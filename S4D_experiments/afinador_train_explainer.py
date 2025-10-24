import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import sys
import os
from itertools import product

# --- CONFIGURACIÓN DE RUTAS ---
PATH_A_TU_PROYECTO_S4D_ECG = '../../kardia_s4d' 
PATH_A_TU_MODELO_S4D_ENTRENADO = '../../kardia_s4d/checkpoint/s4d_15leads/ckpt_best.pth'
PATH_A_TUS_EMBEDDINGS = '../../kardia_s4d/embeddings/embeddings_final.pth'
OUTPUT_TUNING_DIR = 'tuning_results' # Carpeta principal para guardar los resultados

# --- Añadimos las rutas necesarias ---
sys.path.append(PATH_A_TU_PROYECTO_S4D_ECG)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../S4D-ECG')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.s4.s4d import S4D 
from Train import dropout_fn
from txai.models.mask_generators.maskgen import MaskGenerator
from txai.utils.predictors.loss_cl import LabelConsistencyLoss, EmbedConsistencyLoss
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# --- CLASES DE MODELOS Y PÉRDIDA (sin cambios) ---
class S4Model(nn.Module):
    def __init__(self, d_input, d_output=10, d_model=256, n_layers=4, dropout=0.2, prenorm=False, lr=0.001):
        super().__init__();self.prenorm = prenorm;self.encoder = nn.Linear(d_input, d_model);self.s4_layers = nn.ModuleList();self.norms = nn.ModuleList();self.dropouts = nn.ModuleList()
        for _ in range(n_layers):self.s4_layers.append(S4D(d_model, dropout=dropout, transposed=True, lr=min(0.001, lr)));self.norms.append(nn.LayerNorm(d_model));self.dropouts.append(dropout_fn(dropout))
        self.decoder = nn.Linear(d_model, d_output)
    def forward(self, x, **kwargs):
        x = self.encoder(x);x = x.transpose(-1, -2)
        for layer, norm, dropout in zip(self.s4_layers, self.norms, self.dropouts):
            z = x
            if self.prenorm:z = norm(z.transpose(-1, -2)).transpose(-1, -2)
            z, _ = layer(z);z = dropout(z);x = z + x
            if not self.prenorm:x = norm(x.transpose(-1, -2)).transpose(-1, -2)
        x = x.transpose(-1, -2);embedding_secuencia = x;pooled_output = x.mean(dim=1);final_prediction = self.decoder(pooled_output);final_prediction = nn.functional.sigmoid(final_prediction)
        return final_prediction, embedding_secuencia, pooled_output

class S4D_Explainer(nn.Module):
    def __init__(self, s4_model, d_model, max_len, d_inp):
        super().__init__()
        self.s4_model = s4_model
        self.mask_generator = MaskGenerator(d_z=d_model, max_len=max_len, d_inp=d_inp)
    def forward(self, x, times):
        self.s4_model.eval()
        with torch.no_grad():prediction, embedding, pooled_embedding = self.s4_model(x)
        x_T = x.transpose(0, 1);times_T = times.transpose(0, 1);embedding_T = embedding.transpose(0, 1)
        mask_tuple = self.mask_generator(z_seq=embedding_T, src=embedding_T, times=times_T)
        mask = mask_tuple[1]
        return {'prediction': prediction, 'mask': mask, 'pooled_embedding': pooled_embedding}

class Poly1BCELoss(nn.Module):
    def __init__(self, epsilon=2.0, reduction='mean'):
        super().__init__();self.epsilon = epsilon;self.reduction = reduction
    def forward(self, logits, labels):
        if torch.all((logits >= 0) & (logits <= 1)): logits = torch.logit(logits, eps=1e-6)
        bce_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
        pt = torch.exp(-bce_loss)
        poly1_loss = bce_loss + self.epsilon * (1 - pt)
        if self.reduction == 'mean': return poly1_loss.mean()
        elif self.reduction == 'sum': return poly1_loss.sum()
        else: return poly1_loss

# --- BUCLE DE ENTRENAMIENTO MODIFICADO ---
# Ahora acepta los betas como argumentos y devuelve las métricas finales
def train_explainer(explainer, dataloader, optimizer, clf_criterion, device, beta_fidelity, beta_sparsity, beta_consistency):
    explainer.train()
    total_loss, total_fidelity, total_sparsity, total_consistency = 0, 0, 0, 0
    pbar = tqdm(dataloader, desc=f"Entrenando (F:{beta_fidelity}, S:{beta_sparsity}, C:{beta_consistency})", leave=False)

    consistency_criterion_label = LabelConsistencyLoss()
    consistency_criterion_embed = EmbedConsistencyLoss()

    for x, times, y in pbar:
        x, times, y = x.to(device), times.to(device), y.to(device)
        optimizer.zero_grad()
        
        output_original = explainer(x, times)
        prediction_original = output_original['prediction']
        mask_original = output_original['mask']
        embedding_original = output_original['pooled_embedding']

        x_augmented = x + (torch.randn_like(x) * 0.05)
        output_augmented = explainer(x_augmented, times)
        prediction_augmented = output_augmented['prediction']
        embedding_augmented = output_augmented['pooled_embedding']

        sparsity_loss = torch.mean(torch.abs(mask_original))
        
        signal_masked = x * mask_original
        prediction_after_masking, _, _ = explainer.s4_model(signal_masked)
        fidelity_loss = clf_criterion(prediction_after_masking, y)
        
        consistency_loss_label = consistency_criterion_label(prediction_original, prediction_augmented)
        consistency_loss_embed = consistency_criterion_embed(embedding_original, embedding_augmented)
        total_consistency_loss = consistency_loss_label + consistency_loss_embed
        
        loss = (beta_fidelity * fidelity_loss) + (beta_sparsity * sparsity_loss) + (beta_consistency * total_consistency_loss)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_fidelity += fidelity_loss.item()
        total_sparsity += sparsity_loss.item()
        total_consistency += total_consistency_loss.item()
        
    num_batches = len(dataloader)
    avg_metrics = {
        'loss': total_loss / num_batches,
        'fidelity': total_fidelity / num_batches,
        'sparsity': total_sparsity / num_batches,
        'consistency': total_consistency / num_batches
    }
    return avg_metrics


# --- EJECUCIÓN PRINCIPAL: BÚSQUEDA DE HIPERPARÁMETROS (CON CHECKPOINTING Y NORMALIZACIÓN) ---
if __name__ == '__main__':
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Usando dispositivo: {device}")

    # --- Carga de Datos (una sola vez) ---
    print("==> Cargando datos de ECG...")
    data_dict = torch.load(PATH_A_TUS_EMBEDDINGS)
    original_signals = data_dict['original_signals']
    labels = data_dict['labels']
    d_inp, max_len, n_classes = original_signals.shape[2], original_signals.shape[1], labels.shape[1]
    times = torch.arange(max_len).unsqueeze(0).repeat(original_signals.shape[0], 1)
    dataset = TensorDataset(original_signals, times, labels)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # --- Carga del Modelo S4D (una sola vez) ---
    print(f"==> Cargando tu modelo S4D-ECG...")
    s4_model_trained = S4Model(d_input=d_inp, d_output=n_classes, d_model=256, n_layers=4)
    checkpoint = torch.load(PATH_A_TU_MODELO_S4D_ENTRENADO, map_location=device)
    s4_model_trained.load_state_dict(checkpoint['model'])
    s4_model_trained.to(device)
    
    # --- HIPERPARÁMETROS A PROBAR ---
    beta_fidelity_values = [0.1, 0.5, 1.0, 1.5, 2.0]
    beta_sparsity_values = [0.1, 0.5, 1.0, 1.5, 2.0]
    beta_consistency_values = [0.1, 0.5, 1.0, 1.5, 2.0]
    
    epochs = 50
    
    hyperparam_combinations = list(product(beta_fidelity_values, beta_sparsity_values, beta_consistency_values))
    results_history = []

    print(f"\n\n=== INICIANDO BÚSQUEDA DE HIPERPARÁMETROS: {len(hyperparam_combinations)} combinaciones a probar ===")

    # --- BUCLE PRINCIPAL DE AFINACIÓN ---
    for i, (beta_f, beta_s, beta_c) in enumerate(hyperparam_combinations):
        
        run_name = f"run_{i+1}_f_{beta_f}_s_{beta_s}_c_{beta_c}"
        print(f"\n--- Iniciando Corrida {i+1}/{len(hyperparam_combinations)}: {run_name} ---")

        explainer = S4D_Explainer(s4_model=s4_model_trained, d_model=256, max_len=max_len, d_inp=d_inp)
        explainer.to(device)
        optimizer = torch.optim.AdamW(explainer.mask_generator.parameters(), lr=1e-3)
        clf_criterion = Poly1BCELoss(epsilon=2.0)
        
        best_loss_in_run = float('inf')
        best_epoch_in_run = -1
        best_model_state_in_run = None
        best_metrics_in_run = {}

        for epoch in range(epochs):
                    #
            avg_metrics = train_explainer(explainer, dataloader, optimizer, clf_criterion, device, 
                                        beta_fidelity=beta_f, beta_sparsity=beta_s, beta_consistency=beta_c)
            
            
            unweighted_loss = avg_metrics['fidelity'] + avg_metrics['sparsity'] + avg_metrics['consistency']
            
            
            print(f"  Epoch {epoch+1}/{epochs} -> Loss Pond: {avg_metrics['loss']:.4f} | Loss NoPond: {unweighted_loss:.4f} | Fidelidad: {avg_metrics['fidelity']:.4f} | Dispersión: {avg_metrics['sparsity']:.4f} | Consistencia: {avg_metrics['consistency']:.4f}")

            
            current_loss = avg_metrics['loss']
            if current_loss < best_loss_in_run:
                print(f"    ✨ Nuevo mejor resultado en la época {epoch+1}! Loss: {current_loss:.4f} (anterior: {best_loss_in_run:.4f})")
                best_loss_in_run = current_loss
                best_epoch_in_run = epoch + 1
                best_metrics_in_run = avg_metrics
                best_model_state_in_run = {k: v.cpu() for k, v in explainer.state_dict().items()}

        run_dir = os.path.join(OUTPUT_TUNING_DIR, run_name)
        os.makedirs(run_dir, exist_ok=True)
        save_path = os.path.join(run_dir, 'explainer_best.pt')
        
        if best_model_state_in_run:
            torch.save(best_model_state_in_run, save_path)
            print(f"  -> Mejor modelo (de la época {best_epoch_in_run}) guardado en '{save_path}'")
        else:
            print("  -> No se guardó ningún modelo, no hubo entrenamiento exitoso.")

        run_result = {
            'run_name': run_name,
            'best_epoch': best_epoch_in_run,
            'beta_fidelity': beta_f,
            'beta_sparsity': beta_s,
            'beta_consistency': beta_c,
            'best_loss': best_metrics_in_run.get('loss'),
            'best_fidelity': best_metrics_in_run.get('fidelity'),
            'best_sparsity': best_metrics_in_run.get('sparsity'),
            'best_consistency': best_metrics_in_run.get('consistency'),
        }
        results_history.append(run_result)

    # --- RANKING FINAL DE RESULTADOS ---
    print("\n\n=== BÚSQUEDA DE HIPERPARÁMETROS COMPLETADA ===")
    
    if not results_history:
        print("No se completó ninguna corrida. No hay resultados para mostrar.")
    else:
        results_df = pd.DataFrame(results_history)
        
        ### CAMBIO 1: CALCULAR LA PÉRDIDA NORMALIZADA (NO PONDERADA) ###
        results_df['unweighted_loss'] = results_df['best_fidelity'] + results_df['best_sparsity'] + results_df['best_consistency']

        results_df.to_csv(os.path.join(OUTPUT_TUNING_DIR, 'ranking_completo.csv'), index=False)
        print(f"Resultados completos guardados en '{os.path.join(OUTPUT_TUNING_DIR, 'ranking_completo.csv')}'")

        print("\n--- MEJORES 5 MODELOS POR MÉTRICA (MENOR ES MEJOR) ---\n")
        
        ### CAMBIO 2: AÑADIR EL NUEVO RANKING COMO EL MÁS IMPORTANTE ###
        print(">> Ranking por PÉRDIDA NORMALIZADA (SUMA NO PONDERADA - EL MÁS JUSTO):")
        # Mostramos más columnas para tener el contexto completo del ganador
        cols_to_show = ['run_name', 'best_epoch', 'unweighted_loss', 'best_fidelity', 'best_sparsity', 'best_consistency']
        print(results_df.sort_values(by='unweighted_loss', ascending=True)[cols_to_show].head(5).to_string(index=False))

        print("\n>> Ranking por Menor PÉRDIDA DE FIDELIDAD (mejor predicción con máscara):")
        print(results_df.sort_values(by='best_fidelity', ascending=True)[cols_to_show].head(5).to_string(index=False))
        
        print("\n>> Ranking por Menor PÉRDIDA DE DISPERSIÓN (explicaciones más simples):")
        print(results_df.sort_values(by='best_sparsity', ascending=True)[cols_to_show].head(5).to_string(index=False))
        
        print("\n>> Ranking por Menor PÉRDIDA DE CONSISTENCIA (explicaciones más estables):")
        print(results_df.sort_values(by='best_consistency', ascending=True)[cols_to_show].head(5).to_string(index=False))
        
        ### CAMBIO 3: ACLARAR QUÉ SIGNIFICA EL RANKING DE 'best_loss' ###
        print("\n>> Ranking por Menor PÉRDIDA PONDERADA (SESGADO hacia betas bajos):")
        print(results_df.sort_values(by='best_loss', ascending=True)[cols_to_show].head(5).to_string(index=False))