import sys
import os
import argparse

# Agrega el directorio padre al Python Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../kardia_s4d/')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch, torch.nn as nn, numpy as np, matplotlib.pyplot as plt, sys, os
from src.models.s4.s4d import S4D
from Train import dropout_fn
from txai.models.mask_generators.maskgen import MaskGenerator
import warnings
import wfdb
import matplotlib.gridspec as gridspec
warnings.filterwarnings("ignore", category=UserWarning)

# (Pega aquí tus clases S4Model y S4D_Explainer completas)
class S4Model(nn.Module):
    # ... tu clase S4Model completa ...
    def __init__(self, d_input, d_output=8, d_model=256, n_layers=4, dropout=0.2, prenorm=False, lr=0.001):
        super().__init__(); self.prenorm = prenorm; self.encoder = nn.Linear(d_input, d_model); self.s4_layers = nn.ModuleList(); self.norms = nn.ModuleList(); self.dropouts = nn.ModuleList()
        for _ in range(n_layers): self.s4_layers.append(S4D(d_model, dropout=dropout, transposed=True, lr=min(0.001, lr))); self.norms.append(nn.LayerNorm(d_model)); self.dropouts.append(dropout_fn(dropout))
        self.decoder = nn.Linear(d_model, d_output)
    def forward(self, x, times, **kwargs):
        x = self.encoder(x); x = x.transpose(-1, -2)
        for layer, norm, dropout in zip(self.s4_layers, self.norms, self.dropouts):
            z = x
            if self.prenorm: z = norm(z.transpose(-1, -2)).transpose(-1, -2)
            z, _ = layer(z); z = dropout(z); x = z + x
            if not self.prenorm: x = norm(x.transpose(-1, -2)).transpose(-1, -2)
        x = x.transpose(-1, -2); embedding_secuencia = x; pooled_output = x.mean(dim=1); final_prediction = self.decoder(pooled_output); final_prediction = nn.functional.sigmoid(final_prediction)
        return final_prediction, embedding_secuencia

class S4D_Explainer(nn.Module):
    # ... tu clase S4D_Explainer completa ...
    def __init__(self, s4_model, d_model, max_len, d_inp):
        super().__init__()
        self.s4_model = s4_model
        self.mask_generator = MaskGenerator(d_z=d_model, max_len=max_len, d_inp=d_inp)
    def forward(self, x, times):
        self.s4_model.eval();
        with torch.no_grad(): prediction, embedding = self.s4_model(x, times)
        embedding_T = embedding.transpose(0, 1); times_T = times.transpose(0, 1)
        mask_tuple = self.mask_generator(z_seq=embedding_T, src=embedding_T, times=times_T); mask = mask_tuple[1]
        return {'prediction': prediction, 'mask': mask}

# --- FUNCIONES AUXILIARES ---
def preprocess_raw_ecg(raw_signal, sampling_hz=100, target_duration_s=2.5):
    """Convierte una señal cruda (1000, 12) al formato del modelo (250, 15)."""
    target_len = int(sampling_hz * target_duration_s)
    lead_ii_long = raw_signal[:, 1]
    other_11_leads = np.delete(raw_signal, 1, axis=1)
    other_11_leads_short = other_11_leads[:target_len, :]
    lead_ii_segments = lead_ii_long.reshape(4, target_len).T
    lead_i = other_11_leads_short[:, 0:1]
    leads_after_ii = other_11_leads_short[:, 1:]
    processed_signal = np.concatenate([lead_i, lead_ii_segments, leads_after_ii], axis=1)
    return processed_signal

def add_ecg_grid(ax, data_length, sampling_rate=100, major_color='#d62728', minor_color='#ffb6b9'):
    """Agrega una grilla estilo ECG profesional al eje."""
    minor_interval_samples = int(0.04 * sampling_rate)
    for x in range(0, data_length, minor_interval_samples):
        ax.axvline(x=x, color=minor_color, linewidth=0.3, alpha=0.6, zorder=0)
    major_interval_samples = int(0.2 * sampling_rate)
    for x in range(0, data_length, major_interval_samples):
        ax.axvline(x=x, color=major_color, linewidth=0.6, alpha=0.8, zorder=0)
    y_range = ax.get_ylim()
    y_minor_interval = (y_range[1] - y_range[0]) / 20
    for y in np.arange(y_range[0], y_range[1], y_minor_interval):
        ax.axhline(y=y, color=minor_color, linewidth=0.3, alpha=0.6, zorder=0)
    y_major_interval = (y_range[1] - y_range[0]) / 4
    for y in np.arange(y_range[0], y_range[1], y_major_interval):
        ax.axhline(y=y, color=major_color, linewidth=0.6, alpha=0.8, zorder=0)

# --- FUNCIÓN PRINCIPAL DE PLOTEO CON EXPLICACIÓN ---
def plot_ecg_with_explanation(raw_signal, saliency_map, output_path, sampling_rate=100):
    """
    Plotea un ECG de 12 derivaciones con su explicación de saliency superpuesta.
    
    Args:
        raw_signal (np.array): La señal cruda de (1000, 12).
        saliency_map (np.array): El mapa de importancia de (250, 15).
        output_path (str): Ruta para guardar la imagen.
        sampling_rate (int): Frecuencia de muestreo.
    """
    fig = plt.figure(figsize=(24, 16), facecolor='#fef9f3')
    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.1, wspace=0.05, 
                          left=0.05, right=0.95, top=0.95, bottom=0.05)
    
    lead_layout = [
        ['I', 'aVR', 'V1', 'V4'], ['II', 'aVL', 'V2', 'V5'], ['III', 'aVF', 'V3', 'V6']
    ]
    
    raw_indices_map = {'I': 0, 'II': 1, 'III': 2, 'aVR': 3, 'aVL': 4, 'aVF': 5, 'V1': 6, 'V2': 7, 'V3': 8, 'V4': 9, 'V5': 10, 'V6': 11}
    saliency_indices_map = {'I': 0, 'II': 1, 'III': 5, 'aVR': 6, 'aVL': 7, 'aVF': 8, 'V1': 9, 'V2': 10, 'V3': 11, 'V4': 12, 'V5': 13, 'V6': 14}

    time_axis_short = np.arange(int(2.5 * sampling_rate))
    highlight_color = 'dodgerblue' # ¡Color celeste para las zonas resaltadas!

    # Calcular límites Y consistentes por fila
    row_ylims = []
    for row_leads in lead_layout:
        row_min = min(np.min(raw_signal[:len(time_axis_short), raw_indices_map[l]]) for l in row_leads)
        row_max = max(np.max(raw_signal[:len(time_axis_short), raw_indices_map[l]]) for l in row_leads)
        margin = (row_max - row_min) * 0.2
        row_ylims.append((row_min - margin, row_max + margin))

    # Dibujar las 12 derivaciones estándar
    for row_idx, row_leads in enumerate(lead_layout):
        for col_idx, lead in enumerate(row_leads):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.set_facecolor('#fef9f3')
            ax.set_ylim(row_ylims[row_idx]); ax.set_xlim(0, len(time_axis_short))
            add_ecg_grid(ax, len(time_axis_short), sampling_rate)
            
            signal_lead = raw_signal[:len(time_axis_short), raw_indices_map[lead]]
            # Para la derivación II, usamos la saliency de su primer segmento
            saliency_lead = saliency_map[:, saliency_indices_map[lead]]

            # Plotear la señal y la explicación
            ax.plot(time_axis_short, signal_lead, color='black', linewidth=1.2, zorder=10)
            ax.fill_between(time_axis_short, *ax.get_ylim(), where=saliency_lead > 0.5, 
                            color=highlight_color, alpha=0.6, zorder=5)

            ax.set_title(lead, loc='left', fontsize=14, fontweight='bold', pad=2)
            ax.set_xticks([]); ax.set_yticks([]);
            for spine in ax.spines.values(): spine.set_visible(False)
            
    # Dibujar la tira de ritmo (Lead II de 10s)
    ax_rhythm = fig.add_subplot(gs[3, :])
    ax_rhythm.set_facecolor('#fef9f3')

    lead_ii_long_signal = raw_signal[:, raw_indices_map['II']]
    time_axis_long = np.arange(len(lead_ii_long_signal))
    
    # Reconstruir saliency de 10s para Lead II
    saliency_ii_long = np.concatenate([saliency_map[:, i] for i in [1, 2, 3, 4]])

    rhythm_min, rhythm_max = np.min(lead_ii_long_signal), np.max(lead_ii_long_signal)
    rhythm_margin = (rhythm_max - rhythm_min) * 0.2
    ax_rhythm.set_ylim(rhythm_min - rhythm_margin, rhythm_max + rhythm_margin); ax_rhythm.set_xlim(0, len(time_axis_long))
    add_ecg_grid(ax_rhythm, len(time_axis_long), sampling_rate)

    # Plotear la señal y la explicación
    ax_rhythm.plot(time_axis_long, lead_ii_long_signal, color='black', linewidth=1.2, zorder=10)
    ax_rhythm.fill_between(time_axis_long, *ax_rhythm.get_ylim(), where=saliency_ii_long > 0.5,
                           color=highlight_color, alpha=0.6, zorder=5)

    ax_rhythm.set_title(f'Rhythm strip II - 25 mm/s', loc='left', fontsize=14, fontweight='bold', pad=5)
    ax_rhythm.set_xticks([]); ax_rhythm.set_yticks([]);
    for spine in ax_rhythm.spines.values(): spine.set_visible(False)
     
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#fef9f3')
    print(f"\n==> Gráfico de explicación guardado en: {output_path}")
    plt.close()


# --- PROGRAMA PRINCIPAL ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Genera y visualiza una explicación de ECG en formato clínico.')
    parser.add_argument('--s4_model_path', type=str, default='../../kardia_s4d/checkpoint/s4d_15leads/ckpt_best.pth', help='Ruta al modelo S4D entrenado.')
    #parser.add_argument('--explainer_path', type=str, default='models/my_s4d_explainer.pt', help='Ruta al explicador entrenado.')
    parser.add_argument('--explainer_path', type=str, default='tuning_results/run_73_f_1.0_s_2.0_c_1.0/explainer_best.pt', help='Ruta al explicador entrenado.')
    parser.add_argument('--ecg_path', type=str, required=True, help='Ruta al archivo ECG (.hea o .dat, sin extensión).')
    parser.add_argument('--output', type=str, default=None, help='Ruta de salida para la imagen.')
    args = parser.parse_args()

    # 1. Cargar la señal cruda
    print(f"==> 1. Cargando señal ECG desde: {args.ecg_path}")
    
    raw_signal = wfdb.rdsamp(args.ecg_path)[0]

    # 2. Pre-procesar para el modelo
    print(f"==> 2. Pre-procesando señal para el modelo S4D...")
    processed_signal = preprocess_raw_ecg(raw_signal)
    
    # 3. Cargar modelos
    print(f"==> 3. Cargando modelos S4D y Explicador...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    max_len, d_inp_model, n_classes = processed_signal.shape[0], processed_signal.shape[1], 8
    
    s4_model = S4Model(d_input=d_inp_model, d_output=n_classes, d_model=256)
    checkpoint = torch.load(args.s4_model_path, map_location=device)
    s4_model.load_state_dict(checkpoint['model'])
    
    explainer = S4D_Explainer(s4_model=s4_model, d_model=256, max_len=max_len, d_inp=d_inp_model)
    explainer.load_state_dict(torch.load(args.explainer_path, map_location=device))
    explainer.to(device); explainer.eval()
    
    # 4. Generar la explicación
    print(f"==> 4. Generando mapa de importancia (saliency map)...")
    signal_batch = torch.from_numpy(processed_signal.copy().astype(np.float32)).unsqueeze(0).to(device)
    time_batch = torch.arange(max_len).unsqueeze(0).to(device).float()
    output = explainer(signal_batch, time_batch)
    saliency_map_np = output['mask'].cpu().detach().numpy().squeeze(0)

    # 5. Graficar el resultado
    print(f"==> 5. Creando visualización clínica...")
    output_path = "/home/diego/KardiaApp/TimeXplusplus/S4D_experiments/visualizations/resultados"
    plot_ecg_with_explanation(raw_signal, saliency_map_np, output_path)