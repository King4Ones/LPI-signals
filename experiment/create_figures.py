from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
DB = ROOT / 'results' / 'warehouse.sqlite'
CLASSES = ['LFM', 'Costas', 'BPSK', 'Frank', 'P1', 'P2', 'P3', 'P4', 'T1', 'T2', 'T3', 'T4']
NAMES = {
    'real_cnn': 'Real CNN',
    'complex_cnn': 'Complex CNN',
    'complex_hso': 'Complex CNN + HSO',
    'hybrid_snr': 'HSO + self-estimated SNR',
}
COLORS = {'real_cnn': '#64748b', 'complex_cnn': '#2563eb', 'complex_hso': '#0f766e', 'hybrid_snr': '#c2410c'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12})


def read_query(query: str):
    with sqlite3.connect(DB) as con:
        return con.execute(query).fetchall()


def metric_curves() -> None:
    rows = read_query('''SELECT model_name,snr_db,accuracy,macro_f1 FROM v_metrics_by_model_snr ORDER BY snr_db''')
    models = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.35), sharex=True)
    for ax, idx, title, ylabel in [
        (axes[0], 2, 'Classification accuracy', 'Accuracy'),
        (axes[1], 3, 'Macro-F1', 'Macro-F1'),
    ]:
        for model in models:
            subset = [r for r in rows if r[0] == model]
            ax.plot([r[1] for r in subset], [r[idx] for r in subset], marker='o', linewidth=1.9,
                    markersize=4, label=NAMES[model], color=COLORS[model])
        ax.set_title(title)
        ax.set_xlabel('SNR (dB)')
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(-20, -9))
        ax.set_ylim(0, 0.55)
        ax.grid(alpha=.25)
    axes[1].legend(frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1.02))
    fig.suptitle('Performance on the held-out synthetic test split (n=216 per SNR)', y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / 'metrics_by_snr.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def confusion_heatmap() -> None:
    for model in ('complex_hso', 'hybrid_snr'):
        rows = read_query(f'''SELECT true_class,predicted_class,sample_count FROM v_confusion_counts
                              WHERE model_name='{model}' AND snr_db=-20''')
        idx = {name: i for i, name in enumerate(CLASSES)}
        cm = np.zeros((12, 12), dtype=int)
        for true_name, pred_name, count in rows:
            cm[idx[true_name], idx[pred_name]] = count
        fig, ax = plt.subplots(figsize=(7.3, 6.4))
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=max(4, cm.max()))
        ax.set_xticks(range(12), CLASSES, rotation=45, ha='right')
        ax.set_yticks(range(12), CLASSES)
        ax.set_xlabel('Predicted class')
        ax.set_ylabel('True class')
        ax.set_title(f'{NAMES[model]} — confusion matrix at −20 dB (18 samples/class)')
        for i in range(12):
            for j in range(12):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                            color='white' if cm[i, j] > cm.max() * .55 else '#14202e', fontsize=8)
        fig.colorbar(im, ax=ax, shrink=.82, label='Number of signals')
        fig.tight_layout()
        fig.savefig(OUT / f'confusion_{model}_snr_m20.png', dpi=220, bbox_inches='tight')
        plt.close(fig)


def block(ax, x, y, w, h, title, body, color='#dbeafe', edge='#1d4ed8', fontsize=9):
    rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.4, joinstyle='round')
    ax.add_patch(rect)
    ax.text(x+w/2, y+h*.67, title, ha='center', va='center', fontweight='bold', fontsize=fontsize)
    ax.text(x+w/2, y+h*.34, body, ha='center', va='center', fontsize=max(fontsize-1, 7), wrap=True)


def model_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 4.7))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5); ax.axis('off')
    block(ax, .15, 2.03, 1.4, .95, 'Complex IQ', '2 × 1024', '#e0f2fe', '#0284c7')
    block(ax, 1.85, 2.03, 2.25, .95, 'Complex feature extractor', '3 × complex Conv1D\nModReLU + average pooling', '#dbeafe', '#2563eb')
    block(ax, 4.4, 2.03, 1.9, .95, 'HSO pooling', 'Hermitian covariance\n24 × 24 → 576 values', '#ccfbf1', '#0f766e')
    block(ax, 6.65, 2.03, 1.7, .95, 'Shared descriptor', '576 real features', '#f1f5f9', '#475569')
    block(ax, 8.72, 3.43, 2.05, .9, 'SNR auxiliary head', '11-bin probability vector', '#ffedd5', '#c2410c')
    block(ax, 8.72, .68, 2.05, .9, 'Classifier head', 'HSO descriptor +\nSNR probabilities', '#fee2e2', '#b91c1c')
    block(ax, 11.22, .68, 1.95, .9, 'Class output', '12 waveform types', '#fce7f3', '#be185d')
    ax.annotate('', xy=(1.85,2.5), xytext=(1.55,2.5), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(4.4,2.5), xytext=(4.1,2.5), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(6.65,2.5), xytext=(6.3,2.5), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(8.72,3.85), xytext=(8.35,2.78), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(8.72,1.15), xytext=(8.35,2.22), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(11.22,1.13), xytext=(10.77,1.13), arrowprops={'arrowstyle':'->','lw':1.6})
    ax.annotate('', xy=(9.75,1.58), xytext=(9.75,3.42), arrowprops={'arrowstyle':'->','lw':1.6,'connectionstyle':'arc3,rad=-.35'})
    ax.text(7.2, .13, 'Training: L = Lclass + 0.25 × Lsnr.  Inference: true SNR is not provided.',
            ha='center', fontsize=9, color='#475569')
    fig.tight_layout()
    fig.savefig(OUT / 'hybrid_model.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def warehouse_diagram() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 7.2); ax.axis('off')
    dims = [
        (0.2, 5.45, 'dim_dataset', 'id, generator, seed, range'),
        (0.2, 3.9, 'dim_signal_class', 'class, waveform family'),
        (0.2, 2.35, 'dim_snr', 'SNR dB, SNR band'),
        (0.2, .8, 'dim_split', 'train / validation / test'),
        (4.0, 5.2, 'fact_signal', 'one signal × SNR × split\nsource_id, sample_id, file row'),
        (8.5, 5.2, 'fact_prediction', 'one model prediction × signal\ntrue/predicted class, confidence'),
        (8.5, 2.65, 'dim_experiment_run', 'model, seed, epoch, latency'),
        (8.5, .75, 'dim_model', 'architecture, pooling, SNR-aware'),
        (4.0, 1.7, 'fact_class_snr_metric', 'one run × class × SNR\naccuracy, precision, recall, F1'),
    ]
    for x,y,title,body in dims:
        fact = title.startswith('fact')
        block(ax,x,y,3.15,1.05,title,body,'#dbeafe' if not fact else '#dcfce7',
              '#2563eb' if not fact else '#15803d',8)
    # Relationships are deliberately routed through whitespace to avoid crossing labels.
    for start,end in [((3.35,5.95),(4.0,5.85)),((3.35,4.4),(4.0,5.55)),
                      ((3.35,2.85),(4.0,5.35)),((3.35,1.3),(4.0,5.25)),
                      ((7.15,5.72),(8.5,5.72)),((10.05,3.7),(10.05,5.2)),
                      ((8.5,3.15),(7.15,2.25)),((3.35,4.45),(4.0,2.25)),
                      ((3.35,2.8),(4.0,2.25)),((10.05,1.8),(10.05,2.65))]:
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.0,'color':'#64748b'})
    ax.annotate('', xy=(8.5,5.55), xytext=(3.35,4.45),
                arrowprops={'arrowstyle':'->','lw':1.0,'color':'#64748b','connectionstyle':'arc3,rad=-.28'})
    ax.text(6.25,6.75,'Analytical warehouse: SQLite star-schema constellation',ha='center',fontsize=13,fontweight='bold')
    ax.text(6.25,.12,'Waveform arrays stay in compressed NPZ files; SQLite stores IDs, lineage and analytical measures.',
            ha='center',fontsize=9,color='#475569')
    fig.tight_layout()
    fig.savefig(OUT / 'warehouse_schema.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.3, 3.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 3.6); ax.axis('off')
    boxes=[
        (0.1,'Signal generator','12 modulation classes\n120 sources/class'),
        (2.4,'Staging + QA','AWGN −20…−10 dB\nmanifest + split checks'),
        (4.7,'Model runs','4 architectures\ntrain / validate / test'),
        (7.0,'ETL','map IDs, measures\nvalidate keys + counts'),
        (9.3,'Warehouse','SQLite facts +\ndimensions'),
        (11.6,'OLAP / reports','SQL roll-up, drill-down\nmetrics + figures'),
    ]
    for x,title,body in boxes:
        block(ax,x,1.25,2.0,1.05,title,body,'#eff6ff','#2563eb',8)
    for x1,x2 in [(2.1,2.4),(4.4,4.7),(6.7,7.0),(9.0,9.3),(11.3,11.6)]:
        ax.annotate('',xy=(x2,1.78),xytext=(x1,1.78),arrowprops={'arrowstyle':'->','lw':1.5,'color':'#334155'})
    ax.text(7,3.0,'Experiment data space and analytical pipeline',ha='center',fontsize=13,fontweight='bold')
    ax.text(7,.55,'Lineage: dataset seed → source_id → noisy sample_id → model + run seed → prediction and metric rows',
            ha='center',fontsize=9,color='#475569')
    fig.tight_layout()
    fig.savefig(OUT / 'data_pipeline.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    metric_curves()
    confusion_heatmap()
    model_diagram()
    warehouse_diagram()
    pipeline_diagram()
    print('Figures:', ', '.join(sorted(p.name for p in OUT.glob('*.png'))))
