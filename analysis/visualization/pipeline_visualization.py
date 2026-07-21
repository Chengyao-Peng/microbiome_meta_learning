"""
STUNT Meta-Learning Pipeline - Single Publication Figure
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, PathPatch
from matplotlib.path import Path
import numpy as np

# Set up figure
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# Color scheme
c = {
    'data': '#BBDEFB', 'data_e': '#1565C0',
    'train': '#C8E6C9', 'train_e': '#2E7D32',
    'test': '#F8BBD9', 'test_e': '#AD1457',
    'model': '#E1BEE7', 'model_e': '#6A1B9A',
    'eval': '#FFF9C4', 'eval_e': '#F9A825',
    'arrow': '#37474F', 'text': '#212121', 'sub': '#757575'
}

def box(x, y, w, h, text, fc, ec, fs=8, sub=None, bold=False, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,rounding_size=0.1",
                                 facecolor=fc, edgecolor=ec, linewidth=1.5, alpha=alpha))
    weight = 'bold' if bold else 'normal'
    ty = y + h/2 + 0.08 if sub else y + h/2
    ax.text(x + w/2, ty, text, ha='center', va='center', fontsize=fs, fontweight=weight, color=c['text'])
    if sub:
        ax.text(x + w/2, y + h/2 - 0.15, sub, ha='center', va='center', fontsize=fs-2, color=c['sub'], style='italic')

def arrow(s, e, rad=0):
    ax.add_patch(FancyArrowPatch(s, e, arrowstyle='-|>', mutation_scale=10,
                                  color=c['arrow'], linewidth=1.2,
                                  connectionstyle=f'arc3,rad={rad}'))

def section(x, y, w, h, label, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,rounding_size=0.15",
                                 facecolor='white', edgecolor=ec, linewidth=2, linestyle='--', alpha=0.3))
    ax.add_patch(FancyBboxPatch((x, y+h-0.35), w, 0.35, boxstyle="round,rounding_size=0.08",
                                 facecolor=ec, edgecolor='none'))
    ax.text(x + w/2, y + h - 0.17, label, ha='center', va='center', fontsize=9, fontweight='bold', color='white')

# =====================================================================
# ROW 1: Data Sources
# =====================================================================
box(0.3, 8.8, 2.2, 0.8, 'GMrepo v2', c['data'], c['data_e'], fs=9, sub='52,633 runs', bold=True)

box(3.2, 8.8, 2.0, 0.8, 'Filtering', c['data'], c['data_e'], fs=8, sub='5,895 samples')
arrow((2.5, 9.2), (3.2, 9.2))

box(5.8, 8.8, 2.0, 0.8, 'Preprocessing', c['data'], c['data_e'], fs=8, sub='177 species')
arrow((5.2, 9.2), (5.8, 9.2))
ax.text(6.8, 8.55, 'CLR + Z-score', ha='center', va='top', fontsize=6, color=c['sub'])

# Split arrows
arrow((7.8, 9.0), (8.5, 8.0), rad=0.2)
arrow((7.8, 9.4), (8.5, 9.4), rad=0)

# =====================================================================
# ROW 2: Meta-Training (top right) and Meta-Testing data (bottom right)
# =====================================================================
# Meta-training box
section(8.3, 8.7, 5.3, 1.0, 'Meta-Training Data', c['train_e'])
ax.text(10.95, 9.05, '52 projects (unlabeled)', ha='center', va='center', fontsize=8, color=c['text'])

# Meta-testing box
section(8.3, 7.3, 5.3, 1.0, 'Meta-Testing Data', c['test_e'])
ax.text(10.95, 7.65, '5 projects (IBD, T1D, RA, NAFLD, GDM)', ha='center', va='center', fontsize=7, color=c['text'])

# =====================================================================
# ROW 3: STUNT Meta-Training Pipeline
# =====================================================================
section(0.2, 4.6, 7.2, 3.8, 'STUNT Meta-Training', c['train_e'])

# Task generation
box(0.5, 7.4, 1.5, 0.7, 'Feature\nMasking', c['train'], c['train_e'], fs=7)
ax.text(1.25, 7.15, '20-50%', ha='center', va='top', fontsize=6, color=c['sub'])

box(2.3, 7.4, 1.5, 0.7, 'K-means\nClustering', c['train'], c['train_e'], fs=7)
ax.text(3.05, 7.15, 'k=10', ha='center', va='top', fontsize=6, color=c['sub'])

box(4.1, 7.4, 1.5, 0.7, 'Sample\nS & Q', c['train'], c['train_e'], fs=7)
ax.text(4.85, 7.15, 'pseudo-labels', ha='center', va='top', fontsize=6, color=c['sub'])

arrow((2.0, 7.75), (2.3, 7.75))
arrow((3.8, 7.75), (4.1, 7.75))

# Support/Query visualization
ax.add_patch(Rectangle((5.9, 7.35), 0.6, 0.4, facecolor='#81C784', edgecolor=c['train_e']))
ax.text(6.2, 7.55, 'S', ha='center', va='center', fontsize=8, fontweight='bold', color='white')
ax.add_patch(Rectangle((6.55, 7.35), 0.6, 0.4, facecolor='#4CAF50', edgecolor=c['train_e']))
ax.text(6.85, 7.55, 'Q', ha='center', va='center', fontsize=8, fontweight='bold', color='white')

# MLP Network
box(0.5, 5.8, 6.6, 1.1, '', c['model'], c['model_e'], alpha=0.4)
ax.text(3.8, 6.7, 'MLP Embedding Z_θ', ha='center', va='center', fontsize=8, fontweight='bold', color=c['model_e'])

# Network layers
layers = [(0.8, '177', 'Input'), (2.4, '1024', 'Hidden'), (4.0, '1024', 'ReLU'), (5.6, '1024', 'Embed')]
for i, (x, dim, label) in enumerate(layers):
    intensity = 0.4 + i * 0.15
    ax.add_patch(FancyBboxPatch((x, 5.95), 1.3, 0.5, boxstyle="round,rounding_size=0.08",
                                 facecolor=plt.cm.Purples(intensity), edgecolor=c['model_e']))
    ax.text(x + 0.65, 6.2, dim, ha='center', va='center', fontsize=7, fontweight='bold', color='white')
    if i < 3:
        arrow((x + 1.3, 6.2), (x + 1.5, 6.2))

# Prototypical learning
ax.text(3.8, 5.5, 'Prototypical Learning', ha='center', va='center', fontsize=8, fontweight='bold', color=c['train_e'])

# Prototypes
proto_colors = ['#EF5350', '#42A5F5', '#66BB6A', '#FFA726', '#AB47BC']
for i, col in enumerate(proto_colors):
    cx = 1.5 + i * 1.2
    ax.add_patch(Circle((cx, 5.0), 0.2, facecolor=col, edgecolor='white', linewidth=1.5))
    ax.text(cx, 5.0, f'μ{i+1}', ha='center', va='center', fontsize=6, color='white', fontweight='bold')

ax.text(6.8, 5.0, '...', ha='center', va='center', fontsize=10, fontweight='bold')

# Loss
ax.text(3.8, 4.75, 'Cross-Entropy Loss → Backprop', ha='center', va='center', fontsize=7, color=c['sub'], style='italic')

# Connection from training data
arrow((10.95, 8.7), (3.8, 8.3), rad=0.3)

# =====================================================================
# ROW 4: Meta-Testing Pipeline
# =====================================================================
section(7.7, 3.1, 6.0, 4.0, 'STUNT Meta-Testing', c['test_e'])

# Episode split
ax.text(10.7, 6.65, 'Episodic Evaluation (M=100)', ha='center', va='center', fontsize=8, fontweight='bold', color=c['test_e'])

# Data split boxes
ax.add_patch(Rectangle((8.0, 5.9), 1.3, 0.55, facecolor='#F48FB1', edgecolor=c['test_e'], linewidth=1))
ax.text(8.65, 6.18, 'Support', ha='center', va='center', fontsize=7, fontweight='bold')
ax.text(8.65, 5.95, 'K/class', ha='center', va='top', fontsize=5, color=c['sub'])

ax.add_patch(Rectangle((9.5, 5.9), 1.3, 0.55, facecolor='#EC407A', edgecolor=c['test_e'], linewidth=1))
ax.text(10.15, 6.18, 'Query', ha='center', va='center', fontsize=7, fontweight='bold')
ax.text(10.15, 5.95, 'n=10', ha='center', va='top', fontsize=5, color=c['sub'])

ax.add_patch(Rectangle((11.0, 5.9), 2.3, 0.55, facecolor='#C2185B', edgecolor=c['test_e'], linewidth=1))
ax.text(12.15, 6.18, 'Remaining', ha='center', va='center', fontsize=7, fontweight='bold', color='white')
ax.text(12.15, 5.95, 'for baselines', ha='center', va='top', fontsize=5, color='#F8BBD9')

# STUNT inference
box(8.0, 4.8, 5.3, 0.8, 'STUNT: Z_θ(x) → nearest prototype', c['model'], c['model_e'], fs=8, bold=True)
ax.text(10.65, 4.6, 'ŷ = argmin ||Z_θ(x) - μc||²', ha='center', va='top', fontsize=7, color=c['sub'], style='italic')

# Baselines
box(8.0, 3.5, 2.5, 0.8, 'Few-shot\nLR / RF', c['eval'], c['eval_e'], fs=7)
ax.text(9.25, 3.3, 'support only', ha='center', va='top', fontsize=5, color=c['sub'])

box(10.8, 3.5, 2.5, 0.8, 'Full-data\nLR / RF', c['eval'], c['eval_e'], fs=7)
ax.text(12.05, 3.3, 'upper bound', ha='center', va='top', fontsize=5, color=c['sub'])

# Connection from testing data
arrow((10.95, 7.3), (10.7, 6.8))

# Checkpoint arrow from training to testing
box(4.5, 3.3, 2.5, 0.7, 'Checkpoints\n(K=1 to 10)', c['model'], c['model_e'], fs=7, bold=True)
arrow((3.8, 4.6), (5.75, 4.0))
arrow((7.0, 3.65), (8.0, 5.2), rad=-0.3)

# =====================================================================
# ROW 5: Evaluation
# =====================================================================
section(0.2, 0.4, 13.5, 2.6, 'Evaluation & Statistical Analysis', c['eval_e'])

# Metrics
box(0.5, 1.3, 3.5, 1.2, '', c['eval'], c['eval_e'], alpha=0.5)
ax.text(2.25, 2.35, 'Metrics', ha='center', va='center', fontsize=8, fontweight='bold', color=c['eval_e'])
metrics = ['Balanced Accuracy', 'Macro F1', 'AUC-ROC', 'Sensitivity/Specificity']
for i, m in enumerate(metrics):
    ax.text(0.7, 2.0 - i*0.2, f'• {m}', ha='left', va='center', fontsize=6, color=c['text'])

# Statistical tests
box(4.3, 1.3, 3.8, 1.2, '', c['eval'], c['eval_e'], alpha=0.5)
ax.text(6.2, 2.35, 'Statistical Tests', ha='center', va='center', fontsize=8, fontweight='bold', color=c['eval_e'])
stats = ['Bootstrap CI (95%)', 'Wilcoxon signed-rank', 'STUNT vs baselines (α=0.05)']
for i, s in enumerate(stats):
    ax.text(4.5, 2.0 - i*0.2, f'• {s}', ha='left', va='center', fontsize=6, color=c['text'])

# Output
box(8.4, 1.3, 3.0, 1.2, '', c['data'], c['data_e'], alpha=0.5)
ax.text(9.9, 2.35, 'Results', ha='center', va='center', fontsize=8, fontweight='bold', color=c['data_e'])
outputs = ['Performance curves', 'Statistical comparisons', 'Embedding analysis']
for i, o in enumerate(outputs):
    ax.text(8.6, 2.0 - i*0.2, f'• {o}', ha='left', va='center', fontsize=6, color=c['text'])

# Visualization
box(11.7, 1.3, 1.8, 1.2, 'Figures', c['data'], c['data_e'], fs=8, bold=True)

# Arrows to evaluation
arrow((10.7, 3.1), (6.2, 2.7), rad=0.2)
arrow((3.8, 3.3), (3.8, 2.7))

# =====================================================================
# Title
# =====================================================================
ax.text(7, 9.75, 'STUNT: Self-supervised Meta-Learning for Microbiome Disease Classification',
        ha='center', va='center', fontsize=12, fontweight='bold', color=c['text'])

# Save
plt.tight_layout()
plt.savefig('figures/pipeline_figure.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('figures/pipeline_figure.pdf',
            bbox_inches='tight', facecolor='white')
print("Saved: figures/pipeline_figure.png and figures/pipeline_figure.pdf")
plt.close()
