"""
UMAP visualization of microbiome samples colored by health status.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
try:
    from umap import UMAP
except ImportError:
    from umap.umap_ import UMAP
import os

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import load_studies, encode_labels

# Study display names
STUDY_NAMES = {
    'PRJEB7949': 'Inflammatory Bowel Disease',
    'PRJNA289586': 'Type 1 Diabetes',
    'PRJNA356102': 'Rheumatoid Arthritis',
    'PRJNA373901': 'Non-alcoholic Fatty Liver Disease',
    'PRJNA401977': 'Gestational Diabetes Mellitus'
}

SHORT_NAMES = {
    'PRJEB7949': 'IBD',
    'PRJNA289586': 'T1D',
    'PRJNA356102': 'RA',
    'PRJNA373901': 'NAFLD',
    'PRJNA401977': 'GDM'
}

# PERMANOVA R² values (from analysis)
PERMANOVA_R2 = {
    'PRJEB7949': 0.167,
    'PRJNA289586': 0.037,
    'PRJNA356102': 0.008,
    'PRJNA373901': 0.010,
    'PRJNA401977': 0.011
}

PERMANOVA_P = {
    'PRJEB7949': 0.001,
    'PRJNA289586': 0.009,
    'PRJNA356102': 0.080,
    'PRJNA373901': 0.816,
    'PRJNA401977': 0.015
}


def create_umap_panel():
    """Create a panel of UMAP plots for all studies."""

    studies = load_studies()
    study_order = ['PRJEB7949', 'PRJNA289586', 'PRJNA401977', 'PRJNA356102', 'PRJNA373901']

    # Create figure with 1 row, 5 columns
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    # Colors for classes
    colors = {'Control': '#3498db', 'Disease': '#e74c3c'}

    for idx, study_id in enumerate(study_order):
        ax = axes[idx]

        # Find study
        study = next(s for s in studies if s['study_name'] == study_id)

        # Load data
        X = np.load(study['x_path'])
        y_string = np.load(study['y_path'])
        y = encode_labels(y_string, study_id)

        # UMAP
        umap = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        X_umap = umap.fit_transform(X)

        # Plot
        for label, color, name in [(0, colors['Control'], 'Control'),
                                    (1, colors['Disease'], 'Disease')]:
            mask = y == label
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                      c=color, label=name, alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

        # Title with PERMANOVA results
        r2 = PERMANOVA_R2[study_id]
        p = PERMANOVA_P[study_id]
        p_str = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"

        ax.set_title(f"{SHORT_NAMES[study_id]}\n(R² = {r2:.3f}, {p_str})", fontsize=11)
        ax.set_xlabel('UMAP1', fontsize=10)
        if idx == 0:
            ax.set_ylabel('UMAP2', fontsize=10)

        # Remove ticks for cleaner look
        ax.set_xticks([])
        ax.set_yticks([])

        # Add legend only to first plot
        if idx == 0:
            ax.legend(loc='upper left', fontsize=9)

    plt.tight_layout()

    # Save
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/umap_all_studies.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/umap_all_studies.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Saved: figures/umap_all_studies.pdf")
    print("Saved: figures/umap_all_studies.png")


def create_umap_grid():
    """Create a 2x3 grid of UMAP plots (better for some layouts)."""

    studies = load_studies()
    study_order = ['PRJEB7949', 'PRJNA289586', 'PRJNA401977', 'PRJNA356102', 'PRJNA373901']

    # Create figure with 2 rows, 3 columns
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    # Colors for classes
    colors = {'Control': '#3498db', 'Disease': '#e74c3c'}

    for idx, study_id in enumerate(study_order):
        ax = axes[idx]

        # Find study
        study = next(s for s in studies if s['study_name'] == study_id)

        # Load data
        X = np.load(study['x_path'])
        y_string = np.load(study['y_path'])
        y = encode_labels(y_string, study_id)

        n_control = np.sum(y == 0)
        n_disease = np.sum(y == 1)

        # UMAP
        umap = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        X_umap = umap.fit_transform(X)

        # Plot
        for label, color, name in [(0, colors['Control'], 'Control'),
                                    (1, colors['Disease'], 'Disease')]:
            mask = y == label
            n = mask.sum()
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                      c=color, label=f'{name} (n={n})', alpha=0.7, s=60,
                      edgecolors='white', linewidth=0.5)

        # Title with study info and PERMANOVA results
        r2 = PERMANOVA_R2[study_id]
        p = PERMANOVA_P[study_id]
        p_str = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"

        ax.set_title(f"{STUDY_NAMES[study_id]}\n({study_id})", fontsize=11)

        # Add PERMANOVA annotation
        ax.text(0.02, 0.98, f"PERMANOVA\nR² = {r2:.3f}\n{p_str}",
                transform=ax.transAxes, fontsize=9, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_xlabel('UMAP1', fontsize=10)
        ax.set_ylabel('UMAP2', fontsize=10)

        # Remove ticks
        ax.set_xticks([])
        ax.set_yticks([])

        # Legend
        ax.legend(loc='lower right', fontsize=8)

    # Hide the 6th subplot
    axes[5].axis('off')

    plt.tight_layout()

    # Save
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/umap_grid.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/umap_grid.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Saved: figures/umap_grid.pdf")
    print("Saved: figures/umap_grid.png")


def print_sample_table():
    """Print sample size table for the results section."""

    studies = load_studies()
    study_order = ['PRJEB7949', 'PRJNA289586', 'PRJNA401977', 'PRJNA356102', 'PRJNA373901']

    print("\nTable: Sample characteristics of the five metagenomic studies")
    print("=" * 85)
    print(f"{'Project ID':<12} {'Disease':<35} {'Control':<10} {'Disease':<10} {'Total':<8}")
    print("-" * 85)

    total_control = 0
    total_disease = 0

    for study_id in study_order:
        study = next(s for s in studies if s['study_name'] == study_id)

        y_string = np.load(study['y_path'])
        y = encode_labels(y_string, study_id)

        n_control = np.sum(y == 0)
        n_disease = np.sum(y == 1)
        n_total = len(y)

        total_control += n_control
        total_disease += n_disease

        print(f"{study_id:<12} {STUDY_NAMES[study_id]:<35} {n_control:<10} {n_disease:<10} {n_total:<8}")

    print("-" * 85)
    print(f"{'Total':<12} {'':<35} {total_control:<10} {total_disease:<10} {total_control + total_disease:<8}")
    print("=" * 85)


if __name__ == "__main__":
    np.random.seed(42)

    print("Generating UMAP visualizations...")
    create_umap_panel()
    create_umap_grid()

    print_sample_table()
