"""Figures for few-shot meta-learning experiment results."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import MODEL_NAMES, MODEL_ORDER, KS


def sort_models(models):
    """Sort models according to MODEL_ORDER, putting unknown models at the end."""
    ordered = [m for m in MODEL_ORDER if m in models]
    remaining = [m for m in models if m not in MODEL_ORDER]
    return ordered + remaining

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# Simple color palette - one color per model
MODEL_COLORS = {
    'meta': '#FF2400',           # Scarlet - STUNT
    'linear_probe': 'steelblue',   # Coral Pink - LR on STUNT
    'rf_probe': 'gold',       # Mahogany - RF on STUNT
    'raw_proto': '#800020',      # Dark Red - Raw Prototype
    'lr_few': '#172554',         # Dark Navy - Few-shot LR
    'lr_upper': '#172554',       # Dark Navy - Full-data LR (dashed)
    'rf_few': '#CD7F32',         # Lime Green - Few-shot RF
    'rf_upper': '#CD7F32',       # Lime Green - Full-data RF (dashed)
    'meta_cross_k': '#FF2400',   # Scarlet - STUNT cross-k (dashed)
}

# Models that should use dashed lines in learning curves
DASHED_LINE_MODELS = ['rf_upper', 'lr_upper', 'meta_cross_k']

# =============================================================================
# Common Style Settings (for consistent appearance across plots)
# =============================================================================
FIGSIZE = (10, 6)
TITLE_SIZE = 13
LABEL_SIZE = 12
LEGEND_SIZE = 10
TICK_SIZE = 10

# Canvas and axis style
FACE_COLOR = 'white'
AXES_FACE_COLOR = 'white'
SPINE_COLOR = '#333333'
SPINE_WIDTH = 1.0
GRID_COLOR = '#CCCCCC'
GRID_ALPHA = 0.5
GRID_STYLE = '--'


def style_axes(ax):
    """Apply consistent styling to axes."""
    ax.set_facecolor(AXES_FACE_COLOR)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(SPINE_WIDTH)
    ax.tick_params(colors=SPINE_COLOR, labelsize=TICK_SIZE)
    ax.grid(True, axis='y', linestyle=GRID_STYLE, alpha=GRID_ALPHA, color=GRID_COLOR)


def get_model_color(model):
    """Get consistent color for a model."""
    return MODEL_COLORS.get(model, '#333333')


# Metric display names
METRIC_DISPLAY_NAMES = {
    'auc_roc': 'AUC-ROC',
    'balanced_accuracy': 'Balanced Accuracy',
    'f1': 'F1 Score',
    'sensitivity': 'Sensitivity',
    'specificity': 'Specificity',
    'accuracy': 'Accuracy',
}


def format_metric_name(metric):
    """Get display name for a metric."""
    return METRIC_DISPLAY_NAMES.get(metric, metric.replace('_', ' ').title())


# Study display names
STUDY_NAMES = {
    'PRJEB7949': 'Inflammatory Bowel Diseases',
    'PRJNA289586': 'Diabetes Mellitus, Type 1',
    'PRJNA373901': 'Non-alcoholic Fatty Liver Disease',
    'PRJNA401977': 'GDM, Pregnant',
    'PRJNA356102': 'Arthritis, Rheumatoid'}


def get_study_name(study):
    """Get display name for a study."""
    return STUDY_NAMES.get(study, study)

# Metrics configuration
PRIMARY_METRICS = ['auc_roc']  # Main paper (Fig 3, 4, 5, 6)
SECONDARY_METRICS = ['f1', 'balanced_accuracy']  # Supplementary (Fig S2-S5, plus S1 rank chart)

# Output directories
FIGURES_DIR = "figures"
FIGURES_MAIN_DIR = "figures/main"
FIGURES_SUPP_DIR = "figures/supplementary"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(FIGURES_MAIN_DIR, exist_ok=True)
os.makedirs(FIGURES_SUPP_DIR, exist_ok=True)


def load_results(path="results/results.csv"):
    """Load and preprocess results."""
    df = pd.read_csv(path)
    # Add display names
    df['model_name'] = df['model'].map(MODEL_NAMES)
    return df


def simple_ci(data, ci=0.95):                                                                                   
    mean = np.mean(data)                                                                                        
    std = np.std(data, ddof=1)                                                                                  
    n = len(data)                                                                                               
    se = std / np.sqrt(n)                                                                                       
    z = 1.96  # for 95% CI                                                                                      
    return mean, mean - z * se, mean + z * se

def aggregate_by_iteration(df):
    """
    Aggregate data by iteration: compute mean across studies for each iteration.

    This respects the hierarchical structure of the data where iterations are
    independent replications, but observations within an iteration (across studies)
    are correlated.

    Returns a DataFrame with columns: model, k, metric, iteration, value
    where value is the mean across studies for that iteration.
    """
    # Group by model, k, metric, iteration and compute mean across studies
    agg_df = df.groupby(['model', 'k', 'metric', 'iteration'])['value'].mean().reset_index()
    return agg_df


# Models to exclude from learning curves by default
LEARNING_CURVE_EXCLUDE = ['svm', 'meta_cross_k']


# =============================================================================
# 1. Performance vs K (Learning Curves)
# =============================================================================
def plot_learning_curves(df, metric='auc_roc', exclude_models=None, save=True):
    """
    Line plot showing performance vs number of shots (k).
    One line per method with confidence bands.

    Uses iteration-level aggregation: first averages across studies within each
    iteration, then computes bootstrap CI on the 100 iteration-averaged values.

    Args:
        exclude_models: List of model names to exclude (default: ['svm', 'meta_cross_k'])
    """
    if exclude_models is None:
        exclude_models = LEARNING_CURVE_EXCLUDE

    fig, ax = plt.subplots(figsize=FIGSIZE, facecolor=FACE_COLOR)

    metric_df = df[df['metric'] == metric]
    # Aggregate by iteration (average across studies)
    agg_df = aggregate_by_iteration(metric_df)

    models = [m for m in agg_df['model'].unique() if m not in exclude_models]
    models = sort_models(models)  # Apply consistent ordering

    for model in models:
        model_df = agg_df[agg_df['model'] == model]
        means, lowers, uppers, ks = [], [], [], []

        for k in sorted(model_df['k'].unique()):
            # Now values are iteration-averaged (one value per iteration)
            values = model_df[model_df['k'] == k]['value'].dropna().values
            if len(values) > 0:
                mean, lower, upper = simple_ci(values)
                means.append(mean)
                lowers.append(lower)
                uppers.append(upper)
                ks.append(k)

        if len(ks) > 0:
            label = MODEL_NAMES.get(model, model)
            color = get_model_color(model)
            linestyle = '--' if model in DASHED_LINE_MODELS else '-'
            # No markers for full-data upper bound models, triangles for few-shot LR/RF and raw_proto
            if model in ['lr_upper', 'rf_upper']:
                marker = ''
            elif model in ['lr_few', 'rf_few', 'raw_proto']:
                marker = '^'  # Triangle
            else:
                marker = 'o'  # Circle
            ax.plot(ks, means, marker=marker, label=label, linewidth=2, color=color,
                   linestyle=linestyle, alpha=0.8)
            ax.fill_between(ks, lowers, uppers, alpha=0.15, color=color)

    ax.set_xlabel('Number of Shots (K)', fontsize=LABEL_SIZE, color=SPINE_COLOR)
    ax.set_ylabel(format_metric_name(metric), fontsize=LABEL_SIZE, color=SPINE_COLOR)
    ax.set_title(f'Model Performance Across All Experimented Models ({format_metric_name(metric)})',
                 fontsize=TITLE_SIZE, color=SPINE_COLOR)
    ax.legend(loc='lower right', frameon=True, handlelength=3, fontsize=LEGEND_SIZE,
              facecolor=FACE_COLOR, edgecolor=SPINE_COLOR)
    ax.set_xticks(list(KS))
    # Metric-specific y-axis limits
    if metric == 'auc_roc':
        ax.set_ylim(0.50, 0.77)
        ax.set_yticks(np.arange(0.50, 0.78, 0.05))
    else:
        ax.set_ylim(0.42, 0.78)
        ax.set_yticks(np.arange(0.45, 0.79, 0.05))

    style_axes(ax)

    plt.tight_layout()
    if save:
        plt.savefig(f"{FIGURES_DIR}/learning_curves_{metric}.pdf", dpi=300, bbox_inches='tight', facecolor=FACE_COLOR)
        plt.savefig(f"{FIGURES_DIR}/learning_curves_{metric}.png", dpi=300, bbox_inches='tight', facecolor=FACE_COLOR)
    plt.close()
    print(f"Saved: learning_curves_{metric}")


# =============================================================================
# 2. Bar Chart with Error Bars
# =============================================================================


# =============================================================================
# 3. Box/Violin Plots
# =============================================================================


# =============================================================================
# 4. Gap-to-Oracle Plot
# =============================================================================


# =============================================================================
# 5. Heatmap
# =============================================================================


# =============================================================================
# 6. Critical Difference Diagram
# =============================================================================


# =============================================================================
# 7. Paired Scatter Plot
# =============================================================================


# =============================================================================
# 8. Radar/Spider Chart
# =============================================================================


# =============================================================================
# 9. Statistical Significance Summary (Q1: Does meta-learning outperform?)
# =============================================================================


# =============================================================================
# 10. Bump Chart (Ranking across k values)
# =============================================================================
def plot_bump_chart(df, metric='auc_roc', k_values=None, exclude_models=None, save=True):
    """
    Bump chart showing how model rankings change across k values.

    X-axis: k values (number of shots)
    Y-axis: Rank (1 = best, lower is better)
    Each line represents a model's rank trajectory.

    Args:
        df: Results dataframe
        metric: Metric to use for ranking (default: 'auc_roc')
        k_values: List of k values to include (default: [1, 2, 3, ..., 10])
        exclude_models: Models to exclude (default: full-data models)
        save: Whether to save the figure
    """
    if k_values is None:
        k_values = list(range(1, 11))

    if exclude_models is None:
        exclude_models = ['rf_upper', 'lr_upper', 'meta_cross_k']

    # Filter data
    metric_df = df[(df['metric'] == metric) & (df['k'].isin(k_values))]
    metric_df = metric_df[~metric_df['model'].isin(exclude_models)]

    # Calculate mean performance per model per k (averaged across studies and iterations)
    mean_perf = metric_df.groupby(['k', 'model'])['value'].mean().unstack()

    # Rank models at each k (1 = best, higher AUC-ROC = rank 1)
    ranks = mean_perf.rank(axis=1, ascending=False)

    # Get models in order of their rank at k=1 (for legend ordering)
    models = ranks.loc[k_values[0]].sort_values().index.tolist()

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=FACE_COLOR)

    n_models = len(models)

    for model in models:
        model_ranks = ranks[model].loc[k_values]
        color = get_model_color(model)
        label = MODEL_NAMES.get(model, model)

        # Plot line with markers
        ax.plot(k_values, model_ranks, marker='o', markersize=10,
                linewidth=2.5, color=color, label=label, alpha=0.8)

        # Add model name at the end of each line
        # ax.annotate(label, xy=(k_values[-1], model_ranks.iloc[-1]),
        #             xytext=(8, 0), textcoords='offset points',
        #             va='center', ha='left', fontsize=10, color=color
        #             )

    # Customize axes
    ax.set_xlabel('Number of Shots (K)', fontsize=LABEL_SIZE, color=SPINE_COLOR)
    ax.set_ylabel('Rank (1 = Best)', fontsize=LABEL_SIZE, color=SPINE_COLOR)
    ax.set_xticks(k_values)
    ax.set_yticks(range(1, n_models + 1))
    ax.set_ylim(n_models + 0.5, 0.5)  # Invert y-axis so rank 1 is at top
    ax.set_xlim(k_values[0] - 0.3, k_values[-1] + 1)  # Extra space for labels

    ax.set_title(f'Mean Performance Ranking Across Few-Shot Models ({format_metric_name(metric)})',
                 fontsize=TITLE_SIZE, color=SPINE_COLOR)

    # Legend on upper left
    ax.legend(loc='lower right', frameon=True, fontsize=LEGEND_SIZE,
              facecolor=FACE_COLOR, edgecolor=SPINE_COLOR)

    style_axes(ax)
    ax.grid(True, axis='x', linestyle=GRID_STYLE, alpha=GRID_ALPHA, color=GRID_COLOR)

    plt.tight_layout()
    plt.subplots_adjust(right=0.85)

    if save:
        k_str = '_'.join(map(str, k_values))
        plt.savefig(f"{FIGURES_DIR}/bump_chart_{metric}_k{k_str}.pdf", dpi=300, bbox_inches='tight', facecolor=FACE_COLOR)
        plt.savefig(f"{FIGURES_DIR}/bump_chart_{metric}_k{k_str}.png", dpi=300, bbox_inches='tight', facecolor=FACE_COLOR)
    plt.close()
    print(f"Saved: bump_chart_{metric}_k{k_str}")

    # Return the ranking data for reference
    return ranks


# =============================================================================
# 11. Winner Stacked Bar (Few-shot models comparison)
# =============================================================================


# =============================================================================
# 12. Forest Plot (Study-wise STUNT vs Baselines)
# =============================================================================


# =============================================================================
# 12b. Forest Plot for Paired Methods (STUNT embeddings vs Raw features)
# =============================================================================
def plot_forest_plot_paired(df, metric='auc_roc', k_values=[1, 5, 10], save=True):
    """
    Forest plot comparing paired few-shot methods (same classifier, different feature space)
    for each study individually.

    Comparisons:
    - STUNT vs Raw Prototype (Prototypical Network classifier)
    - LR on STUNT vs Few-shot LR (Logistic Regression classifier)
    - RF on STUNT vs Few-shot RF (Random Forest classifier)

    Args:
        df: Results dataframe
        metric: Metric to use (default: 'auc_roc')
        k_values: List of k values to show (default: [1, 5, 10])
        save: Whether to save the figure

    Returns:
        DataFrame with effect sizes and p-values for all comparisons
    """
    from scipy.stats import wilcoxon

    # Define paired comparisons: (STUNT-based, Raw-based, Display name)
    pairs = [
        ('meta', 'raw_proto', 'Prototypical Network'),
        ('linear_probe', 'lr_few', 'Logistic Regression'),
        ('rf_probe', 'rf_few', 'Random Forest'),
    ]

    # Get studies
    first_k_df = df[(df['metric'] == metric) & (df['k'] == k_values[0])]
    studies = sorted(first_k_df['study'].unique())

    # Study colors
    study_colors = {
        'PRJEB7949': '#E41A1C',    # IBD - Red
        'PRJNA289586': '#377EB8',  # T1D - Blue
        'PRJNA373901': '#4DAF4A',  # NAFLD - Green
        'PRJNA401977': '#984EA3',  # GDM - Purple
        'PRJNA356102': '#FF7F00',  # RA - Orange
    }

    # Compute results for all k values
    all_results = []
    for k in k_values:
        metric_df = df[(df['metric'] == metric) & (df['k'] == k)]

        for study in studies:
            study_df = metric_df[metric_df['study'] == study]

            for stunt_model, raw_model, pair_name in pairs:
                stunt_df = study_df[study_df['model'] == stunt_model]
                raw_df = study_df[study_df['model'] == raw_model]

                if len(stunt_df) > 0 and len(raw_df) > 0:
                    merged = stunt_df[['iteration', 'value']].merge(
                        raw_df[['iteration', 'value']],
                        on='iteration', suffixes=('_stunt', '_raw')
                    )
                    diffs = merged['value_stunt'] - merged['value_raw']

                    mean_diff = diffs.mean()
                    std_diff = diffs.std(ddof=1)
                    n = len(diffs)
                    se = std_diff / np.sqrt(n)
                    ci_lower = mean_diff - 1.96 * se
                    ci_upper = mean_diff + 1.96 * se

                    try:
                        if np.any(diffs != 0):
                            stat, p_value = wilcoxon(diffs)
                        else:
                            p_value = 1.0
                    except:
                        p_value = 1.0

                    if p_value < 0.001:
                        sig = '***'
                    elif p_value < 0.01:
                        sig = '**'
                    elif p_value < 0.05:
                        sig = '*'
                    else:
                        sig = ''

                    all_results.append({
                        'k': k,
                        'study': study,
                        'study_name': get_study_name(study),
                        'pair': pair_name,
                        'mean_diff': mean_diff,
                        'ci_lower': ci_lower,
                        'ci_upper': ci_upper,
                        'p_value': p_value,
                        'sig': sig,
                        'significant': p_value < 0.05
                    })

    results_df = pd.DataFrame(all_results)

    # PERMANOVA R² values for each study (class separability)
    # Using Euclidean distance (appropriate for CLR + Z-score transformed data)
    permanova_r2 = {
        'PRJEB7949': 0.167,    # IBD (p=0.001**) - highest separability
        'PRJNA289586': 0.037,  # T1D (p=0.004**)
        'PRJNA401977': 0.011,  # GDM (p=0.023*)
        'PRJNA373901': 0.010,  # NAFLD (p=0.820)
        'PRJNA356102': 0.008,  # RA (p=0.075) - lowest separability
    }

    # Study order by PERMANOVA R² (low to high separability, matching heatmap)
    study_order = [
        'PRJNA356102',  # RA (R² = 0.008)
        'PRJNA401977',  # GDM (R² = 0.011)
        'PRJNA373901',  # NAFLD (R² = 0.010)
        'PRJNA289586',  # T1D (R² = 0.037)
        'PRJEB7949',    # IBD (R² = 0.167)
    ]
    studies_to_plot = [s for s in study_order if s in studies]
    pair_names = [p[2] for p in pairs]

    # Create figure with subplots (smaller panels so text is relatively bigger)
    n_panels = len(k_values)
    if n_panels <= 5:
        n_rows, n_cols = 1, n_panels
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.7 * n_cols, 4), facecolor=FACE_COLOR, sharey=True)
    else:
        n_cols = 5
        n_rows = (n_panels + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.7 * n_cols, 4 * n_rows), facecolor=FACE_COLOR, sharey='row')
        axes = axes.flatten()
    if n_panels == 1:
        axes = [axes]
    elif n_panels <= 5:
        axes = list(axes) if hasattr(axes, '__iter__') else [axes]

    # Calculate y positions once (shared across all panels)
    y_positions = {}  # (study, pair) -> y_pos
    y_study_positions = {}  # study -> y_pos for header
    y_pos = 0

    for study in studies_to_plot:
        y_pos -= 0.5
        y_study_positions[study] = y_pos
        for pair_name in pair_names:
            y_pos -= 1
            y_positions[(study, pair_name)] = y_pos
        y_pos -= 0.5  # Space between studies

    final_y_pos = y_pos

    # Plot each k value
    for idx, (k, ax) in enumerate(zip(k_values, axes)):
        k_results = results_df[results_df['k'] == k]

        for study in studies_to_plot:
            study_results = k_results[k_results['study'] == study]

            # Add study header (on first panel of each row)
            if idx == 0 or (n_panels > 5 and idx == n_cols):
                # Use short study names
                short_names = {
                    'PRJEB7949': 'IBD',
                    'PRJNA289586': 'T1D',
                    'PRJNA401977': 'GDM',
                    'PRJNA373901': 'NAFLD',
                    'PRJNA356102': 'RA'
                }
                study_display_name = short_names.get(study, study)
                ax.text(-0.02, y_study_positions[study], study_display_name, fontsize=10, fontweight='bold',
                        ha='right', va='center', transform=ax.get_yaxis_transform())

            for _, row in study_results.iterrows():
                y = y_positions[(study, row['pair'])]
                color = study_colors.get(study, '#333333')

                # Use opacity to indicate significance
                alpha = 1.0 if row['significant'] else 0.3

                # Plot point and CI
                ax.errorbar(row['mean_diff'], y,
                           xerr=[[row['mean_diff'] - row['ci_lower']],
                                 [row['ci_upper'] - row['mean_diff']]],
                           fmt='o', color=color, markersize=3, capsize=2, capthick=1, alpha=alpha)

                # Add pair name on the left (on first panel of each row)
                if idx == 0 or (n_panels > 5 and idx == n_cols):
                    ax.text(-0.02, y, '  ' + row['pair'], fontsize=9,
                            ha='right', va='center', transform=ax.get_yaxis_transform())

                # Add significance marker next to the point
                if row['sig']:
                    y_adjusted = y - 0.12
                    if row['mean_diff'] >= 0:
                        ax.text(row['ci_upper'] + 0.005, y_adjusted, row['sig'], fontsize=7,
                                ha='left', va='center', color=color)
                    else:
                        ax.text(row['ci_lower'] - 0.005, y_adjusted, row['sig'], fontsize=7,
                                ha='right', va='center', color=color)

        # Vertical line at 0
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1)

        if metric == 'auc_roc':
            # Shading
            ax.axvspan(0, 0.20, alpha=0.1, color='#FDE725')
            ax.axvspan(-0.20, 0, alpha=0.1, color='#440154')

            ax.set_xlim(-0.20, 0.20)
            ax.set_ylim(final_y_pos - 0.5, 0)

        else:
            # Shading
            ax.axvspan(0, 0.29, alpha=0.1, color='#FDE725')
            ax.axvspan(-0.29, 0, alpha=0.1, color='#440154')

            ax.set_xlim(-0.29, 0.29)
            ax.set_ylim(final_y_pos - 0.5, 0)
        ax.set_title(f'K = {k}', fontsize=10, color=SPINE_COLOR)
        ax.set_yticks([])

        style_axes(ax)
        ax.grid(True, axis='x', linestyle=GRID_STYLE, alpha=GRID_ALPHA, color=GRID_COLOR)

    # Add overall title
    fig.suptitle(f'Study-wise Impact of STUNT Embeddings on Model Performance and Statistical Significance',
                 fontsize=10, color=SPINE_COLOR, y=0.92, x=0.55)

    # Add x-axis label in the center bottom
    fig.text(0.55, 0.04, f'Δ {format_metric_name(metric)} (Model on STUNT - Model on raw features)',
             ha='center', fontsize=10, color=SPINE_COLOR)

    plt.tight_layout(rect=[0.05, 0.06, 1, 0.94])

    if save:
        k_str = '_'.join(map(str, k_values))
        plt.savefig(f"{FIGURES_MAIN_DIR}/forest_plot_paired_{metric}_k{k_str}.pdf", dpi=600, bbox_inches='tight', facecolor=FACE_COLOR)
        plt.savefig(f"{FIGURES_MAIN_DIR}/forest_plot_paired_{metric}_k{k_str}.png", dpi=600, bbox_inches='tight', facecolor=FACE_COLOR)
    plt.close()
    print(f"Saved: forest_plot_paired_{metric}_k{k_str}")

    return results_df


# =============================================================================
# 13. Winner Summary (Q5: Which baseline is most competitive?)
# =============================================================================


# =============================================================================
# 11. Cross-K Generalization (Q6: Does fixed-k model generalize?)
# =============================================================================


# =============================================================================
# 12. Confusion Matrix - Aggregated across all studies
# =============================================================================


# =============================================================================
# 13. Confusion Matrix - Per Study
# =============================================================================


# =============================================================================
# 14. Confusion Matrix - All Models for One Study
# =============================================================================


# =============================================================================
# Main: Generate all figures
# =============================================================================
def generate_figures(results_path="results/results.csv", metrics=None, output_dir=None):
    """
    Generate visualization figures for specified metrics.

    Args:
        results_path: Path to results CSV
        metrics: List of metrics to generate figures for (default: all metrics)
        output_dir: Output directory (default: FIGURES_DIR)
    """
    global FIGURES_DIR
    if output_dir:
        FIGURES_DIR = output_dir
        os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Loading results...")
    df = load_results(results_path)

    print(f"Loaded {len(df)} results from {df['study'].nunique()} studies")
    print(f"Models: {df['model'].unique()}")
    print(f"Metrics: {df['metric'].unique()}")
    print(f"K values: {sorted(df['k'].unique())}")

    # Use specified metrics or all available
    if metrics is None:
        metrics = df['metric'].unique().tolist()
    else:
        metrics = [m for m in metrics if m in df['metric'].unique()]

    print(f"Generating figures for: {metrics}")
    print()

    print("Generating learning curves...")
    for metric in metrics:
        plot_learning_curves(df, metric=metric)

    print("\nGenerating paired forest plots (STUNT vs raw features)...")
    for metric in metrics:
        plot_forest_plot_paired(df, metric=metric, k_values=list(range(1, 11)))

    print("\nGenerating performance table heatmaps...")
    for metric in metrics:
        plot_performance_table_heatmap(df, metric=metric, k_values=list(range(1, 11)))

    print("\nGenerating embedding comparison plots...")
    for metric in metrics:
        plot_embedding_comparison_line(df, metric=metric)
        plot_embedding_comparison_heatmap(df, metric=metric)
        plot_embedding_comparison_combined(df, metric=metric)

    print(f"\nAll figures saved to {FIGURES_DIR}/")


def generate_main_figures(results_path="results/results.csv"):
    """Generate the main paper figures (auc_roc): learning curves, forest
    plots, performance heatmaps, embedding comparison."""
    print("GENERATING MAIN PAPER FIGURES")
    print(f"Metrics: {PRIMARY_METRICS}")
    generate_figures(results_path, metrics=PRIMARY_METRICS, output_dir=FIGURES_MAIN_DIR)


def generate_supplementary_figures(results_path="results/results.csv"):
    """Generate the supplementary figures (f1, balanced_accuracy) plus the
    auc_roc rank-trajectory chart."""
    print("GENERATING SUPPLEMENTARY FIGURES")
    print(f"Metrics: {SECONDARY_METRICS}")
    generate_figures(results_path, metrics=SECONDARY_METRICS, output_dir=FIGURES_SUPP_DIR)

    df = load_results(results_path)
    global FIGURES_DIR
    FIGURES_DIR = FIGURES_SUPP_DIR
    plot_bump_chart(df, metric='auc_roc', k_values=list(range(1, 11)))


def generate_all_figures(results_path="results/results.csv"):
    """Generate all figures (main + supplementary)."""
    generate_main_figures(results_path)
    print("\n")
    generate_supplementary_figures(results_path)


# =============================================================================
# 15. Embedding Comparison (STUNT Embeddings vs Raw Features)
# =============================================================================
def compute_embedding_comparison_data(df, metric='auc_roc'):
    """
    Compute performance differences and significance for STUNT embeddings vs raw features.

    Compares equivalent methods using different feature spaces:
    - STUNT (meta) vs Raw Prototype (raw_proto): Same Prototypical Network classifier
    - LR on STUNT (linear_probe) vs Few-shot LR (lr_few): Same Logistic Regression classifier
    - RF on STUNT (rf_probe) vs Few-shot RF (rf_few): Same Random Forest classifier
    """
    from scipy.stats import wilcoxon

    auc_df = df[df['metric'] == metric]

    # Define pairs: (STUNT-based, Raw-based, Classifier name, color)
    pairs = [
        ('meta', 'raw_proto', 'Prototypical Network', '#800020'),
        ('linear_probe', 'lr_few', 'Logistic Regression', '#172554'),
        ('rf_probe', 'rf_few', 'Random Forest', '#CD7F32'),
    ]

    results = []

    for stunt_model, raw_model, classifier, color in pairs:
        for k in range(1, 11):
            k_df = auc_df[auc_df['k'] == k]
            stunt_df = k_df[k_df['model'] == stunt_model]
            raw_df = k_df[k_df['model'] == raw_model]

            # Merge and aggregate by iteration
            merged = stunt_df.merge(raw_df, on=['study', 'iteration'], suffixes=('_stunt', '_raw'))
            iter_agg = merged.groupby('iteration').agg({
                'value_stunt': 'mean',
                'value_raw': 'mean'
            })

            # Compute difference
            diff = iter_agg['value_stunt'] - iter_agg['value_raw']
            mean_diff = diff.mean()
            std_diff = diff.std()
            se_diff = std_diff / np.sqrt(len(diff))

            # Win rate
            wins = (diff > 0).sum()
            win_rate = wins / len(diff) * 100

            # Wilcoxon test
            if np.any(diff != 0):
                stat, p = wilcoxon(diff)
            else:
                p = 1.0

            # Determine verdict
            if win_rate > 50 and p < 0.05:
                verdict = 'STUNT'
            elif win_rate < 50 and p < 0.05:
                verdict = 'Raw'
            else:
                verdict = 'None'

            results.append({
                'classifier': classifier,
                'color': color,
                'k': k,
                'mean_diff': mean_diff,
                'se_diff': se_diff,
                'win_rate': win_rate,
                'p_value': p,
                'verdict': verdict
            })

    return pd.DataFrame(results)


def plot_embedding_comparison_line(df, metric='auc_roc', save=True):
    """
    Line plot showing performance difference (STUNT embedding - Raw features) across k.
    """
    data = compute_embedding_comparison_data(df, metric=metric)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')

    for classifier in data['classifier'].unique():
        clf_data = data[data['classifier'] == classifier]
        color = clf_data['color'].iloc[0]

        ax.plot(clf_data['k'], clf_data['mean_diff'],
                marker='o', linewidth=2, markersize=8,
                color=color, label=classifier)
        ax.fill_between(clf_data['k'],
                        clf_data['mean_diff'] - 1.96*clf_data['se_diff'],
                        clf_data['mean_diff'] + 1.96*clf_data['se_diff'],
                        alpha=0.15, color=color)

    # Reference line at 0
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axhspan(-0.1, 0, alpha=0.05, color='#3b4cc0', label='_nolegend_')
    ax.axhspan(0, 0.1, alpha=0.05, color='red', label='_nolegend_')

    # Labels
    ax.set_xlabel('Number of Shots (K)', fontsize=12)
    ax.set_ylabel(f'Δ {format_metric_name(metric)} (Model on STUNT − Model on Raw features)', fontsize=12)
    ax.set_title(f'Effect of STUNT Embeddings vs Raw Features\n(Same Classifier, Different Feature Space)',
                 fontsize=13)

    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(-0.08, 0.05)

    # Add annotations
    ax.text(10.3, 0.02, 'STUNT\nbetter', fontsize=10, color='darkred', va='center')
    ax.text(10.3, -0.03, 'Raw\nbetter', fontsize=10, color='darkblue', va='center')

    ax.legend(loc='upper right', fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(f'{FIGURES_DIR}/embedding_comparison_line_{metric}.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(f'{FIGURES_DIR}/embedding_comparison_line_{metric}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: embedding_comparison_line_{metric}")


def plot_embedding_comparison_heatmap(df, metric='auc_roc', save=True):
    """
    Heatmap showing when STUNT helps vs Raw helps.
    """
    from matplotlib.colors import LinearSegmentedColormap

    data = compute_embedding_comparison_data(df, metric=metric)

    fig, ax = plt.subplots(figsize=(10, 4), facecolor='white')

    classifiers = ['Prototypical Network', 'Logistic Regression', 'Random Forest']
    k_values = list(range(1, 11))

    # Create matrix: 1 = STUNT better, 0 = no diff, -1 = Raw better
    matrix = np.zeros((len(classifiers), len(k_values)))

    for i, classifier in enumerate(classifiers):
        clf_data = data[data['classifier'] == classifier]
        for j, k in enumerate(k_values):
            k_row = clf_data[clf_data['k'] == k].iloc[0]
            if k_row['verdict'] == 'STUNT':
                matrix[i, j] = 1
            elif k_row['verdict'] == 'Raw':
                matrix[i, j] = -1
            else:
                matrix[i, j] = 0

    # Custom colormap: Red (STUNT) - White (no diff) - Blue (Raw)
    colors = ['#4169E1', 'white', '#DC143C']
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=3)

    im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=-1, vmax=1)

    # Add text annotations
    for i in range(len(classifiers)):
        for j in range(len(k_values)):
            clf_data = data[(data['classifier'] == classifiers[i]) & (data['k'] == k_values[j])]
            win_rate = clf_data['win_rate'].iloc[0]
            p_val = clf_data['p_value'].iloc[0]

            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''

            text_color = 'white' if abs(matrix[i, j]) == 1 else 'black'
            ax.text(j, i, f'{win_rate:.0f}%{sig}', ha='center', va='center',
                   fontsize=9, color=text_color, fontweight='bold')

    ax.set_xticks(range(len(k_values)))
    ax.set_xticklabels(k_values)
    ax.set_yticks(range(len(classifiers)))
    ax.set_yticklabels(classifiers)

    ax.set_xlabel('Number of Shots (K)', fontsize=12)
    ax.set_title(f'STUNT Embedding Win Rate vs Raw Features (Same Classifier)\n' +
                 'Red: STUNT sig. better | White: No sig. diff | Blue: Raw sig. better',
                 fontsize=12)

    plt.tight_layout()
    if save:
        plt.savefig(f'{FIGURES_DIR}/embedding_comparison_heatmap_{metric}.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(f'{FIGURES_DIR}/embedding_comparison_heatmap_{metric}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: embedding_comparison_heatmap_{metric}")


def plot_embedding_comparison_combined(df, metric='auc_roc', save=True):
    """
    Combined figure with both line plot and heatmap for embedding comparison.
    """
    from matplotlib.colors import LinearSegmentedColormap

    data = compute_embedding_comparison_data(df, metric=metric)

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), facecolor='white',
                              gridspec_kw={'height_ratios': [2, 1]})

    # Panel A: Line plot
    ax = axes[0]
    for classifier in data['classifier'].unique():
        clf_data = data[data['classifier'] == classifier]
        color = clf_data['color'].iloc[0]

        ax.plot(clf_data['k'], clf_data['mean_diff'],
                marker='o', linewidth=2, markersize=5,
                color=color, label=classifier)
        ax.fill_between(clf_data['k'],
                        clf_data['mean_diff'] - 1.96*clf_data['se_diff'],
                        clf_data['mean_diff'] + 1.96*clf_data['se_diff'],
                        alpha=0.15, color=color)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axhspan(-0.1, 0, alpha=0.03, color='#440154')
    ax.axhspan(0, 0.1, alpha=0.03, color='#FDE725')

    ax.set_xlabel('Number of Shots (K)', fontsize=12)
    ax.set_ylabel(f'Δ {format_metric_name(metric)} (Model on STUNT - Model on Raw Features)', fontsize=12)
    ax.set_title(f'Overall Impact of STUNT Embeddings on Model Performance',
                 fontsize=12, loc='center')

    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(-0.08, 0.08)

    ax.legend(loc='upper right', fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)

    # Panel B: Heatmap
    ax = axes[1]
    classifiers = ['Prototypical Network', 'Logistic Regression', 'Random Forest']
    k_values = list(range(1, 11))

    matrix = np.zeros((len(classifiers), len(k_values)))
    for i, classifier in enumerate(classifiers):
        clf_data = data[data['classifier'] == classifier]
        for j, k in enumerate(k_values):
            k_row = clf_data[clf_data['k'] == k].iloc[0]
            if k_row['verdict'] == 'STUNT':
                matrix[i, j] = 1
            elif k_row['verdict'] == 'Raw':
                matrix[i, j] = -1
            else:
                matrix[i, j] = 0

    colors = ['#440154', 'white', '#FDE725']
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=256)

    im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=-1, vmax=1, alpha=0.7)

    for i in range(len(classifiers)):
        for j in range(len(k_values)):
            clf_data = data[(data['classifier'] == classifiers[i]) & (data['k'] == k_values[j])]
            win_rate = clf_data['win_rate'].iloc[0]
            p_val = clf_data['p_value'].iloc[0]
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            text_color = 'white' if matrix[i, j] == -1 else 'black'
            ax.text(j, i, f'{win_rate:.0f}%{sig}', ha='center', va='center',
                   fontsize=9, color=text_color, fontweight='bold')

    ax.set_xticks(range(len(k_values)))
    ax.set_xticklabels(k_values)
    ax.set_yticks(range(len(classifiers)))
    ax.set_yticklabels(classifiers)

    ax.set_xlabel('Number of Shots (K)', fontsize=12)
    ax.set_title('Statistical Significance of the Performance Differences and Win Rates of Model on STUNT',
                 fontsize=12, loc='center')

    ax.grid(False)
    plt.tight_layout()
    if save:
        plt.savefig(f'{FIGURES_MAIN_DIR}/embedding_comparison_combined_{metric}.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(f'{FIGURES_MAIN_DIR}/embedding_comparison_combined_{metric}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: embedding_comparison_combined_{metric}")


# =============================================================================
# 16. Performance Table Heatmap (Model x Study)
# =============================================================================
def plot_performance_table_heatmap(df, metric='auc_roc', k_values=None, save=True):
    """
    Heatmap showing model performance across studies for different k values.

    Args:
        df: Results dataframe
        metric: Metric to use (default: 'auc_roc')
        k_values: List of k values to show (default: 1-10)
        save: Whether to save the figure
    """
    if k_values is None:
        k_values = list(range(1, 11))

    metric_df = df[df['metric'] == metric]

    study_names = {
        'PRJEB7949': 'IBD',
        'PRJNA289586': 'T1D',
        'PRJNA373901': 'NAFLD',
        'PRJNA401977': 'GDM',
        'PRJNA356102': 'RA'
    }

    model_display_names = {
        'meta': 'STUNT',
        'raw_proto': 'Raw Prototype',
        'linear_probe': 'Few-shot LR on STUNT',
        'rf_probe': 'Few-shot RF on STUNT',
        'lr_few': 'Few-shot LR',
        'rf_few': 'Few-shot RF',
        'lr_upper': 'Full-data LR',
        'rf_upper': 'Full-data RF'
    }

    # Order studies: RA, GDM, NAFLD, T1D, IBD
    study_order = ['PRJNA356102', 'PRJNA401977', 'PRJNA373901', 'PRJNA289586', 'PRJEB7949']
    model_order = ['meta', 'raw_proto', 'linear_probe', 'rf_probe', 'lr_few', 'rf_few', 'lr_upper', 'rf_upper']

    # Determine layout (extra width for colorbar)
    n_panels = len(k_values)
    if n_panels <= 5:
        n_rows, n_cols = 1, n_panels
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols + 1, 3.2), facecolor=FACE_COLOR)
        if n_panels == 1:
            axes = [axes]
    else:
        n_cols = 5
        n_rows = (n_panels + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.5 * n_cols + 1, 2.2 * n_rows), facecolor=FACE_COLOR)
        axes = axes.flatten()

    for idx, k in enumerate(k_values):
        ax = axes[idx]
        k_df = metric_df[metric_df['k'] == k]

        # Create matrix (rows=models, columns=studies)
        matrix = np.zeros((len(model_order), len(study_order)))
        for i, model in enumerate(model_order):
            for j, study in enumerate(study_order):
                val = k_df[(k_df['model'] == model) & (k_df['study'] == study)]['value'].mean()
                matrix[i, j] = val

        # Create heatmap
        im = ax.imshow(matrix, cmap='viridis', aspect='auto', vmin=0.4, vmax=1.0)

        # Add text annotations
        for i in range(len(model_order)):
            for j in range(len(study_order)):
                val = matrix[i, j]
                # Use colormap to determine text color based on cell brightness
                norm_val = (val - 0.4) / (1.0 - 0.4)  # normalize to vmin/vmax range
                rgba = plt.cm.viridis(np.clip(norm_val, 0, 1))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = 'white' if luminance < 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7, color=text_color)

        # Labels
        ax.set_xticks(range(len(study_order)))
        ax.set_xticklabels([study_names[s] for s in study_order], fontsize=7, rotation=45, ha='center')
        ax.set_yticks(range(len(model_order)))

        # Only show y-axis labels on first column of each row
        if idx == 0 or (n_panels > 5 and idx == n_cols):
            ax.set_yticklabels([model_display_names[m] for m in model_order], fontsize=7)
        else:
            ax.set_yticklabels([])

        ax.set_title(f'K = {k}', fontsize=9)
        ax.grid(False)

    fig.suptitle(f'Mean Model Performance across Individual Studies ({format_metric_name(metric)})',
                 fontsize=10, y=0.98, x=0.55, ha='center')
    plt.tight_layout()

    if save:
        k_str = '_'.join(map(str, k_values))
        plt.savefig(f'{FIGURES_DIR}/performance_table_heatmap_{metric}_k{k_str}.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{FIGURES_DIR}/performance_table_heatmap_{metric}_k{k_str}.pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: performance_table_heatmap_{metric}_k{k_str}")


if __name__ == '__main__':
    generate_all_figures()
