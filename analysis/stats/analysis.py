"""Statistical analysis of meta-learning evaluation results: bootstrap CIs,
paired Wilcoxon tests, Bonferroni/Holm correction, summary statistics."""

import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
import warnings
import os

warnings.filterwarnings('ignore')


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

def simple_ci(data, ci=0.95):                                                                                   
      mean = np.mean(data)                                                                                        
      std = np.std(data, ddof=1)                                                                                  
      n = len(data)                                                                                               
      se = std / np.sqrt(n)                                                                                       
      z = 1.96  # for 95% CI                                                                                      
      return mean, mean - z * se, mean + z * se 

def bootstrap_ci(data, n_bootstrap=1000, ci=0.95, statistic=np.mean, random_seed=42):
    """
    Compute bootstrap confidence interval for a statistic.

    Args:
        data: 1D array of values
        n_bootstrap: number of bootstrap samples
        ci: confidence level (e.g., 0.95 for 95% CI)
        statistic: function to compute (default: mean)
        random_seed: for reproducibility

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    np.random.seed(random_seed)
    data = np.asarray(data)
    data = data[~np.isnan(data)]

    if len(data) == 0:
        return np.nan, np.nan, np.nan

    point_estimate = statistic(data)

    # Bootstrap resampling
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrap_stats.append(statistic(sample))

    bootstrap_stats = np.array(bootstrap_stats)
    alpha = 1 - ci
    ci_lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))

    return point_estimate, ci_lower, ci_upper


def paired_wilcoxon_test(scores_a, scores_b, alternative='two-sided'):
    """
    Perform Wilcoxon signed-rank test for paired samples.

    Args:
        scores_a, scores_b: paired score arrays (same length)
        alternative: 'two-sided', 'greater', or 'less'

    Returns:
        (statistic, p_value)
    """
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    # Remove NaN pairs
    valid = ~(np.isnan(scores_a) | np.isnan(scores_b))
    scores_a = scores_a[valid]
    scores_b = scores_b[valid]

    if len(scores_a) < 10:
        return np.nan, np.nan

    try:
        stat, p_value = stats.wilcoxon(scores_a, scores_b, alternative=alternative)
        return stat, p_value
    except Exception:
        return np.nan, np.nan


def holm_bonferroni_correction(p_values, alpha=0.05):
    """
    Apply Holm-Bonferroni correction for multiple comparisons.

    Args:
        p_values: dict or array of p-values
        alpha: significance level

    Returns:
        dict with keys: 'adjusted_p', 'significant', 'reject'
    """
    if isinstance(p_values, dict):
        keys = list(p_values.keys())
        pvals = np.array([p_values[k] for k in keys])
    else:
        pvals = np.asarray(p_values)
        keys = list(range(len(pvals)))

    n = len(pvals)
    if n == 0:
        return {'adjusted_p': {}, 'significant': {}, 'reject': []}

    # Sort p-values
    sorted_idx = np.argsort(pvals)
    sorted_pvals = pvals[sorted_idx]

    # Holm-Bonferroni adjustment
    adjusted = np.zeros(n)
    reject = np.zeros(n, dtype=bool)

    for i, (idx, p) in enumerate(zip(sorted_idx, sorted_pvals)):
        adjusted_p = p * (n - i)
        adjusted[idx] = min(adjusted_p, 1.0)
        reject[idx] = adjusted_p < alpha

    # Ensure monotonicity
    for i in range(1, n):
        if adjusted[sorted_idx[i]] < adjusted[sorted_idx[i-1]]:
            adjusted[sorted_idx[i]] = adjusted[sorted_idx[i-1]]

    result = {
        'adjusted_p': {keys[i]: adjusted[i] for i in range(n)},
        'significant': {keys[i]: reject[i] for i in range(n)},
        'reject': [keys[i] for i in range(n) if reject[i]]
    }
    return result


def compute_summary_statistics(df, groupby_cols, value_col='value'):
    """
    Compute summary statistics with confidence intervals.

    Uses iteration-level aggregation: first averages across studies within each
    iteration, then computes bootstrap CI on the iteration-averaged values.

    Args:
        df: DataFrame with results
        groupby_cols: columns to group by (e.g., ['model', 'metric', 'k'])
        value_col: column containing scores
        ci: confidence level
        n_bootstrap: bootstrap samples

    Returns:
        DataFrame with mean, std, ci_lower, ci_upper, n
    """
    # First aggregate by iteration (average across studies)
    agg_df = aggregate_by_iteration(df)

    results = []

    for name, group in agg_df.groupby(groupby_cols):
        # Now values are iteration-averaged (one value per iteration)
        values = group[value_col].dropna().values

        if len(values) == 0:
            continue

        mean_val, ci_lower, ci_upper = simple_ci(values)
        std_val = np.std(values)

        row = dict(zip(groupby_cols, name if isinstance(name, tuple) else [name]))
        row.update({
            'mean': mean_val,
            'std': std_val,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'n': len(values)  # Now n = number of iterations
        })
        results.append(row)

    return pd.DataFrame(results)


def pairwise_model_comparison(df, reference_model='meta', metric='balanced_accuracy',
                               groupby=['k', 'iteration']):
    """
    Compare all models against a reference model using paired tests.

    Uses iteration-level aggregation: first averages across studies within each
    iteration, then performs paired tests on iteration-averaged values.
    This avoids pseudoreplication and provides honest p-values.

    Args:
        df: DataFrame with results
        reference_model: model to compare against
        metric: metric to use for comparison
        groupby: columns defining paired observations (default: ['k', 'iteration'])

    Returns:
        DataFrame with comparison results
    """
    df_metric = df[df['metric'] == metric].copy()

    # First aggregate by iteration (average across studies)
    agg_df = aggregate_by_iteration(df_metric)

    # Pivot to get models as columns (now using iteration-averaged values)
    pivot = agg_df.pivot_table(
        index=groupby,
        columns='model',
        values='value',
        aggfunc='first'
    ).reset_index()

    models = [col for col in pivot.columns if col not in groupby]
    if reference_model not in models:
        raise ValueError(f"Reference model '{reference_model}' not found")

    other_models = [m for m in models if m != reference_model]

    results = []
    p_values = {}

    for model in other_models:
        ref_scores = pivot[reference_model].values
        model_scores = pivot[model].values

        # Mean difference (positive = reference better)
        valid = ~(np.isnan(ref_scores) | np.isnan(model_scores))
        diff = ref_scores[valid] - model_scores[valid]
        mean_diff = np.mean(diff)

        # Wilcoxon test (on iteration-averaged values)
        stat, p_val = paired_wilcoxon_test(ref_scores, model_scores)
        p_values[model] = p_val

        # Effect size (Cliff's delta approximation)
        if len(diff) > 0:
            effect_size = mean_diff / (np.std(diff) + 1e-10)
        else:
            effect_size = np.nan

        results.append({
            'model': model,
            'reference': reference_model,
            'mean_diff': mean_diff,
            'effect_size': effect_size,
            'p_value': p_val,
            'n_pairs': np.sum(valid)  # Now n = number of iterations
        })

    # Apply Holm-Bonferroni correction
    correction = holm_bonferroni_correction(p_values)

    for r in results:
        r['adjusted_p'] = correction['adjusted_p'].get(r['model'], np.nan)
        r['significant'] = correction['significant'].get(r['model'], False)

    return pd.DataFrame(results)


def all_pairwise_comparisons(df, metric='balanced_accuracy', groupby=['k', 'iteration']):
    """
    Perform all pairwise model comparisons.

    Uses iteration-level aggregation: first averages across studies within each
    iteration, then performs paired tests on iteration-averaged values.

    Args:
        df: DataFrame with results
        metric: metric for comparison
        groupby: columns defining paired observations (default: ['k', 'iteration'])

    Returns:
        DataFrame with all pairwise comparison results
    """
    df_metric = df[df['metric'] == metric].copy()

    # First aggregate by iteration (average across studies)
    agg_df = aggregate_by_iteration(df_metric)

    pivot = agg_df.pivot_table(
        index=groupby,
        columns='model',
        values='value',
        aggfunc='first'
    ).reset_index()

    models = [col for col in pivot.columns if col not in groupby]

    results = []
    p_values = {}

    for model_a, model_b in combinations(models, 2):
        scores_a = pivot[model_a].values
        scores_b = pivot[model_b].values

        valid = ~(np.isnan(scores_a) | np.isnan(scores_b))
        diff = scores_a[valid] - scores_b[valid]

        # Wilcoxon test (on iteration-averaged values)
        stat, p_val = paired_wilcoxon_test(scores_a, scores_b)

        key = (model_a, model_b)
        p_values[key] = p_val

        results.append({
            'model_a': model_a,
            'model_b': model_b,
            'mean_a': np.nanmean(scores_a),
            'mean_b': np.nanmean(scores_b),
            'mean_diff': np.mean(diff) if len(diff) > 0 else np.nan,
            'p_value': p_val,
            'n_pairs': np.sum(valid)  # Now n = number of iterations
        })

    # Apply correction
    correction = holm_bonferroni_correction(p_values)

    for r in results:
        key = (r['model_a'], r['model_b'])
        r['adjusted_p'] = correction['adjusted_p'].get(key, np.nan)
        r['significant'] = correction['significant'].get(key, False)

    return pd.DataFrame(results)


def cross_k_analysis(df, matched_model='meta', cross_k_model='meta_cross_k'):
    """
    Analyze how a single model (cross_k_model) compares to matched-k models.

    Uses iteration-level aggregation: first averages across studies within each
    iteration, then computes CIs and paired tests on iteration-averaged values.

    Args:
        df: DataFrame with results
        matched_model: model trained on matched k
        cross_k_model: model trained on fixed k (e.g., 5-shot)

    Returns:
        DataFrame with cross-k comparison by k value
    """
    results = []

    for metric in df['metric'].unique():
        df_metric = df[df['metric'] == metric]

        for k in sorted(df['k'].unique()):
            df_k = df_metric[df_metric['k'] == k]

            # First aggregate by iteration (average across studies)
            agg_df = aggregate_by_iteration(df_k)

            matched_scores = agg_df[agg_df['model'] == matched_model]['value'].values
            cross_scores = agg_df[agg_df['model'] == cross_k_model]['value'].values

            if len(matched_scores) == 0 or len(cross_scores) == 0:
                continue

            matched_mean, matched_ci_l, matched_ci_u = simple_ci(matched_scores)
            cross_mean, cross_ci_l, cross_ci_u = simple_ci(cross_scores)

            # Paired test on iteration-averaged values
            df_pivot = agg_df.pivot_table(
                index='iteration',
                columns='model',
                values='value',
                aggfunc='first'
            ).reset_index()

            if matched_model in df_pivot.columns and cross_k_model in df_pivot.columns:
                stat, p_val = paired_wilcoxon_test(
                    df_pivot[matched_model].values,
                    df_pivot[cross_k_model].values
                )
            else:
                p_val = np.nan

            results.append({
                'k': k,
                'metric': metric,
                'matched_mean': matched_mean,
                'matched_ci': f"[{matched_ci_l:.3f}, {matched_ci_u:.3f}]",
                'cross_k_mean': cross_mean,
                'cross_k_ci': f"[{cross_ci_l:.3f}, {cross_ci_u:.3f}]",
                'diff': matched_mean - cross_mean,
                'p_value': p_val
            })

    return pd.DataFrame(results)


def generate_report(results_path='results/results.csv', output_dir='results'):
    """
    Generate comprehensive statistical analysis report.

    Args:
        results_path: path to results CSV
        output_dir: directory to save analysis outputs
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Loading results...")
    df = pd.read_csv(results_path)

    print(f"Loaded {len(df)} rows, {df['model'].nunique()} models, {df['metric'].nunique()} metrics")

    # 1. Summary statistics with CI
    print("\n1. Computing summary statistics with bootstrap CI...")
    summary = compute_summary_statistics(
        df,
        groupby_cols=['model', 'metric', 'k']

    )
    summary = summary.sort_values(['metric', 'k', 'model'])
    summary.to_csv(f'{output_dir}/summary_statistics.csv', index=False)
    print(f"   Saved to {output_dir}/summary_statistics.csv")

    # 2. Aggregated summary (across all k and studies)
    print("\n2. Computing aggregated summary...")
    agg_summary = compute_summary_statistics(
        df,
        groupby_cols=['model', 'metric'],
    )
    agg_summary = agg_summary.sort_values(['metric', 'mean'], ascending=[True, False])
    agg_summary.to_csv(f'{output_dir}/summary_aggregated.csv', index=False)
    print(f"   Saved to {output_dir}/summary_aggregated.csv")

    # Print formatted table
    print("\n   Aggregated Results (mean ± std [95% CI]):")
    for metric in agg_summary['metric'].unique():
        print(f"\n   {metric}:")
        metric_df = agg_summary[agg_summary['metric'] == metric].sort_values('mean', ascending=False)
        for _, row in metric_df.iterrows():
            print(f"     {row['model']:15s}: {row['mean']:.3f} ± {row['std']:.3f} [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]")

    # 3. Pairwise comparisons against meta
    print("\n3. Pairwise comparisons against 'meta' model...")
    for metric in ['sensitivity','specificity','precision','accuracy', 'f1_macro', 'auc_roc']:
        if metric not in df['metric'].values:
            continue
        comparison = pairwise_model_comparison(df, reference_model='meta', metric=metric)
        comparison = comparison.sort_values('mean_diff', ascending=False)
        comparison.to_csv(f'{output_dir}/comparison_vs_meta_{metric}.csv', index=False)

        print(f"\n   {metric} (positive diff = meta better):")
        for _, row in comparison.iterrows():
            sig = "*" if row['significant'] else ""
            print(f"     vs {row['model']:15s}: diff={row['mean_diff']:+.3f}, p={row['p_value']:.4f}, adj_p={row['adjusted_p']:.4f} {sig}")

    # 4. All pairwise comparisons
    print("\n4. All pairwise model comparisons...")
    all_pairs = all_pairwise_comparisons(df, metric='balanced_accuracy')
    all_pairs.to_csv(f'{output_dir}/all_pairwise_comparisons.csv', index=False)
    print(f"   Saved to {output_dir}/all_pairwise_comparisons.csv")

    # 5. Cross-k analysis
    if 'meta_cross_k' in df['model'].values:
        print("\n5. Cross-k generalization analysis...")
        cross_k = cross_k_analysis(df)
        cross_k.to_csv(f'{output_dir}/cross_k_analysis.csv', index=False)
        print(f"   Saved to {output_dir}/cross_k_analysis.csv")

        print("\n   Cross-k vs Matched-k (balanced_accuracy):")
        cross_k_ba = cross_k[cross_k['metric'] == 'balanced_accuracy']
        for _, row in cross_k_ba.iterrows():
            sig = "*" if row['p_value'] < 0.05 else ""
            print(f"     k={row['k']:2d}: matched={row['matched_mean']:.3f}, cross_k={row['cross_k_mean']:.3f}, diff={row['diff']:+.3f} {sig}")

    print("\nAnalysis complete!")
    print(f"All outputs saved to: {output_dir}/")


if __name__ == '__main__':
    generate_report()
