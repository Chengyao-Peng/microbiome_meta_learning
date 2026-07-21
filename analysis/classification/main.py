import os
import logging
import argparse
from tqdm import tqdm
import pandas as pd
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import load_studies, M, KS, QUERY_SIZE, RANDOM_SEED, METRICS, CROSS_K_REFERENCE, encode_labels
from models import load_meta_model, adapt_meta_model
from baselines import (raw_prototype_predict, rf_fewshot_predict, rf_upper_predict,
                       lr_fewshot_predict, lr_upper_predict,
                       linear_probe_predict, rf_probe_predict)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_iteration(args):
    (study_name, X, y, class_0_idx, class_1_idx, k, iteration,
     checkpoint_path, in_features, cross_k_checkpoint_path) = args
    np.random.seed(RANDOM_SEED + iteration)
    # Sampling: Support first (balanced), then Query randomly from remaining
    # 1. Sample support set (balanced: k from each class)
    support_idx_0 = np.random.choice(class_0_idx, k, replace=False)
    support_idx_1 = np.random.choice(class_1_idx, k, replace=False)
    support_idx = np.concatenate([support_idx_0, support_idx_1])
    support_X, support_y = X[support_idx], y[support_idx]
    # 2. Get remaining indices after removing support
    remaining_idx = np.setdiff1d(np.arange(len(y)), support_idx)
    # 3. Sample query set randomly from remaining (not necessarily balanced)
    query_idx = np.random.choice(remaining_idx, QUERY_SIZE, replace=False)
    query_X, query_y = X[query_idx], y[query_idx]
    # 4. Remaining samples for rf_upper (excluding both support and query)
    rem_idx = np.setdiff1d(remaining_idx, query_idx)
    rem_X, rem_y = X[rem_idx], y[rem_idx]

    iteration_results = []
    model, device = None, None

    # Meta model (matched k-shot)
    try:
        model, device = load_meta_model(checkpoint_path, in_features)
        meta_model = adapt_meta_model(support_X, support_y, model, device)
        meta_pred = meta_model.predict(query_X)
        meta_proba = meta_model.predict_proba(query_X)[:, 1]
        # Save embeddings & prototypes
        with torch.no_grad():
            query_emb = meta_model.model(torch.tensor(query_X, dtype=torch.float32).to(device))
            np.save(f"embeddings/{study_name}_k{k}_it{iteration}_query_emb.npy", query_emb.cpu().numpy())
            np.save(f"prototypes/{study_name}_k{k}_it{iteration}_proto.npy", meta_model.prototypes.cpu().numpy())
    except Exception as e:
        logging.error(f"Meta failed in iteration {iteration}: {e}")
        return []

    # Cross-k evaluation: use a fixed model (e.g., 5-shot) across all k values
    try:
        if cross_k_checkpoint_path and os.path.exists(cross_k_checkpoint_path):
            cross_model, cross_device = load_meta_model(cross_k_checkpoint_path, in_features)
            cross_meta_model = adapt_meta_model(support_X, support_y, cross_model, cross_device)
            cross_meta_pred = cross_meta_model.predict(query_X)
            cross_meta_proba = cross_meta_model.predict_proba(query_X)[:, 1]
        else:
            cross_meta_pred, cross_meta_proba = None, None
    except Exception as e:
        logging.warning(f"Cross-k meta failed: {e}")
        cross_meta_pred, cross_meta_proba = None, None

    # Baselines
    raw_pred, raw_proba_class1 = raw_prototype_predict(support_X, support_y, query_X)
    rf_few_pred, rf_few_proba = rf_fewshot_predict(support_X, support_y, query_X, RANDOM_SEED + iteration)
    # Use all non-query samples (support + remaining) for true upper bound
    upper_X = np.concatenate([support_X, rem_X]) if len(rem_X) > 0 else support_X
    upper_y = np.concatenate([support_y, rem_y]) if len(rem_y) > 0 else support_y
    rf_upper_pred, rf_upper_proba = rf_upper_predict(upper_X, upper_y, query_X, RANDOM_SEED + iteration)

    # Logistic Regression baselines
    lr_few_pred, lr_few_proba = lr_fewshot_predict(support_X, support_y, query_X, RANDOM_SEED + iteration)
    lr_upper_pred, lr_upper_proba = lr_upper_predict(upper_X, upper_y, query_X, RANDOM_SEED + iteration)

    # Other baselines
    lp_pred, lp_proba = linear_probe_predict(model, device, support_X, support_y, query_X, RANDOM_SEED + iteration)
    rf_probe_pred, rf_probe_proba = rf_probe_predict(model, device, support_X, support_y, query_X, RANDOM_SEED + iteration)

    # Collect all models
    models_to_eval = [
        ('meta', meta_pred, meta_proba),
        ('raw_proto', raw_pred, raw_proba_class1),
        ('rf_few', rf_few_pred, rf_few_proba),
        ('rf_upper', rf_upper_pred, rf_upper_proba),
        ('lr_few', lr_few_pred, lr_few_proba),
        ('lr_upper', lr_upper_pred, lr_upper_proba),
        ('linear_probe', lp_pred, lp_proba),
        ('rf_probe', rf_probe_pred, rf_probe_proba),
    ]

    # Add cross-k model if available
    if cross_meta_pred is not None:
        models_to_eval.append(('meta_cross_k', cross_meta_pred, cross_meta_proba))

    # Record metrics and confusion matrix components
    for model_name, pred, proba in models_to_eval:
        # Standard metrics
        for met_name, met_func in METRICS.items():
            try:
                if met_name == 'auc_roc':
                    score = met_func(query_y, proba)
                else:
                    score = met_func(query_y, pred)
            except Exception:
                score = np.nan
            iteration_results.append({
                'study': study_name,
                'k': k,
                'iteration': iteration,
                'model': model_name,
                'metric': met_name,
                'value': score
            })

        # Confusion matrix components (TP, TN, FP, FN)
        try:
            pred_arr = np.asarray(pred)
            y_arr = np.asarray(query_y)
            tp = ((pred_arr == 1) & (y_arr == 1)).sum()
            tn = ((pred_arr == 0) & (y_arr == 0)).sum()
            fp = ((pred_arr == 1) & (y_arr == 0)).sum()
            fn = ((pred_arr == 0) & (y_arr == 1)).sum()
        except Exception:
            tp, tn, fp, fn = np.nan, np.nan, np.nan, np.nan

        for cm_name, cm_val in [('tp', tp), ('tn', tn), ('fp', fp), ('fn', fn)]:
            iteration_results.append({
                'study': study_name,
                'k': k,
                'iteration': iteration,
                'model': model_name,
                'metric': cm_name,
                'value': cm_val
            })
    return iteration_results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', default='./logs', type=str,
                         help='Directory containing STUNT training run folders '
                              '(e.g. training/logs, populated from a training run)')
    args = parser.parse_args()

    np.random.seed(RANDOM_SEED)
    os.makedirs("embeddings", exist_ok=True)
    os.makedirs("prototypes", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Cross-k evaluation: use a fixed k-shot model for all k values
    cross_k_checkpoint_path = f"{args.checkpoint_dir}/251201_income_mlp_protonet_10way_{CROSS_K_REFERENCE}shot_15query/best.model"

    studies = load_studies()
    all_results = []

    # Load existing results if resuming
    results_file = "results/results.csv"
    if os.path.exists(results_file):
        existing_df = pd.read_csv(results_file)
        all_results = existing_df.to_dict('records')
        completed = set(zip(existing_df['study'], existing_df['k']))
        logging.info(f"Resuming: loaded {len(all_results)} existing results")
    else:
        completed = set()

    for study in tqdm(studies, desc="Studies"):
        study_name = study['study_name']
        logging.info(f"Processing study: {study_name}")
        X = np.load(study['x_path'])
        y_string = np.load(study['y_path'])
        y = encode_labels(y_string, study_name)
        class_0_idx = np.where(y == 0)[0]
        class_1_idx = np.where(y == 1)[0]
        # max k: need k from each class for support, and QUERY_SIZE from remaining
        max_possible_k = min(len(class_0_idx), len(class_1_idx), (len(y) - QUERY_SIZE) // 2)
        if max_possible_k < 1:
            logging.warning(f"Skipping {study_name}: not enough samples")
            continue
        in_features = X.shape[1]
        for k in tqdm(KS, desc=f"k values for {study_name}", leave=False):
            if k > max_possible_k:
                continue
            # Skip if already completed
            if (study_name, k) in completed:
                logging.info(f"Skipping {study_name} k={k}: already completed")
                continue
            checkpoint_path = f"{args.checkpoint_dir}/251201_income_mlp_protonet_10way_{k}shot_15query/best.model"
            if not os.path.exists(checkpoint_path):
                logging.warning(f"Checkpoint missing for k={k}")
                continue
            logging.info(f"Loading checkpoint: {checkpoint_path}")
            # Parallelize iterations
            k_results = []
            with ProcessPoolExecutor(max_workers=8) as executor:
                args_list = [
                    (study_name, X, y, class_0_idx, class_1_idx, k, it,
                     checkpoint_path, in_features, cross_k_checkpoint_path)
                    for it in range(M)
                ]
                futures = [executor.submit(process_iteration, args) for args in args_list]
                for future in tqdm(as_completed(futures), total=len(futures), desc=f"Iterations for k={k}", leave=False):
                    result = future.result()
                    if result:
                        k_results.extend(result)

            # Save incrementally after each k completes
            all_results.extend(k_results)
            pd.DataFrame(all_results).to_csv(results_file, index=False)
            logging.info(f"Saved checkpoint: {study_name} k={k} ({len(all_results)} total results)")

    logging.info(f"Experiments complete. {len(all_results)} results saved to {results_file}")


if __name__ == '__main__':
    main()
