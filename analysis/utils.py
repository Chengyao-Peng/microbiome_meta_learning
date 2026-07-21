import os
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, recall_score, f1_score

def load_studies(directory="./data/gmrepo/processed/"):
    studies = []
    for filename in os.listdir(directory):
        # Skip hidden directories (e.g., .ipynb_checkpoints)
        if filename.startswith('.'):
            continue
        full_path = os.path.join(directory, filename)
        if os.path.isdir(full_path):
            studies.append({
                'study_name': filename,
                "x_path": f"{directory}{filename}/xtest.npy",
                "y_path": f"{directory}{filename}/ytest.npy"
            })
    return studies

# Constants
M = 100  # number of iterations
KS = range(1, 11)
QUERY_SIZE = 10  # Total query samples (randomly sampled, not necessarily balanced)
RANDOM_SEED = 42

# Cross-k evaluation: which k-shot model to use for cross-k generalization test
CROSS_K_REFERENCE = 5  # Use 5-shot model across all k values

# Analysis settings
BOOTSTRAP_SAMPLES = 1000  # Number of bootstrap samples for CI
CONFIDENCE_LEVEL = 0.95  # Confidence level for intervals
SIGNIFICANCE_ALPHA = 0.05  # Significance level for statistical tests

# Custom metric functions
def specificity_score(y_true, y_pred):
    """Calculate specificity: TN / (TN + FP)"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

# Metrics dictionary
METRICS = {
    'accuracy': accuracy_score,
    'balanced_accuracy': balanced_accuracy_score,
    'auc_roc': roc_auc_score,
    'f1': lambda y_true, y_pred: f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    'sensitivity': lambda y_true, y_pred: recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    'specificity': specificity_score,
}

# Study control class labels (class 0 = control, class 1 = disease)
# Maps study_name -> control class string label
STUDY_CONTROL_LABELS = {
    'PRJEB7949': 'Health',                    # IBD study
    'PRJNA289586': 'Health',                  # Type 1 Diabetes study
    'PRJNA356102': 'Health',                  # Rheumatoid Arthritis study
    'PRJNA373901': 'Health',                  # NAFLD study
    'PRJNA401977': 'Pregnant',                # GDM study (control is healthy pregnant)
}


def encode_labels(y_string, study_name):
    """
    Encode string labels to binary (0 = control, 1 = disease).

    Args:
        y_string: Array of string labels
        study_name: Name of the study (used to look up control class)

    Returns:
        Binary encoded labels (0 = control, 1 = disease)

    Raises:
        ValueError: If study not found in STUDY_CONTROL_LABELS or control label not in data
    """
    if study_name not in STUDY_CONTROL_LABELS:
        unique_labels = np.unique(y_string)
        raise ValueError(
            f"Study '{study_name}' not found in STUDY_CONTROL_LABELS. "
            f"Please add it with the control class label. "
            f"Available labels in data: {unique_labels}"
        )

    control_label = STUDY_CONTROL_LABELS[study_name]
    unique_labels = np.unique(y_string)

    if control_label not in unique_labels:
        raise ValueError(
            f"Control label '{control_label}' not found in study '{study_name}'. "
            f"Available labels: {unique_labels}"
        )

    # Encode: 0 = control, 1 = disease
    y = (y_string != control_label).astype(np.uint8)
    return y


# Model display names for reports
MODEL_NAMES = {
    'meta': 'STUNT',
    'meta_cross_k': 'STUNT (5-shot)',
    'raw_proto': 'Raw Prototype',
    'rf_few': 'Few-shot RF',
    'rf_upper': 'Full-data RF',
    'lr_few': 'Few-shot LR',
    'lr_upper': 'Full-data LR',
    'linear_probe': 'Few-shot LR on STUNT',
    'rf_probe': 'Few-shot RF on STUNT'
}

# Model order for visualizations (internal keys)
MODEL_ORDER = ['meta', 'linear_probe', 'rf_probe', 'raw_proto', 'lr_few', 'rf_few', 'lr_upper', 'rf_upper']

