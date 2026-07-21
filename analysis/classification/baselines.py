import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def raw_prototype_predict(support_X, support_y, query_X):
    """
    Few-shot meta-learning baseline that use raw feature space (relative abundance) to compute class 
    prototypes as mean of support samples (exactly like ProtoNet but without embedding). Predict query 
    by nearest prototype (Euclidean distance).
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    prototypes = []
    for c in [0, 1]:
        proto = support_X[support_y == c].mean(axis=0)
        prototypes.append(proto)
    prototypes = np.stack(prototypes)  # (2, n_features)
    dist = ((query_X[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2).sum(-1)  # (n_query, 2)
    pred = dist.argmin(axis=1)
    proba = F.softmax(-torch.tensor(dist), dim=1).numpy()  # negative distance → softmax
    return pred, proba[:, 1]  # return hard pred + prob of class 1

def rf_fewshot_predict(support_X, support_y, query_X, random_seed):
    rf = RandomForestClassifier(n_estimators=100, max_depth = 3, random_state=random_seed, n_jobs=-1)
    rf.fit(support_X, support_y)
    pred = rf.predict(query_X)
    proba = rf.predict_proba(query_X)[:, 1]
    return pred, proba

def rf_upper_predict(rem_X, rem_y, query_X, random_seed):
    rf = RandomForestClassifier(n_estimators=100, max_depth = 5, random_state=random_seed, n_jobs=-1)
    rf.fit(rem_X, rem_y)
    pred = rf.predict(query_X)
    proba = rf.predict_proba(query_X)[:, 1]
    return pred, proba


def lr_fewshot_predict(support_X, support_y, query_X, random_seed):
    """
    Few-shot Logistic Regression baseline.
    Trained only on the support set.
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    lr = LogisticRegression(random_state=random_seed, max_iter=1000, solver='lbfgs')
    lr.fit(support_X, support_y)
    pred = lr.predict(query_X)
    proba = lr.predict_proba(query_X)
    if proba.shape[1] == 1:
        if support_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]


def lr_upper_predict(train_X, train_y, query_X, random_seed):
    """
    Full-data Logistic Regression baseline.
    Trained on support + remaining samples (all non-query data).
    """
    train_X = np.asarray(train_X)
    train_y = np.asarray(train_y)
    query_X = np.asarray(query_X)
    lr = LogisticRegression(random_state=random_seed, max_iter=1000, solver='lbfgs')
    lr.fit(train_X, train_y)
    pred = lr.predict(query_X)
    proba = lr.predict_proba(query_X)
    if proba.shape[1] == 1:
        if train_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]


def knn_fewshot_predict(support_X, support_y, query_X, n_neighbors=1):
    """
    k-Nearest Neighbors baseline for few-shot learning.
    Uses n_neighbors=1 by default (nearest neighbor).
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    # Ensure n_neighbors doesn't exceed support set size
    k = min(n_neighbors, len(support_y))
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(support_X, support_y)
    pred = knn.predict(query_X)
    proba = knn.predict_proba(query_X)
    # Handle case where only one class is present in support
    if proba.shape[1] == 1:
        if support_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]


def svm_fewshot_predict(support_X, support_y, query_X, random_seed):
    """
    SVM with RBF kernel baseline for few-shot learning.
    Uses probability calibration for predict_proba.
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    # Standardize features for SVM
    scaler = StandardScaler()
    support_X_scaled = scaler.fit_transform(support_X)
    query_X_scaled = scaler.transform(query_X)
    svm = SVC(kernel='rbf', probability=True, random_state=random_seed)
    svm.fit(support_X_scaled, support_y)
    pred = svm.predict(query_X_scaled)
    proba = svm.predict_proba(query_X_scaled)
    if proba.shape[1] == 1:
        if support_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]


def linear_probe_predict(model, device, support_X, support_y, query_X, random_seed):
    """
    Linear probe baseline: use pre-trained ProtoNet embeddings + logistic regression.
    This tests if the learned representation is useful with a different classifier head.
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    # Get embeddings from pre-trained model
    with torch.no_grad():
        support_emb = model(torch.tensor(support_X, dtype=torch.float32).to(device)).cpu().numpy()
        query_emb = model(torch.tensor(query_X, dtype=torch.float32).to(device)).cpu().numpy()
    # Train logistic regression on embeddings
    lr = LogisticRegression(random_state=random_seed, max_iter=1000, solver='lbfgs')
    lr.fit(support_emb, support_y)
    pred = lr.predict(query_emb)
    proba = lr.predict_proba(query_emb)
    if proba.shape[1] == 1:
        if support_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]


def rf_probe_predict(model, device, support_X, support_y, query_X, random_seed):
    """
    RF probe baseline: use pre-trained ProtoNet embeddings + Random Forest.
    This tests if a non-linear classifier on learned representations improves performance.
    """
    support_X = np.asarray(support_X)
    support_y = np.asarray(support_y)
    query_X = np.asarray(query_X)
    # Get embeddings from pre-trained model
    with torch.no_grad():
        support_emb = model(torch.tensor(support_X, dtype=torch.float32).to(device)).cpu().numpy()
        query_emb = model(torch.tensor(query_X, dtype=torch.float32).to(device)).cpu().numpy()
    # Train Random Forest on embeddings
    rf = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=random_seed, n_jobs=-1)
    rf.fit(support_emb, support_y)
    pred = rf.predict(query_emb)
    proba = rf.predict_proba(query_emb)
    if proba.shape[1] == 1:
        if support_y[0] == 0:
            proba = np.hstack([proba, np.zeros((len(query_X), 1))])
        else:
            proba = np.hstack([np.zeros((len(query_X), 1)), proba])
    return pred, proba[:, 1]
