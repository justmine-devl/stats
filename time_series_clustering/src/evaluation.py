import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score, silhouette_score
from scipy.optimize import linear_sum_assignment

def cluster_accuracy(y_true, y_pred):
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    mapping = {row: col for row, col in zip(row_ind, col_ind)}
    y_pred_mapped = np.array([mapping.get(l, -1) for l in y_pred])
    return np.mean(y_pred_mapped == y_true)

def compute_external_metrics(y_true, y_pred):
    if y_true is None:
        return None
    return {
        "ari": adjusted_rand_score(y_true, y_pred),
        "nmi": normalized_mutual_info_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "accuracy": cluster_accuracy(y_true, y_pred)
    }

def compute_internal_metrics(X, y_pred):
    if len(set(y_pred)) < 2:
        return {"silhouette": np.nan}
    if X.ndim == 3:
        X_flat = X.reshape(X.shape[0], -1)
    else:
        X_flat = X
    return {"silhouette": silhouette_score(X_flat, y_pred)}

def evaluate_clustering(y_true, y_pred, X=None):
    metrics = {}
    ext = compute_external_metrics(y_true, y_pred)
    if ext:
        metrics.update(ext)
    if X is not None:
        int_m = compute_internal_metrics(X, y_pred)
        metrics.update(int_m)
    return metrics
