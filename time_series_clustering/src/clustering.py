import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from tslearn.clustering import TimeSeriesKMeans

def run_kmeans(X, n_clusters, random_state=42):
    if X.ndim == 3:
        X_flat = X.reshape(X.shape[0], -1)
    else:
        X_flat = X
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(X_flat)
    return labels, model

def run_agglomerative(X, n_clusters, metric="euclidean"):
    if X.ndim == 3:
        X_flat = X.reshape(X.shape[0], -1)
    else:
        X_flat = X
    model = AgglomerativeClustering(n_clusters=n_clusters, metric=metric, linkage="ward" if metric == "euclidean" else "complete")
    labels = model.fit_predict(X_flat)
    return labels, model

def run_dbscan(features, eps=0.5, min_samples=5):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(features)
    return labels, model

def run_dtw_kmeans(X, n_clusters, random_state=42):
    model = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw", random_state=random_state, n_init=2)
    labels = model.fit_predict(X)
    return labels, model

def run_feature_based_clustering(features, method="kmeans", n_clusters=3, random_state=42):
    if method == "kmeans":
        return run_kmeans(features, n_clusters, random_state)
    elif method == "agglomerative":
        return run_agglomerative(features, n_clusters)
    else:
        raise ValueError(f"Unsupported feature-based method: {method}")
