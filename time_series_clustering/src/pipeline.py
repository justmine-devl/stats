import pandas as pd
import numpy as np
import os
import logging
from .io_utils import load_dataset
from .preprocessing import preprocess_dataset
from .representations import build_feature_matrix
from .clustering import run_kmeans, run_agglomerative, run_dbscan, run_dtw_kmeans, run_feature_based_clustering
from .evaluation import evaluate_clustering
from .statistics import summarize_results, run_statistical_tests
from .visualization import plot_cluster_series, plot_metric_boxplots, plot_embedding
from .config import OUTPUT_FIGS, OUTPUT_TABLES, OUTPUT_LOGS

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def cluster_with_method(X, method, seed, config):
    n_clusters = config.get("clusters", 3)
    if method == "kmeans":
        return run_kmeans(X, n_clusters, random_state=seed)
    elif method == "agglomerative":
        return run_agglomerative(X, n_clusters)
    elif method == "dtw_kmeans":
        return run_dtw_kmeans(X, n_clusters, random_state=seed)
    elif method == "dbscan":
        features = build_feature_matrix(X)
        return run_dbscan(features)
    elif method == "feature_kmeans":
        features = build_feature_matrix(X)
        return run_feature_based_clustering(features, method="kmeans", n_clusters=n_clusters, random_state=seed)
    else:
        raise ValueError(f"Unsupported method: {method}")

def run_experiment(dataset_path, config):
    logger.info(f"Loading dataset: {dataset_path}")
    X, y = load_dataset(dataset_path)
    logger.info("Preprocessing data...")
    X_proc = preprocess_dataset(X, config)
    methods = config.get("methods", ["kmeans", "agglomerative", "dtw_kmeans"])
    repeats = config.get("repeats", 10)
    all_results = []
    for method in methods:
        logger.info(f"Running method: {method}")
        for seed in range(repeats):
            labels, model = cluster_with_method(X_proc, method, seed, config)
            scores = evaluate_clustering(y, labels, X_proc)
            all_results.append({"method": method, "seed": seed, **scores})
    results_df = pd.DataFrame(all_results)
    os.makedirs(OUTPUT_TABLES, exist_ok=True)
    results_df.to_csv(os.path.join(OUTPUT_TABLES, "results.csv"), index=False)
    summary = summarize_results(results_df)
    summary.to_csv(os.path.join(OUTPUT_TABLES, "summary_statistics.csv"))
    stats_tests = run_statistical_tests(results_df)
    stats_tests.to_csv(os.path.join(OUTPUT_TABLES, "statistical_tests.csv"), index=False)
    os.makedirs(OUTPUT_FIGS, exist_ok=True)
    best_method = methods[0]
    last_labels, _ = cluster_with_method(X_proc, best_method, 0, config)
    plot_cluster_series(X_proc, last_labels, os.path.join(OUTPUT_FIGS, "cluster_plots.png"))
    plot_metric_boxplots(results_df, os.path.join(OUTPUT_FIGS, "metric_boxplots.png"))
    features = build_feature_matrix(X_proc)
    plot_embedding(features, last_labels, os.path.join(OUTPUT_FIGS, "embedding.png"))
    logger.info("Experiment completed successfully.")
    return results_df
