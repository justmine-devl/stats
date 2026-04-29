import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_cluster_series(X, labels, output_path):
    n_clusters = len(np.unique(labels))
    fig, axes = plt.subplots(n_clusters, 1, figsize=(10, 2 * n_clusters), squeeze=False)
    for i in range(n_clusters):
        cluster_data = X[labels == i]
        if len(cluster_data) == 0: continue
        for series in cluster_data:
            if X.ndim == 3:
                axes[i][0].plot(series[0], color="gray", alpha=0.3)
            else:
                axes[i][0].plot(series, color="gray", alpha=0.3)
        mean_series = np.mean(cluster_data, axis=0)
        if X.ndim == 3:
            axes[i][0].plot(mean_series[0], color="blue", linewidth=2)
        else:
            axes[i][0].plot(mean_series, color="blue", linewidth=2)
        axes[i][0].set_title(f"Cluster {i}")
        axes[i][0].axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_metric_boxplots(results_df, output_path):
    metrics = [col for col in results_df.columns if col not in ["method", "seed"]]
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        sns.boxplot(x="method", y=metric, data=results_df)
        plt.title(f"Distribution of {metric} across methods")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path.replace(".png", f"_{metric}.png"))
        plt.close()

def plot_embedding(features, labels, output_path):
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, random_state=42)
    emb = tsne.fit_transform(features)
    plt.figure(figsize=(8, 6))
    plt.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="viridis", marker="o", alpha=0.6)
    plt.colorbar(label="Cluster")
    plt.title("t-SNE Projection of Time Series Features")
    plt.savefig(output_path)
    plt.close()
