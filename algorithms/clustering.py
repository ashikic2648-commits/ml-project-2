import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .common import save_plot


def run_clustering(df, feature_1, feature_2, graph_dir, run_id):
    numeric = df.select_dtypes(include="number").columns.tolist()
    if (
        feature_1 not in numeric
        or feature_2 not in numeric
        or feature_1 == feature_2
    ):
        raise ValueError("Choose two different numeric feature columns.")

    frame = df[[feature_1, feature_2]].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna()
    if len(frame) < 3:
        raise ValueError("At least three complete rows are required for clustering.")
    if (frame.nunique() < 2).any():
        raise ValueError("Both selected features must contain more than one value.")

    scaled = StandardScaler().fit_transform(frame)
    kmeans_labels = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(scaled)
    em_labels = GaussianMixture(
        n_components=2, random_state=42, reg_covar=1e-6
    ).fit_predict(scaled)

    graphs = []
    for labels, title, filename, color_map, group_name in [
        (kmeans_labels, "K-Means Clusters", "kmeans", "viridis", "Cluster"),
        (em_labels, "Expectation Maximization (GMM) Clusters", "em", "plasma", "Component"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 5))
        scatter = ax.scatter(
            frame[feature_1], frame[feature_2], c=labels, cmap=color_map, s=22
        )
        ax.set_xlabel(feature_1)
        ax.set_ylabel(feature_2)
        ax.set_title(title)
        fig.colorbar(scatter, ax=ax, label=group_name)
        graphs.append(
            {
                "title": title,
                "url": save_plot(fig, graph_dir, f"{filename}_{run_id}.png"),
            }
        )

    kmeans_counts = pd.Series(kmeans_labels).value_counts().sort_index()
    em_counts = pd.Series(em_labels).value_counts().sort_index()
    rows = [
        [f"Cluster {index}", int(kmeans_counts.get(index, 0)), int(em_counts.get(index, 0))]
        for index in range(2)
    ]
    return {
        "title": "K-Means and Expectation Maximization",
        "graphs": graphs,
        "tables": [
            {
                "title": "Cluster counts",
                "headers": ["Group", "K-Means", "Gaussian Mixture"],
                "rows": rows,
            }
        ],
    }
