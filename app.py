import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from flask import Flask, render_template, url_for
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "breast_cancer.csv")
GRAPH_DIR = os.path.join(BASE_DIR, "static", "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)

app = Flask(__name__)

# The CSV is loaded once when the Flask application starts.
DATA = pd.read_csv(DATASET_PATH)

RF_FEATURES = DATA.select_dtypes(include="number").columns.tolist()
BN_FEATURES = ["mean radius", "mean texture", "mean concave points"]
CLUSTER_FEATURES = ["mean radius", "mean concave points"]


def dashboard_context():
    return {
        "dataset_rows": len(DATA),
        "feature_count": len(RF_FEATURES),
        "question_count": 3,
    }


def save_plot(fig, filename):
    path = os.path.join(GRAPH_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return url_for("static", filename=f"graphs/{filename}")


def execution_datetime():
    return datetime.now().strftime("%d %b %Y, %I:%M:%S %p")


@app.route("/")
def index():
    return render_template("index.html", **dashboard_context())


@app.route("/run/random-forest", methods=["POST"])
def run_random_forest():
    executed_at = execution_datetime()
    X = DATA[RF_FEATURES]
    y = DATA["diagnosis"]

    X = X.replace([np.inf, -np.inf], np.nan)
    missing_before = int(X.isna().sum().sum())
    X = X.fillna(X.median(numeric_only=True))
    y = y.dropna()
    X = X.loc[y.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = ["malignant", "benign"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels,
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Random Forest Confusion Matrix")
    graph_url = save_plot(fig, "random_forest_confusion_matrix.png")

    result = {
        "accuracy": f"{accuracy_score(y_test, predictions):.2%}",
        "graph_url": graph_url,
    }
    matrix_rows = [
        ["Malignant", int(matrix[0][0]), int(matrix[0][1])],
        ["Benign", int(matrix[1][0]), int(matrix[1][1])],
    ]
    prediction_rows = [
        [str(actual), str(predicted)]
        for actual, predicted in list(zip(y_test, predictions))[:10]
    ]
    return render_template(
        "results.html",
        executed_at=executed_at,
        question_number="01",
        question_category="Classification",
        title="Random Forest Classification",
        metric=result["accuracy"],
        graphs=[{"title": "Confusion Matrix", "url": result["graph_url"]}],
        tables=[
            {
                "title": "Dataset and Model Setup",
                "subtitle": "Suitable numeric classification data with diagnosis as the target.",
                "headers": ["Step", "Details"],
                "rows": [
                    ["Dataset", "Breast Cancer Wisconsin"],
                    ["Target variable", "diagnosis"],
                    ["Input features", f"{len(RF_FEATURES)} numeric features"],
                    ["Preprocessing", f"Replaced infinite values and median-filled {missing_before} missing value(s)"],
                    ["Training set", f"{len(X_train)} rows ({len(X_train) / len(X):.0%})"],
                    ["Testing set", f"{len(X_test)} rows ({len(X_test) / len(X):.0%})"],
                    ["Model", "Random Forest Classifier (100 trees)"],
                ],
            },
            {
                "title": "Confusion Matrix Table",
                "subtitle": "Rows show actual diagnosis classes; columns show predicted classes.",
                "headers": ["Actual / Predicted", "Malignant", "Benign"],
                "rows": matrix_rows,
            },
            {
                "title": "Sample Test Predictions",
                "subtitle": "First 10 predictions made using the trained model.",
                "headers": ["Actual Diagnosis", "Predicted Diagnosis"],
                "rows": prediction_rows,
            },
        ],
    )


def discretise_column(series):
    median = series.median()
    return np.where(series >= median, "High", "Low")


@app.route("/run/graphical-models", methods=["POST"])
def run_graphical_models():
    executed_at = execution_datetime()
    discrete = pd.DataFrame(
        {
            feature: discretise_column(DATA[feature])
            for feature in BN_FEATURES
        }
    )
    discrete["diagnosis"] = DATA["diagnosis"]

    # Bayesian naive structure: each feature is a direct parent of diagnosis.
    evidence = {feature: "High" for feature in BN_FEATURES}

    classes = ["malignant", "benign"]
    posterior = {}
    for diagnosis in classes:
        subset = discrete[discrete["diagnosis"] == diagnosis]
        probability = (len(subset) + 1) / (len(discrete) + len(classes))
        for feature in BN_FEATURES:
            observed = evidence[feature]
            matching = (subset[feature] == observed).sum()
            probability *= (matching + 1) / (len(subset) + 2)
        posterior[diagnosis] = probability

    posterior_total = sum(posterior.values())
    posterior = {
        diagnosis: probability / posterior_total
        for diagnosis, probability in posterior.items()
    }

    # Simple pairwise Markov factor inference using Laplace smoothing.
    markov_posterior = {}
    for diagnosis in classes:
        subset = discrete[discrete["diagnosis"] == diagnosis]
        score = (len(subset) + 1) / (len(discrete) + len(classes))
        for feature in BN_FEATURES:
            high_and_diagnosis = (
                (subset[feature] == "High")
                & (subset["diagnosis"] == diagnosis)
            ).sum()
            score *= (high_and_diagnosis + 1) / (len(subset) + 2)
        for index in range(len(BN_FEATURES) - 1):
            left = BN_FEATURES[index]
            right = BN_FEATURES[index + 1]
            high_pair = (
                (subset[left] == "High")
                & (subset[right] == "High")
            ).sum()
            score *= (high_pair + 1) / (len(subset) + 4)
        markov_posterior[diagnosis] = score

    markov_total = sum(markov_posterior.values())
    markov_posterior = {
        diagnosis: probability / markov_total
        for diagnosis, probability in markov_posterior.items()
    }

    evidence_text = ", ".join(
        f"{feature}={value}"
        for feature, value in evidence.items()
    )
    bayesian_inference_rows = [
        [diagnosis, f"{probability:.4f}"]
        for diagnosis, probability in posterior.items()
    ]
    markov_inference_rows = [
        [diagnosis, f"{probability:.4f}"]
        for diagnosis, probability in markov_posterior.items()
    ]

    bayesian_graph = nx.DiGraph()
    bayesian_graph.add_nodes_from(BN_FEATURES + ["diagnosis"])
    bayesian_graph.add_edges_from(
        (feature, "diagnosis") for feature in BN_FEATURES
    )

    bayesian_labels = {
        "mean radius": "Mean\nRadius",
        "mean texture": "Mean\nTexture",
        "mean concave points": "Mean Concave\nPoints",
        "diagnosis": "Diagnosis",
    }
    bayesian_colors = [
        "#e8b44f" if node == "diagnosis" else "#4d86bf"
        for node in bayesian_graph.nodes()
    ]
    positions = {
        "mean radius": (-1.15, 0.55),
        "mean texture": (-1.15, -0.55),
        "mean concave points": (-1.15, -1.55),
        "diagnosis": (1.15, -0.5),
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw_networkx(
        bayesian_graph,
        positions,
        ax=ax,
        labels=bayesian_labels,
        node_color=bayesian_colors,
        edge_color="#60758a",
        arrows=True,
        arrowstyle="-|>",
        arrowsize=22,
        width=2,
        node_size=4200,
        font_size=9,
        font_weight="bold",
        font_color="#17324d",
        edgecolors="#ffffff",
        linewidths=1.5,
    )
    ax.set_title(
        "Bayesian Belief Network",
        fontsize=15,
        fontweight="bold",
        pad=18,
        color="#17324d",
    )
    ax.text(
        0.5, -0.03,
        "Directed relationships: selected features -> diagnosis",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#687789",
    )
    ax.axis("off")
    bayesian_url = save_plot(fig, "bayesian_network.png")

    markov_graph = nx.Graph()
    markov_graph.add_nodes_from(BN_FEATURES + ["diagnosis"])
    markov_edges = [
        (BN_FEATURES[0], BN_FEATURES[1]),
        (BN_FEATURES[1], BN_FEATURES[2]),
    ]
    markov_edges.extend(
        (feature, "diagnosis") for feature in BN_FEATURES
    )
    markov_graph.add_edges_from(markov_edges)

    markov_positions = {
        "mean radius": (-1.2, 0.65),
        "mean texture": (-1.2, -0.65),
        "mean concave points": (0.0, -1.35),
        "diagnosis": (1.2, -0.65),
    }
    markov_colors = [
        "#e8b44f" if node == "diagnosis" else "#55a78c"
        for node in markov_graph.nodes()
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw_networkx(
        markov_graph,
        markov_positions,
        ax=ax,
        labels=bayesian_labels,
        node_color=markov_colors,
        edge_color="#60758a",
        width=2,
        node_size=4200,
        font_size=9,
        font_weight="bold",
        font_color="#17324d",
        edgecolors="#ffffff",
        linewidths=1.5,
    )
    ax.set_title(
        "Undirected Markov Network",
        fontsize=15,
        fontweight="bold",
        pad=18,
        color="#17324d",
    )
    ax.text(
        0.5, -0.03,
        "Undirected relationships: pairwise associations",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#687789",
    )
    ax.axis("off")
    markov_url = save_plot(fig, "markov_network.png")

    result = {
        "evidence_text": evidence_text,
        "bayesian_inference_rows": bayesian_inference_rows,
        "markov_inference_rows": markov_inference_rows,
        "bayesian_url": bayesian_url,
        "markov_url": markov_url,
    }
    discretisation_rows = [
        [feature, f"Median = {DATA[feature].median():.4f}", "Low / High"]
        for feature in BN_FEATURES
    ]
    bayesian_edges = [
        [feature, "diagnosis", "Directed"]
        for feature in BN_FEATURES
    ]
    markov_edges = [
        [BN_FEATURES[0], BN_FEATURES[1], "Undirected"],
        [BN_FEATURES[1], BN_FEATURES[2], "Undirected"],
        [BN_FEATURES[0], "diagnosis", "Undirected"],
        [BN_FEATURES[1], "diagnosis", "Undirected"],
        [BN_FEATURES[2], "diagnosis", "Undirected"],
    ]
    return render_template(
        "results.html",
        executed_at=executed_at,
        question_number="02",
        question_category="Probabilistic Models",
        title="Bayesian and Markov Networks",
        metric=None,
        graphs=[
            {"title": "Bayesian Belief Network", "url": result["bayesian_url"]},
            {"title": "Undirected Markov Network", "url": result["markov_url"]},
        ],
        tables=[
            {
                "title": "Dataset and Network Setup",
                "subtitle": "Breast Cancer Wisconsin is used as the probabilistic dataset.",
                "headers": ["Step", "Details"],
                "rows": [
                    ["Dataset", "Breast Cancer Wisconsin"],
                    ["Rows", str(len(DATA))],
                    ["Selected features", ", ".join(BN_FEATURES)],
                    ["Target variable", "diagnosis"],
                    ["Discretisation", "Median split: values below median = Low, values at or above median = High"],
                    ["Bayesian structure", "Each selected feature is a direct parent of diagnosis"],
                    ["Markov structure", "Three adjacent feature/target pairwise factors"],
                ],
            },
            {
                "title": "Feature Discretisation",
                "subtitle": "Each continuous numeric feature was converted to Low or High.",
                "headers": ["Feature", "Median Threshold", "States"],
                "rows": discretisation_rows,
            },
            {
                "title": "Bayesian Network Edges",
                "subtitle": "Arrows show direct probabilistic relationships.",
                "headers": ["Parent", "Child", "Relationship"],
                "rows": bayesian_edges,
            },
            {
                "title": "Markov Network Edges",
                "subtitle": "Undirected edges show pairwise associations.",
                "headers": ["Node 1", "Node 2", "Relationship"],
                "rows": markov_edges,
            },
            {
                "title": "Bayesian Basic Inference",
                "subtitle": f"Evidence: {result['evidence_text']}",
                "headers": ["Diagnosis", "Probability"],
                "rows": result["bayesian_inference_rows"],
            },
            {
                "title": "Markov Basic Inference",
                "subtitle": f"Evidence: {result['evidence_text']}",
                "headers": ["Diagnosis", "Probability"],
                "rows": result["markov_inference_rows"],
            }
        ],
    )


@app.route("/run/clustering", methods=["POST"])
def run_clustering():
    executed_at = execution_datetime()
    frame = DATA[CLUSTER_FEATURES].copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    missing_before = int(frame.isna().sum().sum())
    frame = frame.fillna(frame.median(numeric_only=True)).dropna()
    scaled = StandardScaler().fit_transform(frame)

    kmeans_labels = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10,
    ).fit_predict(scaled)
    em_labels = GaussianMixture(
        n_components=2,
        random_state=42,
        reg_covar=1e-6,
    ).fit_predict(scaled)

    graphs = []
    for labels, title, filename, cmap in [
        (kmeans_labels, "K-Means Clusters", "kmeans_clusters.png", "viridis"),
        (em_labels, "Gaussian Mixture (EM) Clusters", "em_clusters.png", "plasma"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        scatter = ax.scatter(
            frame[CLUSTER_FEATURES[0]],
            frame[CLUSTER_FEATURES[1]],
            c=labels,
            cmap=cmap,
            s=22,
        )
        ax.set_xlabel(CLUSTER_FEATURES[0])
        ax.set_ylabel(CLUSTER_FEATURES[1])
        ax.set_title(title)
        fig.colorbar(scatter, ax=ax, label="Cluster")
        graphs.append(save_plot(fig, filename))

    kmeans_counts = np.bincount(kmeans_labels, minlength=2)
    em_counts = np.bincount(em_labels, minlength=2)
    cluster_rows = [
        [f"Cluster {index}", int(kmeans_counts[index]), int(em_counts[index])]
        for index in range(2)
    ]
    agreement = adjusted_rand_score(kmeans_labels, em_labels)
    sample_rows = [
        [
            str(index + 1),
            f"{frame.iloc[index][CLUSTER_FEATURES[0]]:.4f}",
            f"{frame.iloc[index][CLUSTER_FEATURES[1]]:.4f}",
            f"Cluster {kmeans_labels[index]}",
            f"Component {em_labels[index]}",
        ]
        for index in range(min(10, len(frame)))
    ]

    result = {
        "kmeans_url": graphs[0],
        "em_url": graphs[1],
        "cluster_rows": cluster_rows,
    }
    return render_template(
        "results.html",
        executed_at=executed_at,
        question_number="03",
        question_category="Clustering",
        title="K-Means and EM Clustering",
        metric=None,
        graphs=[
            {"title": "K-Means Clusters", "url": result["kmeans_url"]},
            {"title": "Gaussian Mixture (EM) Clusters", "url": result["em_url"]},
        ],
        tables=[
            {
                "title": "Preprocessing and Model Setup",
                "subtitle": "Diagnosis is excluded because clustering is performed on unlabeled numeric data.",
                "headers": ["Step", "Details"],
                "rows": [
                    ["Dataset", "Breast Cancer Wisconsin"],
                    ["Target excluded", "diagnosis"],
                    ["Selected numeric features", ", ".join(CLUSTER_FEATURES)],
                    ["Preprocessing", f"{missing_before} missing/infinite value(s) replaced with feature medians"],
                    ["Standardisation", "StandardScaler applied to both features"],
                    ["Rows clustered", str(len(frame))],
                    ["K-Means", "2 clusters, random_state=42, n_init=10"],
                    ["EM", "Gaussian Mixture, 2 components, random_state=42"],
                ],
            },
            {
                "title": "Cluster Counts",
                "subtitle": "Number of rows assigned to each cluster or component.",
                "headers": ["Group", "K-Means", "Gaussian Mixture"],
                "rows": result["cluster_rows"],
            },
            {
                "title": "Clustering Comparison",
                "subtitle": "Adjusted Rand Index compares whether the two methods form the same grouping.",
                "headers": ["Comparison", "Result"],
                "rows": [
                    ["Adjusted Rand Index", f"{agreement:.4f}"],
                    ["Interpretation", "1.0 indicates identical cluster grouping; 0.0 is close to random grouping."],
                ],
            },
            {
                "title": "Sample Cluster Assignments",
                "subtitle": "First 10 standardized-dataset records with their K-Means and EM assignments.",
                "headers": [
                    "Record",
                    CLUSTER_FEATURES[0],
                    CLUSTER_FEATURES[1],
                    "K-Means",
                    "EM",
                ],
                "rows": sample_rows,
            },
        ],
    )


if __name__ == "__main__":
    app.run(debug=True)
