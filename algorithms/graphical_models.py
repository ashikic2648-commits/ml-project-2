import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.inference import BeliefPropagation, VariableElimination
from pgmpy.models import DiscreteBayesianNetwork, MarkovNetwork

from .common import save_plot


def _bin_column(series):
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        values = series.fillna("Missing").astype(str)
    elif numeric.nunique() < 2:
        values = numeric.astype("string").fillna("Missing")
    else:
        bins = min(3, numeric.nunique())
        ranked = numeric.rank(method="first")
        values = pd.qcut(ranked, q=bins, duplicates="drop").astype("string")
        values = values.where(numeric.notna(), "Missing")
    return pd.Series(values, index=series.index).astype("category")


def _draw_network(edges, directed, title, graph_dir, filename):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_edges_from(edges)
    fig, ax = plt.subplots(figsize=(7, 5))
    positions = nx.spring_layout(graph, seed=42)
    draw_options = {
        "ax": ax,
        "node_color": "#dbeafe",
        "edge_color": "#64748b",
        "node_size": 2200,
        "font_size": 8,
        "arrows": directed,
        "with_labels": True,
    }
    if directed:
        draw_options["arrowsize"] = 16
    nx.draw_networkx(graph, positions, **draw_options)
    ax.set_title(title)
    ax.axis("off")
    return save_plot(fig, graph_dir, filename)


def run_graphical_models(df, target, features, graph_dir, run_id):
    if target not in df.columns:
        raise ValueError("Select a valid target column.")
    if not features or any(feature not in df.columns for feature in features):
        raise ValueError("Select at least two valid input features.")
    if target in features:
        raise ValueError("The target column cannot also be an input feature.")
    if len(set(features)) != len(features):
        raise ValueError("Select each input feature only once.")
    if not 2 <= len(features) <= 5:
        raise ValueError("Select between two and five input features.")

    columns = features + [target]
    data = pd.DataFrame(
        {column: _bin_column(df[column]) for column in columns},
        index=df.index,
    ).dropna().reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("At least two rows are required for probabilistic inference.")

    bayesian_edges = [(feature, target) for feature in features]
    bayesian = DiscreteBayesianNetwork(bayesian_edges)
    bayesian.fit(data, estimator=MaximumLikelihoodEstimator)
    bayesian.check_model()

    evidence_values = data[features[:2]].value_counts().index[0]
    evidence = {
        feature: str(value)
        for feature, value in zip(features[:2], evidence_values)
    }
    bayesian_posterior = VariableElimination(bayesian).query(
        variables=[target], evidence=evidence, show_progress=False
    )
    bayesian_rows = [
        [str(state), f"{float(probability):.4f}"]
        for state, probability in zip(
            bayesian_posterior.state_names[target], bayesian_posterior.values
        )
    ]

    markov_edges = [
        (features[index], features[index + 1])
        for index in range(len(features) - 1)
    ]
    markov_edges.extend([(features[0], target), (features[-1], target)])
    markov = MarkovNetwork(markov_edges)
    state_names = {
        column: [str(state) for state in data[column].cat.categories]
        for column in columns
    }
    for left, right in markov_edges:
        counts = pd.crosstab(data[left], data[right]).reindex(
            index=state_names[left], columns=state_names[right], fill_value=0
        )
        probabilities = counts.to_numpy(dtype=float, copy=True)
        probabilities /= probabilities.sum()
        markov.add_factors(
            DiscreteFactor(
                [left, right],
                [len(state_names[left]), len(state_names[right])],
                probabilities,
                state_names={left: state_names[left], right: state_names[right]},
            )
        )
    markov.check_model()
    markov_posterior = BeliefPropagation(markov).query(
        variables=[target], evidence=evidence, show_progress=False
    )
    markov_rows = [
        [str(state), f"{float(probability):.4f}"]
        for state, probability in zip(
            markov_posterior.state_names[target], markov_posterior.values
        )
    ]

    return {
        "title": "Bayesian Belief Network and Markov Network",
        "graphs": [
            {
                "title": "Bayesian Belief Network",
                "url": _draw_network(
                    bayesian_edges,
                    True,
                    "Bayesian Belief Network",
                    graph_dir,
                    f"bayesian_{run_id}.png",
                ),
            },
            {
                "title": "Undirected Markov Network",
                "url": _draw_network(
                    markov_edges,
                    False,
                    "Undirected Markov Network",
                    graph_dir,
                    f"markov_{run_id}.png",
                ),
            },
        ],
        "tables": [
            {
                "title": "Bayesian inference",
                "headers": ["Target class", "Probability"],
                "rows": bayesian_rows,
            },
            {
                "title": "Markov inference",
                "headers": ["Target class", "Probability"],
                "rows": markov_rows,
            },
        ],
    }
