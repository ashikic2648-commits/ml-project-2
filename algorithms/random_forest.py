import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .common import save_plot


def run_random_forest(df, target, features, graph_dir, run_id):
    if target not in df.columns:
        raise ValueError("Select a valid target column.")
    if not features or any(feature not in df.columns for feature in features):
        raise ValueError("Select at least one valid input feature.")
    if target in features:
        raise ValueError("The target column cannot also be an input feature.")
    if len(set(features)) != len(features):
        raise ValueError("Select each input feature only once.")

    data = df[features + [target]].dropna(subset=[target]).copy()
    if len(data) < 5:
        raise ValueError("At least five rows with a target value are required.")
    if data[target].nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    X = data[features].replace([np.inf, -np.inf], np.nan)
    if X.isna().all().any():
        raise ValueError("Each selected feature must contain at least one usable value.")
    y = data[target]

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [name for name in features if name not in numeric_features]
    preprocessors = []
    if numeric_features:
        preprocessors.append(
            ("numeric", SimpleImputer(strategy="median"), numeric_features)
        )
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        preprocessors.append(("categorical", categorical_pipeline, categorical_features))

    model = Pipeline(
        [
            ("preprocess", ColumnTransformer(preprocessors)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    class_counts = y.value_counts()
    test_rows = int(np.ceil(len(y) * 0.2))
    stratify = (
        y
        if class_counts.min() >= 2
        and test_rows >= len(class_counts)
        and len(y) - test_rows >= len(class_counts)
        else None
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    fig, ax = plt.subplots(figsize=(6, 5))
    labels = list(pd.unique(y))
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[str(label) for label in labels],
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        xticks_rotation=30,
    )
    ax.set_title("Random Forest Confusion Matrix")
    confusion_matrix_url = save_plot(fig, graph_dir, f"rf_cm_{run_id}.png")

    return {
        "title": "Random Forest Classification",
        "accuracy": f"{accuracy:.2%}",
        "graphs": [{"title": "Confusion Matrix", "url": confusion_matrix_url}],
        "tables": [],
    }
