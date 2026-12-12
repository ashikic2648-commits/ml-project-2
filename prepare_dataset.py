"""Create a labelled Breast Cancer Wisconsin Diagnostic CSV using scikit-learn's copy."""
from sklearn.datasets import load_breast_cancer
import pandas as pd

dataset = load_breast_cancer(as_frame=True)
df = dataset.data.copy()
# sklearn encodes malignant=0 and benign=1. Store readable diagnosis labels.
df["diagnosis"] = dataset.target.map({0: "malignant", 1: "benign"})
df.to_csv("breast_cancer.csv", index=False)
print("Created breast_cancer.csv")
print("Rows and columns:", df.shape)
print(df.head())
print("Diagnosis counts:")
print(df["diagnosis"].value_counts())
