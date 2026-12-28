"""Leakage-safe preprocessing pipeline builders."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(X):
    """Create a transformer using the columns and dtypes in the training data."""
    categorical = X.select_dtypes(include=["string"]).columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ],
        remainder="drop",
    )


def make_pipeline(preprocessor, estimator):
    """Combine preprocessing and a classifier so fold fitting stays isolated."""
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )
