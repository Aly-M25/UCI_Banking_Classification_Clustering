"""Target-free customer segmentation helpers."""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def make_segmentation_preprocessor(X):
    """Build preprocessing using only the supplied target-free feature table."""
    categorical = X.select_dtypes(include=["string"]).columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",
    )


def evaluate_cluster_counts(
    X,
    k_values=range(2, 7),
    sample_size: int = 2000,
    random_state: int = 42,
):
    """Fit MiniBatchKMeans for candidate k values and estimate silhouette.

    Silhouette is computed on a reproducible sample to keep computation
    practical. Returns the fitted preprocessor, a score table, and fitted models.
    """
    preprocessor = make_segmentation_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    rng = np.random.default_rng(random_state)
    n_sample = min(sample_size, transformed.shape[0])
    sample_idx = rng.choice(transformed.shape[0], size=n_sample, replace=False)
    rows, models = [], {}

    for k in k_values:
        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=10,
            batch_size=1024,
        )
        labels = model.fit_predict(transformed)
        score = silhouette_score(
            transformed[sample_idx], labels[sample_idx], metric="euclidean"
        )
        rows.append({"k": k, "silhouette_sample": score})
        models[k] = (model, labels)

    scores = pd.DataFrame(rows).sort_values(
        "silhouette_sample", ascending=False
    ).reset_index(drop=True)
    return preprocessor, scores, models
