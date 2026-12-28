"""Candidate classification models and cross-validation helpers."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import make_pipeline


SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}


def build_candidate_models(preprocessor, random_state: int = 42):
    """Build a majority reference plus the required model families."""
    estimators = {
        "Dummy reference": DummyClassifier(strategy="most_frequent"),
        "Decision tree baseline": DecisionTreeClassifier(random_state=random_state),
        "Logistic regression": LogisticRegression(
            max_iter=2000, random_state=random_state
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
    }
    return {
        name: make_pipeline(preprocessor, estimator)
        for name, estimator in estimators.items()
    }


def compare_models(
    pipelines,
    X_train,
    y_train,
    cv,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Cross-validate candidates and return mean and standard deviation scores."""
    rows = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=n_jobs,
            return_train_score=False,
        )
        row = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        "precision_mean", ascending=False
    ).reset_index(drop=True)
