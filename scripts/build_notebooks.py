"""Build clean, reproducible notebooks for the project workflow."""

import json
from pathlib import Path


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


eda = [
    md("""# 01 - Exploratory Data Analysis

Goal: understand the UCI Bank Marketing data and identify modeling considerations for the pre-call subscription task. Recorded fields may be inspected for understanding; modeling later excludes fields not established as available before the call."""),
    code("""from pathlib import Path
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data import load_raw_data

sns.set_theme(style="whitegrid")
df_raw = load_raw_data()
df = df_raw.drop_duplicates().copy()
eda_df, _ = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["y"]
)
print("Raw shape:", df_raw.shape)
print("After exact duplicate removal:", df.shape)
print("Exact duplicate rows removed:", int(df_raw.duplicated().sum()))
display(df.head())"""),
    md("## Data quality and target"),
    code("""display(df.dtypes.rename("dtype").to_frame())
display(df.isna().sum().rename("missing_values").to_frame())
display(eda_df["y"].value_counts().rename("training_count").to_frame())
display((eda_df["y"].value_counts(normalize=True) * 100).round(2).rename("training_percent").to_frame())

plt.figure(figsize=(5, 4))
sns.countplot(data=eda_df, x="y", order=["no", "yes"])
plt.title("Training target class counts")
plt.xlabel("Term deposit subscribed")
plt.ylabel("Records")
plt.tight_layout()
plt.show()"""),
    md("The target is imbalanced. Use recall, precision, F1, ROC AUC, and average precision alongside accuracy. Supervised EDA charts use only the training partition; the held-out partition is kept for final evaluation. Exact duplicate rows are removed; that does not identify repeat contacts from the same client."),
    md("## Feature distributions"),
    code("""# Duration is excluded from predictive features because it is unavailable pre-call.
numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "duration"]
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.histplot(data=eda_df, x=col, ax=ax, bins=40)
    ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.boxplot(data=eda_df, x="y", y=col, order=["no", "yes"], ax=ax)
    ax.set_title(f"{col} by target")
plt.tight_layout()
plt.show()"""),
    md("Balance, current-campaign contacts, pdays, and previous-contact counts have skewed distributions and long tails. Large values are not automatically errors. pdays == -1 means the client was not contacted in a previous campaign; it is not a negative elapsed time."),
    md("## Categorical features and target rates"),
    code("""categorical_cols = [
    c for c in df.select_dtypes(include=["object", "category"]).columns
    if c != "y"
]
for col in categorical_cols:
    summary = (
        eda_df.groupby(col, observed=True)["y"]
          .agg(n="size", subscription_rate=lambda s: (s == "yes").mean())
          .sort_values("subscription_rate", ascending=False)
    )
    print(f"\\n{col}")
    display(summary.round({"subscription_rate": 3}))

cols = 3
rows = int(np.ceil(len(categorical_cols) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
for ax, col in zip(axes.ravel(), categorical_cols):
    proportions = pd.crosstab(eda_df[col], eda_df["y"], normalize="index")
    proportions = proportions.reindex(columns=["no", "yes"], fill_value=0)
    proportions.plot(kind="bar", stacked=True, ax=ax, legend=False)
    ax.set_title(f"{col}: outcome share within category")
    ax.set_xlabel(col)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelrotation=45)
axes[0, 0].legend(title="Subscribed")
for ax in axes.ravel()[len(categorical_cols):]:
    ax.remove()
plt.tight_layout()
plt.show()"""),
    md("Read stacked bars together with group sizes: each bar shows outcome proportions within a category, but rates for tiny groups can be unstable. These are descriptive associations, not causal effects. poutcome success is a prior-campaign result and is separate from the current target."),
    md("## Subscription rates across numeric ranges"),
    code("""rate_df = eda_df.copy()
rate_df["subscribed"] = (rate_df["y"] == "yes").astype(int)
rate_df["balance_bin"] = pd.qcut(rate_df["balance"], q=8, duplicates="drop")
rate_df["campaign_bin"] = pd.cut(
    rate_df["campaign"], bins=[0, 1, 2, 3, 4, 9, np.inf],
    labels=["1", "2", "3", "4", "5-9", "10+"], include_lowest=True
)
rate_df["previous_bin"] = pd.cut(
    rate_df["previous"], bins=[-1, 0, 1, 2, 3, np.inf],
    labels=["0", "1", "2", "3", "4+"]
)
rate_df["pdays_group"] = pd.cut(
    rate_df["pdays"].where(rate_df["pdays"] >= 0),
    bins=[-0.1, 30, 90, 180, np.inf],
    labels=["0-30", "31-90", "91-180", "181+"]
).astype("object").fillna("not previously contacted")

rate_features = [
    ("balance_bin", "Balance (quantile bins)"),
    ("campaign_bin", "Contacts in current campaign"),
    ("previous_bin", "Contacts before current campaign"),
]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (feature, title) in zip(axes, rate_features):
    sns.pointplot(data=rate_df, x=feature, y="subscribed", errorbar=None, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Subscription rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

display(rate_df.groupby("pdays_group", observed=True)["subscribed"]
        .agg(n="size", subscription_rate="mean")
        .sort_values("subscription_rate", ascending=False).round(3))"""),
    md("These binned plots show observed rates, not causal effects. Include counts when writing conclusions, especially for sparse bins. Recorded month/day and current-campaign totals are examined here but excluded from the pre-call model unless availability before the call can be established."),
]

preprocessing = [
    md("""# 02 - Preprocessing and Feature Decisions

Create a leakage-safe train/test split and define preprocessing. Learned transformations stay inside model pipelines so each cross-validation fold fits them only on its training portion."""),
    code("""from pathlib import Path
import sys
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data import load_raw_data, prepare_model_data
from src.preprocessing import make_preprocessor

raw_df = load_raw_data()
X, y, audit = prepare_model_data(raw_df)
print(audit)
print("Feature shape:", X.shape)
print("Target rate:", y.mean().round(3))
display(X.head())"""),
    md("""## Decisions and prediction-time boundary

- Remove exact duplicate records; this does not solve the missing-client-ID limitation.
- Exclude duration because it is only known after the call.
- Exclude campaign because its recorded current-campaign total is not established as known before the call being predicted.
- Exclude recorded day and month unless they represent a planned call date available at prediction time. If so, evaluate calendar features separately.
- Keep pdays and add previously_contacted so the -1 code has an explicit indicator.
- Keep values such as unknown as categories; the supplied data documentation reports no blank missing values."""),
    code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Training:", X_train.shape)
print("Held-out test:", X_test.shape)
print("Train subscription rate:", round(y_train.mean(), 3))
print("Test subscription rate:", round(y_test.mean(), 3))

preprocessor = make_preprocessor(X_train)
print("Numeric columns:", X_train.select_dtypes(include="number").columns.tolist())
print("Categorical columns:", X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist())
print("No blank values in features:", not X_train.isna().any().any())"""),
    md("Do not fit the preprocessor on all of X before splitting. The random split is stratified but cannot ensure repeated records from a client stay on one side. The data is historical, so held-out results are not a guarantee for current campaigns."),
]

modeling = [
    md("""# 03 - Model Comparison and Evaluation

Compare a majority-class reference, decision-tree baseline, logistic regression, random forest, linear SVM, and KNN. Use the same stratified folds and metrics. Average precision and recall are relevant because yes is the minority class."""),
    code("""from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay,
    roc_auc_score, average_precision_score
)

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data import load_raw_data, prepare_model_data
from src.preprocessing import make_preprocessor
from src.models import build_candidate_models, compare_models

X, y, audit = prepare_model_data(load_raw_data())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
preprocessor = make_preprocessor(X_train)
pipelines = build_candidate_models(preprocessor, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"""),
    md("""## Cross-validated comparison

Balanced class weights are an experiment for logistic regression, random forest, and linear SVM. They may improve minority-class recall while reducing precision. KNN has no class_weight parameter. Compare metrics rather than assuming weighting is better. The decision tree is the baseline model; the dummy classifier is the simple reference."""),
    code("""results_df = compare_models(pipelines, X_train, y_train, cv=cv, n_jobs=-1)
display(results_df.round(3))"""),
    md("""## Tune the strongest candidate using training data only

Select the non-dummy candidate with highest cross-validated average precision, then run a small search for that model. The held-out test set is not involved in selection or tuning."""),
    code("""selected_name = results_df.loc[
    results_df["model"] != "Dummy reference"
].iloc[0]["model"]
print("Candidate selected for tuning:", selected_name)

param_grids = {
    "Decision tree baseline": {
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_leaf": [1, 10, 30],
    },
    "Logistic regression": {"classifier__C": [0.1, 1.0, 10.0]},
    "Random forest": {
        "classifier__n_estimators": [150, 300],
        "classifier__max_depth": [None, 15],
        "classifier__min_samples_leaf": [1, 5],
    },
    "Linear SVM": {"classifier__C": [0.1, 1.0, 10.0]},
    "KNN": {
        "classifier__n_neighbors": [9, 15, 25],
        "classifier__weights": ["uniform", "distance"],
    },
}

search = GridSearchCV(
    pipelines[selected_name], param_grids[selected_name],
    scoring="average_precision", cv=cv, n_jobs=-1,
    refit=True, return_train_score=True,
)
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print("Best search CV average precision:", round(search.best_score_, 3))
best_model = search.best_estimator_"""),
    md("""## Final held-out test evaluation

Evaluate the selected tuned pipeline once on the held-out test data. Use the default threshold for this report. Select any deployment threshold from training/validation evidence and calling capacity, not by optimizing against the test set."""),
    code("""from sklearn.calibration import CalibratedClassifierCV

# LinearSVC has decision scores but no predict_proba. Calibrate it using
# training-only folds so the app can report an estimated probability.
if hasattr(best_model.named_steps["classifier"], "predict_proba"):
    deployment_model = best_model
else:
    deployment_model = CalibratedClassifierCV(
        estimator=best_model, method="sigmoid", cv=3
    )
    deployment_model.fit(X_train, y_train)

y_probability = deployment_model.predict_proba(X_test)[:, 1]
y_pred = (y_probability >= 0.5).astype(int)
print(classification_report(
    y_test, y_pred, target_names=["no", "yes"], zero_division=0
))
print("Test ROC AUC:", round(roc_auc_score(y_test, y_probability), 3))
print("Test average precision:", round(average_precision_score(y_test, y_probability), 3))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["no", "yes"], cmap="Blues", values_format="d"
)
plt.title("Held-out test confusion matrix")
plt.tight_layout()
plt.show()"""),
    code("""# Save the complete inference pipeline for the Streamlit app.
from pathlib import Path
import joblib

model_dir = PROJECT_ROOT / "models"
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "bank_marketing_pipeline.joblib"
joblib.dump(deployment_model, model_path)
print("Saved:", model_path)"""),
    md("Discuss false positives and false negatives in outreach terms. These records are old and have no reliable client identifier, so random-split results may not represent entirely new clients or future customers."),
]

segmentation = [
    md("""# 04 - Target-Free Customer Segmentation

Cluster customers using prepared input features only. The target y is not passed into preprocessing, cluster fitting, silhouette scoring, or cluster-count selection. Outcome rates may be inspected separately after the clusters are fixed."""),
    code("""from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data import load_raw_data, prepare_model_data
from src.segmentation import evaluate_cluster_counts

X, y, audit = prepare_model_data(load_raw_data())
segmentation_preprocessor, cluster_scores, cluster_models = evaluate_cluster_counts(
    X, k_values=range(2, 7), sample_size=2000, random_state=42
)
display(cluster_scores.round(3))"""),
    md("""## Choose and profile a candidate solution

Silhouette is one diagnostic, not a guarantee that groups are useful. Review candidate k values, cluster sizes, and profiles before deciding whether segmentation provides actionable insight."""),
    code("""best_k = int(cluster_scores.iloc[0]["k"])
clusterer, labels = cluster_models[best_k]
segments = X.copy()
segments["segment"] = labels

display(segments["segment"].value_counts().sort_index().rename("customers").to_frame())
numeric_features = X.select_dtypes(include="number").columns.tolist()
display(segments.groupby("segment")[numeric_features].median().round(2))

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()
for col in categorical_features:
    print(f"\\n{col}: share within each segment")
    display(pd.crosstab(
        segments["segment"], segments[col], normalize="index"
    ).round(2))"""),
    md("""## Optional post-hoc outcome profile

The next cell joins y only after clusters have been fit and k selected using feature-only silhouette scores. It is descriptive and must not be used to revise clusters or claim causal effects."""),
    code("""posthoc = segments[["segment"]].copy()
posthoc["subscribed"] = y.to_numpy()
display(posthoc.groupby("segment")["subscribed"]
        .agg(customers="size", subscription_rate="mean")
        .sort_values("subscription_rate", ascending=False).round(3))"""),
    md("State whether the segments are stable, interpretable, and useful for outreach. If profiles overlap heavily or do not suggest a distinct action, conclude segmentation was not useful rather than forcing an interpretation."),
]

all_cells = eda + preprocessing + modeling + segmentation
outputs = {
    "EDA.ipynb": eda,
    "Preprocessing.ipynb": preprocessing,
    "Modeling.ipynb": modeling,
    "Segmentation.ipynb": segmentation,
    "Graduation_Project.ipynb": all_cells,
}
notebook_dir = Path(__file__).resolve().parents[1] / "notebooks"
notebook_dir.mkdir(parents=True, exist_ok=True)
for filename, cells in outputs.items():
    path = notebook_dir / filename
    path.write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
