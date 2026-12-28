# Bank Marketing Graduation Project

This project studies pre-call prioritization for a term-deposit marketing
campaign using UCI's `bank-full.csv` dataset.

## Notebook order

Run the notebooks in this order from the project root (or set the notebook
working directory to the project root):

1. `notebooks/EDA.ipynb` — data quality checks, target and feature exploration.
2. `notebooks/Preprocessing.ipynb` — feature decisions, stratified holdout split,
   and leakage-safe preprocessing setup.
3. `notebooks/Modeling.ipynb` — majority reference, decision-tree baseline,
   model comparison, cross-validation, tuning, and final held-out test results.
4. `notebooks/Segmentation.ipynb` — target-free clustering and segment profiles.

`notebooks/Graduation_Project.ipynb` is the consolidated, ordered workflow for
submission. It presents the same project stages in one notebook.

## Data and prediction boundary

Place the UCI full dataset at `data/raw/bank-full.csv`. The supplied data notes
are in `data/raw/bank-names.txt`. The target is `y` (`yes` / `no`).

The project predicts before the current call. The shared preparation code
excludes `duration`, the total current-campaign `campaign` count, and the
recorded current-contact `day` and `month`, because these values are not
established as available before the call. If a planned call date is available
in a real use case, evaluate calendar features separately using that planned
date. `pdays == -1` means no contact in a previous campaign; the numeric value
is retained and a `previously_contacted` indicator is added.

Exact duplicate rows are removed. There is no reliable client identifier, so a
random split cannot guarantee separation of repeated records from the same
person. The records are historical; performance is not evidence of current
campaign performance.

## Setup

Use Python 3.10 or newer, install the packages in `requirements.txt`, and
launch Jupyter from the project directory. For example:

```text
python -m pip install -r requirements.txt
jupyter lab
```

## Streamlit app

Run the Modeling notebook through the artifact-saving cell, then start the app:

```text
streamlit run src/app.py
```

The notebook saves the fitted inference pipeline at
`models/bank_marketing_pipeline.joblib`. The app asks for pre-call inputs and
reports a model estimate, not a guarantee of subscription.
