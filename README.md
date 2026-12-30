# Bank Marketing Graduation Project

Predict term-deposit subscriptions from bank marketing records and explore
customer segments with K-Means. The consolidated notebook covers EDA,
preprocessing, classifier comparison, SMOTENC and undersampling, hyperparameter
tuning, evaluation, threshold experiments, and clustering.

## Project files

- `notebooks/UCI_Banking_Project.ipynb` — finalized notebook
- `src/app.py` — Streamlit assessment interface
- `src/` — shared project modules
- `models/bank_marketing_pipeline.joblib` — saved inference pipeline
- `data/raw/bank-full.csv` and `bank-names.txt` — dataset and field notes
- `requirements.txt` — Python dependencies

## Dataset

The project uses **bank-full.csv**, the original full version of UCI Bank
Marketing, with 45,211 records, 16 input fields and target `y`. It is distinct
from `bank-additional-full.csv`. The notebook reads the semicolon-delimited
file from `data/raw/`.

Source [UCI Bank Marketing, dataset 222](https://archive.ics.uci.edu/dataset/222/bank+marketing),
distributed in `bank.zip`. Credit to Moro, Rita and Cortez,
[Bank Marketing](https://doi.org/10.24432/C5K306), CC BY 4.0.

## Setup

From the project root, create a virtual environment and install dependencies.
The notebook records Python 3.14.5 as its kernel version.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Run the notebook

```powershell
python -m jupyter lab
```

Open `notebooks/UCI_Banking_Project.ipynb`, select the environment's Python
kernel, and run cells from top to bottom. The model-saving cell writes
`models/bank_marketing_pipeline.joblib`. Cross-validation and grid searches
can take considerable time and memory.

## Run the app

From the project root, with the environment activated

```powershell
python -m streamlit run src/app.py
```

The app loads the saved pipeline and displays a subscription estimate. If the
artifact is missing or incompatible with your installed library versions, rerun
the notebook's model-training and saving cells in the same environment. Load
only trusted joblib artifacts.

## Interpretation and limits

The saved model uses historical campaign fields, including recorded contact
day, month and campaign count. The app accepts planned values for these fields,
so pre-call performance with those inputs has not been established. The
notebook explores a 0.45 classification threshold; the app displays the model
probability without applying that threshold. Historical results may not
generalize to current campaigns, and the dataset lacks reliable client IDs.
The app is a project prototype.
