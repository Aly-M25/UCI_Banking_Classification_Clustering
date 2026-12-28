"""Streamlit interface for the fitted pre-call subscription model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "bank_marketing_pipeline.joblib"

st.set_page_config(page_title="Bank outreach prioritizer", page_icon="🏦")
st.title("Bank outreach prioritizer")
st.write(
    "Estimate subscription likelihood from information available before a call. "
    "This model is based on historical campaign records and is a project prototype."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Trained model artifact not found. Run the model selection and saving cells "
        "in the Modeling notebook first."
    )
    st.stop()

model = load_model()

job_options = [
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown",
]
education_options = ["primary", "secondary", "tertiary", "unknown"]
contact_options = ["cellular", "telephone", "unknown"]
poutcome_options = ["failure", "other", "success", "unknown"]
month_options = [
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec"
]

with st.form("customer_inputs"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        job = st.selectbox("Job", job_options)
        marital = st.selectbox("Marital status", ["married", "single", "divorced"])
        education = st.selectbox("Education", education_options)
        default = st.selectbox("Credit in default", ["no", "yes"])
        balance = st.number_input("Average yearly balance (€)", value=0, step=100)
        campaign = st.number_input(
                        "Contact number in this campaign, including this call",
                        min_value=1,
                        max_value=63,
                        value=1,
                    )

        day = st.number_input(
            "Planned call day of month",
            min_value=1,
            max_value=31,
            value=15,
        )
    with col2:
        housing = st.selectbox("Housing loan", ["no", "yes"])
        loan = st.selectbox("Personal loan", ["no", "yes"])
        contact = st.selectbox("Contact method", contact_options)
        pdays = st.number_input(
            "Days since previous campaign contact (-1 = none)",
            min_value=-1,
            max_value=999,
            value=-1,
        )
        previous = st.number_input(
            "Contacts before this campaign", min_value=0, max_value=300, value=0
        )
        poutcome = st.selectbox("Previous campaign outcome", poutcome_options)
        month = st.selectbox("Planned call month", month_options)

    submitted = st.form_submit_button("Estimate likelihood")

if submitted:
    row = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "previously_contacted": int(pdays != -1),
        "campaign": campaign,
        "day": day,
        "month": month,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Estimated subscription likelihood", f"{probability:.1%}")
    st.caption(
        "Use this estimate to support outreach prioritization, not as a guarantee. "
        "The training records are historical and do not represent current campaigns."
    )
