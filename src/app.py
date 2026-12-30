"""Streamlit interface for the fitted pre-call subscription model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "bank_marketing_pipeline.joblib"

st.set_page_config(
    page_title="Bank outreach prioritizer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Soft geometric accents around the dashboard, adapted to the active theme. */
    [data-testid="stAppViewContainer"] {
        background-color: rgba(80, 165, 151, .07);
        background-image:
            linear-gradient(135deg, rgba(22, 133, 121, .15) 0 32%, transparent 32.3%),
            linear-gradient(225deg, rgba(64, 145, 171, .14) 0 38%, transparent 38.3%),
            linear-gradient(45deg, rgba(22, 133, 121, .11) 0 36%, transparent 36.3%),
            radial-gradient(ellipse at 80% 12%, rgba(113, 193, 174, .12), transparent 55%);
        background-size: 290px 340px, 340px 370px, 260px 320px, 100% 100%;
        background-position: left top, right top, left bottom, center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    .block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        background: linear-gradient(115deg, #103b46 0%, #116b69 70%, #16857b 100%);
        border-radius: 20px; padding: 30px 34px; color: #fff; margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(16, 59, 70, .16);
    }
    .hero .eyebrow {font-size: .75rem; letter-spacing: .15em; font-weight: 700;
        color: #b6eee2; text-transform: uppercase;}
    .hero h1 {color: #fff; font-size: clamp(1.9rem, 4vw, 3rem);
        line-height: 1.15; margin: 8px 0 10px; padding: 0;}
    .hero p {color: #e0f5f0; margin: 0; max-width: 740px; line-height: 1.55;}
    .section-tag {font-size: .75rem; font-weight: 700; letter-spacing: .1em;
        color: #168579; text-transform: uppercase; margin-bottom: 3px;}
    .result-card {border: 1px solid rgba(22, 133, 121, .45); border-radius: 16px;
        background: rgba(22, 133, 121, .08); padding: 20px 24px; margin: 12px 0;}
    .result-card .value {font-size: 2.6rem; font-weight: 750; line-height: 1.2;
        color: #168579;}
    .result-card .label {font-size: .9rem; font-weight: 600;}
    div[data-testid="stForm"] {border-radius: 16px; padding: 22px;}
    div[data-testid="stFormSubmitButton"] button {
        background: #116b69; color: white; border: 1px solid #116b69;
        border-radius: 10px; font-weight: 650; padding: .55rem 1.3rem;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background: #0d5553; color: white; border-color: #0d5553;
    }
    </style>
    <div class="hero">
        <div class="eyebrow">Bank marketing · Decision support</div>
        <h1>Bank outreach prioritizer</h1>
        <p>Estimate term deposit subscription likelihood using customer and campaign
        information available before a call. Historical model · Project prototype</p>
    </div>
    """,
    unsafe_allow_html=True,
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
    "jul", "aug", "sep", "oct", "nov", "dec",
]
previously_contacted_options = ["yes", "no"]

st.markdown('<div class="section-tag">01 · Customer assessment</div>', unsafe_allow_html=True)
st.subheader("Enter assessment details")
st.caption("Complete the profile and campaign details, then estimate the likelihood.")

with st.form("customer_inputs"):
    st.markdown("#### Customer profile")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        job = st.selectbox("Job", job_options)
        marital = st.selectbox("Marital status", ["married", "single", "divorced"])
        education = st.selectbox("Education", education_options)
    with col2:
        default = st.selectbox("Credit in default", ["no", "yes"])
        balance = st.number_input("Average yearly balance (€)", value=0, step=100)
        housing = st.selectbox("Housing loan", ["no", "yes"])
        loan = st.selectbox("Personal loan", ["no", "yes"])

    st.divider()
    st.markdown("#### Planned campaign contact")
    col1, col2 = st.columns(2)
    with col1:
        contact = st.selectbox("Contact method", contact_options)
        campaign = st.number_input(
            "Contact number in this campaign, including this call",
            min_value=1, max_value=63, value=1,
        )
    with col2:
        day = st.number_input("Planned call day of month", min_value=1, max_value=31, value=15)
        month = st.selectbox("Planned call month", month_options)

    st.divider()
    st.markdown("#### Previous campaign history")
    col1, col2 = st.columns(2)
    with col1:
        pdays = st.number_input(
            "Days since previous campaign contact (0 = none)",
            min_value=0, max_value=999, value=0,
        )
        previous = st.number_input(
            "Contacts before this campaign", min_value=0, max_value=300, value=0,
        )
    with col2:
        poutcome = st.selectbox("Previous campaign outcome", poutcome_options)
        previously_contacted = st.selectbox(
            "Was previously contacted", previously_contacted_options
        )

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
        "previously_contacted": str(previously_contacted == "yes"),
        "total_contacts": campaign + previous,
        "total_loans": int(housing == "yes") + int(loan == "yes"),
        "campaign": campaign,
        "day": day,
        "month": month,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    st.session_state["last_probability"] = probability

if "last_probability" in st.session_state:
    probability = st.session_state["last_probability"]
    st.markdown('<div class="section-tag">02 · Assessment result</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="label">Estimated subscription likelihood</div>'
        f'<div class="value">{probability:.1%}</div></div>',
        unsafe_allow_html=True,
    )
    st.progress(probability, text="Estimated likelihood for the last submitted profile")
    st.caption("Submit the form again to update this estimate after changing inputs.")

st.caption(
    "Use this estimate to support outreach planning. The model uses historical campaign "
    "records and requires validation on current data before operational use."
)
