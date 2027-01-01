from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Payback Prediction v2 — DS66 Kelompok 5",
    layout="wide",
)

MODEL_CANDIDATES = [
    Path("loan_payback_best_6models_v2.joblib"),
    Path("models/loan_payback_best_6models_v2.joblib"),
    Path("artifacts/loan_payback_best_6models_v2.joblib"),
]
BENCHMARK_CANDIDATES = [
    Path("benchmark_6models_results_v2.csv"),
    Path("artifacts/benchmark_6models_results_v2.csv"),
]
CM_CANDIDATES = [
    Path("confusion_matrix_best_model_v2.png"),
    Path("artifacts/confusion_matrix_best_model_v2.png"),
]

GRADE_SUBGRADES = [
    f"{g}{n}"
    for g in ["A", "B", "C", "D", "E", "F"]
    for n in range(1, 6)
]


@st.cache_resource
def load_model():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path), str(path)
    return None, None


def find_existing_file(candidates):
    for path in candidates:
        if path.exists():
            return path
    return None


st.title("Loan Payback Prediction (v2)")
st.caption(
    "Final Project DS66 — Kelompok 5 (DSRINA) | Model terbaik: "
    "HistGradientBoostingClassifier (ROC-AUC 0.9180, full split 475k/118k). "
    "Nilai pendapatan & pinjaman mengikuti satuan dataset (USD)."
)

model, model_path = load_model()
if model is None:
    st.error(
        "File `loan_payback_best_6models_v2.joblib` tidak ditemukan di repositori. "
        "Pastikan file artefak sudah di-commit ke root, `models/`, atau `artifacts/`."
    )
    st.stop()

st.subheader("Input Profil Debitur")

c1, c2, c3 = st.columns(3)

with c1:
    annual_income = st.number_input(
        "Annual Income (USD)",
        min_value=0.0,
        max_value=5_000_000.0,
        value=50_000.0,
        step=1_000.0,
        help="Pendapatan tahunan kotor debitur (sesuai skala train.csv).",
    )
    debt_to_income_ratio = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0,
        max_value=2.0,
        value=0.15,
        step=0.01,
        format="%.3f",
    )
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700,
        step=1,
    )
    loan_amount = st.number_input(
        "Loan Amount (USD)",
        min_value=100.0,
        max_value=1_000_000.0,
        value=15_000.0,
        step=500.0,
    )

with c2:
    interest_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=50.0,
        value=12.50,
        step=0.10,
        format="%.2f",
    )
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    marital_status = st.selectbox(
        "Marital Status", ["Single", "Married", "Divorced", "Widowed"]
    )
    education_level = st.selectbox(
        "Education Level",
        ["High School", "Bachelor's", "Master's", "PhD", "Other"],
    )

with c3:
    employment_status = st.selectbox(
        "Employment Status",
        ["Employed", "Self-employed", "Unemployed", "Retired", "Student"],
    )
    loan_purpose = st.selectbox(
        "Loan Purpose",
        [
            "Debt consolidation",
            "Home improvement",
            "Credit card",
            "Medical",
            "Business",
            "Education",
            "Car",
            "Other",
        ],
    )
    grade_subgrade = st.selectbox(
        "Grade Subgrade",
        GRADE_SUBGRADES,
        index=GRADE_SUBGRADES.index("C3"),
    )
    threshold_p1 = st.slider(
        "Threshold P(Paid Back = 1)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.01,
    )
    risk_threshold_c0 = 1.0 - threshold_p1
    st.caption(
        f"Ekivalen batas risiko gagal bayar `P(Default = 0) >= {risk_threshold_c0:.2f}` "
        "(di notebook v2, menurunkan threshold kelas 0 menekan expected cost)."
    )

submit = st.button("Hitung Prediksi", type="primary")

if submit:
    input_df = pd.DataFrame(
        [
            {
                "annual_income": float(annual_income),
                "debt_to_income_ratio": float(debt_to_income_ratio),
                "credit_score": float(credit_score),
                "loan_amount": float(loan_amount),
                "interest_rate": float(interest_rate),
                "gender": gender,
                "marital_status": marital_status,
                "education_level": education_level,
                "employment_status": employment_status,
                "loan_purpose": loan_purpose,
                "grade_subgrade": grade_subgrade,
            }
        ]
    )

    proba = model.predict_proba(input_df)[0]
    p_default = float(proba[0])
    p_paid_back = float(proba[1])
    decision_paid_back = int(p_paid_back >= threshold_p1)

    st.divider()
    st.subheader("Hasil Evaluasi Risiko")

    m1, m2, m3 = st.columns(3)
    m1.metric("P(Paid Back = 1)", f"{p_paid_back:.2%}")
    m2.metric("P(Default = 0)", f"{p_default:.2%}")
    m3.metric(
        "Keputusan (Threshold Aktif)",
        "Layak / Paid Back" if decision_paid_back == 1 else "Risiko Default",
    )

    if decision_paid_back == 1:
        st.success(
            f"Profil memenuhi threshold `P(Paid Back = 1) >= {threshold_p1:.2f}`."
        )
    else:
        st.warning(
            f"Profil terdeteksi berisiko gagal bayar pada threshold `P(Paid Back = 1) >= {threshold_p1:.2f}`."
        )

    st.info(
        "Catatan: Hasil ini merupakan simulasi analitis berbasis model v2 "
        f"(`{model_path}`), bukan keputusan kredit final."
    )

bench_path = find_existing_file(BENCHMARK_CANDIDATES)
cm_path = find_existing_file(CM_CANDIDATES)

if bench_path or cm_path:
    with st.expander("Referensi Benchmark & Confusion Matrix (v2)"):
        if bench_path:
            st.dataframe(pd.read_csv(bench_path), use_container_width=True)
        if cm_path:
            st.image(str(cm_path), caption="Confusion Matrix — Gradient Boosting (HistGB)")
