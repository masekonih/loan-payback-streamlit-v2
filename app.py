import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Payback Prediction v2 — Kelompok 5 (DSRINA)",
    page_icon="💳",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "loan_payback_best_6models_v2.joblib")
BENCHMARK_CSV = os.path.join(BASE_DIR, "benchmark_6models_results_v2.csv")
CM_PATH_PRIMARY = os.path.join(BASE_DIR, "confusion_matrix_histgb_th_05.png")
CM_PATH_FALLBACK = os.path.join(BASE_DIR, "confusion_matrix_best_model_v2.png")

EXPECTED_COLS = [
    "annual_income",
    "debt_to_income_ratio",
    "credit_score",
    "loan_amount",
    "interest_rate",
    "gender",
    "marital_status",
    "education_level",
    "employment_status",
    "loan_purpose",
    "grade_subgrade",
]


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


st.title("Loan Payback Prediction v2")
st.caption(
    "Digital Skola Data Science Bootcamp Batch 66 • Kelompok 5 (DSRINA) • Model: Gradient Boosting (HistGB)"
)

if not os.path.exists(MODEL_PATH):
    st.error(f"File model tidak ditemukan: {MODEL_PATH}")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Gagal memuat artefak model: {exc}")
    st.stop()

tab_pred, tab_bench = st.tabs(["Prediksi Risiko Kredit", "Benchmark 6 Model & Evaluasi"])

with tab_pred:
    st.subheader("Input Profil Debitur")
    c1, c2, c3 = st.columns(3)

    with c1:
        annual_income = st.number_input("Annual Income", min_value=0.0, value=50000.0, step=1000.0)
        debt_to_income_ratio = st.number_input(
            "Debt-to-Income Ratio", min_value=0.0, max_value=5.0, value=0.15, step=0.01
        )
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700, step=1)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=15000.0, step=500.0)

    with c2:
        interest_rate = st.number_input(
            "Interest Rate (%)", min_value=0.0, max_value=60.0, value=12.5, step=0.1
        )
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
        education_level = st.selectbox(
            "Education Level", ["High School", "Bachelor's", "Master's", "PhD", "Other"]
        )

    with c3:
        employment_status = st.selectbox(
            "Employment Status", ["Employed", "Self-employed", "Unemployed", "Retired", "Student"]
        )
        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["Debt consolidation", "Home", "Car", "Education", "Business", "Medical", "Vacation", "Other"],
        )
        grade_subgrade = st.selectbox(
            "Grade Subgrade",
            [f"{g}{s}" for g in ["A", "B", "C", "D", "E", "F"] for s in ["1", "2", "3", "4", "5"]],
            index=12,
        )
        threshold = st.slider(
            "Threshold P(Paid Back = 1)", min_value=0.30, max_value=0.80, value=0.50, step=0.05
        )

    if st.button("Hitung Prediksi", type="primary"):
        input_df = pd.DataFrame(
            [
                {
                    "annual_income": annual_income,
                    "debt_to_income_ratio": debt_to_income_ratio,
                    "credit_score": credit_score,
                    "loan_amount": loan_amount,
                    "interest_rate": interest_rate,
                    "gender": gender,
                    "marital_status": marital_status,
                    "education_level": education_level,
                    "employment_status": employment_status,
                    "loan_purpose": loan_purpose,
                    "grade_subgrade": grade_subgrade,
                }
            ]
        )[EXPECTED_COLS]

        try:
            prob_paid_back = float(model.predict_proba(input_df)[0, 1])
        except Exception as exc:
            st.error(f"Gagal menjalankan prediksi: {exc}")
            st.stop()

        prob_default = 1.0 - prob_paid_back
        pred_label = 1 if prob_paid_back >= threshold else 0

        m1, m2, m3 = st.columns(3)
        m1.metric("P(Paid Back = 1)", f"{prob_paid_back:.2%}")
        m2.metric("P(Default = 0)", f"{prob_default:.2%}")
        m3.metric("Keputusan Model", "PAID BACK (1)" if pred_label == 1 else "DEFAULT RISK (0)")
        st.progress(min(max(prob_paid_back, 0.0), 1.0))

        if pred_label == 1:
            st.success(f"Profil berada di atas threshold ({threshold:.2f}) — indikasi pelunasan lebih kuat.")
        else:
            st.warning(
                f"Profil berada di bawah threshold ({threshold:.2f}) — perlu review kredit / pengetatan underwriting."
            )

        st.caption("Ringkasan Profil Debitur")
        st.dataframe(input_df, width="stretch", hide_index=True)

with tab_bench:
    st.subheader("Perbandingan 6 Model (Stratified 80/20)")
    if os.path.exists(BENCHMARK_CSV):
        try:
            bench_df = pd.read_csv(BENCHMARK_CSV)
            st.dataframe(bench_df, width="stretch")
        except Exception as exc:
            st.error(f"Gagal membaca {BENCHMARK_CSV}: {exc}")
    else:
        st.info("Letakkan benchmark_6models_results_v2.csv di folder yang sama dengan app.py.")

    cm_path = CM_PATH_PRIMARY if os.path.exists(CM_PATH_PRIMARY) else CM_PATH_FALLBACK
    if os.path.exists(cm_path):
        st.subheader("Confusion Matrix — HistGB (Threshold 0.50)")
        st.image(cm_path, width="stretch")
    else:
        st.info("Letakkan file gambar Confusion Matrix di folder yang sama dengan app.py.")
