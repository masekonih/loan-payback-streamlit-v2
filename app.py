import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Payback Prediction (v2) — DS66 Kelompok 5",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stNumberInput"],
        div[data-testid="stSelectbox"],
        div[data-testid="stSlider"] {
            margin-bottom: 0.4rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
        }
        div[data-testid="stHorizontalBlock"] {
            margin-bottom: 0.5rem;
        }
        div[data-testid="stButton"] {
            scroll-margin-top: 5rem;
            margin-top: 0.35rem;
            margin-bottom: 0.75rem;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 0.9rem;
            padding-bottom: 0.75rem;
        }
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] hr {
            margin: 0.45rem 0;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] li {
            font-size: 0.86rem;
            line-height: 1.3;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "loan_payback_best_6models_v2.joblib"
BENCHMARK_CSV_PATH = "benchmark_6models_results_v2.csv"
CM_IMAGE_PATH = "confusion_matrix_best_model_v2.png"


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


with st.sidebar:
    st.markdown("### Credit Risk Analytics")
    st.caption("Simulasi risiko gagal bayar pinjaman konsumen (profil finansial, demografi & kredit).")
    st.divider()

    st.markdown("**Ringkasan Model (v2)**")
    st.markdown(
        """
        - **Model:** `HistGradientBoosting`
        - **ROC-AUC:** `0.9180` (475k/118k)
        - **Pipeline:** `Imputer` + `OneHotEncoder`
        - **Artefak:** `loan_payback_best_6models_v2.joblib`
        """
    )
    st.divider()

    st.markdown("**Kelompok 5 (DSRINA)**")
    st.caption(
        "DS66 • Bagus Rizal Fadhillah, Najmah Istikaanah, "
        "Syarifa Dyfianti, Riyen Perdana, Eko Sapdo Wigoro"
    )

st.title("Loan Payback Prediction (v2)")
st.caption(
    "Final Project DS66 — Kelompok 5 (DSRINA) | "
    "Model terbaik: HistGradientBoostingClassifier (ROC-AUC 0.9180, full split 475k/118k). "
    "Nilai pendapatan & pinjaman mengikuti satuan dataset (USD)."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan di direktori aplikasi. "
        "Pastikan file artefak v2 sudah diunggah ke repositori GitHub bersama `app.py`."
    )
    st.stop()

model = load_model(MODEL_PATH)

st.subheader("Input Profil Debitur")

GRADE_SUBGRADES = [
    f"{g}{n}" for g in ["A", "B", "C", "D", "E", "F"] for n in range(1, 6)
]

col1, col2, col3 = st.columns(3)

with col1:
    annual_income = st.number_input(
        "Annual Income (USD)",
        min_value=1000.0,
        max_value=500000.0,
        value=50000.0,
        step=1000.0,
        format="%.2f",
        help="Total pendapatan tahunan peminjam dalam satuan USD sesuai dataset train.csv.",
    )
    debt_to_income_ratio = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.150,
        step=0.010,
        format="%.3f",
    )
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=700,
        step=5,
    )
    loan_amount = st.number_input(
        "Loan Amount (USD)",
        min_value=500.0,
        max_value=100000.0,
        value=15000.0,
        step=500.0,
        format="%.2f",
    )

with col2:
    interest_rate = st.number_input(
        "Interest Rate (%)",
        min_value=1.0,
        max_value=30.0,
        value=12.50,
        step=0.10,
        format="%.2f",
    )
    gender = st.selectbox(
        "Gender",
        options=["Female", "Male", "Other"],
        index=0,
    )
    marital_status = st.selectbox(
        "Marital Status",
        options=["Single", "Married", "Divorced", "Widowed"],
        index=0,
    )
    education_level = st.selectbox(
        "Education Level",
        options=["High School", "Bachelor's", "Master's", "PhD", "Other"],
        index=0,
    )

with col3:
    employment_status = st.selectbox(
        "Employment Status",
        options=["Employed", "Self-employed", "Unemployed", "Retired", "Student"],
        index=0,
    )
    loan_purpose = st.selectbox(
        "Loan Purpose",
        options=[
            "Debt consolidation",
            "Car",
            "Home",
            "Education",
            "Business",
            "Medical",
            "Vacation",
            "Other",
        ],
        index=0,
    )
    grade_subgrade = st.selectbox(
        "Grade Subgrade",
        options=GRADE_SUBGRADES,
        index=GRADE_SUBGRADES.index("C3"),
    )
    threshold_paid_back = st.slider(
        "Threshold P(Paid Back = 1)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        format="%.2f",
    )
    default_equiv = round(1.0 - threshold_paid_back, 2)
    st.caption(
        f"Ekivalen batas risiko gagal bayar `P(Default = 0) >= {default_equiv:.2f}` "
        "(di notebook v2, menurunkan threshold kelas 0 menekan *expected cost*)."
    )

st.write("")
predict_clicked = st.button("Hitung Prediksi", type="primary")

if predict_clicked:
    input_df = pd.DataFrame(
        [
            {
                "annual_income": annual_income,
                "debt_to_income_ratio": debt_to_income_ratio,
                "credit_score": int(credit_score),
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
    )

    proba = model.predict_proba(input_df)[0]
    p_default = float(proba[0])
    p_paid_back = float(proba[1])
    is_paid_back = p_paid_back >= threshold_paid_back
    keputusan = "Layak (Paid Back)" if is_paid_back else "Risiko Default"

    st.divider()
    st.subheader("Hasil Evaluasi Risiko")

    m1, m2, m3 = st.columns(3)
    m1.metric("P(Paid Back = 1)", f"{p_paid_back * 100:.2f}%")
    m2.metric("P(Default = 0)", f"{p_default * 100:.2f}%")
    m3.metric("Keputusan (Threshold Aktif)", keputusan)

    if is_paid_back:
        st.success(f"Profil memenuhi threshold `P(Paid Back = 1) >= {threshold_paid_back:.2f}`.")
    else:
        st.warning(
            f"Profil terdeteksi berisiko gagal bayar pada threshold `P(Paid Back = 1) >= {threshold_paid_back:.2f}`."
        )

    st.info(
        f"Catatan: Hasil ini merupakan simulasi analitis berbasis model v2 (`{MODEL_PATH}`), "
        "bukan keputusan kredit final."
    )

with st.expander("Referensi Benchmark & Confusion Matrix (v2)"):
    if os.path.exists(BENCHMARK_CSV_PATH):
        st.markdown("**Hasil Benchmark 6 Model (v2)**")
        df_bench = pd.read_csv(BENCHMARK_CSV_PATH)
        st.dataframe(df_bench, use_container_width=True, hide_index=True)
    else:
        st.warning(f"File `{BENCHMARK_CSV_PATH}` belum ditemukan di repositori.")

    if os.path.exists(CM_IMAGE_PATH):
        st.markdown("**Confusion Matrix Model Terbaik (v2)**")
        st.image(CM_IMAGE_PATH, caption="Confusion Matrix — Gradient Boosting (HistGB)", width=520)
    else:
        st.warning(f"File `{CM_IMAGE_PATH}` belum ditemukan di repositori.")
