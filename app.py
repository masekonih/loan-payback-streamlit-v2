import os
import joblib
import pandas as pd
import streamlit as st

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Loan Payback Prediction v2 — Kelompok 5 (DSRINA)",
    page_icon="🏦",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "loan_payback_best_6models_v2.joblib")
BENCHMARK_CSV = os.path.join(BASE_DIR, "benchmark_6models_results_v2.csv")
CM_PATH = os.path.join(BASE_DIR, "confusion_matrix_histgb_th_05.png")

# Memuat model pipeline v2 (HistGB) yang sudah dilatih
@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(f"File model tidak ditemukan: {MODEL_PATH}")
    st.stop()

model = load_model(MODEL_PATH)

# =========================
# Sidebar
# =========================
st.sidebar.title("🏦 Credit Risk Analytics")
st.sidebar.info(
    """
Aplikasi ini memprediksi peluang pelunasan pinjaman calon debitur berdasarkan profil finansial, demografi, dan karakteristik kredit.
"""
)
st.sidebar.success(
    """
**Pipeline Model (v2):**
- Benchmark: `6 Model Stratified (80/20)`
- Best Classifier: `Gradient Boosting (HistGB)`
- ROC-AUC: `0.9183`
"""
)
st.sidebar.caption("Final Project Data Science Batch 66\nKelompok 5 (DSRINA) • Runtime Ref: Python 3.13.18")

# =========================
# Header
# =========================
st.title("🏦 Sistem Prediksi Pelunasan Pinjaman v2")
st.markdown(
    """
**Final Project Data Science Batch 66 — Kelompok 5 (DSRINA)**

Lengkapi profil finansial dan pengajuan kredit calon debitur di bawah ini, lalu klik **Prediksi Status Pelunasan**.
"""
)

tab_pred, tab_bench = st.tabs(["📊 Prediksi Risiko Kredit", "📈 Benchmark 6 Model & Evaluasi"])

# =========================
# Tab 1: Prediksi Risiko Kredit
# =========================
with tab_pred:
    with st.expander("📝 Informasi Profil & Pengajuan Pinjaman Debitur", expanded=True):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 💰 Data Finansial & Pinjaman")

            annual_income = st.number_input(
                "Pendapatan Tahunan (Annual Income - $)",
                min_value=0.0,
                max_value=1000000.0,
                value=50000.0,
                step=1000.0,
            )

            debt_to_income_ratio = st.slider(
                "Rasio Utang terhadap Pendapatan (DTI)",
                min_value=0.0,
                max_value=1.5,
                value=0.15,
                step=0.01,
            )

            credit_score = st.slider(
                "Skor Kredit (Credit Score)",
                min_value=300,
                max_value=900,
                value=700,
                step=5,
            )

            loan_amount = st.number_input(
                "Jumlah Pinjaman (Loan Amount - $)",
                min_value=0.0,
                max_value=200000.0,
                value=15000.0,
                step=500.0,
            )

            interest_rate = st.slider(
                "Suku Bunga (Interest Rate - %)",
                min_value=0.0,
                max_value=40.0,
                value=12.5,
                step=0.1,
            )

        with col2:
            st.markdown("#### 👤 Data Demografi & Karakteristik Kredit")

            gender = st.radio(
                "Jenis Kelamin (Gender)",
                options=["Female", "Male", "Other"],
                horizontal=True,
            )

            marital_status = st.selectbox(
                "Status Pernikahan (Marital Status)",
                ["Single", "Married", "Divorced", "Widowed"],
            )

            education_level = st.selectbox(
                "Tingkat Pendidikan (Education Level)",
                ["High School", "Bachelor's", "Master's", "PhD", "Other"],
                index=0,
            )

            employment_status = st.selectbox(
                "Status Pekerjaan (Employment Status)",
                ["Employed", "Self-employed", "Unemployed", "Retired", "Student"],
            )

            loan_purpose = st.selectbox(
                "Tujuan Pinjaman (Loan Purpose)",
                [
                    "Debt consolidation",
                    "Home",
                    "Car",
                    "Education",
                    "Business",
                    "Medical",
                    "Vacation",
                    "Other",
                ],
            )

            grade_subgrade = st.selectbox(
                "Peringkat Kredit (Grade - Subgrade)",
                [f"{g}{s}" for g in ["A", "B", "C", "D", "E", "F"] for s in ["1", "2", "3", "4", "5"]],
                index=12,  # C3
            )

            threshold = st.slider(
                "Threshold Keputusan P(Paid Back = 1)",
                min_value=0.30,
                max_value=0.80,
                value=0.50,
                step=0.05,
            )

    if st.button("🚀 Prediksi Status Pelunasan", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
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
        }])

        with st.spinner("Menganalisis kelayakan kredit debitur dengan HistGB..."):
            proba = model.predict_proba(input_data)[0]
            prob_paid_back = float(proba[1])
            prob_default = float(proba[0])
            prediction = 1 if prob_paid_back >= threshold else 0

        st.divider()
        st.subheader("📊 Hasil Analisis & Prediksi Model")

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            if prediction == 1:
                st.success(f"✅ **PINJAMAN DIPREDIKSI LUNAS (Threshold ≥ {threshold:.2f})**")
            else:
                st.warning(f"⚠️ **PERLU REVIEW / RISIKO GAGAL BAYAR (Threshold < {threshold:.2f})**")

            m1, m2 = st.columns(2)
            m1.metric(
                label="Peluang Lunas (Paid Back = 1)",
                value=f"{prob_paid_back:.2%}",
            )
            m2.metric(
                label="Risiko Gagal Bayar (Default = 0)",
                value=f"{prob_default:.2%}",
            )

            st.markdown("**Indikator Tingkat Keyakinan Pelunasan:**")
            st.progress(min(max(prob_paid_back, 0.0), 1.0))

        with res_col2:
            st.markdown("### 📋 Ringkasan Profil Debitur")

            summary_df = pd.DataFrame({
                "Parameter": [
                    "Annual Income",
                    "Debt-to-Income (DTI)",
                    "Credit Score",
                    "Loan Amount",
                    "Interest Rate",
                    "Gender",
                    "Marital Status",
                    "Education Level",
                    "Employment Status",
                    "Loan Purpose",
                    "Grade - Subgrade",
                    "Threshold Aktif",
                ],
                "Nilai Input": [
                    f"${annual_income:,.2f}",
                    f"{debt_to_income_ratio:.2f}",
                    str(credit_score),
                    f"${loan_amount:,.2f}",
                    f"{interest_rate:.1f}%",
                    gender,
                    marital_status,
                    education_level,
                    employment_status,
                    loan_purpose,
                    grade_subgrade,
                    f"{threshold:.2f}",
                ],
            })

            st.dataframe(
                summary_df,
                hide_index=True,
                use_container_width=True,
            )

# =========================
# Tab 2: Benchmark 6 Model & Evaluasi
# =========================
with tab_bench:
    st.subheader("Perbandingan 6 Model (Stratified 80/20)")
    if os.path.exists(BENCHMARK_CSV):
        st.dataframe(pd.read_csv(BENCHMARK_CSV), use_container_width=True)
    else:
        st.info("Letakkan benchmark_6models_results_v2.csv di folder yang sama dengan app.py.")

    if os.path.exists(CM_PATH):
        st.subheader("Confusion Matrix — HistGB (Threshold 0.50)")
        st.image(CM_PATH, use_container_width=True)

st.markdown("---")
st.caption("Developed with Streamlit | HistGB v2 (ROC-AUC 0.9183) | Kelompok 5 (DSRINA) — Digital Skola Batch 66")
