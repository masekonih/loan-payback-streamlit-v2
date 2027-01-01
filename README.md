
# 🏦 Loan Payback Prediction v2 — Kelompok 5 (DSRINA)

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Model](https://img.shields.io/badge/Best%20Model-HistGB%20(ROC--AUC%200.9180)-success)

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi peluang pelunasan pinjaman (*loan payback*) calon debitur menggunakan **Gradient Boosting (`HistGB`)** hasil *benchmark* 6 model terstratifikasi (`80/20`) yang dimuat dari `loan_payback_best_6models_v2.joblib`. Proyek ini merupakan *Final Project* **Digital Skola Data Science Bootcamp Batch 66**.

- **Live App:** https://masekonih-loan-payback-v2.streamlit.app
- **Repository:** https://github.com/masekonih/loan-payback-streamlit-v2

## Ringkasan Pemodelan

- **Konteks Proyek:** Final Project Kelompok 5 (DSRINA) - Data Science Bootcamp Batch 66 Digital Skola
- **Target:** Peluang pelunasan pinjaman (loan payback vs default)
- **Benchmark & Best Model:** Gradient Boosting (HistGB) terpilih dari 6 algoritma (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting / HistGB, SVM / LinearSVC, dan KNN) - ROC-AUC 0.9180 (`loan_payback_best_6models_v2.joblib`)
- **Pendekatan:** Prediksi biner (1 = Paid Back, 0 = Default Risk) disertai probabilitas P(Paid Back = 1) dan P(Default = 0) serta slider threshold dinamis untuk screening awal kredit

## Fitur Utama

- **Prediksi Risiko Kredit Interaktif:** Input terstruktur dalam 2 kolom (Data Finansial & Pinjaman serta Data Demografi & Karakteristik Kredit) di dalam expander yang rapi.
- **Kontrol Threshold Dinamis:** Slider Threshold Keputusan P(Paid Back = 1) (0.30–0.80, default 0.50) untuk simulasi kebijakan underwriting kredit.
- **Ringkasan Visual & Audit Input:** Menampilkan probabilitas P(Paid Back = 1), P(Default = 0), indikator progress bar keyakinan, serta tabel Ringkasan Profil Debitur.
- **Transparansi Evaluasi Model:** Tab khusus Benchmark 6 Model & Evaluasi yang memuat tabel perbandingan CSV dan visualisasi Confusion Matrix HistGB.

## Isi Repositori

## 1. Tujuan, Cara Menjalankan & Versi Library

### Tujuan
Membantu proses screening awal kelayakan kredit dengan memperkirakan apakah calon debitur berpeluang melunasi pinjaman (Paid Back) atau berisiko gagal bayar (Default), lengkap dengan probabilitas, kontrol threshold, ringkasan profil, serta transparansi hasil benchmark 6 model.

### Prasyarat Lingkungan
Referensi lingkungan training & deployment:
- Python: `3.13.18` (Streamlit Cloud: `3.13`)
- Dependencies (`requirements.txt`):
  - `streamlit`
  - `scikit-learn==1.6.1`
  - `numpy==2.4.6`
  - `pandas==2.2.3`
  - `joblib==1.6.0`
  - `matplotlib==3.10.0`

### Menjalankan Secara Lokal
```bash
git clone [https://github.com/masekonih/loan-payback-streamlit-v2.git](https://github.com/masekonih/loan-payback-streamlit-v2.git)
cd loan-payback-streamlit-v2
pip install -r requirements.txt
streamlit run app.py

```text
loan-payback-streamlit-v2/
├── app.py                               # Aplikasi utama Streamlit (UI terstruktur & Tab Evaluasi)
├── loan_payback_best_6models_v2.joblib  # Artefak pipeline model terbaik (HistGB)
├── benchmark_6models_results_v2.csv     # Hasil benchmark 6 model (Stratified 80/20)
├── confusion_matrix_histgb_th_05.png    # Visualisasi Confusion Matrix (threshold 0.50)
├── requirements.txt                     # Dependensi terkunci sesuai runtime Colab
└── README.md                            # Dokumentasi proyek
