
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
1. `git clone [https://github.com/masekonih/loan-payback-streamlit-v2.git](https://github.com/masekonih/loan-payback-streamlit-v2.git)`
2. `cd loan-payback-streamlit-v2`
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

Catatan kompatibilitas: Seluruh pustaka utama dikunci sesuai runtime pelatihan Google Colab (Python 3.13.18) agar artefak `loan_payback_best_6models_v2.joblib` dapat dimuat tanpa konflik versi maupun error deserialisasi.

## 2. Data Dictionary

| Kolom / Input | Tipe di UI | Satuan / Rentang | Makna Bisnis |
| :--- | :--- | :--- | :--- |
| `annual_income` | Number input | USD (1.000.000) | Pendapatan tahunan debitur |
| `debt_to_income_ratio` | Slider | Rasio (0.00–1.50) | Rasio beban utang terhadap pendapatan |
| `credit_score` | Slider | Poin (300–900) | Skor kredit historis debitur |
| `loan_amount` | Number input | USD (200.000) | Nominal pinjaman yang diajukan |
| `interest_rate` | Slider | Persen (0.0–40.0%) | Tingkat suku bunga pinjaman |
| `gender` | Radio | Female, Male, Other | Jenis kelamin debitur |
| `marital_status` | Selectbox | Single, Married, Divorced, Widowed | Status pernikahan |
| `education_level` | Selectbox | High School, Bachelor's, Master's, PhD, Other | Tingkat pendidikan terakhir |
| `employment_status` | Selectbox | Employed, Self-employed, Unemployed, Retired, Student | Status pekerjaan |
| `loan_purpose` | Selectbox | Debt consolidation, Home, Car, Education, Business, Medical, Vacation, Other | Tujuan penggunaan dana |
| `grade_subgrade` | Selectbox | A1–F5 | Peringkat risiko/kualitas kredit |
| `threshold` | Slider | Probabilitas (0.30–0.80, default 0.50) | Batas ambang keputusan kelas Paid Back (1) |

Output Model: Kelas prediksi (1 = diprediksi lunas / Paid Back, 0 = berisiko gagal bayar / Default) beserta probabilitas P(Paid Back = 1) dan P(Default = 0).

## 3. Asumsi dan Keterbatasan

- **Mata uang & skala:** Nilai pendapatan dan pinjaman pada antarmuka mengikuti skala USD sesuai skema fitur pelatihan; konversi ke IDR atau mata uang lain memerlukan kalibrasi ulang.
- **Bukan keputusan kredit final:** Hasil prediksi berfungsi sebagai alat bantu screening analitik, bukan pengganti komite kredit, verifikasi agunan, pengecekan BI/SLIK, maupun tinjauan covenant.
- **Sensitivitas model & drift:** Performa HistGB tetap dapat dipengaruhi oleh batas ambang (threshold) serta pergeseran kondisi ekonomi dibanding data latih.
- **Konsistensi label input:** Penulisan kategori/label dan key fitur di `app.py` wajib selaras dengan encoder saat pelatihan agar tidak terjadi mismatch saat inference.

## 4. Hasil Evaluasi Model dan Cara Membacanya

### Ringkasan Performa Terbaik (HistGB)
- Best Classifier: Gradient Boosting (HistGB)
- ROC-AUC: `0.9180`
- Threshold Optimal: `0.50` (alternatif simulasi v2: `0.35` untuk F1 Class 0 tertinggi `0.7301` dan `0.30` untuk expected cost terendah `39.251,0` pada rasio 5:1)
  - Recall (Class 0 / Default): `0.5927`
  - Precision (Class 0 / Default): `0.8921`
  - F1-Score (Class 0 / Default): `0.7122`
  - Accuracy: `0.9036`

### Confusion Matrix (Threshold P(1) >= 0.50)

| True Label \ Predicted Label | Predicted Default (0) | Predicted Paid Back (1) |
| :--- | :---: | :---: |
| True Default (0) | 14,166 | 9,734 |
| True Paid Back (1) | 1,713 | 93,186 |

### Cara Membaca Probabilitas & Metrik
- **Probabilitas & threshold:** Evaluasi P(Paid Back = 1) dan P(Default = 0) berdampingan dengan label 0/1, terutama untuk kasus borderline yang layak ditinjau analis. Menurunkan threshold P(Paid Back = 1) dari 0.50 ke 0.30 justru memperlonggar penerimaan (menurunkan Recall kelas default dan menaikkan missed defaults).
- **Trade-off risiko:** Nilai pada Confusion Matrix membantu memahami keseimbangan antara meloloskan debitur berisiko (false negative / missed defaults: 9,734) dan menolak debitur layak (false positive: 1,713). Perbandingan lengkap 6 model (termasuk catatan *subset* KNN `30k/10k` / `fair_comparison=False`) dapat dilihat langsung pada tab Benchmark 6 Model & Evaluasi di aplikasi atau file `benchmark_6models_results_v2.csv`.

## 5. Langkah Berikutnya Setelah Hand Over

1. **Kalibrasi risk-averse berbasis kerugian:** Menguji kenaikan threshold P(Paid Back = 1) (mis. 0.60–0.75) atau cost-sensitive tuning langsung pada probabilitas P(Default = 0) sesuai selera risiko institusi.
2. **Monitoring & validasi data:** Menambahkan input validation lanjutan dan pemantauan data drift pada fitur kunci (`credit_score`, `debt_to_income_ratio`, dan `grade_subgrade`).
3. **Tata kelola rilis:** Menautkan notebook eksperimen (`Final_Project_DS66_Kel5_Clean_v2.ipynb`), mencatat versi artefak `loan_payback_best_6models_v2.joblib`, dan mendokumentasikan setiap perubahan fitur pada rilis berikutnya.

## Tim Pengembang
Kelompok 5 (DSRINA) - Digital Skola Data Science Bootcamp Batch 66
