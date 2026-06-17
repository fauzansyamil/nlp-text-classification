# 📊 NLP Text Classification - Klasifikasi Sentimen Twitter Indonesia

> **Project UAS - Mata Kuliah Pemrosesan Bahasa Alami (IF134)**

Aplikasi web untuk klasifikasi teks bahasa Indonesia menggunakan teknik Natural Language Processing (NLP) dan Machine Learning. Project ini mengimplementasikan pipeline NLP lengkap mulai dari preprocessing data hingga evaluasi model klasifikasi.

---

## 📋 Daftar Isi

- [Deskripsi Project](#-deskripsi-project)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Requirements](#-requirements)
- [Instalasi & Setup](#-instalasi--setup)
- [Cara Menjalankan](#-cara-menjalankan)
- [Struktur Project](#-struktur-project)
- [Pipeline NLP](#-pipeline-nlp)
- [Dataset](#-dataset)
- [Model yang Digunakan](#-model-yang-digunakan)
- [Screenshot](#-screenshot)
- [Troubleshooting](#-troubleshooting)
- [Referensi](#-referensi)

---

## 📝 Deskripsi Project

Project ini merupakan tugas UAS mata kuliah **Pemrosesan Bahasa Alami (IF134)** yang bertujuan untuk membangun sistem klasifikasi teks bahasa Indonesia. Sistem ini dapat mengklasifikasikan sentimen dari teks Twitter Indonesia menjadi kategori positif, negatif, atau netral.

### Tujuan Pembelajaran:
1. Memahami tahapan preprocessing teks bahasa Indonesia
2. Mengimplementasikan ekstraksi fitur dengan Bag of Words dan TF-IDF
3. Membandingkan performa berbagai algoritma klasifikasi
4. Mengevaluasi model dengan metrik yang tepat
5. Membangun aplikasi web interaktif dengan Streamlit

---

## ✨ Fitur Aplikasi

| No | Fitur | Deskripsi |
|----|-------|-----------|
| 1 | **Upload Dataset** | Upload file CSV untuk analisis |
| 2 | **Preprocessing** | Case folding, cleaning, tokenisasi, stopword removal, stemming |
| 3 | **Feature Extraction** | Bag of Words (BoW) dan TF-IDF |
| 4 | **Model Training** | Naive Bayes, Decision Tree, SVM |
| 5 | **Evaluasi Model** | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |
| 6 | **Visualisasi** | Grafik perbandingan model dan heatmap |
| 7 | **Prediksi Real-time** | Prediksi sentimen untuk teks baru |

---

## 💻 Requirements

### System Requirements
- **OS**: Windows 10/11 (64-bit)
- **Python**: 3.9 atau lebih baru
- **RAM**: Minimal 4GB (8GB recommended)
- **Storage**: 500MB free space

### Software Requirements
- Python 3.9+
- pip (Python package manager)
- Visual Studio Code (recommended)
- Git (optional, untuk version control)

### Kaggle API Setup
Untuk download dataset otomatis, Anda perlu setup Kaggle API:
1. Buat akun di [Kaggle](https://www.kaggle.com)
2. Buka [Account Settings](https://www.kaggle.com/account)
3. Scroll ke bagian "API" dan klik "Create New API Token"
4. File `kaggle.json` akan terdownload
5. Pindahkan file ke: `C:\Users\<username>\.kaggle\kaggle.json`

---

## 🔧 Instalasi & Setup

### Langkah 1: Clone/Download Project
```bash
# Jika menggunakan Git
git clone <repository-url>
cd nlp-text-classification

# Atau download ZIP dan extract
```

### Langkah 2: Jalankan Setup Script
Buka **Command Prompt** atau **PowerShell** di folder project, lalu jalankan:

```batch
setup.bat
```

Script ini akan otomatis:
- ✅ Mengecek instalasi Python
- ✅ Membuat virtual environment
- ✅ Menginstall semua dependencies
- ✅ Download dataset dari Kaggle
- ✅ Setup NLTK data (stopwords, tokenizer)
- ✅ Membuat struktur folder

### Langkah 3: Verifikasi Instalasi
Setelah setup selesai, pastikan:
- Folder `venv\` sudah terbuat
- File dataset ada di `data\raw\`
- Tidak ada error saat instalasi

---

## 🚀 Cara Menjalankan

### Opsi 1: Menggunakan Script (Recommended)
```batch
run.bat
```

### Opsi 2: Manual
```batch
# Aktivasi virtual environment
venv\Scripts\activate

# Jalankan Streamlit app
streamlit run app/streamlit_app.py
```

### Opsi 3: PowerShell
```powershell
# Aktivasi virtual environment
.\venv\Scripts\Activate.ps1

# Jalankan Streamlit app
streamlit run app/streamlit_app.py
```

Aplikasi akan terbuka di browser pada alamat: **http://localhost:8501**

---

## 📁 Struktur Project

```
nlp-text-classification/
│
├── 📂 data/
│   ├── 📂 raw/                    # Dataset mentah dari Kaggle
│   ├── 📂 processed/              # Dataset setelah preprocessing
│   └── 📄 sample_test.csv         # Data untuk testing prediksi
│
├── 📂 models/
│   ├── 📄 naive_bayes.pkl         # Model Naive Bayes tersimpan
│   ├── 📄 decision_tree.pkl       # Model Decision Tree tersimpan
│   ├── 📄 svm.pkl                 # Model SVM tersimpan
│   └── 📄 vectorizers.pkl         # BoW & TF-IDF vectorizers
│
├── 📂 notebooks/
│   ├── 📓 01_data_exploration.ipynb
│   ├── 📓 02_preprocessing.ipynb
│   ├── 📓 03_feature_extraction.ipynb
│   ├── 📓 04_model_training.ipynb
│   └── 📓 05_evaluation.ipynb
│
├── 📂 src/
│   ├── 📄 __init__.py             # Package initialization
│   ├── 📄 data_loader.py          # Fungsi load dataset
│   ├── 📄 preprocessing.py        # Fungsi preprocessing
│   ├── 📄 feature_extraction.py   # BoW & TF-IDF
│   ├── 📄 model_training.py       # Training functions
│   └── 📄 evaluation.py           # Evaluation metrics
│
├── 📂 app/
│   ├── 📄 streamlit_app.py        # Main Streamlit application
│   └── 📄 utils.py                # Helper functions
│
├── 📂 visualizations/
│   ├── 📂 confusion_matrix/       # Heatmap confusion matrix
│   └── 📂 comparison_charts/      # Grafik perbandingan
│
├── 📂 docs/
│   └── 📄 dokumentasi.md          # Dokumentasi tambahan
│
├── 📄 requirements.txt            # Python dependencies
├── 📄 .gitignore                  # Git ignore rules
├── 📄 setup.bat                   # Setup script Windows
├── 📄 run.bat                     # Run script Windows
└── 📄 README.md                   # Dokumentasi (file ini)
```

---

## 🔄 Pipeline NLP

### 1. Data Loading
- Load dataset dari file CSV
- Validasi format dan kolom yang diperlukan
- Tampilkan statistik dataset

### 2. Preprocessing
Pipeline preprocessing teks bahasa Indonesia:

| Tahap | Deskripsi | Contoh |
|-------|-----------|--------|
| **Case Folding** | Ubah ke huruf kecil | "BAGUS Sekali" → "bagus sekali" |
| **Cleaning** | Hapus URL, mention, hashtag, angka, emoji | "@user bagus! 😊 #happy" → "bagus" |
| **Tokenisasi** | Pisahkan menjadi token | "saya suka makan" → ["saya", "suka", "makan"] |
| **Stopword Removal** | Hapus kata umum | ["saya", "suka", "makan"] → ["suka", "makan"] |
| **Stemming** | Ubah ke kata dasar (Sastrawi) | "berlarian" → "lari" |

### 3. Feature Extraction
- **Bag of Words (BoW)**: Representasi frekuensi kemunculan kata
- **TF-IDF**: Term Frequency - Inverse Document Frequency

### 4. Model Training
Training 3 algoritma klasifikasi:
- **Naive Bayes** - Probabilistic classifier
- **Decision Tree** - Rule-based classifier
- **Support Vector Machine (SVM)** - Hyperplane-based classifier

### 5. Evaluation
Metrik evaluasi yang digunakan:
- **Accuracy**: Persentase prediksi benar
- **Precision**: Ketepatan prediksi positif
- **Recall**: Kemampuan menemukan semua positif
- **F1-Score**: Harmonic mean precision & recall
- **Confusion Matrix**: Visualisasi prediksi vs aktual

---

## 📊 Dataset

### Sumber Data
Dataset yang digunakan adalah **Indonesian Twitter Sentiment** dari Kaggle.

| Informasi | Detail |
|-----------|--------|
| **Sumber** | Kaggle Public Dataset |
| **Bahasa** | Indonesia |
| **Domain** | Twitter/Social Media |
| **Label** | Positif, Negatif, Netral |

### Kolom Dataset
- `text` / `tweet`: Teks tweet dalam bahasa Indonesia
- `label` / `sentiment`: Label sentimen (positif/negatif/netral)

### Download Manual
Jika download otomatis gagal, download manual dari:
1. https://www.kaggle.com/datasets/rizalazh/indonesian-twitter-sentiment-dataset
2. https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter

Extract file ke folder `data/raw/`

---

## 🤖 Model yang Digunakan

### 1. Naive Bayes
- **Tipe**: MultinomialNB
- **Kelebihan**: Cepat, cocok untuk teks
- **Cocok untuk**: Dataset dengan fitur independen

### 2. Decision Tree
- **Tipe**: DecisionTreeClassifier
- **Kelebihan**: Mudah diinterpretasi
- **Cocok untuk**: Dataset dengan decision boundaries jelas

### 3. Support Vector Machine (SVM)
- **Tipe**: LinearSVC
- **Kelebihan**: Akurat untuk high-dimensional data
- **Cocok untuk**: Dataset teks dengan banyak fitur

---

## 📸 Screenshot

> *Screenshot akan ditambahkan setelah aplikasi selesai dibuat*

### Halaman Utama
```
[Screenshot halaman utama aplikasi]
```

### Hasil Preprocessing
```
[Screenshot tabel before/after preprocessing]
```

### Visualisasi Evaluasi
```
[Screenshot confusion matrix dan grafik perbandingan]
```

---

## ❓ Troubleshooting

### Error: Python tidak ditemukan
```
❌ ERROR: Python tidak ditemukan!
```
**Solusi**:
1. Install Python dari https://www.python.org/downloads/
2. Saat install, centang **"Add Python to PATH"**
3. Restart Command Prompt dan coba lagi

### Error: PowerShell Execution Policy
```
cannot be loaded because running scripts is disabled on this system
```
**Solusi**:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Error: Kaggle API tidak ditemukan
```
⚠️ WARNING: Kaggle API key tidak ditemukan!
```
**Solusi**:
1. Login ke Kaggle dan buat API token
2. Simpan `kaggle.json` ke `C:\Users\<username>\.kaggle\`

### Error: Module not found
```
ModuleNotFoundError: No module named 'xxx'
```
**Solusi**:
```batch
# Pastikan venv aktif
venv\Scripts\activate

# Install ulang dependencies
pip install -r requirements.txt
```

### Error: Port 8501 already in use
```
Address already in use
```
**Solusi**:
```batch
# Gunakan port lain
streamlit run app/streamlit_app.py --server.port 8502
```

### Error: NLTK data not found
```
Resource punkt not found
```
**Solusi**:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

---

## 📚 Referensi

### Library Documentation
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NLTK Documentation](https://www.nltk.org/)
- [Sastrawi GitHub](https://github.com/sastrawi/sastrawi)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

### Artikel & Tutorial
- [Text Classification with Python](https://realpython.com/python-keras-text-classification/)
- [Indonesian NLP Resources](https://github.com/irfnrdh/indonesian-nlp)

---

## 👨‍💻 Informasi Project

| Item | Detail |
|------|--------|
| **Mata Kuliah** | Pemrosesan Bahasa Alami (IF134) |
| **Jenis Tugas** | Ujian Akhir Semester (UAS) |
| **Framework** | Python + Streamlit |
| **Environment** | Windows 11 + venv |

---

## 📄 Lisensi

Project ini dibuat untuk keperluan akademik (UAS) dan bersifat open source untuk pembelajaran.

---

*Dibuat dengan ❤️ untuk UAS Pemrosesan Bahasa Alami*
