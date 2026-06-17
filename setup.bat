@echo off
REM =============================================================================
REM Setup Script - NLP Text Classification Project
REM Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
REM Environment: Windows 11 dengan Python venv
REM =============================================================================

setlocal EnableDelayedExpansion
title NLP Project Setup

echo.
echo ===============================================================================
echo                    NLP TEXT CLASSIFICATION - SETUP
echo                    Project UAS - Pemrosesan Bahasa Alami
echo ===============================================================================
echo.

REM -----------------------------------------------------------------------------
REM STEP 1: Cek Python Installation
REM -----------------------------------------------------------------------------
echo [1/8] Memeriksa instalasi Python...
echo.

python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python tidak ditemukan!
    echo.
    echo    Pastikan Python sudah terinstall dan ditambahkan ke PATH.
    echo    Download Python di: https://www.python.org/downloads/
    echo.
    echo    Saat install, centang "Add Python to PATH"
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo [OK] Python ditemukan: versi %PYTHON_VERSION%
echo.

REM -----------------------------------------------------------------------------
REM STEP 2: Cek pip
REM -----------------------------------------------------------------------------
echo [2/8] Memeriksa pip...
echo.

python -m pip --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] pip tidak ditemukan!
    echo    Coba jalankan: python -m ensurepip --upgrade
    pause
    exit /b 1
)
echo [OK] pip tersedia
echo.

REM -----------------------------------------------------------------------------
REM STEP 3: Buat Virtual Environment
REM -----------------------------------------------------------------------------
echo [3/8] Membuat virtual environment...
echo.

if exist "venv\" (
    echo [INFO] Virtual environment sudah ada. Menghapus yang lama...
    rmdir /s /q venv
)

python -m venv venv
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Gagal membuat virtual environment!
    pause
    exit /b 1
)
echo [OK] Virtual environment berhasil dibuat di folder 'venv\'
echo.

REM -----------------------------------------------------------------------------
REM STEP 4: Aktivasi Virtual Environment
REM -----------------------------------------------------------------------------
echo [4/8] Mengaktifkan virtual environment...
echo.

call venv\Scripts\activate.bat
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Gagal mengaktifkan virtual environment!
    pause
    exit /b 1
)
echo [OK] Virtual environment aktif
echo.

REM -----------------------------------------------------------------------------
REM STEP 5: Upgrade pip
REM -----------------------------------------------------------------------------
echo [5/8] Meng-upgrade pip ke versi terbaru...
echo.

python -m pip install --upgrade pip
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Gagal upgrade pip, melanjutkan dengan versi saat ini...
)
echo [OK] pip sudah up-to-date
echo.

REM -----------------------------------------------------------------------------
REM STEP 6: Install Dependencies
REM -----------------------------------------------------------------------------
echo [6/8] Menginstall dependencies dari requirements.txt...
echo.
echo    Ini mungkin memakan waktu beberapa menit...
echo.

pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Gagal menginstall dependencies!
    echo    Coba jalankan manual: pip install -r requirements.txt
    pause
    exit /b 1
)
echo.
echo [OK] Semua dependencies berhasil diinstall
echo.

REM -----------------------------------------------------------------------------
REM STEP 7: Download Dataset dari Kaggle
REM -----------------------------------------------------------------------------
echo [7/8] Mendownload dataset dari Kaggle...
echo.

REM Cek apakah Kaggle API key sudah ada
if not exist "%USERPROFILE%\.kaggle\kaggle.json" (
    echo [WARNING] Kaggle API key tidak ditemukan!
    echo.
    echo    Untuk setup Kaggle API:
    echo    1. Buka https://www.kaggle.com/account
    echo    2. Scroll ke "API" section
    echo    3. Klik "Create New API Token"
    echo    4. Simpan file kaggle.json ke: %USERPROFILE%\.kaggle\
    echo.
    echo    Skipping dataset download...
    echo.
    goto :skip_kaggle
)

REM Buat folder data\raw jika belum ada
if not exist "data\raw" mkdir data\raw

REM Download dataset (coba primary, jika gagal coba alternative)
echo    Mencoba download dataset primary...
kaggle datasets download -d rizalazh/indonesian-twitter-sentiment-dataset -p data\raw --unzip
if %ERRORLEVEL% NEQ 0 (
    echo    Dataset primary tidak tersedia, mencoba alternative 1...
    kaggle datasets download -d ilhamfp31/indonesian-abusive-and-hate-speech-twitter -p data\raw --unzip
    if %ERRORLEVEL% NEQ 0 (
        echo    Alternative 1 tidak tersedia, mencoba alternative 2...
        kaggle datasets download -d datasnaek/indonesian-indonlu -p data\raw --unzip
        if %ERRORLEVEL% NEQ 0 (
            echo [WARNING] Tidak dapat mendownload dataset otomatis.
            echo    Silakan download manual dari Kaggle dan extract ke folder data\raw\
            goto :skip_kaggle
        )
    )
)
echo [OK] Dataset berhasil didownload ke data\raw\
echo.

:skip_kaggle

REM -----------------------------------------------------------------------------
REM STEP 8: Setup NLTK Data
REM -----------------------------------------------------------------------------
echo [8/8] Mendownload NLTK data (stopwords, punkt tokenizer)...
echo.

python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True); print('[OK] NLTK data downloaded successfully')"
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Gagal download NLTK data, akan didownload saat runtime
)
echo.

REM -----------------------------------------------------------------------------
REM STEP 9: Buat folder structure (jika belum ada)
REM -----------------------------------------------------------------------------
echo Memastikan struktur folder lengkap...
echo.

if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "models" mkdir models
if not exist "notebooks" mkdir notebooks
if not exist "src" mkdir src
if not exist "app" mkdir app
if not exist "visualizations\confusion_matrix" mkdir visualizations\confusion_matrix
if not exist "visualizations\comparison_charts" mkdir visualizations\comparison_charts
if not exist "docs" mkdir docs

echo [OK] Struktur folder sudah lengkap
echo.

REM -----------------------------------------------------------------------------
REM SETUP COMPLETE
REM -----------------------------------------------------------------------------
echo.
echo ===============================================================================
echo                          SETUP BERHASIL!
echo ===============================================================================
echo.
echo Struktur Project:
echo    - data\raw\          : Dataset mentah dari Kaggle
echo    - data\processed\    : Dataset setelah preprocessing
echo    - models\            : Trained models (.pkl)
echo    - notebooks\         : Jupyter notebooks
echo    - src\               : Source code modules
echo    - app\               : Streamlit application
echo    - visualizations\    : Grafik dan visualisasi
echo    - docs\              : Dokumentasi
echo.
echo Untuk menjalankan aplikasi:
echo    1. Jalankan: run.bat
echo    ATAU
echo    2. Aktivasi venv: venv\Scripts\activate
echo       Lalu jalankan: streamlit run app/streamlit_app.py
echo.
echo Catatan:
echo    - Virtual environment: venv\
echo    - Aktivasi manual: venv\Scripts\activate
echo    - Deaktivasi: deactivate
echo.

pause
