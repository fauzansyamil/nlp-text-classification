@echo off
REM =============================================================================
REM Run Script - NLP Text Classification Streamlit App
REM Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
REM =============================================================================

setlocal EnableDelayedExpansion
title NLP Text Classification App

echo.
echo ===============================================================================
echo               NLP TEXT CLASSIFICATION - STREAMLIT APP
echo               Project UAS - Pemrosesan Bahasa Alami
echo ===============================================================================
echo.

REM -----------------------------------------------------------------------------
REM Cek apakah virtual environment sudah ada
REM -----------------------------------------------------------------------------
if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment tidak ditemukan!
    echo.
    echo    Jalankan setup.bat terlebih dahulu untuk membuat environment.
    echo.
    pause
    exit /b 1
)

REM -----------------------------------------------------------------------------
REM Cek apakah Streamlit app file ada
REM -----------------------------------------------------------------------------
if not exist "app\streamlit_app.py" (
    echo [ERROR] File app\streamlit_app.py tidak ditemukan!
    echo.
    echo    Pastikan file aplikasi Streamlit sudah dibuat.
    echo.
    pause
    exit /b 1
)

REM -----------------------------------------------------------------------------
REM Aktivasi Virtual Environment
REM -----------------------------------------------------------------------------
echo [INFO] Mengaktifkan virtual environment...
call venv\Scripts\activate.bat

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Gagal mengaktifkan virtual environment!
    pause
    exit /b 1
)

echo [OK] Virtual environment aktif
echo.

REM -----------------------------------------------------------------------------
REM Run Streamlit App
REM -----------------------------------------------------------------------------
echo [INFO] Menjalankan Streamlit app...
echo.
echo    Browser akan terbuka otomatis di http://localhost:8501
echo    Tekan Ctrl+C untuk menghentikan server
echo.
echo ===============================================================================
echo.

streamlit run app/streamlit_app.py --server.headless=false

REM -----------------------------------------------------------------------------
REM Jika Streamlit berhenti
REM -----------------------------------------------------------------------------
echo.
echo ===============================================================================
echo.
echo [INFO] Streamlit app dihentikan.
echo.

pause
