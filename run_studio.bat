@echo off
setlocal EnableExtensions
title KTR COREBOOK Lecture Video Studio

cd /d "%~dp0"

echo ============================================================
echo   KTR COREBOOK - Local Unit PDF to 10 Lecture Videos Studio
echo ============================================================
echo.

REM 1. Verify Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not on PATH.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo and check "Add Python to PATH".
    pause
    exit /b 1
)

REM 2. Verify FFmpeg and FFprobe
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [ERROR] ffmpeg is NOT found on PATH.
    echo Install it on Windows using:
    echo   winget install --id Gyan.FFmpeg -e
    echo Or download from https://www.gyan.dev/ffmpeg/builds/ and add bin\ to PATH.
    echo Then restart this launcher.
    pause
    exit /b 1
)
where ffprobe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] ffprobe is NOT found on PATH.
    echo Ensure FFmpeg bin\ folder containing both ffmpeg.exe and ffprobe.exe is on PATH.
    pause
    exit /b 1
)

REM 3. Create .env from .env.example if missing
if not exist ".env" (
    if exist ".env.example" (
        copy /y ".env.example" ".env" >nul
        echo [INFO] Created .env from .env.example.
        echo        Open .env and paste your GEMINI_API_KEY before planning episodes.
        echo.
    )
)

REM 4. Install dependencies if missing
python -c "import streamlit, google.genai, edge_tts, pymupdf, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing Python requirements...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] pip install failed. Check your internet connection and retry.
        pause
        exit /b 1
    )
)

echo [OK] Environment verified. Launching Streamlit at http://localhost:8501 ...
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false

endlocal
