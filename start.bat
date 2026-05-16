@echo off
title AgriSense AI — Starting Server
color 0A

echo.
echo  ============================================
echo    AgriSense AI — Starting Backend Server
echo  ============================================
echo.

cd /d "%~dp0backend"

echo  [1/3] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python not found. Install from python.org
    pause & exit /b
)

echo  [2/3] Installing dependencies (first run only)...
pip install fastapi uvicorn tensorflow pillow python-multipart --quiet

echo  [3/3] Starting server on http://127.0.0.1:8000
echo.
echo  Open your browser at: http://127.0.0.1:8000/login
echo  Press Ctrl+C to stop the server.
echo.

start "" http://127.0.0.1:8000/login
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload

pause
