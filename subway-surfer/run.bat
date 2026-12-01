@echo off
chcp 65001 >nul
title Subway Surfer - Pose Control
cd /d "%~dp0"

:: UTF-8 so the game's Unicode log lines never crash on a cp1252 console
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo ============================================
echo   Subway Surfer - Pose Control
echo ============================================
echo.

:: ./setup.bat in the repo root creates one shared venv at ..\.venv
if exist "..\.venv\Scripts\python.exe" (
    echo Using shared virtual environment...
    "..\.venv\Scripts\python.exe" subway_surfer.py
) else if exist ".venv\Scripts\python.exe" (
    echo Using local virtual environment...
    ".venv\Scripts\python.exe" subway_surfer.py
) else if exist "venv\Scripts\python.exe" (
    echo Using local virtual environment...
    "venv\Scripts\python.exe" subway_surfer.py
) else (
    echo Using system Python...
    python subway_surfer.py
)

echo.
pause
