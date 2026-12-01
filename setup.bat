@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
title open-vision-games - setup
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo ============================================================
echo   Open Vision Games - one-time setup
echo ============================================================
echo.

:: ---------------------------------------------------------------- Python
set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
    python --version >nul 2>&1
    if not errorlevel 1 set "PY=python"
)
if not defined PY goto :nopython

for /f "tokens=2" %%v in ('%PY% --version 2^>^&1') do set "PYVER=%%v"
echo   Python found: %PYVER%  (%PY%)

for /f "tokens=1,2 delims=." %%a in ("%PYVER%") do (
    set "MAJ=%%a"
    set "MIN=%%b"
)
if %MAJ% LSS 3 goto :oldpython
if %MAJ% EQU 3 if %MIN% LSS 9 goto :oldpython
echo.

:: ------------------------------------------------------------ virtualenv
:: One shared venv at the repo root; both games' run.bat look for it.
if exist ".venv\Scripts\python.exe" (
    echo   Reusing existing virtual environment: .venv
) else (
    echo   Creating virtual environment: .venv
    %PY% -m venv .venv
    if errorlevel 1 goto :venvfail
)
set "VPY=.venv\Scripts\python.exe"
echo.

:: ----------------------------------------------------------- dependencies
echo   Upgrading pip ...
"%VPY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 goto :pipfail
echo.

echo   Installing dependencies (this can take 1-3 minutes) ...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto :pipfail
echo.

:: ------------------------------------------------------------- verifying
echo   Verifying the environment ...
echo.
"%VPY%" verify_env.py

echo.
echo ============================================================
echo   Setup finished.
echo.
echo   Start a game with:
echo     fruit-ninja\run.bat
echo     subway-surfer\run.bat
echo ============================================================
echo.
pause
exit /b 0

:: ------------------------------------------------------------------ errors
:nopython
echo.
echo   [X] Python was not found.
echo.
echo   1. Download Python 3.11 or 3.12 from https://python.org/downloads/
echo   2. During install, tick "Add python.exe to PATH"
echo   3. Run this setup again.
echo.
pause
exit /b 1

:oldpython
echo.
echo   [X] Python %PYVER% is too old - 3.9 or newer is required.
echo       Install 3.12 from https://python.org/downloads/
echo.
pause
exit /b 1

:venvfail
echo.
echo   [X] Could not create the virtual environment.
echo       Try: %PY% -m venv .venv
echo.
pause
exit /b 1

:pipfail
echo.
echo   [X] Dependency install failed - see the red output above.
echo       Common fixes:
echo         - no internet / corporate proxy
echo         - run this script as Administrator
echo         - python -m pip install --upgrade pip
echo.
pause
exit /b 1
