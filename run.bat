@echo off
setlocal EnableExtensions
title ProcureGuard AI Launcher

rem Always run relative to this file, including when it is double-clicked.
cd /d "%~dp0"

echo ============================================================
echo                 ProcureGuard AI
echo ============================================================
echo.

rem TensorFlow in this project is supported with Python 3.12.  Keep the
rem environment in a short path to avoid Windows long-path installation errors.
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 was not found. Installing it with Windows Package Manager...
    where winget >nul 2>&1
    if errorlevel 1 (
        echo.
        echo ERROR: Python 3.12 is required, and winget is not available.
        echo Install Python 3.12 from https://www.python.org/downloads/
        echo Then double-click run.bat again.
        goto :failed
    )

    winget install --exact --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    if errorlevel 1 goto :failed

    py -3.12 -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo Python was installed, but Windows has not refreshed the launcher yet.
        echo Close this window and double-click run.bat again.
        goto :failed
    )
)

set "VENV_DIR=%USERPROFILE%\.procureguard\venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating the ProcureGuard Python environment...
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failed
)

echo Checking project dependencies...
"%VENV_PY%" -c "import streamlit, pandas, plotly, mysql.connector, sklearn, tensorflow, groq, dotenv, reportlab" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies. The first run can take several minutes...
    "%VENV_PY%" -m pip install --upgrade pip
    if errorlevel 1 goto :failed
    "%VENV_PY%" -m pip install -r requirements.txt -r phase11_requirements.txt
    if errorlevel 1 goto :failed
)

echo.
echo Starting ProcureGuard AI...
echo Your browser should open at http://127.0.0.1:8501
echo Keep this window open while using the application.
echo Press Ctrl+C here to stop it.
echo.

"%VENV_PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
if errorlevel 1 goto :failed
goto :eof

:failed
echo.
echo ProcureGuard AI could not be started. Review the error above.
pause
exit /b 1
