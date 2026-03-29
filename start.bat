@echo off
REM ============================================================
REM AI Agent MVP - Windows Quick Start
REM ============================================================

echo.
echo ============================================================
echo      AI Agent MVP - Quick Start (Windows)
echo ============================================================
echo.

cd /d "%~dp0"

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.9+ from https://python.org
    pause
    exit /b 1
)

echo [OK] Python found

REM Check if venv exists
if not exist "venv" (
    echo.
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created
    
    echo.
    echo Installing dependencies...
    call venv\Scripts\pip.exe install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed
) else (
    echo [OK] Virtual environment exists
)

REM Check configuration
if not exist "config\settings.yaml" (
    echo [ERROR] config\settings.yaml not found
    echo Please create the configuration file
    pause
    exit /b 1
)
echo [OK] Configuration files found

REM Start the app
echo.
echo ============================================================
echo Starting AI Agent MVP...
echo ============================================================
echo.
echo Open your browser to: http://localhost:8501
echo Press Ctrl+C to stop the server
echo.

call venv\Scripts\python.exe -m streamlit run app.py --server.port=8501

pause
