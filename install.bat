@echo off
REM ParetoGFlow Installation Script for Windows
REM This script automates the entire setup process from the README

echo ============================================================
echo ParetoGFlow Installation Script (Windows)
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.9 or higher.
    exit /b 1
)

echo [OK] Python is installed

REM Step 1: Create Virtual Environment
echo.
echo Step 1: Creating virtual environment...
echo ------------------------------------------------------------

if exist venv (
    echo [WARNING] Virtual environment already exists
    set /p RECREATE="Do you want to remove it and create a new one? (y/n): "
    if /i "%RECREATE%"=="y" (
        rmdir /s /q venv
        python -m venv venv
        echo [OK] Created new virtual environment
    )
) else (
    python -m venv venv
    echo [OK] Created virtual environment
)

REM Activate environment
call venv\Scripts\activate.bat
echo [OK] Activated virtual environment

REM Step 2: Upgrade pip
echo.
echo Step 2: Upgrading pip...
echo ------------------------------------------------------------
python -m pip install --upgrade pip
echo [OK] Upgraded pip

REM Step 3: Install PyTorch
echo.
echo Step 3: Installing PyTorch...
echo ------------------------------------------------------------

REM Check for CUDA
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARNING] CUDA not detected, installing CPU version
    pip install torch torchvision
) else (
    echo [OK] CUDA detected
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
)

echo [OK] Installed PyTorch

REM Step 4: Install Dependencies
echo.
echo Step 4: Installing dependencies...
echo ------------------------------------------------------------

pip install -r requirements.txt
echo [OK] Installed all dependencies

REM Step 5: Install Package
echo.
echo Step 5: Installing ParetoGFlow package...
echo ------------------------------------------------------------

pip install -e .
echo [OK] Installed ParetoGFlow

REM Step 6: Create Directories
echo.
echo Step 6: Creating directory structure...
echo ------------------------------------------------------------

if not exist data\real mkdir data\real
if not exist data\synthetic mkdir data\synthetic
if not exist checkpoints mkdir checkpoints
if not exist results mkdir results
if not exist benchmark_results mkdir benchmark_results

echo [OK] Created all directories

REM Step 7: Download Data
echo.
echo Step 7: Downloading sample data...
echo ------------------------------------------------------------

python scripts\download_data.py
echo [OK] Downloaded sample data

REM Step 8: Generate Synthetic Logs
echo.
echo Step 8: Generating synthetic logs...
echo ------------------------------------------------------------

python scripts\generate_synthetic_logs.py --n_traces 50
echo [OK] Generated synthetic logs

REM Step 9: Verify Setup
echo.
echo Step 9: Verifying installation...
echo ------------------------------------------------------------

python scripts\verify_setup.py

REM Final Summary
echo.
echo ============================================================
echo Installation Complete!
echo ============================================================
echo.
echo Next steps:
echo   1. Activate environment: venv\Scripts\activate.bat
echo   2. Run example: python examples\simple_example.py
echo   3. Train on data: python src\train.py --log_path data\real\running_example.xes
echo   4. See QUICKSTART.md for more examples
echo.
echo For help, see:
echo   - QUICKSTART.md - Quick start guide
echo   - SETUP_GUIDE.md - Detailed setup instructions
echo   - README.md - Full documentation
echo.

pause

