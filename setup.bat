@echo off
REM Nerve Segmentation - Setup and Training Script
REM Organizes everything and starts the training pipeline

echo.
echo ================================================================================
echo         NERVE SEGMENTATION - Medical Image Segmentation
echo              Optimized for High Dice Score with Generalization
echo ================================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.8+
    exit /b 1
)

echo [1/3] Installing dependencies...
cd src
pip install -r requirements.txt --upgrade
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    exit /b 1
)
cd ..
echo ✅ Dependencies installed

echo.
echo [2/3] Creating project directories...
if not exist "logs" mkdir logs
if not exist "outputs" mkdir outputs
if not exist "models" mkdir models
echo ✅ Directories created

echo.
echo [3/3] Ready to train!
echo.
echo To start training, run:
echo   python src/train.py
echo.
echo To use inference:
echo   python src/inference.py
echo.
echo Documentation available in:
echo   - README.md (root)
echo   - src/README.md (detailed docs)
echo.
echo ================================================================================
