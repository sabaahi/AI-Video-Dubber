@echo off
SETLOCAL EnableDelayedExpansion

:: ═══════════════════════════════════════════════════════════════════════════
:: AI Video Dubber - Installation Script (GPU + Fixed Activation)
:: ═══════════════════════════════════════════════════════════════════════════

COLOR 0A
TITLE AI Video Dubber - GPU Installation

:: Get the script directory
cd /d "%~dp0"
set PROJECT_DIR=%CD%

echo.
echo ═══════════════════════════════════════════════════════════════════════════
echo    AI VIDEO DUBBER - GPU INSTALLATION
echo    Project Directory: %PROJECT_DIR%
echo ═══════════════════════════════════════════════════════════════════════════
echo.

:: Check if Python is installed
echo [Step 1/10] Checking Python installation...
where python >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Python is not installed or not in PATH!
    echo.
    echo Please install Python 3.9-3.10 from:
    echo https://www.python.org/downloads/
    echo.
    echo Make sure to check "Add Python to PATH" during installation!
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo    ✓ Found Python %PYTHON_VERSION%
echo.

:: Check NVIDIA GPU
echo [Step 2/10] Checking NVIDIA GPU...
where nvidia-smi >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo    [WARNING] NVIDIA GPU not detected!
    echo    Will install CPU version.
    set GPU_AVAILABLE=0
) ELSE (
    nvidia-smi >nul 2>&1
    IF !ERRORLEVEL! EQU 0 (
        echo    ✓ NVIDIA GPU detected!
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
        set GPU_AVAILABLE=1
    ) ELSE (
        echo    [WARNING] NVIDIA drivers not working!
        set GPU_AVAILABLE=0
    )
)
echo.

:: Check FFmpeg
echo [Step 3/10] Checking FFmpeg installation...
where ffmpeg >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo    [WARNING] FFmpeg not found!
    echo.
    choice /C YN /M "Install FFmpeg via winget"
    IF !ERRORLEVEL! EQU 1 (
        winget install --id=Gyan.FFmpeg -e --silent
        IF !ERRORLEVEL! NEQ 0 (
            echo    [ERROR] FFmpeg installation failed!
            echo    Please install manually: https://ffmpeg.org/download.html
            pause
            exit /b 1
        )
        echo    ✓ FFmpeg installed
    ) ELSE (
        echo    Please install FFmpeg manually and run again.
        pause
        exit /b 1
    )
) ELSE (
    echo    ✓ FFmpeg found
)
echo.

:: Remove old venv if exists
echo [Step 4/10] Setting up virtual environment...
IF EXIST "%PROJECT_DIR%\venv" (
    echo    Virtual environment exists.
    choice /C YN /M "Recreate it (recommended for clean install)"
    IF !ERRORLEVEL! EQU 1 (
        echo    Removing old venv...
        rmdir /S /Q "%PROJECT_DIR%\venv" 2>nul
        timeout /t 3 /nobreak >nul
    )
)

:: Create venv
IF NOT EXIST "%PROJECT_DIR%\venv" (
    echo    Creating virtual environment...
    python -m venv "%PROJECT_DIR%\venv"
    IF !ERRORLEVEL! NEQ 0 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo    ✓ Virtual environment created
) ELSE (
    echo    ✓ Using existing virtual environment
)
echo.

:: Activate virtual environment
echo [Step 5/10] Activating virtual environment...

:: Check if activate.bat exists
IF NOT EXIST "%PROJECT_DIR%\venv\Scripts\activate.bat" (
    echo [ERROR] activate.bat not found!
    echo Trying to recreate venv...
    rmdir /S /Q "%PROJECT_DIR%\venv" 2>nul
    python -m venv "%PROJECT_DIR%\venv"
    IF NOT EXIST "%PROJECT_DIR%\venv\Scripts\activate.bat" (
        echo [ERROR] Failed to create proper virtual environment!
        echo.
        echo Try manually:
        echo   python -m venv venv
        echo   venv\Scripts\activate
        echo   pip install -r requirements.txt
        echo.
        pause
        exit /b 1
    )
)

:: Activate using call
call "%PROJECT_DIR%\venv\Scripts\activate.bat"

:: Verify activation by checking pip location
for /f "tokens=*" %%i in ('where pip 2^>nul') do set PIP_PATH=%%i
echo    Pip location: %PIP_PATH%

:: Check if pip is from venv
echo %PIP_PATH% | findstr /C:"venv" >nul
IF %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Venv may not be properly activated
    echo    Trying alternative activation...
    
    :: Direct path activation
    set PATH=%PROJECT_DIR%\venv\Scripts;%PATH%
    set VIRTUAL_ENV=%PROJECT_DIR%\venv
)

:: Verify Python is from venv
for /f "tokens=*" %%i in ('where python 2^>nul') do (
    echo    Python: %%i
    goto :python_found
)
:python_found

echo    ✓ Virtual environment activated
echo.

:: Upgrade pip
echo [Step 6/10] Upgrading pip and setuptools...
"%PROJECT_DIR%\venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel --quiet
IF %ERRORLEVEL% NEQ 0 (
    "%PROJECT_DIR%\venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
)
echo    ✓ Build tools updated
echo.

:: Install PyTorch
echo [Step 7/10] Installing PyTorch...
IF %GPU_AVAILABLE% EQU 1 (
    echo    Installing PyTorch with CUDA 12.1 (GPU)...
    echo    This is ~2.5GB, please wait...
    "%PROJECT_DIR%\venv\Scripts\pip.exe" install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
    IF !ERRORLEVEL! NEQ 0 (
        echo    [WARNING] CUDA version failed, trying CPU...
        "%PROJECT_DIR%\venv\Scripts\pip.exe" install torch==2.1.2 torchaudio==2.1.2
    )
) ELSE (
    echo    Installing PyTorch (CPU version)...
    "%PROJECT_DIR%\venv\Scripts\pip.exe" install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu
)
echo    ✓ PyTorch installed
echo.

:: Verify PyTorch GPU
echo    Verifying PyTorch installation...
"%PROJECT_DIR%\venv\Scripts\python.exe" -c "import torch; print('    PyTorch:', torch.__version__); print('    CUDA:', torch.cuda.is_available())"
echo.

:: Install dependencies
echo [Step 8/10] Installing dependencies...
echo.

echo    [1/6] Core packages...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install numpy scipy pyyaml tqdm requests psutil --quiet

echo    [2/6] Audio/Video processing...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install moviepy ffmpeg-python pydub soundfile librosa --quiet

echo    [3/6] Speech recognition (Faster-Whisper)...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install faster-whisper

echo    [4/6] Translation (Transformers for Seamless M4T)...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install transformers sentencepiece protobuf sacremoses accelerate
"%PROJECT_DIR%\venv\Scripts\pip.exe" install deep-translator

echo    [5/6] TTS and Voice Cloning...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install TTS
IF %ERRORLEVEL% NEQ 0 (
    "%PROJECT_DIR%\venv\Scripts\pip.exe" install --no-cache-dir TTS
)

echo    [6/6] GUI and extras...
"%PROJECT_DIR%\venv\Scripts\pip.exe" install PyQt6 noisereduce pyloudnorm demucs huggingface-hub

echo.
echo    ✓ Dependencies installed!
echo.

:: Create directories
echo [Step 9/10] Creating project directories...
IF NOT EXIST "%PROJECT_DIR%\models" mkdir "%PROJECT_DIR%\models"
IF NOT EXIST "%PROJECT_DIR%\temp" mkdir "%PROJECT_DIR%\temp"
IF NOT EXIST "%PROJECT_DIR%\output" mkdir "%PROJECT_DIR%\output"
IF NOT EXIST "%PROJECT_DIR%\models\huggingface_cache" mkdir "%PROJECT_DIR%\models\huggingface_cache"
echo    ✓ Directories created
echo.

:: Set environment variables
setx HF_HOME "%PROJECT_DIR%\models\huggingface_cache" >nul 2>&1
setx TRANSFORMERS_CACHE "%PROJECT_DIR%\models\huggingface_cache" >nul 2>&1

:: Create run.bat
echo [Step 10/10] Creating launcher...
(
    echo @echo off
    echo TITLE AI Video Dubber
    echo cd /d "%PROJECT_DIR%"
    echo call "%PROJECT_DIR%\venv\Scripts\activate.bat"
    echo echo.
    echo echo Starting AI Video Dubber...
    echo echo.
    echo python main.py
    echo if errorlevel 1 (
    echo     echo.
    echo     echo Application closed with error.
    echo     pause
    echo ^)
) > "%PROJECT_DIR%\run.bat"
echo    ✓ Created run.bat
echo.

:: Verify installation
echo ═══════════════════════════════════════════════════════════════════════════
echo    VERIFYING INSTALLATION...
echo ═══════════════════════════════════════════════════════════════════════════
echo.

set INSTALL_OK=1

"%PROJECT_DIR%\venv\Scripts\python.exe" -c "import torch; print('  ✓ PyTorch:', torch.__version__); print('  ✓ CUDA:', torch.cuda.is_available())" 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo   ✗ PyTorch not found
    set INSTALL_OK=0
)

"%PROJECT_DIR%\venv\Scripts\python.exe" -c "from faster_whisper import WhisperModel; print('  ✓ Faster-Whisper: OK')" 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo   ✗ Faster-Whisper not found
    set INSTALL_OK=0
)

"%PROJECT_DIR%\venv\Scripts\python.exe" -c "from transformers import AutoProcessor; print('  ✓ Transformers: OK')" 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo   ✗ Transformers not found
    set INSTALL_OK=0
)

"%PROJECT_DIR%\venv\Scripts\python.exe" -c "from TTS.api import TTS; print('  ✓ TTS: OK')" 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo   ✗ TTS not found
    set INSTALL_OK=0
)

"%PROJECT_DIR%\venv\Scripts\python.exe" -c "from PyQt6.QtWidgets import QApplication; print('  ✓ PyQt6: OK')" 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo   ✗ PyQt6 not found
    set INSTALL_OK=0
)

echo.

IF %INSTALL_OK% EQU 0 (
    echo ═══════════════════════════════════════════════════════════════════════════
    echo    [WARNING] Some packages may not have installed correctly!
    echo ═══════════════════════════════════════════════════════════════════════════
    echo.
    echo    You can try running the app anyway - it may still work.
    echo.
)

:: Success message
echo ═══════════════════════════════════════════════════════════════════════════
echo    ✓ INSTALLATION COMPLETE!
echo ═══════════════════════════════════════════════════════════════════════════
echo.
echo    📦 First-run will download AI models (~15GB):
echo       • Whisper Large-v3 (~3GB)
echo       • Seamless M4T (~10GB)
echo       • XTTS v2 (~1.8GB)
echo.
echo    🚀 To start the application:
echo       Double-click: run.bat
echo.
echo    📁 Models will be saved in:
echo       %PROJECT_DIR%\models\huggingface_cache
echo.
echo ═══════════════════════════════════════════════════════════════════════════
echo.

choice /C YN /M "Start the application now"
IF %ERRORLEVEL% EQU 1 (
    echo.
    echo Launching AI Video Dubber...
    "%PROJECT_DIR%\venv\Scripts\python.exe" main.py
    IF %ERRORLEVEL% NEQ 0 (
        echo.
        echo Application exited with error.
        pause
    )
)

echo.
echo Installation complete!
pause
exit /b 0