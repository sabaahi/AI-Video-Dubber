@echo off
TITLE AI Video Dubber
cd /d "%~dp0"
call venv\Scripts\activate.bat

echo ================================================
echo Starting AI Video Dubber...
echo ================================================
echo.

python main.py

echo.
echo ================================================
echo Application closed (Error code: %errorlevel%)
echo ================================================
echo.

pause