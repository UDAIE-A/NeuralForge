@echo off
setlocal
cd /d "%~dp0"
title NeuralForge Studio

echo ======================================================
echo               NeuralForge Studio
echo ======================================================
echo.

:: Detect Python from venv or system PATH
if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
    echo [INFO] Using virtual environment: %~dp0venv
) else (
    set "PYTHON_EXE=python"
    echo [WARNING] venv directory not found. Falling back to system python.
)

:: Verify Python executable
"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Python could not be found or executed.
    echo Please ensure Python is installed or venv is configured.
    echo.
    pause
    exit /b 1
)

:: Automatically launch the browser after a short delay
start "" /b cmd /c "ping 127.0.0.1 -n 3 >nul && start http://127.0.0.1:8000"

echo [INFO] Starting NeuralForge Studio Web UI...
echo [INFO] Local URL: http://127.0.0.1:8000
echo [INFO] Image Studio: http://127.0.0.1:8000/image
echo [INFO] Press Ctrl+C to stop the server.
echo.

:: Run the server
"%PYTHON_EXE%" -m webui.server %*

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] The server closed unexpectedly with code %errorlevel%.
    pause
)
