@echo off
setlocal

cd /d "%~dp0"

set "MODEL_DIR=webui\models\qwen2.5-0.5b-instruct"
set "MODEL_FILE=%MODEL_DIR%\model.safetensors"

set "MIRROR_URL=https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors"
set "HF_URL=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors"

echo ==========================================
echo Qwen2.5-0.5B-Instruct Model Downloader
echo ==========================================
echo.

if exist "%MODEL_FILE%" (
    echo [OK] Model already exists.
    echo.
    pause
    exit /b 0
)

if not exist "%MODEL_DIR%" (
    mkdir "%MODEL_DIR%"
)

echo [INFO] Downloading model.safetensors...
echo [INFO] File size is about 1 GB.
echo.
echo [1/2] Trying Hugging Face mirror...
echo.

curl.exe -L --fail --retry 3 "%MIRROR_URL%" -o "%MODEL_FILE%"

if not errorlevel 1 goto SUCCESS

echo.
echo [WARN] Mirror download failed.
echo [INFO] Trying official Hugging Face...
echo.

if exist "%MODEL_FILE%" del "%MODEL_FILE%"

curl.exe -L --fail --retry 3 "%HF_URL%" -o "%MODEL_FILE%"

if not errorlevel 1 goto SUCCESS

if exist "%MODEL_FILE%" del "%MODEL_FILE%"

echo.
echo ==========================================
echo [ERROR] Model download failed.
echo ==========================================
echo.
echo Please check your network connection.
echo Then run download_model.bat again.
echo.
pause
exit /b 1

:SUCCESS
echo.
echo ==========================================
echo [OK] Model download completed.
echo ==========================================
echo.
echo Model saved to:
echo %MODEL_FILE%
echo.
pause
exit /b 0