@echo off
chcp 65001 >nul
title 城市脉搏 · AI+能源大赛 WebUI
cd /d "%~dp0"

echo ============================================
echo   城市脉搏 · 数字孪生与分位数负荷预测 WebUI
echo   FastAPI + Vue3 + ECharts (本地离线)
echo ============================================
echo.

REM 使用当前系统 Python，避免提交包绑定开发者电脑路径
set PY=python

echo [1/2] 检查缓存...
if not exist "cache\data.npz" (
  echo       缺少 cache\data.npz，请确认提交包完整。
  pause
  exit /b 1
) else if not exist "cache\dt_evo.csv" (
  echo       缺少 cache\dt_evo.csv，请确认提交包完整。
  pause
  exit /b 1
) else if not exist "..\models\v3_deploy.pth" (
  echo       缺少 models\v3_deploy.pth，请确认提交包完整。
  pause
  exit /b 1
) else (
  echo       v3 模型与缓存已就绪
)

echo [2/2] 检查服务是否已在运行...
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8001/api/health' -TimeoutSec 2; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  echo       服务已在运行 → http://127.0.0.1:8001
  start "" http://127.0.0.1:8001
  pause
  exit /b
)

echo       启动服务 → http://127.0.0.1:8001  (按 Ctrl+C 停止)
echo.
%PY% -m uvicorn app.main:app --host 127.0.0.1 --port 8001
pause
