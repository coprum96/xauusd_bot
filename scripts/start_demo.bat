@echo off
REM One-command XAUUSD DEMO start (Pepperstone-Demo only).
REM Usage from repo root:
REM   scripts\start_demo.bat

setlocal
cd /d "%~dp0\.."

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing .venv.
  echo Run these once:
  echo   python -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo   .venv\Scripts\python.exe -m pip install -e .
  exit /b 1
)

"%PY%" -c "import pandas" 1>nul 2>nul
if errorlevel 1 (
  echo pandas missing in .venv — installing dependencies...
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 exit /b %errorlevel%
  "%PY%" -m pip install -e .
  if errorlevel 1 exit /b %errorlevel%
)

echo repo: %CD%
echo python: %PY%

echo checking Telegram...
"%PY%" -m xauusd_research.demo check-telegram
if errorlevel 1 exit /b %errorlevel%

echo ensuring gold risk config (force from defaults)...
"%PY%" -m xauusd_research.demo ensure-risk --force
if errorlevel 1 exit /b %errorlevel%

echo preparing live news...
"%PY%" -m xauusd_research.demo prepare-live-news
if errorlevel 1 exit /b %errorlevel%

echo starting demo-run. Ctrl+C to stop.
echo kill switch: state\xauusd_demo\STOP
"%PY%" -m xauusd_research.demo demo-run --preset both --max-quote-age-seconds 15 --enable-demo-orders --risk-config config\demo\xauusd_risk.json --live-news config\demo\xauusd_live_news.json
exit /b %errorlevel%
