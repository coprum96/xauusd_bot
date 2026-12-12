@echo off
REM One-command XAUUSD DEMO start (Pepperstone-Demo only).
REM Usage from repo root:
REM   scripts\start_demo.bat

setlocal
cd /d "%~dp0\.."

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing .venv. Run: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -e ".[dev]"
  exit /b 1
)

echo repo: %CD%
echo python: %PY%

echo checking Telegram...
"%PY%" -m xauusd_research.demo check-telegram
if errorlevel 1 exit /b %errorlevel%

echo ensuring gold risk config...
"%PY%" -m xauusd_research.demo ensure-risk
if errorlevel 1 exit /b %errorlevel%

echo preparing live news...
"%PY%" -m xauusd_research.demo prepare-live-news
if errorlevel 1 exit /b %errorlevel%

echo starting demo-run. Ctrl+C to stop.
echo kill switch: state\xauusd_demo\STOP
"%PY%" -m xauusd_research.demo demo-run --preset both --max-quote-age-seconds 15 --enable-demo-orders --risk-config config\demo\xauusd_risk.json --live-news config\demo\xauusd_live_news.json
exit /b %errorlevel%
