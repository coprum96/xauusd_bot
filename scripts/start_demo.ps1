# One-command XAUUSD DEMO start (Pepperstone-Demo only).
# Strategies: london_sweep_reclaim + ny_compressed_orb_retest (research PASS not claimed).
# Requires MT5 already open and logged into Pepperstone-Demo. Does not launch MT5.
#
# Usage (from repo root on Windows):
#   .\scripts\start_demo.ps1
# Optional:
#   .\scripts\start_demo.ps1 -SkipTelegramCheck   # not recommended
#   .\scripts\start_demo.ps1 -Once                # single cycle then exit

param(
    [switch]$SkipTelegramCheck,
    [switch]$Once,
    [double]$MaxQuoteAgeSeconds = 15
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing .venv. Create it first: python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -e `".[dev]`""
}

function Invoke-Demo([string[]]$DemoArgs) {
    & $VenvPython -m xauusd_research.demo @DemoArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

Write-Host "repo: $Root"
Write-Host "python: $VenvPython"

if (-not $SkipTelegramCheck) {
    Write-Host "checking Telegram (.env token + chat_id)..."
    Invoke-Demo @("check-telegram")
}

Write-Host "ensuring gold risk config (force from defaults)..."
Invoke-Demo @("ensure-risk", "--force")

Write-Host "preparing live USD high-impact news coverage..."
Invoke-Demo @("prepare-live-news")

$RunArgs = @(
    "demo-run",
    "--preset", "both",
    "--max-quote-age-seconds", "$MaxQuoteAgeSeconds",
    "--enable-demo-orders",
    "--risk-config", "config\demo\xauusd_risk.json",
    "--live-news", "config\demo\xauusd_live_news.json"
)
if ($Once) {
    $RunArgs += "--once"
}

Write-Host "starting demo-run (both presets, DEMO orders ON). Ctrl+C to stop."
Write-Host "kill switch: state\xauusd_demo\STOP"
& $VenvPython -m xauusd_research.demo @RunArgs
exit $LASTEXITCODE
