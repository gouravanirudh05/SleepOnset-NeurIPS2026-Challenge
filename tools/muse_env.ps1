# Muse work environment (PowerShell). Dot-source it from anywhere:
#     . .\tools\muse_env.ps1
# Activates ../.venv-muse (NeuralBench 0.4.0) and points benchopt and
# NeuralBench at ../data, the layout described in OVERVIEW.md section 5.
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path        # sleep_pred/
$env:BENCHOPT_DATA_HOME = Join-Path $root "data"
$env:NEURALBENCH_CONFIG = Join-Path $root "data\neuralbench_config.json"
$env:SLEEP_OFFICIAL = Join-Path $root "2026-competition-latest\tracks\sleep_onset"
. (Join-Path $root ".venv-muse\Scripts\Activate.ps1")
Write-Host "Muse env ready: data=$env:BENCHOPT_DATA_HOME  official=$env:SLEEP_OFFICIAL"
