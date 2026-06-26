$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Join-Path $PSScriptRoot "src")
python (Join-Path $PSScriptRoot "main.py") --mock --generations 1 --top-k 2 --mutation-count 2 --data-mode real --start 2019-01-01 --end 2024-12-31 --output-dir (Join-Path $PSScriptRoot "outputs\run_realdata_latest")


