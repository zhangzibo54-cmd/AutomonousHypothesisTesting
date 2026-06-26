$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Join-Path $PSScriptRoot "src")
python (Join-Path $PSScriptRoot "main.py") --mock --generations 2 --top-k 2 --mutation-count 2 --data-mode mock --output-dir (Join-Path $PSScriptRoot "outputs\run_mock_latest")

