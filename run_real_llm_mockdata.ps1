$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Join-Path $PSScriptRoot "src")
# Use official OpenAI endpoint by default; remove this line if you intentionally use a compatible proxy ending in /v1.\nRemove-Item Env:OPENAI_BASE_URL -ErrorAction SilentlyContinue
# Set OPENAI_API_KEY outside this script before running.
python (Join-Path $PSScriptRoot "main.py") --real-llm --llm-model gpt-4o-mini --generations 1 --top-k 2 --mutation-count 1 --data-mode mock --output-dir (Join-Path $PSScriptRoot "outputs\run_real_llm_mockdata_latest")


