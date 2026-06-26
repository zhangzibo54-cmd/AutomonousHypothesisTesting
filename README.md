# Bayesian Agent Evolution Single

A proof-of-concept research agent for autonomous hypothesis testing and Bayesian-style hypothesis evolution.

The project represents each candidate scientific/economic hypothesis as a node. A node contains:

- a set of explanatory variables or influence factors `X`,
- a model family, such as a linear Gaussian model,
- a likelihood or conditional distribution for `Y | X`,
- evaluation metrics such as BIC, training RMSE, generalization RMSE, and diagnostic values.

The agent uses an LLM to propose new hypotheses or mutations, deterministic statistical code to fit and evaluate each node, and a BIC-based posterior-like score to select promising hypotheses for the next generation.

## Main proof-of-concept task

The final experiment studies factors that influence Japanese average rice prices.

Current target:

```text
Y_t = log(rice_price at month t+1)
```

The most important completed run is:

```text
outputs/rice_next_log_price_fundamental_real_llm_gen6
```

The main empirical result is that fertilizer/input-cost variables, especially `fertilizer_phosphate_rock_return_lag1`, were discovered and preserved as high-posterior hypotheses. This is an interpretable economic result, but it should be read as predictive/hypothesis-discovery evidence rather than causal evidence.

## Why BIC is used

Training error and holdout/generalization error are useful diagnostics, but they do not directly encode scientific simplicity. BIC gives a computationally cheap approximation to Bayesian model evidence:

```text
BIC(v) = k_v * log(n) - 2 * log(maximized likelihood of node v)
Pi(v | D) proportional to Pi(v) * exp(-0.5 * BIC(v))
```

This lets the agent treat node posterior belief as evolutionary fitness while penalizing unnecessary parameters.

## Repository layout

```text
main.py                         Command-line entry point
src/bayes_agent_single/          Core package
tests/                           Smoke tests
docs/                            Project notes and future-work documents
final_reports/                   Final report docx files
outputs/                         Kept final run artifacts only
requirements.txt                 Python dependencies
run_*.ps1                        Convenience PowerShell runners
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
```

For real LLM calls, set your API key only through the environment:

```powershell
$env:OPENAI_API_KEY="your-key"
Remove-Item Env:OPENAI_BASE_URL -ErrorAction SilentlyContinue
```

Do not hardcode API keys in source files, notebooks, or documentation.

## Quick smoke test

The default smoke test uses mock LLM behavior and mock data, so it does not consume API quota:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python main.py --mock --generations 1 --top-k 1 --mutation-count 1 --data-mode mock --output-dir outputs/smoke_check
```

## Final rice experiment command

The completed six-generation proof-of-concept run was produced with a command of this form:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
Remove-Item Env:OPENAI_BASE_URL -ErrorAction SilentlyContinue
python main.py `
  --real-llm `
  --real-explainer `
  --official-openai `
  --llm-model gpt-4o-mini `
  --task rice `
  --data-mode real `
  --target-mode next_log_price_level `
  --start 2018-01-01 `
  --end 2026-12-31 `
  --horizon 1 `
  --generations 6 `
  --top-k 2 `
  --mutation-count 2 `
  --score-mode bic `
  --output-dir outputs/rice_next_log_price_fundamental_real_llm_gen6
```

## Important limitations

- This is a proof of concept, not a production research platform.
- The current results are predictive and hypothesis-discovery results, not causal identification.
- Data collection is still semi-automatic; robust source discovery remains future work.
- BIC is useful but conservative; it may over-penalize richer models with useful interactions or nonlinearities.
- Much of the implementation was produced through AI-assisted coding from the human-written design and workflow plan. See the final report for the detailed disclosure.

## Further documentation

- `docs/DATA_COLLECTION_WORKFLOW.md`
- `docs/TODO.md`
- `docs/PROJECT_STRUCTURE.md`
- `final_reports/final_bayesian_agent_evolution_rice_price_report_en.docx`
