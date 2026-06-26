# Project Structure

This repository is organized as a small Python proof-of-concept project.

## Root files

- `main.py`: command-line entry point. It parses experiment options, constructs LLM/data-planning components, runs the evolution loop, and writes reports.
- `requirements.txt`: runtime dependencies.
- `README.md`: English overview, setup, and core experiment commands.
- `run_*.ps1`: Windows PowerShell convenience commands.

## Source package

- `src/bayes_agent_single/evolution.py`: main generation loop, parent selection, mutation evaluation, and posterior update flow.
- `src/bayes_agent_single/schemas.py`: dataclasses for nodes, proposals, data requests, and evaluations.
- `src/bayes_agent_single/evaluator.py`: deterministic statistical fitting and model metrics.
- `src/bayes_agent_single/belief_update.py`: posterior-like model weighting from evidence/BIC.
- `src/bayes_agent_single/llm_mutator.py`: LLM mutation prompt and structured proposal parsing.
- `src/bayes_agent_single/llm_explainer.py`: optional LLM generation-level analysis.
- `src/bayes_agent_single/llm_data_planner.py`: LLM or rule-based data planning.
- `src/bayes_agent_single/data_agent.py`: feature store, validation, and data availability checks.
- `src/bayes_agent_single/real_collectors.py`: USD/JPY-oriented registered collectors.
- `src/bayes_agent_single/rice_collectors.py`: Japanese rice-price data and objective feature collectors.
- `src/bayes_agent_single/rice_data_lake.py`: local rice data-lake construction helpers.
- `src/bayes_agent_single/source_catalog.py`: source-catalog discovery helpers.
- `src/bayes_agent_single/research_strategy.py`: alternative round-based strategy loop experiments.
- `src/bayes_agent_single/visualization.py`: evolution tree and diagnostic plotting.
- `src/bayes_agent_single/report.py`: Markdown run summaries.

## Documentation

- `docs/DATA_COLLECTION_WORKFLOW.md`: intended data-collection and validation workflow.
- `docs/TODO.md`: future work and design notes.
- `final_reports/`: final English and Chinese-reference docx reports.

## Outputs kept after cleanup

Only the final rice proof-of-concept run and the all-feature baseline are kept in `outputs/`:

- `outputs/rice_next_log_price_fundamental_real_llm_gen6/`
- `outputs/rice_next_log_price_fundamental_baseline/`

Earlier smoke-test and exploratory output folders were removed to keep the project readable.
