# TODO: Bayesian Agent Evolution Single

## Current experiment mode: linear-only strategy loop

- Temporarily restrict the LLM strategist to `linear_gaussian` so we can isolate whether performance problems come from variable selection/data quality rather than model-family changes.
- During this linear-only phase, the LLM should improve experiments by:
  - keeping `usd_jpy_momentum` as the baseline anchor,
  - cumulatively adding 1-2 validated or registered variables,
  - avoiding unregistered generated collectors unless necessary,
  - comparing train RMSE, walk-forward RMSE, walk-forward log predictive likelihood, BIC, and p-value diagnostics.
- Re-enable and compare richer model families only after the linear feature-selection workflow is stable.

## Later extension: LLM-assisted optimizer/model-code generation

- Keep numerical parameter estimation deterministic and reproducible; do **not** let the LLM directly set fitted parameters or posterior weights.
- When the model family becomes too complex for the current hand-written evaluator, let the LLM propose evaluator/optimizer code as a **candidate patch**, then run it only after:
  - static safety checks,
  - unit tests on synthetic data with known ground truth,
  - no-lookahead/time-axis tests,
  - comparison against baseline evaluators,
  - human review before enabling in the main loop.
- Store every LLM-generated optimizer as an artifact with:
  - model-family name,
  - mathematical objective,
  - optimization method,
  - parameter count / effective degrees-of-freedom rule for BIC,
  - test results,
  - rejection reason if it fails.
- Candidate future model families:
  - ridge / lasso / elastic net with deterministic time-series cross-validation,
  - quadratic and interaction Gaussian models with clear parameter-count accounting,
  - simple threshold/regime linear models with pre-registered regime variable rules,
  - ARX / autoregressive exogenous model,
  - Bayesian linear regression with conjugate priors,
  - robust regression / Student-t likelihood,
  - richer regime-switching or threshold models,
  - tree/boosting models with time-series validation and an alternative information criterion.

## Later extension: broader data collection and source discovery

- Current strategy should **prefer existing validated features and registered deterministic collectors** before asking the LLM to generate a new collector.
- Build a broader source-discovery layer instead of relying on one-shot LLM-generated scraping code:
  - maintain a registry of trusted sources and query endpoints, e.g. Yahoo chart, FRED, U.S. Treasury, Fed H.15, BOJ Time-Series, MOF Japan, Cabinet Office Japan, Statistics Bureau Japan, IMF, World Bank, OECD;
  - crawl or query these source catalogs for dataset names, release calendars, URLs, frequencies, and units;
  - let the LLM rank source candidates from this catalog rather than invent URLs from scratch;
  - record `observation_date`, `release_date`, `available_date`, source URL, frequency, units, missing rate, and leakage checks for each collected series;
  - add source-specific deterministic collectors for recurring variables such as Nikkei, EUR/USD, JGB yields, CPI inflation, current account, trade balance, and real effective exchange rates.
- Improve generated collector safety/quality:
  - lint generated code before execution,
  - reject deprecated patterns such as `pd.np`,
  - auto-test collectors on a small date range,
  - require raw and aligned CSV audit files,
  - only promote successful generated collectors into the deterministic registry after repeated validation.

## Current principle

LLM may propose model structures, variables, transformations, collector code, and diagnostics.
Statistical code must still compute fitted parameters, likelihood/BIC/evidence, walk-forward error, and posterior weights.


## Rice raw-price all-feature linear baseline (2026-06-26 09:52:03)

Target: `Y_t = rice_price_t` (raw MAFF rice price, yen per 60kg).
Feature universe: `0` validated objective/non-rice-derived features, including `82` newly added fundamental/environment features.

Important note: because `n_obs=57` and `n_features=0`, ordinary OLS with all variables is underdetermined and would overfit. The recorded all-data linear baseline therefore uses deterministic `ridge_gaussian` with alpha=1.0. This is still a linear model in all candidate variables.

Metrics:

- n_obs: `57`
- n_features: `0`
- parameter_count/effective BIC count: `2`
- BIC: `1197.410664`
- train RMSE: `2727.269131` yen/60kg
- generalization RMSE: `16719.188050` yen/60kg
- holdout log predictive likelihood: `-497.173606`
- holdout chi2 p approx: `5.56605e-132`

New fundamental/environment feature names are saved in:
`outputs/rice_raw_price_fundamental_smoke2/preloaded_objective_rice_features.json` under `fundamental_features`.


## CORRECTED rice raw-price all-feature linear baseline (2026-06-26 09:53:56)

Target: `Y_t = rice_price_t` (raw MAFF rice price, yen per 60kg).
Feature universe after proper `EvolutionRunner` preload: `402` validated objective/non-rice-derived features, including `86` fundamental/environment features.

The previous baseline entry with `n_features=0` was an initialization mistake: it instantiated `FeatureStore` directly and did not trigger the rice objective-feature preloader. This corrected entry uses `EvolutionRunner.initialize()`.

Because `n_obs=57` and `n_features=402`, ordinary OLS with all variables is underdetermined and would overfit. The all-data linear baseline uses deterministic `ridge_gaussian` with alpha=1.0.

Metrics:

- n_obs: `57`
- n_features: `402`
- fundamental/environment features: `86`
- parameter_count/effective BIC count: `58`
- BIC: `711.088437`
- train RMSE: `5.817451` yen/60kg
- generalization RMSE: `14737.268877` yen/60kg
- holdout log predictive likelihood: `-57757900.441200`
- holdout chi2 p approx: `0`

Feature list and catalog output directory:
`outputs/rice_raw_price_fundamental_baseline_corrected/`


## Rice next-log-price all-feature linear baseline (2026-06-26 10:10:56)

Target: `Y_t = log(rice_price_{t+1})`.
This is the requested log-price prediction baseline using all collected data/features.

Feature universe after proper `EvolutionRunner` preload: `402` validated objective/non-rice-derived features, including `86` fundamental/environment features.

Because `n_obs=56` and `n_features=402`, ordinary OLS with all variables is underdetermined and would have non-unique interpolating solutions. The all-data linear baseline therefore uses deterministic `ridge_gaussian` with alpha=1.0. This is still a linear model in all variables.

Metrics:

- n_obs: `56`
- n_features: `402`
- fundamental/environment features: `86`
- parameter_count/effective BIC count: `57`
- BIC: `-461.358037`
- train RMSE: `0.000383` log-price units
- generalization RMSE: `0.561745` log-price units
- holdout log predictive likelihood: `-18303807.339221`
- holdout chi2 p approx: `0`

Output directory: `outputs/rice_next_log_price_fundamental_baseline/`
