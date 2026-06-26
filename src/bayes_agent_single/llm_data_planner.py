"""LLM-assisted data planning for missing model features.

This module implements:
- RuleBasedDataPlanner: conservative mapping from requested variables to registered features or known aliases.
- OpenAIDataPlanner: asks an LLM to map a request to known data or propose up to three executable public-source collectors.
- _discover_candidates_for_request: collect candidate public sources before prompting the LLM.
- _collector_spec_from_payload: convert LLM JSON into GeneratedCollectorSpec objects for later validation/execution.

Important boundary: this module only plans data acquisition. FeatureStore and generated_collector.py still decide whether data is safe enough to enter the model."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .generated_collector import save_generated_collector_artifact, validate_generated_collector_code
from .schemas import DataPlanResult, DataRequest, GeneratedCollectorSpec, to_dict
from .source_catalog import candidate_to_dict, discover_source_candidates
from .utils import write_json
try:
    from .rice_collectors import RICE_REGISTERED_FEATURE_CATALOG, OBJECTIVE_RICE_FEATURE_CATALOG
except Exception:
    RICE_REGISTERED_FEATURE_CATALOG = {}
    OBJECTIVE_RICE_FEATURE_CATALOG = {}


REGISTERED_FEATURES = {
    "us_jp_rate_spread",
    "us_interest_rate",
    "japan_interest_rate",
    "us_interest_rate_diff",
    "oil_return",
    "vix_change",
    "dxy_return",
    "equity_market_return",
    "gold_price_change",
    "usd_jpy_momentum",
    "rice_price_momentum",
    "rice_transaction_quantity_change",
    "global_rice_price_return",
    "global_rice_price_jpy_return",
    "usd_jpy_monthly_return",
    "rice_price_level",
    "hokkaido_rice_price_return",
    "tohoku_rice_price_return",
    "niigata_rice_price_return",
    "kyushu_rice_price_return",
    "regional_rice_price_dispersion_change",
}

REGISTERED_FEATURE_CATALOG = {
    "us_jp_rate_spread": {
        "description": "US-Japan interest-rate spread proxy.",
        "economic_meaning": "Carry / monetary-policy divergence channel for USD/JPY.",
        "transformation": "us_rate - japan_rate, currently robust U.S. Treasury 10Y minus BOJ FM02 short-term rate proxy.",
        "frequency": "business_day_aligned",
        "proxy_cautions": "Japan leg is BOJ short-term money-market rate, not daily 10Y JGB yield.",
    },
    "us_interest_rate": {
        "description": "U.S. interest-rate/yield proxy.",
        "economic_meaning": "U.S. yield or policy-rate side of rate-differential/carry channel.",
        "transformation": "robust U.S. rate collector; FRED/Treasury/Fed/Yahoo fallback.",
        "frequency": "daily or business_day_aligned",
    },
    "japan_interest_rate": {
        "description": "Japan interest-rate proxy.",
        "economic_meaning": "Japan policy/short-rate side of rate-differential/carry channel.",
        "transformation": "BOJ FM02 uncollateralized overnight call rate monthly average aligned to prediction dates.",
        "frequency": "monthly aligned to business days",
    },
    "us_interest_rate_diff": {
        "description": "Alias-like registered feature for US-Japan rate differential.",
        "economic_meaning": "Same broad rate-differential channel as us_jp_rate_spread.",
        "transformation": "us_interest_rate - japan_interest_rate",
        "frequency": "business_day_aligned",
    },
    "oil_return": {
        "description": "Crude oil futures return proxy.",
        "economic_meaning": "Japan import-cost / terms-of-trade pressure and global risk channel.",
        "transformation": "safe percentage return from Yahoo CL=F close.",
        "frequency": "business_day_aligned",
    },
    "vix_change": {
        "description": "Change in VIX volatility index.",
        "economic_meaning": "Risk sentiment / safe-haven regime channel.",
        "transformation": "daily VIX difference divided by 100, from Yahoo ^VIX.",
        "frequency": "business_day_aligned",
        "proxy_cautions": "This is VIX change, not VIX level.",
    },
    "dxy_return": {
        "description": "Broad U.S. dollar index return proxy.",
        "economic_meaning": "Broad USD strength channel for USD/JPY.",
        "transformation": "log return of Yahoo DX-Y.NYB or fallback DX=F.",
        "frequency": "business_day_aligned",
        "proxy_cautions": "DXY is a dollar index proxy, not necessarily a Fed trade-weighted broad dollar index.",
    },
    "equity_market_return": {
        "description": "U.S. equity-market return proxy.",
        "economic_meaning": "Global risk appetite / U.S. equity channel for USD/JPY.",
        "transformation": "daily log return of Yahoo ^GSPC close.",
        "frequency": "business_day_aligned",
        "proxy_cautions": "This is S&P 500 return, not the Japanese equity market.",
    },
    "gold_price_change": {
        "description": "Gold price return proxy.",
        "economic_meaning": "Safe-haven / inflation-hedge / broad risk-aversion channel.",
        "transformation": "daily log return of Yahoo GC=F close.",
        "frequency": "business_day_aligned",
        "proxy_cautions": "Gold futures are used as a liquid proxy for gold price changes.",
    },
    "usd_jpy_momentum": {
        "description": "Five-business-day lagged USD/JPY log momentum.",
        "economic_meaning": "Autoregressive / market momentum baseline.",
        "transformation": "log_usd_jpy[t] - log_usd_jpy[t-5]",
        "frequency": "business_day",
    },
}
REGISTERED_FEATURE_CATALOG.update(RICE_REGISTERED_FEATURE_CATALOG)
REGISTERED_FEATURE_CATALOG.update(OBJECTIVE_RICE_FEATURE_CATALOG)
REGISTERED_FEATURES.update(OBJECTIVE_RICE_FEATURE_CATALOG.keys())

ALIASES = {
    "usd_jpy_interest_rate_diff": "us_jp_rate_spread",
    "interest_rate_diff": "us_jp_rate_spread",
    "interest_rate_differential": "us_jp_rate_spread",
    "rate_spread": "us_jp_rate_spread",
    "rate_differential": "us_jp_rate_spread",
    "us_japan_rate_spread": "us_jp_rate_spread",
    "us_japan_yield_spread": "us_jp_rate_spread",
    "usd_jpy_rate_spread": "us_jp_rate_spread",
    "usd_jpy_yield_spread": "us_jp_rate_spread",
    "us_japan_interest_rate_spread": "us_jp_rate_spread",
    "us_jp_yield_spread": "us_jp_rate_spread",
    "jp_interest_rate": "japan_interest_rate",
    "japanese_interest_rate": "japan_interest_rate",
    "us_rate": "us_interest_rate",
    "us_yield": "us_interest_rate",
    "us_interest_rate_differential": "us_interest_rate_diff",
    "us_japan_rate_diff": "us_interest_rate_diff",
    "us_japan_nominal_rate_diff": "us_interest_rate_diff",
    "us_japan_nominal_rate_spread": "us_jp_rate_spread",
    "us_japan_nominal_yield_spread": "us_jp_rate_spread",
    "oil_price_change": "oil_return",
    "crude_oil_return": "oil_return",
    "vix": "vix_change",
    "vix_return": "vix_change",
    "dollar_index_return": "dxy_return",
    "dollar_strength": "dxy_return",
    "usd_strength": "dxy_return",
    "usd_index": "dxy_return",
    "broad_usd_index": "dxy_return",
    "broad_usd_strength": "dxy_return",
    "broad_usd_strength_index": "dxy_return",
    "dxy": "dxy_return",
    "sp500_return": "equity_market_return",
    "s&p500_return": "equity_market_return",
    "s&p_500_return": "equity_market_return",
    "sp_500_return": "equity_market_return",
    "stock_market_return": "equity_market_return",
    "us_stock_market_return": "equity_market_return",
    "equity_return": "equity_market_return",
    "equity_market": "equity_market_return",
    "us_equity_market_return": "equity_market_return",
    "risk_appetite_equity_return": "equity_market_return",
    "gold_return": "gold_price_change",
    "gold_price_return": "gold_price_change",
    "gold_futures_return": "gold_price_change",
    "gold_change": "gold_price_change",
    "safe_haven_gold": "gold_price_change",
    "rice_momentum": "rice_price_momentum",
    "lagged_rice_price_change": "rice_price_momentum",
    "rice_quantity_change": "rice_transaction_quantity_change",
    "rice_transaction_volume_change": "rice_transaction_quantity_change",
    "global_rice_price_jpy": "global_rice_price_jpy_return",
    "international_rice_price": "global_rice_price_return",
    "world_rice_price": "global_rice_price_return",
    "exchange_rate_pass_through": "usd_jpy_monthly_return",
    "hokkaido_price": "hokkaido_rice_price_return",
    "tohoku_price": "tohoku_rice_price_return",
    "niigata_price": "niigata_rice_price_return",
    "kyushu_price": "kyushu_rice_price_return",
    "regional_price_dispersion": "regional_rice_price_dispersion_change",
}

RICE_LOCAL_ONLY_FEATURES = {
    "rice_price_momentum",
    "rice_transaction_quantity_change",
    "rice_price_level",
    "hokkaido_rice_price_return",
    "tohoku_rice_price_return",
    "niigata_rice_price_return",
    "kyushu_rice_price_return",
    "regional_rice_price_dispersion_change",
}


class RuleBasedDataPlanner:
    """Maps LLM-proposed data requests to registered collectors when possible.

    This is the safe default. It does not execute LLM-generated code.
    """

    def __init__(self, output_dir: Path | None = None, task_name: str = "usdjpy"):
        self.output_dir = output_dir
        self.task_name = task_name
        self.plans: list[DataPlanResult] = []

    def plan(
        self,
        req: DataRequest,
        available_features: set[str],
        data_mode: str,
        feature_catalog: dict[str, dict[str, object]] | None = None,
    ) -> DataPlanResult:
        name = req.variable_name
        if self.task_name == "rice" and name not in available_features and name not in RICE_LOCAL_ONLY_FEATURES and name not in ALIASES:
            result = DataPlanResult(
                original_variable_name=name,
                action="pending",
                canonical_variable_name=None,
                explanation=(
                    "Rice local-data-lake experiment is local-only: this requested variable is not one of the "
                    "validated local MAFF/data-lake features. No web download or external collector is allowed."
                ),
                warnings=["local-only rice experiment rejected external or non-local feature request"],
            )
            self.plans.append(result)
            return result
        if self.task_name == "rice" and name in ALIASES and ALIASES[name] not in RICE_LOCAL_ONLY_FEATURES:
            result = DataPlanResult(
                original_variable_name=name,
                action="pending",
                canonical_variable_name=None,
                explanation="Alias maps to a non-local feature, rejected for rice local-data-lake experiment.",
                warnings=["local-only rice experiment rejected non-local alias"],
            )
            self.plans.append(result)
            return result
        if name in available_features or name in REGISTERED_FEATURES:
            result = DataPlanResult(
                original_variable_name=name,
                action="use_registered_feature",
                canonical_variable_name=name,
                explanation="Requested variable already matches a registered feature/collector.",
            )
        elif name in ALIASES:
            canonical = ALIASES[name]
            result = DataPlanResult(
                original_variable_name=name,
                action="use_registered_feature",
                canonical_variable_name=canonical,
                explanation=f"Mapped LLM variable name {name} to registered feature {canonical}.",
            )
        else:
            result = DataPlanResult(
                original_variable_name=name,
                action="pending",
                canonical_variable_name=None,
                explanation=(
                    "No registered collector or alias exists. In full mode, ask LLM to propose a source spec or generated collector."
                ),
                warnings=["Data request remains pending until a collector is registered or generated safely."],
            )
        self.plans.append(result)
        return result

    def save(self) -> None:
        if self.output_dir:
            write_json(self.output_dir / "data_plans.json", [to_dict(p) for p in self.plans])


class OpenAIDataPlanner:
    """Uses LLM to map a DataRequest to a registered collector or propose a generated collector.

    It does not execute generated code. It only saves collector artifacts for human
    review or later sandboxed execution.
    """

    def __init__(
        self,
        output_dir: Path,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        force_generate: bool = False,
        task_name: str = "usdjpy",
    ):
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai package is not installed or unavailable on PYTHONPATH") from e
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")
        self.output_dir = output_dir
        self.model = model
        self.force_generate = force_generate
        self.task_name = task_name
        self.client = OpenAI(api_key=api_key, base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None)
        self.plans: list[DataPlanResult] = []

    def plan(
        self,
        req: DataRequest,
        available_features: set[str],
        data_mode: str,
        feature_catalog: dict[str, dict[str, object]] | None = None,
    ) -> DataPlanResult:
        # Try the safe rule-based layer first.
        rb = RuleBasedDataPlanner(task_name=self.task_name)
        safe = rb.plan(req, available_features, data_mode, feature_catalog=feature_catalog)
        allow_generated_fallback = (
            self.force_generate
            and self.task_name == "rice"
            and req.variable_name in {"global_rice_price_return", "global_rice_price_jpy_return"}
        )
        if safe.action == "use_registered_feature" and not allow_generated_fallback:
            self.plans.append(safe)
            return safe

        discovered_candidates = self._discover_candidates_for_request(req)
        prompt = self._build_prompt(
            req,
            available_features,
            data_mode,
            discovered_candidates=discovered_candidates,
            feature_catalog=feature_catalog,
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cautious data acquisition planner. Prefer registered collectors. "
                        "If no collector exists, propose safe collector code but do not assume it will be executed. Output JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        payload = json.loads(resp.choices[0].message.content or "{}")
        action = str(payload.get("action", "pending"))
        if action == "use_registered_feature":
            canonical = str(payload.get("canonical_variable_name", "")) or None
            if canonical in ALIASES:
                canonical = ALIASES[canonical]
            valid_targets = set(available_features) | REGISTERED_FEATURES
            if canonical not in valid_targets:
                result = DataPlanResult(
                    original_variable_name=req.variable_name,
                    action="pending",
                    canonical_variable_name=None,
                    explanation=(
                        f"LLM proposed canonical feature {canonical!r}, but it is not currently available, "
                        "registered, or a known alias. Rejecting the mapping to avoid hallucinated feature reuse."
                    ),
                    warnings=list(payload.get("warnings", [])) + ["Rejected hallucinated canonical feature mapping."],
                )
                self.plans.append(result)
                return result
            result = DataPlanResult(
                original_variable_name=req.variable_name,
                action="use_registered_feature",
                canonical_variable_name=canonical,
                explanation=str(payload.get("explanation", "")),
                warnings=[
                    *list(payload.get("warnings", [])),
                    *self._semantic_match_warnings(payload),
                ],
            )
        elif action == "generate_collector":
            raw_specs = payload.get("generated_collectors") or []
            if not raw_specs and payload.get("generated_collector"):
                raw_specs = [payload.get("generated_collector")]
            specs = [
                self._collector_spec_from_payload(req, spec_payload, rank=i)
                for i, spec_payload in enumerate(raw_specs[:3], start=1)
            ]
            warnings = list(payload.get("warnings", []))
            valid_specs: list[GeneratedCollectorSpec] = []
            for spec in specs:
                try:
                    warnings.extend(validate_generated_collector_code(spec.python_code))
                    self._save_generated_collector_candidate(spec)
                    valid_specs.append(spec)
                except Exception as e:
                    warnings.append(f"Generated collector candidate {spec.candidate_rank} failed static safety check: {e!r}")
            result = DataPlanResult(
                original_variable_name=req.variable_name,
                action="generate_collector" if valid_specs else "pending",
                canonical_variable_name=None,
                explanation=str(payload.get("explanation", "")),
                generated_collector=valid_specs[0] if valid_specs else None,
                generated_collectors=valid_specs,
                source_discovery=list(payload.get("source_discovery", [])),
                data_quality_standard=list(payload.get("data_quality_standard", [])),
                warnings=warnings,
            )
        else:
            result = DataPlanResult(
                original_variable_name=req.variable_name,
                action="pending",
                explanation=str(payload.get("explanation", "No usable collector plan.")),
                warnings=list(payload.get("warnings", [])),
            )
        self.plans.append(result)
        return result

    def save(self) -> None:
        write_json(self.output_dir / "data_plans.json", [to_dict(p) for p in self.plans])

    def _discover_candidates_for_request(self, req: DataRequest) -> list[dict]:
        query_terms = [
            req.variable_name.replace("_", " "),
            req.economic_meaning,
            req.transformation,
            *req.source_candidates,
        ]
        try:
            scope = "rice" if self.task_name == "rice" else "all"
            candidates = discover_source_candidates(query_terms, scope=scope, max_per_query=5)
        except Exception as e:
            return [{
                "candidate_id": "source_catalog_error",
                "source_site": "system",
                "title": "source catalog discovery failed",
                "url": "",
                "description": repr(e),
            }]
        candidate_dicts = [candidate_to_dict(c) for c in candidates]
        out_dir = self.output_dir / "source_catalog"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", req.variable_name)[:80] or "request"
        write_json(out_dir / f"{safe_name}_candidates.json", candidate_dicts)
        return candidate_dicts

    def _registered_catalog_for_task(self) -> dict[str, dict[str, object]]:
        if self.task_name == "rice":
            names = {
                "rice_price_momentum",
                "rice_transaction_quantity_change",
                "global_rice_price_return",
                "global_rice_price_jpy_return",
                "usd_jpy_monthly_return",
                "rice_price_level",
                "hokkaido_rice_price_return",
                "tohoku_rice_price_return",
                "niigata_rice_price_return",
                "kyushu_rice_price_return",
                "regional_rice_price_dispersion_change",
            }
            return {k: v for k, v in REGISTERED_FEATURE_CATALOG.items() if k in names}
        return REGISTERED_FEATURE_CATALOG

    def _task_prompt_blocks(self) -> dict[str, object]:
        if self.task_name == "rice":
            return {
                "task_line": (
                    "We need to collect a feature for a Japanese rice price forecasting agent. "
                    "The target is one-month-ahead log change of MAFF all-brand average rice relative transaction price."
                ),
                "examples": [
                    '"rice_volume_change" can map to "rice_transaction_quantity_change" if it means MAFF transaction quantity change.',
                    '"international_rice_price" can map to "global_rice_price_return" as a global rice market proxy.',
                    '"exchange_rate_pass_through" can map to "usd_jpy_monthly_return" as an import-cost proxy.',
                ],
                "workflow_extra": [
                    "For MAFF rice CSV candidates, inspect the actual CSV header columns shown in the candidate descriptions.",
                    "Prefer official MAFF/e-Stat/JMA/Customs/World Bank/FRED sources over generic pages.",
                    "For Japanese monthly/annual data, explicitly separate observation_date from available_date/release lag.",
                    "If only monthly observation dates are available, use a conservative available_date = date + 30 days.",
                ],
                "proxy_rules": [
                    "Rice transaction quantity change is a demand/supply tightness proxy, not a pure inventory variable.",
                    "MAFF private inventory/sales CSVs can be used if the header columns clearly expose month and value fields.",
                    "Weather variables should be limited to past weather for major rice-producing prefectures; do not use future-season realizations.",
                    "Import variables should use HS1006 rice imports and must have monthly/annual timestamp semantics.",
                ],
                "endpoint_hints": [
                    "MAFF rice price/inventory/sales page: https://www.maff.go.jp/j/seisan/keikaku/soukatu/aitaikakaku.html",
                    "MAFF linked CSVs often use UTF-8-SIG and Japanese headers such as 産地, 品種銘柄, *_価格, *_数量, 集荷数量, 契約数量, 販売数量.",
                    "FRED global rice CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id=PRICENPQUSDM",
                    "World Bank Pink Sheet page may contain XLS/XLSX links for monthly commodity prices.",
                    "Yahoo chart JPY=X may be used only for exchange-rate market data.",
                ],
            }
        return {
            "task_line": "We need to collect a feature for a USD/JPY depreciation prediction agent.",
            "examples": [
                '"broad_usd_strength_index" can map to "dxy_return" as a broad USD proxy.',
                '"interest_rate_differential" can map to "us_jp_rate_spread".',
                '"vix" can map to "vix_change" only with a proxy warning because level != change.',
            ],
            "workflow_extra": [
                "If the requested variable is composite, such as a US-Japan rate spread, select component candidates and state which candidate covers each side.",
            ],
            "proxy_rules": [
                "Prefer government-bond yields, policy rates, overnight/money-market rates, or Treasury/Fed/BOJ market-rate tables.",
                "Prefer daily market-rate series when the requested frequency is daily.",
                "Treat bank lending/deposit rates as weaker proxies unless explicitly requested.",
            ],
            "endpoint_hints": [
                "For VIX level/index variables, prefer Yahoo chart ticker ^VIX.",
                "For crude oil, prefer Yahoo chart ticker CL=F.",
                "For broad dollar index, prefer Yahoo chart ticker DX-Y.NYB or DX=F.",
                "For FRED CSV, use https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES_ID.",
            ],
        }

    def _collector_spec_from_payload(self, req: DataRequest, spec_payload: dict, rank: int) -> GeneratedCollectorSpec:
        return GeneratedCollectorSpec(
            variable_name=req.variable_name,
            source_description=str(spec_payload.get("source_description", "")),
            allowed_domains=list(spec_payload.get("allowed_domains", [])),
            python_code=str(spec_payload.get("python_code", "")),
            expected_output_columns=list(spec_payload.get("expected_output_columns", ["date", req.variable_name])),
            safety_notes=list(spec_payload.get("safety_notes", [])),
            execution_enabled=False,
            candidate_rank=int(spec_payload.get("candidate_rank", rank) or rank),
            source_probe=str(spec_payload.get("source_probe", "")),
            data_quality_standard=list(spec_payload.get("data_quality_standard", [])),
        )

    def _save_generated_collector_candidate(self, spec: GeneratedCollectorSpec) -> None:
        save_generated_collector_artifact(self.output_dir, spec)
        out_dir = self.output_dir / "generated_collectors"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"{spec.variable_name}_candidate_{spec.candidate_rank}"
        write_json(out_dir / f"{suffix}.json", to_dict(spec))
        (out_dir / f"{suffix}.py").write_text(spec.python_code, encoding="utf-8")

    def _build_prompt(
        self,
        req: DataRequest,
        available_features: set[str],
        data_mode: str,
        discovered_candidates: list[dict] | None = None,
        feature_catalog: dict[str, dict[str, object]] | None = None,
    ) -> str:
        candidate_preview = (discovered_candidates or [])[:90]
        available_feature_catalog = feature_catalog or {}
        task = self._task_prompt_blocks()
        registered_catalog = self._registered_catalog_for_task()
        generated_fallback_instruction = ""
        if self.force_generate and self.task_name == "rice" and req.variable_name in {"global_rice_price_return", "global_rice_price_jpy_return"}:
            generated_fallback_instruction = (
                "Important fallback instruction: this rice global-price variable has a registered collector, "
                "but the deterministic FRED collector may fail in the current network. For this request, "
                "prefer action=\"generate_collector\" using the discovered FRED or World Bank candidates; "
                "do not simply return use_registered_feature.\n"
            )
        return f"""
{task["task_line"]}
Data mode: {data_mode}
Force generated collector when no safe mapping exists: {self.force_generate}
{generated_fallback_instruction}
Registered features/collectors: {sorted(registered_catalog.keys())}
Registered feature semantic catalog:
{json.dumps(registered_catalog, ensure_ascii=False, indent=2)}
Known aliases: {ALIASES}
Currently collected and validated features: {sorted(available_features)}
Currently collected feature catalog with provenance/time-axis information:
{json.dumps(available_feature_catalog, ensure_ascii=False, indent=2)}

DataRequest:
{json.dumps(to_dict(req), ensure_ascii=False, indent=2)}

Real discovered source candidates from trusted/public catalogs and official pages:
{json.dumps(candidate_preview, ensure_ascii=False, indent=2)}

First, do a semantic/proxy matching stage before considering new data collection:
1. Compare the DataRequest variable name, economic meaning, transformation, preferred frequency,
   and expected direction against:
   - currently collected feature catalog,
   - registered feature semantic catalog,
   - known aliases.
2. If an existing feature is an exact or acceptable proxy, return action="use_registered_feature".
3. This semantic match can be approximate, but it must be explicit and conservative.
   Examples:
{chr(10).join("   - " + str(x) for x in task["examples"])}
4. If using a proxy, explain the proxy difference and include a warning.
5. Only return use_registered_feature when canonical_variable_name is one of the registered
   features or currently collected features. Do not hallucinate a new canonical feature.

If no safe mapping exists, propose generated collector specs.
If "Force generated collector" is true, do not return pending unless the request is clearly impossible
or unsafe after considering the source_candidates and public endpoint hints.

Data discovery workflow you must follow before writing collector code:
1. First inspect the real discovered source candidates above. Prefer these candidates over invented sources.
{chr(10).join(str(i + 2) + ". " + str(x) for i, x in enumerate(task["workflow_extra"]))}
3. List 2-3 plausible public data sources/endpoints, including exact domains and why each could contain the variable.
4. For each source, state a source_probe: what the code will request and what fields/columns it will inspect.
5. Define the data quality standard before coding: required columns, date column semantics, available_date rule,
   frequency, minimum coverage, missing-rate threshold, transformation, and no-lookahead condition.
6. Write up to 3 collector candidates, ordered by reliability. Prefer official/FRED/central-bank sources for macro
   series and Yahoo chart only for market prices/indexes that Yahoo actually serves.
7. If a source is uncertain, the collector code must inspect the returned schema and raise a clear ValueError instead
   of assuming nonexistent columns.

Task-specific proxy preference rules:
{chr(10).join("- " + str(x) for x in task["proxy_rules"])}
- Do not choose paid/proprietary sources unless there is a public endpoint candidate.

If you propose generated_collector.python_code, it must be complete executable Python code:
- define exactly: def collect(start: str, end: str):
- return a pandas DataFrame
- include columns: date, {req.variable_name}
- preferably include available_date; if release_date is known, include release_date too
- use only pandas, numpy, requests, datetime, io, json, math, re
- requests.get must include timeout
- no placeholders, no pass, no undefined helper functions
- no example.com, fake domains, paid/proprietary APIs, or API-key-dependent endpoints
- no file system access
- do not use future information: available_date must be the date when the value is known to a forecaster
- include schema checks: verify required payload keys/CSV columns exist before building the feature
- fail loudly with ValueError when the endpoint response does not contain the expected fields

For FRED-like CSV sources, use requests.get(url, timeout=20), io.StringIO, pandas.read_csv.
For market daily data, available_date can equal date.
For macro data without release dates, use conservative available_date = date + an explicit lag.

Public endpoint hints:
{chr(10).join("- " + str(x) for x in task["endpoint_hints"])}

If you cannot provide a real executable public-source collector, return action="pending"
instead of inventing a placeholder collector.

Return JSON:
{{
  "action": "use_registered_feature | generate_collector | pending",
  "canonical_variable_name": "registered feature or null",
  "explanation": "...",
  "match_type": "exact | alias | semantic_proxy | none",
  "match_confidence": 0.0,
  "proxy_difference": "empty if exact; otherwise explain semantic/unit/transformation difference",
  "proxy_acceptable": true,
  "source_discovery": [
    "candidate source 1: exact endpoint/domain, expected fields, why it is plausible",
    "candidate source 2: ..."
  ],
  "data_quality_standard": [
    "date column must be parsed to datetime",
    "available_date must be <= prediction date after alignment",
    "missing_rate should be < 0.50 after alignment",
    "..."
  ],
  "warnings": ["..."],
  "generated_collectors": [
  {{
    "candidate_rank": 1,
    "source_description": "...",
    "allowed_domains": ["example.com"],
    "source_probe": "GET ... and inspect fields ...",
    "data_quality_standard": ["required columns ...", "available_date rule ..."],
    "python_code": "import pandas as pd\nimport requests\nfrom io import StringIO\n\ndef collect(start: str, end: str):\n    url = '...'\n    r = requests.get(url, timeout=20)\n    r.raise_for_status()\n    df = pd.read_csv(StringIO(r.text))\n    # parse dates, build {req.variable_name}, build available_date\n    return df[['date', '{req.variable_name}', 'available_date']]\n",
    "expected_output_columns": ["date", "{req.variable_name}", "available_date"],
    "safety_notes": ["..."]
  }}
  ]
}}
""".strip()

    def _semantic_match_warnings(self, payload: dict) -> list[str]:
        warnings: list[str] = []
        match_type = str(payload.get("match_type", "") or "")
        if match_type and match_type not in {"exact", "alias", "none"}:
            warnings.append(f"LLM semantic match type: {match_type}")
        confidence = payload.get("match_confidence", None)
        if confidence is not None:
            warnings.append(f"LLM semantic match confidence: {confidence}")
        proxy_difference = str(payload.get("proxy_difference", "") or "")
        if proxy_difference:
            warnings.append(f"Proxy difference: {proxy_difference}")
        if payload.get("proxy_acceptable", True) is False:
            warnings.append("LLM marked proxy as not fully acceptable; mapping kept only because canonical feature is registered/available.")
        return warnings
