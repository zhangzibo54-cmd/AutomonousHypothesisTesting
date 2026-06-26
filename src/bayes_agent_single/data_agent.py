"""Validated feature-store and data-acquisition gate for the evolution runner.

This module implements:
- FeatureStore: owns the base prediction dataframe, validated feature catalog, caches, and all feature-collection gates.
- FeatureStore.ensure_features: collect missing variables only through registered collectors or LLM-planned generated collectors.
- FeatureStore.ensure_derived_features: build safe deterministic derived variables such as past lags and reject unknown features without a data request.
- FeatureStore.build_dataset: assemble the final modeling dataframe for one node after all feature validation has passed.

Design rule: LLMs may request or propose data, but only FeatureStore can mark a feature as validated and make it available to model evaluation."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from .schemas import DataRequest, ValidationReport
from .llm_data_planner import RuleBasedDataPlanner
from .generated_collector import execute_generated_collector_spec
try:
    from .real_collectors import collect_real_market_feature, make_real_usdjpy_dataset
except Exception:  # keep mock mode usable even if optional real collectors fail to import
    collect_real_market_feature = None
    make_real_usdjpy_dataset = None
try:
    from .rice_collectors import collect_real_rice_feature, make_real_rice_dataset, write_rice_source_reference, collect_rice_objective_feature_bundle
except Exception:
    collect_real_rice_feature = None
    make_real_rice_dataset = None
    write_rice_source_reference = None
    collect_rice_objective_feature_bundle = None


class FeatureStore:
    """Stores validated features. New collection happens only through ensure_features()."""

    def __init__(
        self,
        output_dir: Path,
        horizon: int = 20,
        n_days: int = 900,
        seed: int = 7,
        data_mode: str = "mock",
        start: str = "2018-01-01",
        end: str = "2025-12-31",
        data_planner=None,
        execute_generated_collectors: bool = False,
        task_name: str = "usdjpy",
        target_mode: str = "forecast_return",
    ):
        self.output_dir = output_dir
        self.horizon = horizon
        self.n_days = n_days
        self.seed = seed
        self.data_mode = data_mode
        self.start = start
        self.end = end
        self.task_name = task_name
        self.target_mode = target_mode
        self.raw_dir = output_dir / "raw_data"
        self.cache_dir = output_dir / "validated_cache"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.df = self._make_real_base_dataset() if data_mode == "real" else self._make_base_dataset()
        self.validated_features = {"usd_jpy_momentum"}
        self.collection_log: list[str] = []
        self.feature_catalog: dict[str, dict[str, object]] = {}
        self.data_planner = data_planner or RuleBasedDataPlanner(output_dir=output_dir)
        self.execute_generated_collectors = execute_generated_collectors
        self._initialize_feature_catalog()

    def _make_real_base_dataset(self) -> pd.DataFrame:
        if self.task_name == "rice":
            if make_real_rice_dataset is None:
                raise RuntimeError("rice collectors are unavailable")
            return make_real_rice_dataset(self.start, self.end, horizon=self.horizon, output_dir=self.output_dir, target_mode=self.target_mode)
        if make_real_usdjpy_dataset is None:
            raise RuntimeError("real collectors are unavailable")
        return make_real_usdjpy_dataset(self.start, self.end, self.horizon)

    def _make_base_dataset(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range("2018-01-01", periods=self.n_days)
        rate_spread = np.zeros(len(dates))
        oil_return = np.zeros(len(dates))
        vix_change = np.zeros(len(dates))
        dxy_return = np.zeros(len(dates))
        equity_market_return = np.zeros(len(dates))
        gold_price_change = np.zeros(len(dates))
        for t in range(1, len(dates)):
            rate_spread[t] = 0.98 * rate_spread[t - 1] + rng.normal(0, 0.03)
            oil_return[t] = 0.15 * oil_return[t - 1] + rng.normal(0, 0.012)
            vix_change[t] = 0.10 * vix_change[t - 1] + rng.normal(0, 0.025)
            dxy_return[t] = 0.20 * dxy_return[t - 1] + rng.normal(0, 0.006)
            equity_market_return[t] = 0.12 * equity_market_return[t - 1] + rng.normal(0, 0.010)
            gold_price_change[t] = 0.10 * gold_price_change[t - 1] + rng.normal(0, 0.008)
        ret = (
            0.001
            + 0.0045 * rate_spread
            - 0.020 * oil_return
            + 0.006 * dxy_return
            - 0.004 * vix_change
            + 0.003 * equity_market_return
            + 0.002 * gold_price_change
            + rng.normal(0, 0.010, len(dates))
        )
        log_s = np.log(110.0) + np.cumsum(ret)
        s = np.exp(log_s)
        df = pd.DataFrame({"date": dates, "usd_jpy": s})
        df["log_usd_jpy"] = np.log(df["usd_jpy"])
        df["usd_jpy_momentum"] = df["log_usd_jpy"].diff(5).fillna(0.0)
        # Hidden oracle columns. These simulate external data not available until collected.
        df["_us_jp_rate_spread"] = rate_spread
        df["_us_interest_rate"] = 2.0 + 0.5 * rate_spread
        df["_japan_interest_rate"] = 0.5 - 0.5 * rate_spread
        df["_us_interest_rate_diff"] = df["_us_interest_rate"] - df["_japan_interest_rate"]
        df["_oil_return"] = oil_return
        df["_vix_change"] = vix_change
        df["_dxy_return"] = dxy_return
        df["_equity_market_return"] = equity_market_return
        df["_gold_price_change"] = gold_price_change
        df["target"] = df["log_usd_jpy"].shift(-self.horizon) - df["log_usd_jpy"]
        return df.dropna().reset_index(drop=True)

    @property
    def available_features(self) -> set[str]:
        """Return feature columns that have passed validation and exist in df."""
        return set(f for f in self.validated_features if f in self.df.columns)

    def _initialize_feature_catalog(self) -> None:
        """Create an auditable catalog for data that is already available.

        The catalog is intentionally separate from posterior/evidence. It is only
        provenance and time-axis documentation for collected/validated features.
        """
        if self.task_name == "rice":
            if write_rice_source_reference is not None and self.data_mode == "real":
                try:
                    write_rice_source_reference(self.output_dir)
                except Exception as e:
                    self.collection_log.append(f"rice source reference write failed: {e!r}")
            if self.target_mode in {"price_level", "raw_price_level", "next_log_price_level"}:
                # In hypothesis/explanation mode, do not expose rice-price-derived
                # variables as candidate causes. Objective variables are preloaded
                # later from market/macro sources.
                self.validated_features = set()
                self.feature_catalog = {}
                self._write_feature_catalog()
                return
            if "rice_price_momentum" not in self.df.columns:
                raise RuntimeError("rice task requires rice_price_momentum in base dataset")
            self.validated_features = {"rice_price_momentum"}
            self.feature_catalog = {
                "rice_price_momentum": {
                    "variable_name": "rice_price_momentum",
                    "description": "Lagged one-month log change of MAFF all-brand average rice relative transaction price.",
                    "economic_meaning": "Autoregressive persistence / short-term rice price momentum baseline.",
                    "collection_mode": "base_feature",
                    "source": "MAFF rice relative transaction price / quantity CSVs",
                    "frequency": "monthly",
                    "coverage_start": str(self.df["date"].min().date()),
                    "coverage_end": str(self.df["date"].max().date()),
                    "transformation": "log_rice_price[t] - log_rice_price[t-1]",
                    "release_lag_assumption": "MAFF monthly data; conservative 30-day availability lag for external features",
                    "leakage_check": True,
                    "time_axis_check": True,
                    "missing_rate": float(self.df["rice_price_momentum"].isna().mean()),
                    "validation_passed": True,
                    "rejection_reason": None,
                }
            }
            self._write_feature_catalog()
            return

        self.feature_catalog = {
            "usd_jpy_momentum": {
                "variable_name": "usd_jpy_momentum",
                "description": "Five-business-day lagged log momentum of USD/JPY, derived only from historical USD/JPY values.",
                "economic_meaning": "Short-term exchange-rate persistence / momentum baseline.",
                "collection_mode": "base_feature",
                "source": "derived from base USD/JPY series",
                "frequency": "business_day",
                "coverage_start": str(self.df["date"].min().date()),
                "coverage_end": str(self.df["date"].max().date()),
                "transformation": "log_usd_jpy[t] - log_usd_jpy[t-5]",
                "release_lag_assumption": "uses only lagged market prices available before or at prediction date",
                "leakage_check": True,
                "time_axis_check": True,
                "missing_rate": float(self.df["usd_jpy_momentum"].isna().mean()),
                "validation_passed": True,
                "rejection_reason": None,
            }
        }
        self._write_feature_catalog()

    def _record_feature_catalog(
        self,
        req: DataRequest,
        report: ValidationReport,
        collection_mode: str,
        canonical_variable_name: str | None = None,
    ) -> None:
        if not report.passed:
            return
        name = req.variable_name
        self.feature_catalog[name] = {
            "variable_name": name,
            "canonical_variable_name": canonical_variable_name,
            "description": req.economic_meaning,
            "economic_meaning": req.economic_meaning,
            "collection_mode": collection_mode,
            "source": report.source,
            "dataset_id": report.dataset_id,
            "frequency": report.frequency,
            "coverage_start": report.coverage_start,
            "coverage_end": report.coverage_end,
            "transformation": req.transformation,
            "release_lag_assumption": req.release_lag_assumption,
            "expected_direction": req.expected_direction,
            "leakage_risk": req.leakage_risk,
            "leakage_check": report.leakage_check,
            "time_axis_check": report.time_axis_check,
            "availability_lag_days": report.availability_lag_days,
            "max_available_date": report.max_available_date,
            "missing_rate": report.missing_rate,
            "validation_passed": report.passed,
            "cleaning_steps": report.cleaning_steps,
            "warnings": report.warnings,
            "rejection_reason": report.rejection_reason,
        }
        self._write_feature_catalog()

    def _write_feature_catalog(self) -> None:
        json_path = self.output_dir / "collected_features.json"
        md_path = self.output_dir / "collected_features.md"
        json_path.write_text(json.dumps(self.feature_catalog, ensure_ascii=False, indent=2), encoding="utf-8")

        lines = [
            "# Collected and Validated Features",
            "",
            "This file is an audit catalog of features currently available to the agent.",
            "A feature appearing here means it passed the current validation gate; it does not imply causal validity.",
            "",
            "| variable | mode | source | frequency | coverage | missing | leakage check | time-axis check | description |",
            "|---|---|---|---|---|---:|---:|---:|---|",
        ]
        for name, item in sorted(self.feature_catalog.items()):
            coverage = f"{item.get('coverage_start', '')} to {item.get('coverage_end', '')}"
            desc = str(item.get("description", "")).replace("|", "\\|")
            source = str(item.get("source", "")).replace("|", "\\|")
            lines.append(
                f"| `{name}` | {item.get('collection_mode', '')} | {source} | {item.get('frequency', '')} | "
                f"{coverage} | {float(item.get('missing_rate', 0.0)):.4f} | "
                f"{item.get('leakage_check', False)} | {item.get('time_axis_check', False)} | {desc} |"
            )
        lines.extend([
            "",
            "## Time-axis rule",
            "",
            "For generated collectors, raw rows are aligned with `merge_asof` using `available_date <= prediction_date`.",
            "The aligned audit CSV keeps observation and availability columns so future-function leakage can be inspected.",
        ])
        md_path.write_text("\n".join(lines), encoding="utf-8")

    def ensure_features(self, requests: list[DataRequest]) -> list[ValidationReport]:
        """Collect only features that are requested and missing."""
        reports: list[ValidationReport] = []
        for req in requests:
            if req.variable_name in self.available_features:
                continue
            try:
                plan = self.data_planner.plan(
                    req,
                    self.available_features,
                    self.data_mode,
                    feature_catalog=self.feature_catalog,
                )
            except TypeError:
                # Backward compatibility for custom planners with the old signature.
                plan = self.data_planner.plan(req, self.available_features, self.data_mode)
            self.data_planner.save()
            collector_candidates = list(plan.generated_collectors)
            if not collector_candidates and plan.generated_collector is not None:
                collector_candidates = [plan.generated_collector]
            if plan.action == "generate_collector" and collector_candidates:
                if self.execute_generated_collectors:
                    for spec in sorted(collector_candidates, key=lambda s: s.candidate_rank):
                        aligned_df, generated_report = execute_generated_collector_spec(
                            spec=spec,
                            start=self.start,
                            end=self.end,
                            base_dates=self.df["date"],
                            output_dir=self.output_dir,
                            req_frequency=req.preferred_frequency,
                            release_lag_assumption=req.release_lag_assumption,
                        )
                        generated_report.warnings = [
                            f"candidate_rank={spec.candidate_rank}",
                            f"source_probe={spec.source_probe}",
                            *generated_report.warnings,
                        ]
                        reports.append(generated_report)
                        if generated_report.passed and aligned_df is not None:
                            if req.variable_name in self.df.columns and req.variable_name not in self.validated_features:
                                self.df = self.df.drop(columns=[req.variable_name])
                            self.df = self.df.merge(aligned_df, on="date", how="left")
                            self.validated_features.add(req.variable_name)
                            self.collection_log.append(
                                f"executed generated collector candidate {spec.candidate_rank} for {req.variable_name}"
                            )
                            self._save_validated_cache(req.variable_name, generated_report)
                            self._record_feature_catalog(req, generated_report, "llm_generated_collector_executed")
                            break
                    continue
                reports.append(ValidationReport(
                    dataset_id=req.variable_name,
                    variable_name=req.variable_name,
                    passed=False,
                    source="generated_collector_not_executed",
                    download_time=datetime.now(timezone.utc).isoformat(),
                    coverage_start=str(self.df["date"].min().date()),
                    coverage_end=str(self.df["date"].max().date()),
                    frequency="unknown",
                    missing_rate=1.0,
                    timestamp_check=False,
                    unit_check=False,
                    leakage_check=False,
                    outlier_check=False,
                    cleaning_steps=["generated collector saved but execution disabled"],
                    warnings=["Run with --execute-generated-collectors to execute generated collector code."],
                    rejection_reason="generated collector execution disabled",
                    time_axis_check=False,
                ))
                continue
            if plan.action == "use_registered_feature" and plan.canonical_variable_name:
                canonical = plan.canonical_variable_name
                if canonical != req.variable_name:
                    canonical_req = DataRequest(
                        variable_name=canonical,
                        economic_meaning=req.economic_meaning,
                        preferred_frequency=req.preferred_frequency,
                        required_start_date=req.required_start_date,
                        required_end_date=req.required_end_date,
                        source_candidates=req.source_candidates,
                        transformation=req.transformation,
                        release_lag_assumption=req.release_lag_assumption,
                        expected_direction=req.expected_direction,
                        leakage_risk=req.leakage_risk,
                        validation_requirements=req.validation_requirements,
                    )
                    canonical_reports = self.ensure_features([canonical_req])
                    reports.extend(canonical_reports)
                    if canonical in self.available_features:
                        self.df[req.variable_name] = self.df[canonical]
                        self.validated_features.add(req.variable_name)
                        alias_report = ValidationReport(
                            dataset_id=f"{req.variable_name}_alias_{canonical}",
                            variable_name=req.variable_name,
                            passed=True,
                            source=f"alias of registered feature {canonical}",
                            download_time=datetime.now(timezone.utc).isoformat(),
                            coverage_start=str(self.df["date"].min().date()),
                            coverage_end=str(self.df["date"].max().date()),
                            frequency="same_as_canonical",
                            missing_rate=float(self.df[req.variable_name].isna().mean()),
                            timestamp_check=True,
                            unit_check=True,
                            leakage_check=True,
                            outlier_check=True,
                            cleaning_steps=[f"mapped by data planner: {req.variable_name} -> {canonical}"],
                            warnings=[plan.explanation],
                            rejection_reason=None,
                        )
                        reports.append(alias_report)
                        self._save_validated_cache(req.variable_name, alias_report)
                        self._record_feature_catalog(req, alias_report, "alias_of_validated_feature", canonical_variable_name=canonical)
                    else:
                        reports.append(ValidationReport(
                            dataset_id=req.variable_name,
                            variable_name=req.variable_name,
                            passed=False,
                            source="data_planner_alias",
                            download_time=datetime.now(timezone.utc).isoformat(),
                            coverage_start=str(self.df["date"].min().date()),
                            coverage_end=str(self.df["date"].max().date()),
                            frequency="unknown",
                            missing_rate=1.0,
                            timestamp_check=False,
                            unit_check=False,
                            leakage_check=False,
                            outlier_check=False,
                            cleaning_steps=[],
                            warnings=[f"Alias target {canonical} could not be collected."],
                            rejection_reason="alias target unavailable",
                        ))
                    continue
            cached_report = self._try_load_cached_feature(req.variable_name)
            if cached_report is not None:
                reports.append(cached_report)
                self.validated_features.add(req.variable_name)
                self._record_feature_catalog(req, cached_report, "validated_cache")
                continue
            report = self._collect_real_feature(req) if self.data_mode == "real" else self._collect_feature(req)
            reports.append(report)
            if report.passed:
                self.validated_features.add(req.variable_name)
                self._save_validated_cache(req.variable_name, report)
                self._record_feature_catalog(
                    req,
                    report,
                    "registered_real_collector" if self.data_mode == "real" else "mock_collector",
                )
            elif req.variable_name in self.df.columns and req.variable_name not in self.validated_features:
                self.df = self.df.drop(columns=[req.variable_name])
        return reports

    def ensure_derived_features(self, feature_names: list[str]) -> list[ValidationReport]:
        """Create safe deterministic derived features requested by a model node.

        This catches LLM mutations such as `usd_jpy_momentum_lag_1` even when the
        LLM forgot to include an explicit DataRequest. Only past-looking lags are
        accepted here; anything else must go through normal data collection.
        """
        reports: list[ValidationReport] = []
        for name in feature_names:
            if name in self.available_features:
                continue
            now = datetime.now(timezone.utc).isoformat()
            lag_match = re.fullmatch(r"(.+)_lag_([1-9][0-9]*)", name)
            if lag_match:
                base_name = lag_match.group(1)
                lag = int(lag_match.group(2))
                if base_name not in self.available_features:
                    reports.append(ValidationReport(
                        dataset_id=name,
                        variable_name=name,
                        passed=False,
                        source="derived_feature",
                        download_time=now,
                        coverage_start=str(self.df["date"].min().date()),
                        coverage_end=str(self.df["date"].max().date()),
                        frequency="business_day",
                        missing_rate=1.0,
                        timestamp_check=True,
                        unit_check=False,
                        leakage_check=False,
                        outlier_check=False,
                        cleaning_steps=[],
                        warnings=[f"Cannot build {name}: base feature {base_name} is not validated."],
                        rejection_reason="derived feature base unavailable",
                        time_axis_check=False,
                    ))
                    continue
                self.df[name] = self.df[base_name].shift(lag)
                missing_rate = float(self.df[name].isna().mean())
                report = ValidationReport(
                    dataset_id=f"{name}_derived_from_{base_name}",
                    variable_name=name,
                    passed=missing_rate < 0.20,
                    source=f"derived lag from {base_name}",
                    download_time=now,
                    coverage_start=str(self.df["date"].min().date()),
                    coverage_end=str(self.df["date"].max().date()),
                    frequency="business_day",
                    missing_rate=missing_rate,
                    timestamp_check=True,
                    unit_check=True,
                    leakage_check=True,
                    outlier_check=True,
                    cleaning_steps=[f"created {lag}-period lag using shift({lag})", "no future values used"],
                    warnings=[],
                    rejection_reason=None if missing_rate < 0.20 else "derived lag missing rate too high",
                    time_axis_check=True,
                    availability_lag_days=lag,
                    max_available_date=str(self.df["date"].max().date()),
                )
                reports.append(report)
                if report.passed:
                    self.validated_features.add(name)
                    req = DataRequest(
                        variable_name=name,
                        economic_meaning=f"{lag}-period lag of validated feature {base_name}.",
                        transformation=f"{base_name}.shift({lag})",
                        release_lag_assumption="strictly lagged derived feature; available before prediction date",
                        expected_direction="unknown",
                        leakage_risk="low: constructed only from past values",
                    )
                    self._save_validated_cache(name, report)
                    self._record_feature_catalog(req, report, "derived_lag_feature", canonical_variable_name=base_name)
                continue

            reports.append(ValidationReport(
                dataset_id=name,
                variable_name=name,
                passed=False,
                source="derived_feature",
                download_time=now,
                coverage_start=str(self.df["date"].min().date()),
                coverage_end=str(self.df["date"].max().date()),
                frequency="unknown",
                missing_rate=1.0,
                timestamp_check=False,
                unit_check=False,
                leakage_check=False,
                outlier_check=False,
                cleaning_steps=[],
                warnings=[f"No data request or safe derived-feature rule exists for {name}."],
                rejection_reason="missing feature without data request",
                time_axis_check=False,
            ))
        return reports

    def _cache_paths(self, name: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{name}.csv", self.cache_dir / f"{name}.validation.json"

    def _try_load_cached_feature(self, name: str) -> ValidationReport | None:
        csv_path, report_path = self._cache_paths(name)
        if not csv_path.exists() or not report_path.exists():
            return None
        try:
            cached = pd.read_csv(csv_path)
            cached["date"] = pd.to_datetime(cached["date"])
            if name not in cached.columns:
                return None
            self.df = self.df.merge(cached[["date", name]], on="date", how="left")
            missing_rate = float(self.df[name].isna().mean())
            self.df[name] = self.df[name].ffill().fillna(0.0)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["download_time"] = datetime.now(timezone.utc).isoformat()
            payload["source"] = payload.get("source", "") + " (cached)"
            payload["missing_rate"] = missing_rate
            payload["passed"] = missing_rate < 0.20
            payload["rejection_reason"] = None if payload["passed"] else "cached feature failed current alignment"
            return ValidationReport(**payload)
        except Exception:
            return None

    def _save_validated_cache(self, name: str, report: ValidationReport) -> None:
        if name not in self.df.columns:
            return
        csv_path, report_path = self._cache_paths(name)
        self.df[["date", name]].to_csv(csv_path, index=False)
        report_path.write_text(json.dumps(report.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")

    def _collect_feature(self, req: DataRequest) -> ValidationReport:
        name = req.variable_name
        now = datetime.now(timezone.utc).isoformat()
        source_col = f"_{name}"
        warnings: list[str] = []
        if source_col not in self.df.columns:
            return ValidationReport(
                dataset_id=name,
                variable_name=name,
                passed=False,
                source="mock_collector",
                download_time=now,
                coverage_start=str(self.df["date"].min().date()),
                coverage_end=str(self.df["date"].max().date()),
                frequency="business_day",
                missing_rate=1.0,
                timestamp_check=True,
                unit_check=False,
                leakage_check=False,
                outlier_check=False,
                cleaning_steps=[],
                warnings=[f"No collector exists for requested variable: {name}"],
                rejection_reason="missing collector",
            )
        self.df[name] = self.df[source_col]
        # Store raw snapshot for provenance. In a real collector this would be raw API/CSV data.
        raw_path = self.raw_dir / f"{name}.csv"
        self.df[["date", name]].to_csv(raw_path, index=False)
        missing_rate = float(self.df[name].isna().mean())
        outlier_ok = bool((self.df[name].abs() < self.df[name].std() * 12 + 1e-12).all())
        passed = missing_rate < 0.05 and outlier_ok
        if "macro" in req.release_lag_assumption.lower() and "conservative" not in req.release_lag_assumption.lower():
            warnings.append("Macro data should include explicit release lag; using conservative warning.")
        file_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:12]
        self.collection_log.append(f"collected {name} from mock_collector hash={file_hash}")
        return ValidationReport(
            dataset_id=f"{name}_{file_hash}",
            variable_name=name,
            passed=passed,
            source="mock_collector_deterministic_synthetic",
            download_time=now,
            coverage_start=str(self.df["date"].min().date()),
            coverage_end=str(self.df["date"].max().date()),
            frequency="business_day",
            missing_rate=missing_rate,
            timestamp_check=True,
            unit_check=True,
            leakage_check=True,
            outlier_check=outlier_ok,
            cleaning_steps=["aligned by business date", "checked missing rate", "checked simple outliers", "recorded raw snapshot"],
            warnings=warnings,
            rejection_reason=None if passed else "failed validation checks",
        )

    def _collect_real_feature(self, req: DataRequest) -> ValidationReport:
        """Collect a requested feature from real external sources.

        This is only called when data_mode == "real" and the requested variable
        is not already in the validated feature set.
        """
        name = req.variable_name
        now = datetime.now(timezone.utc).isoformat()
        if self.task_name == "rice":
            collector_available = collect_real_rice_feature is not None
        else:
            collector_available = collect_real_market_feature is not None
        if not collector_available:
            return ValidationReport(
                dataset_id=name,
                variable_name=name,
                passed=False,
                source="real_collector_import_failed",
                download_time=now,
                coverage_start=str(self.df["date"].min().date()),
                coverage_end=str(self.df["date"].max().date()),
                frequency="business_day",
                missing_rate=1.0,
                timestamp_check=False,
                unit_check=False,
                leakage_check=False,
                outlier_check=False,
                cleaning_steps=[],
                warnings=["real collector module is unavailable"],
                rejection_reason="real collector unavailable",
            )

        try:
            if self.task_name == "rice":
                collected = collect_real_rice_feature(name, self.start, self.end, self.df["date"], output_dir=self.output_dir)
            else:
                collected = collect_real_market_feature(name, self.start, self.end, self.df["date"])
            self.df = self.df.merge(collected.data, on="date", how="left")
            raw_path = self.raw_dir / f"{name}_real.csv"
            collected.data.to_csv(raw_path, index=False)
            missing_rate = float(self.df[name].isna().mean())
            self.df[name] = self.df[name].ffill().fillna(0.0)
            outlier_limit = 1e6 if self.task_name == "rice" and name == "rice_price_level" else 5.0
            outlier_ok = bool((self.df[name].abs() <= outlier_limit).all())
            passed = missing_rate < 0.20 and outlier_ok
            file_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:12]
            self.collection_log.append(f"collected {name} from {collected.source} hash={file_hash}")
            return ValidationReport(
                dataset_id=f"{name}_{file_hash}",
                variable_name=name,
                passed=passed,
                source=collected.source,
                download_time=now,
                coverage_start=str(collected.data["date"].min().date()),
                coverage_end=str(collected.data["date"].max().date()),
                frequency=getattr(collected, "frequency", "business_day_aligned"),
                missing_rate=missing_rate,
                timestamp_check=True,
                unit_check=True,
                leakage_check=True,
                outlier_check=outlier_ok,
                cleaning_steps=[
                    "downloaded external source",
                    "aligned to task prediction dates",
                    "forward-filled market/macro values",
                    "checked missing rate",
                    "recorded raw snapshot",
                ],
                warnings=collected.warnings,
                rejection_reason=None if passed else "failed real-data validation checks",
                availability_lag_days=getattr(collected, "availability_lag_days", None),
                max_available_date=getattr(collected, "max_available_date", None),
            )
        except Exception as e:
            return ValidationReport(
                dataset_id=name,
                variable_name=name,
                passed=False,
                source="real_collector",
                download_time=now,
                coverage_start=str(self.df["date"].min().date()),
                coverage_end=str(self.df["date"].max().date()),
                frequency="unknown",
                missing_rate=1.0,
                timestamp_check=False,
                unit_check=False,
                leakage_check=False,
                outlier_check=False,
                cleaning_steps=[],
                warnings=[repr(e)],
                rejection_reason="real collection failed",
            )

    def build_dataset(self, features: list[str]) -> pd.DataFrame:
        """Assemble a modeling dataframe only from validated feature columns.

        Evaluation code calls this after data validation.  Missing or unvalidated
        features raise an error so a node cannot silently use hallucinated,
        pending, or leakage-prone data.
        """
        missing = [f for f in features if f not in self.available_features]
        if missing:
            raise ValueError(f"Features are not validated/available: {missing}")
        cols = ["date", "target"] + features
        return self.df[cols].dropna().reset_index(drop=True)

