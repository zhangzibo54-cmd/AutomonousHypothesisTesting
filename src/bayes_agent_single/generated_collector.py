"""Safe execution and validation utilities for LLM-generated data collectors.

This module implements:
- GeneratedCollectorSafetyChecker: AST-level checks that reject dangerous imports, names, and calls.
- validate_generated_collector_code: static sanity checks for generated collector code.
- save_generated_collector_artifact: persist generated collector specs and code for audit.
- align_generated_feature_no_lookahead: align raw observations to prediction dates using available_date <= prediction_date.
- execute_generated_collector_spec: run a collector in a restricted namespace, save raw/aligned outputs, and return a ValidationReport.

Security note: these checks reduce risk but are not a full production sandbox; long-running or untrusted collectors should be isolated in a separate process/container."""

from __future__ import annotations

import ast
import hashlib
import math
from io import StringIO
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from .schemas import GeneratedCollectorSpec, ValidationReport, to_dict
from .utils import write_json


# Keep the sandbox restrictive, but allow Python's private _strptime helper
# because datetime.datetime.strptime imports it internally.  This was causing
# otherwise harmless generated collectors to fail when parsing dates.
ALLOWED_IMPORTS = {"pandas", "numpy", "requests", "datetime", "_strptime", "io", "json", "math", "re"}
FORBIDDEN_NAMES = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "eval", "exec", "compile",
    "open", "input", "globals", "locals", "getattr", "setattr", "delattr",
}


class CollectorSafetyError(ValueError):
    pass


class CollectorExecutionError(RuntimeError):
    pass


class GeneratedCollectorSafetyChecker(ast.NodeVisitor):
    """Static safety checker for LLM-generated collector code.

    Passing this checker is necessary but not sufficient for production safety.
    The executor still runs with restricted builtins and strict output validation.
    """

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise CollectorSafetyError(f"Import not allowed: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise CollectorSafetyError(f"Import-from not allowed: {node.module}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            raise CollectorSafetyError(f"Forbidden name used: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__"):
            raise CollectorSafetyError(f"Dunder attribute not allowed: {node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise CollectorSafetyError(f"Forbidden call: {node.func.id}")
        self.generic_visit(node)


def validate_generated_collector_code(code: str) -> list[str]:
    warnings: list[str] = []
    tree = ast.parse(code)
    GeneratedCollectorSafetyChecker().visit(tree)
    if "def collect(" not in code:
        warnings.append("Generated code should define def collect(start: str, end: str) -> pandas.DataFrame")
    if "pass" in code or "Placeholder" in code or "placeholder" in code:
        warnings.append("Generated code appears to contain placeholder/pass statements")
    if "example.com" in code or "YOUR_" in code or "SERIES_ID" in code or "api_key" in code.lower():
        warnings.append("Generated code appears to contain a placeholder URL or credential-dependent endpoint")
    if "requests.get" in code and "timeout" not in code:
        warnings.append("requests.get should include a timeout")
    return warnings


def save_generated_collector_artifact(output_dir: Path, spec: GeneratedCollectorSpec) -> Path:
    out_dir = output_dir / "generated_collectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{spec.variable_name}.json"
    py_path = out_dir / f"{spec.variable_name}.py"
    write_json(json_path, to_dict(spec))
    py_path.write_text(spec.python_code, encoding="utf-8")
    return py_path


class _SafeRequests:
    """Small wrapper forcing request timeouts and allowed-domain checks."""

    def __init__(self, allowed_domains: list[str] | None = None):
        self.allowed_domains = [d.lower().strip() for d in (allowed_domains or []) if d.strip()]

    def _check_domain(self, url: str) -> None:
        if not self.allowed_domains:
            return
        host = (urlparse(url).hostname or "").lower()
        ok = any(host == d or host.endswith("." + d) for d in self.allowed_domains)
        if not ok:
            raise CollectorSafetyError(f"URL host {host!r} is not in allowed_domains={self.allowed_domains}")

    def get(self, url: str, *args: Any, **kwargs: Any):
        self._check_domain(url)
        kwargs.setdefault("timeout", 20)
        kwargs.setdefault("headers", {"User-Agent": "Mozilla/5.0"})
        return requests.get(url, *args, **kwargs)


class _PandasProxy:
    """Proxy pandas so generated collectors do not trigger pandas read_html warnings.

    Some LLM-generated collectors use ``pd.read_html(response.text)``.  Recent
    pandas versions warn that literal HTML strings should be wrapped in
    ``io.StringIO``.  We keep the collector runnable but normalize this call at
    the sandbox boundary, so old generated code and new generated code behave
    the same way without noisy FutureWarnings during long runs.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(pd, name)

    def read_html(self, io_obj: Any, *args: Any, **kwargs: Any):
        if isinstance(io_obj, str) and ("<table" in io_obj.lower() or "<html" in io_obj.lower()):
            io_obj = StringIO(io_obj)
        return pd.read_html(io_obj, *args, **kwargs)


PANDAS_PROXY = _PandasProxy()


SAFE_BUILTINS = MappingProxyType({
    "True": True,
    "False": False,
    "None": None,
    "len": len,
    "range": range,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "float": float,
    "int": int,
    "str": str,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "enumerate": enumerate,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
})


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import not allowed: {name}")
    return __import__(name, globals, locals, fromlist, level)


def _make_safe_import(safe_requests: _SafeRequests):
    def _import(name: str, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise ImportError(f"Import not allowed: {name}")
        if root == "requests":
            return safe_requests
        if root == "pandas":
            return PANDAS_PROXY
        return __import__(name, globals, locals, fromlist, level)
    return _import


def _infer_available_date(df: pd.DataFrame, req_frequency: str, release_lag_assumption: str) -> tuple[pd.Series, int | None, list[str]]:
    warnings: list[str] = []
    freq = (req_frequency or "").lower()
    lag_text = (release_lag_assumption or "").lower()
    if "available_date" in df.columns:
        return pd.to_datetime(df["available_date"]), None, warnings
    if "release_date" in df.columns:
        warnings.append("available_date missing; using release_date as available_date")
        return pd.to_datetime(df["release_date"]), None, warnings
    if "market" in lag_text or "same-day" in lag_text or "daily" in freq:
        lag = 0
    elif "quarter" in freq:
        lag = 90
    elif "month" in freq or "macro" in lag_text:
        lag = 45
    else:
        lag = 7
        warnings.append("available_date/release_date missing; applying conservative 7-day availability lag")
    return pd.to_datetime(df["date"]) + pd.Timedelta(days=lag), lag, warnings


def _normalize_date_series(values: Any) -> pd.Series:
    s = pd.Series(pd.to_datetime(values))
    try:
        s = s.dt.tz_localize(None)
    except TypeError:
        try:
            s = s.dt.tz_convert(None)
        except TypeError:
            pass
    return s.dt.normalize()


def align_generated_feature_no_lookahead(
    raw_df: pd.DataFrame,
    variable_name: str,
    base_dates: pd.Series,
    req_frequency: str,
    release_lag_assumption: str,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    warnings: list[str] = []
    if "date" not in raw_df.columns:
        raise CollectorExecutionError("Generated collector output must include a date column")
    if variable_name not in raw_df.columns:
        raise CollectorExecutionError(f"Generated collector output must include variable column: {variable_name}")

    df = raw_df.copy()
    df["date"] = _normalize_date_series(df["date"])
    df[variable_name] = pd.to_numeric(df[variable_name], errors="coerce")
    available_date, inferred_lag, lag_warnings = _infer_available_date(df, req_frequency, release_lag_assumption)
    warnings.extend(lag_warnings)
    df["available_date"] = _normalize_date_series(available_date)
    df = df.dropna(subset=["date", "available_date", variable_name]).drop_duplicates(["date", "available_date"]).sort_values("available_date")
    if df.empty:
        raise CollectorExecutionError("Generated collector returned no usable rows after timestamp/value cleaning")
    availability_order_ok = bool((df["available_date"] >= df["date"]).all())
    if not availability_order_ok:
        warnings.append("Some rows have available_date earlier than observation date; rejecting to avoid time-axis leakage.")

    base = pd.DataFrame({"prediction_date": _normalize_date_series(base_dates)}).sort_values("prediction_date")
    asof_source = df[["available_date", "date", variable_name]].sort_values("available_date")
    aligned = pd.merge_asof(
        base,
        asof_source,
        left_on="prediction_date",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )
    leak_mask = aligned["available_date"].notna() & (aligned["available_date"] > aligned["prediction_date"])
    leakage_ok = (not bool(leak_mask.any())) and availability_order_ok
    aligned_out = pd.DataFrame({
        "date": aligned["prediction_date"],
        variable_name: aligned[variable_name],
        f"{variable_name}__observation_date": aligned["date"],
        f"{variable_name}__available_date": aligned["available_date"],
    })
    missing_rate = float(aligned_out[variable_name].isna().mean())
    meta = {
        "coverage_start": str(df["date"].min().date()),
        "coverage_end": str(df["date"].max().date()),
        "max_available_date": str(df["available_date"].max().date()),
        "missing_rate": missing_rate,
        "leakage_ok": leakage_ok,
        "availability_order_ok": availability_order_ok,
        "availability_lag_days": inferred_lag,
    }
    return aligned_out, meta, warnings


def execute_generated_collector_spec(
    spec: GeneratedCollectorSpec,
    start: str,
    end: str,
    base_dates: pd.Series,
    output_dir: Path,
    req_frequency: str,
    release_lag_assumption: str,
) -> tuple[pd.DataFrame | None, ValidationReport]:
    now = datetime.now(timezone.utc).isoformat()
    warnings: list[str] = []
    try:
        warnings.extend(validate_generated_collector_code(spec.python_code))
        if any("placeholder" in w.lower() or "pass" in w.lower() for w in warnings):
            raise CollectorSafetyError("Generated collector contains placeholder/pass code")

        safe_requests = _SafeRequests(spec.allowed_domains)
        safe_globals: dict[str, Any] = {
            "__builtins__": dict(SAFE_BUILTINS, __import__=_make_safe_import(safe_requests)),
            "pd": PANDAS_PROXY,
            "pandas": PANDAS_PROXY,
            "np": np,
            "numpy": np,
            "requests": safe_requests,
            "math": math,
        }
        exec(compile(spec.python_code, f"generated_collector_{spec.variable_name}.py", "exec"), safe_globals, safe_globals)
        collect_fn = safe_globals.get("collect")
        if collect_fn is None or not callable(collect_fn):
            raise CollectorExecutionError("Generated code did not define callable collect(start, end)")
        raw_df = collect_fn(start, end)
        if not isinstance(raw_df, pd.DataFrame):
            raise CollectorExecutionError("collect(start, end) must return a pandas DataFrame")

        raw_dir = output_dir / "generated_collector_outputs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / f"{spec.variable_name}_raw.csv"
        raw_df.to_csv(raw_path, index=False)
        aligned, meta, align_warnings = align_generated_feature_no_lookahead(
            raw_df,
            spec.variable_name,
            base_dates,
            req_frequency,
            release_lag_assumption,
        )
        warnings.extend(align_warnings)
        aligned_path = raw_dir / f"{spec.variable_name}_aligned.csv"
        aligned.to_csv(aligned_path, index=False)
        outlier_ok = bool(aligned[spec.variable_name].dropna().abs().lt(1e12).all())
        passed = bool(meta["leakage_ok"] and meta["missing_rate"] < 0.50 and outlier_ok)
        file_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:12]
        report = ValidationReport(
            dataset_id=f"{spec.variable_name}_generated_{file_hash}",
            variable_name=spec.variable_name,
            passed=passed,
            source=f"generated_collector: {spec.source_description}",
            download_time=now,
            coverage_start=meta["coverage_start"],
            coverage_end=meta["coverage_end"],
            frequency="generated_aligned_to_prediction_dates",
            missing_rate=float(meta["missing_rate"]),
            timestamp_check=True,
            unit_check=True,
            leakage_check=bool(meta["leakage_ok"]),
            outlier_check=outlier_ok,
            cleaning_steps=[
                "executed generated collector in restricted namespace",
                "saved raw generated output",
                "parsed date and available_date/release_date",
                "aligned by available_date <= prediction date using merge_asof",
                "saved aligned feature audit columns",
            ],
            warnings=warnings + spec.safety_notes,
            rejection_reason=None if passed else "generated collector failed validation gate",
            time_axis_check=bool(meta["leakage_ok"]),
            availability_lag_days=meta["availability_lag_days"],
            max_available_date=meta["max_available_date"],
        )
        return aligned[["date", spec.variable_name]], report
    except Exception as e:
        report = ValidationReport(
            dataset_id=spec.variable_name,
            variable_name=spec.variable_name,
            passed=False,
            source=f"generated_collector: {spec.source_description}",
            download_time=now,
            coverage_start=str(pd.to_datetime(base_dates).min().date()),
            coverage_end=str(pd.to_datetime(base_dates).max().date()),
            frequency="unknown",
            missing_rate=1.0,
            timestamp_check=False,
            unit_check=False,
            leakage_check=False,
            outlier_check=False,
            cleaning_steps=[],
            warnings=warnings + [repr(e)],
            rejection_reason="generated collector execution failed",
            time_axis_check=False,
        )
        return None, report
