"""Registered real-market and macro collectors for USD/JPY experiments.

This module implements:
- Yahoo/FRED/Treasury/BOJ collection helpers for market and macro features.
- collect_real_market_feature: registered feature dispatcher used by FeatureStore.
- make_real_usdjpy_dataset: construct the base USD/JPY dataset and fixed-horizon target.

Registered collectors are preferred over LLM-generated collectors because their source and transformation logic are known in advance."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests


@dataclass
class CollectedSeries:
    name: str
    data: pd.DataFrame
    source: str
    warnings: list[str]
    frequency: str = "business_day_aligned"
    availability_lag_days: int | None = None
    max_available_date: str | None = None


class CollectorError(RuntimeError):
    pass


def _get_with_retry(url: str, timeout: int = 20, retries: int = 1) -> requests.Response:
    last_error: Exception | None = None
    for _ in range(retries + 1):
        try:
            return requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        except Exception as e:
            last_error = e
    raise CollectorError(f"request failed after retries: {last_error!r}")


def _post_with_retry(url: str, data: dict[str, str] | list[tuple[str, str]], timeout: int = 20, retries: int = 1) -> requests.Response:
    last_error: Exception | None = None
    headers = {"User-Agent": "Mozilla/5.0"}
    for _ in range(retries + 1):
        try:
            return requests.post(url, data=data, timeout=timeout, headers=headers)
        except Exception as e:
            last_error = e
    raise CollectorError(f"post failed after retries: {last_error!r}")


def _safe_pct_return(series: pd.Series) -> pd.Series:
    """Return-like transform that is robust to rare nonpositive futures prices."""
    denom = series.shift(1).abs().replace(0, np.nan)
    out = series.diff() / denom
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)


def _to_unix(date_str: str) -> int:
    d = dt.datetime.fromisoformat(date_str).replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp())


def yahoo_chart_close(ticker: str, start: str, end: str, column_name: str) -> CollectedSeries:
    """Collect daily close from Yahoo chart endpoint using only requests.

    This is intentionally lightweight so the project can run without yfinance.
    """
    period1 = _to_unix(start)
    period2 = _to_unix(end)
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{quote(ticker, safe='')}?period1={period1}&period2={period2}&interval=1d&events=history"
    )
    r = _get_with_retry(url, timeout=20, retries=1)
    if r.status_code != 200:
        raise CollectorError(f"Yahoo request failed for {ticker}: HTTP {r.status_code}")
    payload = r.json()
    result = payload.get("chart", {}).get("result")
    if not result:
        raise CollectorError(f"Yahoo returned no result for {ticker}: {payload.get('chart', {}).get('error')}")
    res = result[0]
    timestamps = res.get("timestamp") or []
    quote_data = res.get("indicators", {}).get("quote", [{}])[0]
    close = quote_data.get("close") or []
    if not timestamps or not close:
        raise CollectorError(f"Yahoo returned empty close series for {ticker}")
    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
    df = pd.DataFrame({"date": dates, column_name: close}).dropna()
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return CollectedSeries(name=column_name, data=df, source=f"Yahoo chart {ticker}", warnings=[])


def fred_csv(series_id: str, column_name: str, start: str | None = None, end: str | None = None) -> CollectedSeries:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    if start:
        url += f"&observation_start={start}"
    if end:
        url += f"&observation_end={end}"
    # FRED can be slow/unavailable in some networks. Keep this short so the
    # agent records a pending data failure instead of blocking the evolution.
    r = _get_with_retry(url, timeout=12, retries=0)
    if r.status_code != 200:
        raise CollectorError(f"FRED request failed for {series_id}: HTTP {r.status_code}")
    df = pd.read_csv(StringIO(r.text))
    if "observation_date" not in df.columns or series_id not in df.columns:
        raise CollectorError(f"Unexpected FRED CSV columns for {series_id}: {list(df.columns)}")
    df = df.rename(columns={"observation_date": "date", series_id: column_name})
    df["date"] = pd.to_datetime(df["date"])
    df[column_name] = pd.to_numeric(df[column_name].replace(".", np.nan), errors="coerce")
    df = df.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return CollectedSeries(name=column_name, data=df, source=f"FRED {series_id}", warnings=[])


def _align_level_to_base_dates(
    series: CollectedSeries,
    column_name: str,
    base_dates: pd.Series,
    *,
    max_staleness_days: int = 45,
) -> pd.DataFrame:
    dates = pd.DataFrame({"date": pd.to_datetime(base_dates).dt.normalize()}).sort_values("date")
    source = series.data[["date", column_name]].copy()
    source["date"] = pd.to_datetime(source["date"]).dt.normalize()
    source = source.dropna(subset=["date", column_name]).drop_duplicates("date").sort_values("date")
    if source.empty:
        raise CollectorError(f"{column_name} source is empty after parsing")
    source[f"{column_name}__observation_date"] = source["date"]
    source[f"{column_name}__available_date"] = source["date"]
    aligned = pd.merge_asof(dates, source, on="date", direction="backward")
    age = (aligned["date"] - aligned[f"{column_name}__observation_date"]).dt.days
    aligned.loc[age > max_staleness_days, column_name] = np.nan
    return aligned


def treasury_daily_10y(start: str, end: str, column_name: str = "us_10y") -> CollectedSeries:
    """Collect the U.S. 10Y Treasury yield from the Treasury daily yield curve page."""
    start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for year in range(start_ts.year, end_ts.year + 1):
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={year}&page&_format=csv"
        )
        try:
            r = _get_with_retry(url, timeout=20, retries=1)
            if r.status_code != 200:
                raise CollectorError(f"HTTP {r.status_code}")
            frame = pd.read_csv(StringIO(r.text))
            frames.append(frame)
        except Exception as e:
            errors.append(f"{year}: {e!r}")
    if frames:
        df = pd.concat(frames, ignore_index=True)
    else:
        url = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve"
        r = _get_with_retry(url, timeout=20, retries=1)
        if r.status_code != 200:
            raise CollectorError(f"Treasury request failed: HTTP {r.status_code}; CSV errors={errors}")
        try:
            tables = pd.read_html(StringIO(r.text))
        except Exception as e:
            raise CollectorError(f"Treasury HTML table parse failed: {e!r}; CSV errors={errors}") from e
        if not tables:
            raise CollectorError(f"Treasury page had no parseable tables; CSV errors={errors}")
        df = tables[0].copy()
    if "Date" not in df.columns or "10 Yr" not in df.columns:
        raise CollectorError(f"Unexpected Treasury columns: {list(df.columns)}")
    df = df.rename(columns={"Date": "date", "10 Yr": column_name})
    df["date"] = pd.to_datetime(df["date"])
    df[column_name] = pd.to_numeric(df[column_name], errors="coerce")
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
    df = df.dropna(subset=[column_name]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if df.empty:
        raise CollectorError("Treasury daily 10Y returned no rows in requested range")
    return CollectedSeries(
        name=column_name,
        data=df[["date", column_name]],
        source="U.S. Treasury Daily Treasury Yield Curve Rate, 10 Yr",
        warnings=[],
        frequency="daily_market",
        availability_lag_days=0,
        max_available_date=str(df["date"].max().date()),
    )


def fed_h15_daily_10y(start: str, end: str, column_name: str = "us_10y") -> CollectedSeries:
    """Fallback parser for the Federal Reserve H.15 page."""
    url = "https://www.federalreserve.gov/releases/h15/"
    r = _get_with_retry(url, timeout=20, retries=1)
    if r.status_code != 200:
        raise CollectorError(f"Fed H.15 request failed: HTTP {r.status_code}")
    try:
        tables = pd.read_html(StringIO(r.text))
    except Exception as e:
        raise CollectorError(f"Fed H.15 HTML table parse failed: {e!r}") from e
    for table in tables:
        cols = [str(c).strip() for c in table.columns]
        if not any("10" in c and ("Treasury" in c or "Yr" in c or "year" in c.lower()) for c in cols):
            continue
        date_col = next((c for c in table.columns if str(c).strip().lower() in {"date", "dates"}), None)
        rate_col = next((c for c in table.columns if "10" in str(c) and ("Treasury" in str(c) or "Yr" in str(c) or "year" in str(c).lower())), None)
        if date_col is None or rate_col is None:
            continue
        df = table[[date_col, rate_col]].rename(columns={date_col: "date", rate_col: column_name})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce")
        start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
        df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        df = df.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
        if not df.empty:
            return CollectedSeries(
                name=column_name,
                data=df[["date", column_name]],
                source="Federal Reserve H.15 10-year Treasury yield",
                warnings=[],
                frequency="daily_market",
                availability_lag_days=0,
                max_available_date=str(df["date"].max().date()),
            )
    raise CollectorError("Fed H.15 page did not expose a parseable daily 10Y table")


def robust_us_rate_collector(start: str, end: str, column_name: str = "us_10y") -> CollectedSeries:
    """Robust U.S. rate collector: FRED DGS10, then Treasury, Fed H.15, Yahoo ^TNX."""
    warnings: list[str] = []
    for label, collect_fn in [
        ("FRED DGS10", lambda: fred_csv("DGS10", column_name, start, end)),
        ("FRED DFF", lambda: fred_csv("DFF", column_name, start, end)),
        ("Treasury daily 10Y", lambda: treasury_daily_10y(start, end, column_name)),
        ("Fed H.15 10Y", lambda: fed_h15_daily_10y(start, end, column_name)),
        ("Yahoo ^TNX", lambda: yahoo_chart_close("^TNX", start, end, column_name)),
    ]:
        try:
            ser = collect_fn()
            ser.warnings = warnings + ser.warnings
            if label == "Yahoo ^TNX":
                ser.warnings.append("Yahoo ^TNX is used as a market fallback for U.S. 10Y yield.")
            return ser
        except Exception as e:
            warnings.append(f"{label} failed: {e!r}")
    raise CollectorError("All U.S. rate collectors failed: " + " | ".join(warnings))


def boj_fm02_collector(start: str, end: str, column_name: str = "jp_short_rate") -> CollectedSeries:
    """Collect BOJ FM02 uncollateralized overnight call rate monthly average.

    The BOJ Time-Series Data Search site is a Shift_JIS CGI flow:
    1. POST extraction request with lstCode=FM02'STRACLUCON.
    2. POST the returned download form.
    3. Fetch the generated CSV link.
    """
    endpoint = "https://www.stat-search.boj.or.jp/ssi/cgi-bin/famecgi2"
    start_year = str(pd.to_datetime(start).year)
    end_year = str(pd.to_datetime(end).year)
    code = "FM02'STRACLUCON"

    extract_payload: list[tuple[str, str]] = [
        ("cgi", "$nme_r000"),
        ("txtYyyyFrom", start_year),
        ("txtYyyyTo", end_year),
        ("cmbFREQ", "NONE"),
        ("cmbFREQ_OPTION", "NONE"),
        ("obj_name", "FM02"),
        ("lstCode", code),
    ]
    extract = _post_with_retry(endpoint, extract_payload, timeout=20, retries=1)
    if extract.status_code != 200:
        raise CollectorError(f"BOJ FM02 extraction failed: HTTP {extract.status_code}")
    extract_text = extract.content.decode("shift_jis", errors="replace")

    def hidden(name: str, default: str = "") -> str:
        m = re.search(rf'name="{re.escape(name)}"\s+value="([^"]*)"', extract_text, flags=re.IGNORECASE)
        return m.group(1) if m else default

    download_payload: list[tuple[str, str]] = [
        ("cgi", "$nme_r030"),
        ("chkfrq", hidden("chkfrq", "MM")),
        ("rdoheader", "SIMPLE"),
        ("rdodelimitar", "COMMA"),
        ("hdnYyyyFrom", hidden("hdnYyyyFrom", start_year)),
        ("hdnYyyyTo", hidden("hdnYyyyTo", end_year)),
        ("hdncode", hidden("hdncode", code)),
        ("sw_freq", hidden("sw_freq", "NONE")),
        ("sw_yearend", hidden("sw_yearend", "NONE")),
        ("sw_observed", hidden("sw_observed", "NONE")),
    ]
    download = _post_with_retry(endpoint, download_payload, timeout=20, retries=1)
    if download.status_code != 200:
        raise CollectorError(f"BOJ FM02 download form failed: HTTP {download.status_code}")
    download_text = download.content.decode("shift_jis", errors="replace")
    m = re.search(r'href="([^"]+\.csv)"', download_text, flags=re.IGNORECASE)
    if not m:
        raise CollectorError("BOJ FM02 download page did not include a CSV link")
    csv_url = "https://www.stat-search.boj.or.jp" + m.group(1)
    csv_resp = _get_with_retry(csv_url, timeout=20, retries=1)
    if csv_resp.status_code != 200:
        raise CollectorError(f"BOJ FM02 CSV request failed: HTTP {csv_resp.status_code}")
    csv_text = csv_resp.content.decode("shift_jis", errors="replace")
    rows: list[dict[str, object]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or "/" not in line:
            continue
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue
        date_text, value_text = parts[0].strip(), parts[1].strip().strip('"')
        date = pd.to_datetime(date_text + "/01", format="%Y/%m/%d", errors="coerce")
        value = pd.to_numeric(value_text, errors="coerce")
        if pd.notna(date) and pd.notna(value):
            rows.append({"date": date, column_name: float(value)})
    df = pd.DataFrame(rows)
    start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
    df = df.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if df.empty:
        raise CollectorError("BOJ FM02 CSV returned no rows in requested range")
    return CollectedSeries(
        name=column_name,
        data=df[["date", column_name]],
        source="BOJ Time-Series Data Search FM02'STRACLUCON uncollateralized overnight call rate monthly average",
        warnings=[
            "Japan leg uses BOJ monthly short-term money market rate, not daily 10Y JGB yield.",
            "Monthly observation is aligned backward to prediction dates; no future month value is used.",
        ],
        frequency="monthly",
        availability_lag_days=0,
        max_available_date=str(df["date"].max().date()),
    )


def collect_real_market_feature(variable_name: str, start: str, end: str, base_dates: pd.Series) -> CollectedSeries:
    dates = pd.DataFrame({"date": pd.to_datetime(base_dates).dt.normalize()})

    if variable_name == "equity_market_return":
        ser = yahoo_chart_close("^GSPC", start, end, "sp500")
        df = dates.merge(ser.data, on="date", how="left").ffill()
        df["equity_market_return"] = np.log(df["sp500"].where(df["sp500"] > 0)).diff().fillna(0.0)
        return CollectedSeries(
            "equity_market_return",
            df[["date", "equity_market_return"]],
            ser.source,
            ser.warnings,
            frequency="business_day_aligned",
            availability_lag_days=0,
            max_available_date=str(df["date"].max().date()),
        )

    if variable_name == "gold_price_change":
        ser = yahoo_chart_close("GC=F", start, end, "gold_price")
        df = dates.merge(ser.data, on="date", how="left").ffill()
        df["gold_price_change"] = np.log(df["gold_price"].where(df["gold_price"] > 0)).diff().fillna(0.0)
        return CollectedSeries(
            "gold_price_change",
            df[["date", "gold_price_change"]],
            ser.source,
            ser.warnings,
            frequency="business_day_aligned",
            availability_lag_days=0,
            max_available_date=str(df["date"].max().date()),
        )

    if variable_name == "oil_return":
        ser = yahoo_chart_close("CL=F", start, end, "oil_price")
        df = dates.merge(ser.data, on="date", how="left").ffill()
        df["oil_return"] = _safe_pct_return(df["oil_price"])
        return CollectedSeries("oil_return", df[["date", "oil_return"]], ser.source, ser.warnings)

    if variable_name == "vix_change":
        ser = yahoo_chart_close("^VIX", start, end, "vix")
        df = dates.merge(ser.data, on="date", how="left").ffill()
        df["vix_change"] = df["vix"].diff().fillna(0.0) / 100.0
        return CollectedSeries("vix_change", df[["date", "vix_change"]], ser.source, ser.warnings)

    if variable_name == "dxy_return":
        warnings = []
        try:
            ser = yahoo_chart_close("DX-Y.NYB", start, end, "dxy")
        except Exception as e:
            warnings.append(f"DX-Y.NYB failed: {e}; trying DX=F")
            ser = yahoo_chart_close("DX=F", start, end, "dxy")
        df = dates.merge(ser.data, on="date", how="left").ffill()
        df["dxy_return"] = np.log(df["dxy"]).diff().fillna(0.0)
        return CollectedSeries("dxy_return", df[["date", "dxy_return"]], ser.source, ser.warnings + warnings)

    if variable_name in {"us_jp_rate_spread", "us_interest_rate", "japan_interest_rate", "us_interest_rate_diff"}:
        us = robust_us_rate_collector(start, end, "us_10y")
        jp = boj_fm02_collector(start, end, "jp_short_rate")
        us_aligned = _align_level_to_base_dates(us, "us_10y", base_dates, max_staleness_days=10)
        jp_aligned = _align_level_to_base_dates(jp, "jp_short_rate", base_dates, max_staleness_days=45)
        df = dates.merge(
            us_aligned[["date", "us_10y", "us_10y__observation_date", "us_10y__available_date"]],
            on="date",
            how="left",
        ).merge(
            jp_aligned[["date", "jp_short_rate", "jp_short_rate__observation_date", "jp_short_rate__available_date"]],
            on="date",
            how="left",
        )
        df[["us_10y", "jp_short_rate"]] = df[["us_10y", "jp_short_rate"]].ffill()
        df["us_jp_rate_spread"] = df["us_10y"] - df["jp_short_rate"]
        df["us_interest_rate"] = df["us_10y"]
        df["japan_interest_rate"] = df["jp_short_rate"]
        df["us_interest_rate_diff"] = df["us_jp_rate_spread"]
        output_name = variable_name
        max_available_date = min(
            pd.to_datetime(us.max_available_date).date() if us.max_available_date else df["date"].max().date(),
            pd.to_datetime(jp.max_available_date).date() if jp.max_available_date else df["date"].max().date(),
        )
        df[f"{output_name}__available_date"] = df[["us_10y__available_date", "jp_short_rate__available_date"]].max(axis=1)
        return CollectedSeries(
            output_name,
            df[["date", output_name, f"{output_name}__available_date"]],
            f"{us.source} - {jp.source}",
            us.warnings + jp.warnings,
            frequency="business_day_aligned",
            availability_lag_days=0,
            max_available_date=str(max_available_date),
        )

    raise CollectorError(f"No real collector is registered for {variable_name}")


def make_real_usdjpy_dataset(start: str, end: str, horizon: int) -> pd.DataFrame:
    ser = yahoo_chart_close("JPY=X", start, end, "usd_jpy")
    df = ser.data.copy()
    df = df[df["usd_jpy"] > 0].copy()
    df["log_usd_jpy"] = np.log(df["usd_jpy"])
    df["usd_jpy_momentum"] = df["log_usd_jpy"].diff(5).fillna(0.0)
    df["target"] = df["log_usd_jpy"].shift(-horizon) - df["log_usd_jpy"]
    return df.dropna().reset_index(drop=True)
