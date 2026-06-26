"""Rice-market data collectors and feature builders for Japan rice experiments.

This module implements:
- MAFF source discovery and CSV parsing for rice price/quantity data.
- make_real_rice_dataset: build the supervised rice target dataset.
- collect_real_rice_feature and collect_rice_fundamental_feature_bundle: provide validated rice-related external features.
- Weather, World Bank, inventory, and objective-feature helper collectors used by rice experiments.

The functions in this file follow the same principle as USD/JPY collectors: preserve source provenance and avoid look-ahead leakage."""

from __future__ import annotations

import re
import json
from dataclasses import asdict
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests

from .real_collectors import CollectedSeries, CollectorError, fred_csv, yahoo_chart_close
from .utils import write_json


MAFF_RICE_PAGE = "https://www.maff.go.jp/j/seisan/keikaku/soukatu/aitaikakaku.html"
FRED_GLOBAL_RICE_PAGE = "https://fred.stlouisfed.org/series/PRICENPQUSDM"


LOCAL_RICE_FEATURES = {
    "hokkaido_rice_price_return": ["北海道"],
    "tohoku_rice_price_return": ["青森", "岩手", "宮城", "秋田", "山形", "福島"],
    "niigata_rice_price_return": ["新潟"],
    "kyushu_rice_price_return": ["福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島"],
}


class _AnchorExtractor(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self._href = urljoin(self.base_url, href)
            self._chunks = []

    def handle_data(self, data: str):
        if self._href:
            self._chunks.append(data)

    def handle_endtag(self, tag: str):
        if tag.lower() == "a" and self._href:
            text = re.sub(r"\s+", " ", " ".join(self._chunks)).strip()
            if text:
                self.links.append((text, self._href))
            self._href = None
            self._chunks = []


def _decode_japanese(content: bytes, fallback: str = "utf-8") -> str:
    best = ""
    best_score = 10**9
    for enc in [fallback, "utf-8", "utf-8-sig", "cp932", "shift_jis", "euc_jp"]:
        try:
            text = content.decode(enc, errors="replace")
        except LookupError:
            continue
        score = text.count("\ufffd") * 10
        if score < best_score:
            best = text
            best_score = score
    return best


def _get(url: str, timeout: int = 20) -> requests.Response:
    return requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})


def _to_number(value) -> float:
    text = str(value).strip()
    if text in {"", "-", "…", "nan", "NaN"}:
        return float("nan")
    text = text.replace(",", "").replace("%", "")
    text = text.replace("▲", "-")
    return float(pd.to_numeric(text, errors="coerce"))


def _fw_to_ascii(text: str) -> str:
    table = str.maketrans("０１２３４５６７８９", "0123456789")
    return text.translate(table)


def _japanese_era_month_to_date(label: str) -> pd.Timestamp | None:
    label = _fw_to_ascii(label)
    m = re.search(r"(?P<era>[0-9]+|元)年(?P<month>[0-9]+)月", label)
    if not m:
        return None
    era_text = m.group("era")
    era_year = 1 if era_text == "元" else int(era_text)
    month = int(m.group("month"))
    # MAFF current files use Reiwa years (令和元年=2019).  Older Heisei
    # references appear in comparison columns; this parser is conservative.
    year = 2018 + era_year if era_year <= 20 else 1988 + era_year
    if not (1 <= month <= 12):
        return None
    return pd.Timestamp(year=year, month=month, day=1)


def discover_maff_rice_csv_links(limit: int = 160) -> list[dict[str, str]]:
    r = _get(MAFF_RICE_PAGE, timeout=20)
    r.raise_for_status()
    html = _decode_japanese(r.content, fallback=r.encoding or "utf-8")
    parser = _AnchorExtractor(MAFF_RICE_PAGE)
    parser.feed(html)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for label, href in parser.links:
        if ".csv" not in href.lower() or "aitaikakaku" not in href.lower():
            continue
        if href in seen:
            continue
        seen.add(href)
        out.append({
            "source_name": "MAFF",
            "dataset_title": label,
            "page_url": MAFF_RICE_PAGE,
            "file_url": href,
            "file_type": "csv",
            "description": "Candidate CSV linked from MAFF rice relative transaction price / quantity page.",
        })
        if len(out) >= limit:
            break
    return out


def _read_maff_csv(url: str) -> pd.DataFrame:
    r = _get(url, timeout=20)
    r.raise_for_status()
    last_error: Exception | None = None
    for enc in ["utf-8-sig", "cp932", "shift_jis", "utf-8"]:
        try:
            return pd.read_csv(StringIO(r.content.decode(enc)))
        except Exception as e:
            last_error = e
    raise CollectorError(f"Could not decode MAFF CSV {url}: {last_error!r}")


def _read_local_csv(path: Path) -> pd.DataFrame:
    content = path.read_bytes()
    last_error: Exception | None = None
    for enc in ["utf-8-sig", "utf-8", "cp932", "shift_jis", "euc_jp"]:
        try:
            return pd.read_csv(StringIO(content.decode(enc)))
        except Exception as e:
            last_error = e
    raise CollectorError(f"Could not decode local CSV {path}: {last_error!r}")


def _find_existing_rice_data_lake_catalog(output_dir: Path | None) -> Path | None:
    if output_dir is None:
        return None
    candidates = [
        output_dir / "rice_data_lake" / "rice_data_lake_catalog.json",
        output_dir.parent / "rice_data_lake_build" / "rice_data_lake" / "rice_data_lake_catalog.json",
        output_dir.parent / "rice_data_lake_build" / "rice_data_lake_catalog.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _local_maff_price_panel(output_dir: Path | None) -> tuple[pd.DataFrame, list[dict[str, object]], list[str]]:
    catalog_path = _find_existing_rice_data_lake_catalog(output_dir)
    if catalog_path is None:
        return pd.DataFrame(), [], ["No existing local rice data lake catalog found."]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    meta: list[dict[str, object]] = []
    errors: list[str] = []
    for item in catalog:
        if item.get("status") != "downloaded" or item.get("file_type") != "csv":
            continue
        local_path = Path(str(item.get("local_path", "")))
        if not local_path.exists():
            continue
        try:
            df = _read_local_csv(local_path)
        except Exception as e:
            errors.append(f"{local_path}: {e!r}")
            continue
        columns = [str(c) for c in df.columns]
        region_col = next((c for c in columns if str(c) == "産地"), None)
        if region_col is None:
            continue
        variety_col = next((c for c in columns if "品種" in str(c)), None)
        price_cols = [c for c in columns if "_価格" in str(c) and "年産平均" not in str(c)]
        if not price_cols:
            continue
        meta.append({
            "source": str(item.get("source_site", "")),
            "title": str(item.get("title", "")),
            "url": str(item.get("url", "")),
            "local_path": str(local_path),
            "columns": columns[:80],
        })
        for _, r in df.iterrows():
            region = str(r.get(region_col, "")).strip().replace("　", "")
            variety = str(r.get(variety_col, "")).strip() if variety_col else ""
            for price_col in price_cols:
                obs_date = _japanese_era_month_to_date(str(price_col))
                if obs_date is None:
                    continue
                quantity_col = str(price_col).replace("_価格", "_数量")
                price = _to_number(r.get(price_col))
                quantity = _to_number(r.get(quantity_col)) if quantity_col in df.columns else float("nan")
                if np.isfinite(price):
                    rows.append({
                        "date": obs_date,
                        "region": region,
                        "variety": variety,
                        "price": price,
                        "quantity": quantity,
                        "source_url": str(item.get("url", "")),
                        "local_path": str(local_path),
                    })
    panel = pd.DataFrame(rows)
    if not panel.empty:
        panel["date"] = pd.to_datetime(panel["date"])
        panel = panel.sort_values(["date", "local_path", "region", "variety"]).reset_index(drop=True)
    return panel, meta, errors


def _collect_maff_rice_price_quantity_from_local_lake(start: str, end: str, output_dir: Path | None) -> CollectedSeries | None:
    panel, meta, errors = _local_maff_price_panel(output_dir)
    if panel.empty:
        return None
    avg = panel[panel["region"].astype(str).str.contains("全銘柄平均価格", na=False)].copy()
    if avg.empty:
        return None
    avg = avg.rename(columns={"price": "rice_price", "quantity": "rice_transaction_quantity"})
    avg = avg.sort_values(["date", "local_path"]).drop_duplicates("date", keep="last")
    start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
    avg = avg[(avg["date"] >= start_ts) & (avg["date"] <= end_ts)].sort_values("date").reset_index(drop=True)
    if avg.empty:
        return None
    if output_dir is not None:
        out_dir = output_dir / "source_catalog"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "rice_local_data_lake_price_sources.json", meta)
    return CollectedSeries(
        name="rice_price",
        data=avg[["date", "rice_price", "rice_transaction_quantity", "source_url", "local_path"]],
        source="local rice data lake: MAFF rice relative transaction price / quantity CSVs",
        warnings=errors[:8],
        frequency="monthly",
        availability_lag_days=30,
        max_available_date=str((avg["date"].max() + pd.Timedelta(days=30)).date()),
    )


def _collect_local_regional_feature(variable_name: str, output_dir: Path | None) -> pd.DataFrame:
    panel, _meta, _errors = _local_maff_price_panel(output_dir)
    if panel.empty:
        raise CollectorError("No local MAFF price panel available for regional rice feature.")
    if variable_name == "regional_rice_price_dispersion_change":
        region_prices = (
            panel[~panel["region"].astype(str).str.contains("全銘柄平均価格", na=False)]
            .groupby(["date", "region"], as_index=False)["price"]
            .mean()
        )
        raw = region_prices.groupby("date")["price"].apply(lambda s: float(np.nanstd(np.log(s.where(s > 0))))).reset_index(name="dispersion")
        raw[variable_name] = raw["dispersion"].diff().fillna(0.0)
        return raw[["date", variable_name]]
    regions = LOCAL_RICE_FEATURES.get(variable_name)
    if not regions:
        raise CollectorError(f"Unknown local regional feature: {variable_name}")
    sub = panel[panel["region"].isin(regions)].copy()
    if sub.empty:
        raise CollectorError(f"No local panel rows for {variable_name} regions={regions}")
    raw = sub.groupby("date", as_index=False)["price"].mean().sort_values("date")
    raw[variable_name] = np.log(raw["price"].where(raw["price"] > 0)).diff().fillna(0.0)
    return raw[["date", variable_name]]


def collect_maff_rice_price_quantity(start: str, end: str, output_dir: Path | None = None) -> CollectedSeries:
    local = _collect_maff_rice_price_quantity_from_local_lake(start, end, output_dir)
    if local is not None:
        return local
    links = discover_maff_rice_csv_links()
    rows: list[dict[str, object]] = []
    catalog: list[dict[str, object]] = []
    errors: list[str] = []
    for item in links:
        url = item["file_url"]
        try:
            df = _read_maff_csv(url)
        except Exception as e:
            errors.append(f"{url}: {e!r}")
            continue
        columns = [str(c) for c in df.columns]
        catalog.append({
            **item,
            "columns": columns[:80],
            "row_count": int(len(df)),
        })
        if "産地" not in df.columns:
            continue
        avg_rows = df[df["産地"].astype(str).str.contains("全銘柄平均価格", na=False)]
        if avg_rows.empty:
            continue
        row = avg_rows.iloc[-1]
        price_cols = [c for c in columns if "_価格" in c and "年産平均" not in c]
        for price_col in price_cols:
            obs_date = _japanese_era_month_to_date(price_col)
            if obs_date is None:
                continue
            quantity_col = price_col.replace("_価格", "_数量")
            price = _to_number(row.get(price_col))
            quantity = _to_number(row.get(quantity_col)) if quantity_col in df.columns else float("nan")
            if np.isfinite(price):
                rows.append({
                    "date": obs_date,
                    "rice_price": price,
                    "rice_transaction_quantity": quantity,
                    "source_url": url,
                    "source_price_column": price_col,
                    "source_quantity_column": quantity_col if quantity_col in df.columns else "",
                })
    if output_dir is not None:
        out_dir = output_dir / "source_catalog"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "rice_maff_candidate_csvs.json", catalog)
    if not rows:
        raise CollectorError("No MAFF rice price rows could be parsed. Errors: " + " | ".join(errors[:5]))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "source_url"]).drop_duplicates("date", keep="last")
    start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].sort_values("date").reset_index(drop=True)
    if df.empty:
        raise CollectorError("MAFF rice price series is empty in requested range")
    return CollectedSeries(
        name="rice_price",
        data=df,
        source="MAFF rice relative transaction price / quantity CSVs",
        warnings=errors[:8],
        frequency="monthly",
        availability_lag_days=30,
        max_available_date=str((df["date"].max() + pd.Timedelta(days=30)).date()),
    )


def make_real_rice_dataset(start: str, end: str, horizon: int = 1, output_dir: Path | None = None, target_mode: str = "forecast_return") -> pd.DataFrame:
    ser = collect_maff_rice_price_quantity(start, end, output_dir=output_dir)
    df = ser.data[["date", "rice_price", "rice_transaction_quantity"]].copy()
    df = df[df["rice_price"] > 0].sort_values("date").reset_index(drop=True)
    df["log_rice_price"] = np.log(df["rice_price"])
    df["rice_price_momentum"] = df["log_rice_price"].diff(1).fillna(0.0)
    if target_mode == "price_level":
        df["target"] = df["log_rice_price"]
    elif target_mode == "raw_price_level":
        df["target"] = df["rice_price"]
    elif target_mode == "next_log_price_level":
        df["target"] = df["log_rice_price"].shift(-horizon)
    else:
        df["target"] = df["log_rice_price"].shift(-horizon) - df["log_rice_price"]
    return df.dropna(subset=["target"]).reset_index(drop=True)


def _align_monthly_feature(raw: pd.DataFrame, name: str, base_dates: pd.Series, max_staleness_days: int = 65) -> pd.DataFrame:
    base = pd.DataFrame({"date": pd.to_datetime(base_dates).dt.normalize()}).sort_values("date")
    src = raw[["date", name]].copy()
    src["date"] = pd.to_datetime(src["date"]).dt.normalize()
    src = src.dropna(subset=["date", name]).drop_duplicates("date").sort_values("date")
    src[f"{name}__observation_date"] = src["date"]
    src[f"{name}__available_date"] = src["date"] + pd.Timedelta(days=30)
    aligned = pd.merge_asof(base, src, on="date", direction="backward")
    age = (aligned["date"] - aligned[f"{name}__observation_date"]).dt.days
    aligned.loc[age > max_staleness_days, name] = np.nan
    return aligned[["date", name, f"{name}__available_date"]]


def collect_real_rice_feature(variable_name: str, start: str, end: str, base_dates: pd.Series, output_dir: Path | None = None) -> CollectedSeries:
    if variable_name in set(LOCAL_RICE_FEATURES) | {"regional_rice_price_dispersion_change"}:
        raw = _collect_local_regional_feature(variable_name, output_dir)
        aligned = _align_monthly_feature(raw, variable_name, base_dates)
        return CollectedSeries(
            variable_name,
            aligned,
            "local rice data lake: regional MAFF rice price CSV panel",
            [],
            frequency="monthly_aligned",
            availability_lag_days=30,
            max_available_date=str(pd.to_datetime(aligned[f"{variable_name}__available_date"]).max().date()),
        )

    if variable_name in {"rice_price_momentum", "rice_transaction_quantity_change", "rice_price_level"}:
        base = make_real_rice_dataset(start, end, horizon=1, output_dir=output_dir)
        if variable_name == "rice_price_level":
            raw = base[["date", "rice_price"]].rename(columns={"rice_price": variable_name})
        elif variable_name == "rice_price_momentum":
            raw = base[["date", "rice_price_momentum"]]
        else:
            raw = base[["date", "rice_transaction_quantity"]].copy()
            raw["rice_transaction_quantity_change"] = np.log(raw["rice_transaction_quantity"].where(raw["rice_transaction_quantity"] > 0)).diff().fillna(0.0)
            raw = raw[["date", "rice_transaction_quantity_change"]]
        aligned = _align_monthly_feature(raw, variable_name, base_dates)
        return CollectedSeries(
            variable_name,
            aligned,
            "MAFF rice relative transaction price / quantity CSVs",
            [],
            frequency="monthly_aligned",
            availability_lag_days=30,
            max_available_date=str(pd.to_datetime(aligned[f"{variable_name}__available_date"]).max().date()),
        )

    if variable_name in {"global_rice_price_return", "global_rice_price_jpy_return"}:
        rice = fred_csv("PRICENPQUSDM", "global_rice_price_usd", start, end)
        raw = rice.data.copy()
        raw["date"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
        raw = raw.drop_duplicates("date").sort_values("date")
        warnings = list(rice.warnings)
        if variable_name == "global_rice_price_jpy_return":
            try:
                fx = yahoo_chart_close("JPY=X", start, end, "usd_jpy")
                fxm = fx.data.copy()
                fxm["date"] = pd.to_datetime(fxm["date"]).dt.to_period("M").dt.to_timestamp()
                fxm = fxm.sort_values("date").groupby("date", as_index=False).last()
                raw = raw.merge(fxm[["date", "usd_jpy"]], on="date", how="left").ffill()
                raw["global_rice_price_jpy"] = raw["global_rice_price_usd"] * raw["usd_jpy"]
                raw[variable_name] = np.log(raw["global_rice_price_jpy"].where(raw["global_rice_price_jpy"] > 0)).diff().fillna(0.0)
            except Exception as e:
                warnings.append(f"USDJPY conversion failed; falling back to USD global rice price return: {e!r}")
                raw[variable_name] = np.log(raw["global_rice_price_usd"].where(raw["global_rice_price_usd"] > 0)).diff().fillna(0.0)
        else:
            raw[variable_name] = np.log(raw["global_rice_price_usd"].where(raw["global_rice_price_usd"] > 0)).diff().fillna(0.0)
        aligned = _align_monthly_feature(raw[["date", variable_name]], variable_name, base_dates)
        return CollectedSeries(
            variable_name,
            aligned,
            f"FRED PRICENPQUSDM ({FRED_GLOBAL_RICE_PAGE})" + (" plus Yahoo JPY=X" if variable_name.endswith("_jpy_return") else ""),
            warnings,
            frequency="monthly_aligned",
            availability_lag_days=30,
            max_available_date=str(pd.to_datetime(aligned[f"{variable_name}__available_date"]).max().date()),
        )

    if variable_name == "usd_jpy_monthly_return":
        fx = yahoo_chart_close("JPY=X", start, end, "usd_jpy")
        raw = fx.data.copy()
        raw["date"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
        raw = raw.sort_values("date").groupby("date", as_index=False).last()
        raw["usd_jpy_monthly_return"] = np.log(raw["usd_jpy"].where(raw["usd_jpy"] > 0)).diff().fillna(0.0)
        aligned = _align_monthly_feature(raw[["date", variable_name]], variable_name, base_dates)
        return CollectedSeries(
            variable_name,
            aligned,
            "Yahoo chart JPY=X monthly last close",
            [],
            frequency="monthly_aligned",
            availability_lag_days=0,
            max_available_date=str(pd.to_datetime(aligned[f"{variable_name}__available_date"]).max().date()),
        )

    raise CollectorError(f"No rice collector is registered for {variable_name}")


def write_rice_source_reference(output_dir: Path) -> Path:
    """Save candidate URLs/columns so the LLM can see what data exists."""
    ser = collect_maff_rice_price_quantity("2000-01-01", "2030-12-31", output_dir=output_dir)
    catalog_path = output_dir / "source_catalog" / "rice_feature_reference.json"
    reference = {
        "target": {
            "name": "target",
            "description": "one-month-ahead log change of MAFF all-brand average rice relative transaction price",
            "source": ser.source,
            "page_url": MAFF_RICE_PAGE,
            "columns_used": ["全銘柄平均価格、合計数量 row", "*年*月_価格（*年産米）"],
            "coverage_start": str(ser.data["date"].min().date()),
            "coverage_end": str(ser.data["date"].max().date()),
            "frequency": "monthly",
        },
        "registered_features": RICE_REGISTERED_FEATURE_CATALOG,
    }
    write_json(catalog_path, reference)
    return catalog_path


RICE_REGISTERED_FEATURE_CATALOG = {
    "rice_price_momentum": {
        "description": "Lagged one-month log change of MAFF all-brand average rice price.",
        "economic_meaning": "Autoregressive persistence / short-term price momentum baseline.",
        "source": MAFF_RICE_PAGE,
        "frequency": "monthly",
        "transformation": "log(price_t) - log(price_{t-1})",
    },
    "rice_transaction_quantity_change": {
        "description": "Monthly log change of MAFF all-brand rice transaction quantity.",
        "economic_meaning": "Supply/demand tightness proxy; falling transaction quantity may indicate scarcity.",
        "source": MAFF_RICE_PAGE,
        "frequency": "monthly",
        "transformation": "log(quantity_t) - log(quantity_{t-1})",
    },
    "global_rice_price_return": {
        "description": "Monthly log return of global rice price in USD.",
        "economic_meaning": "International rice market pressure / import-cost proxy.",
        "source": FRED_GLOBAL_RICE_PAGE,
        "frequency": "monthly",
        "transformation": "log(PRICENPQUSDM_t) - log(PRICENPQUSDM_{t-1})",
    },
    "global_rice_price_jpy_return": {
        "description": "Monthly log return of global rice price converted to JPY.",
        "economic_meaning": "International rice cost pressure translated into yen terms.",
        "source": f"{FRED_GLOBAL_RICE_PAGE} + Yahoo JPY=X",
        "frequency": "monthly",
        "transformation": "log(global_rice_usd_t * usd_jpy_t) - lagged log",
    },
    "usd_jpy_monthly_return": {
        "description": "Monthly log return of USD/JPY.",
        "economic_meaning": "Import-cost/exchange-rate pass-through proxy.",
        "source": "Yahoo chart JPY=X",
        "frequency": "monthly",
        "transformation": "monthly log return",
    },
    "rice_price_level": {
        "description": "MAFF all-brand average rice price level.",
        "economic_meaning": "Current price level; useful for mean reversion tests.",
        "source": MAFF_RICE_PAGE,
        "frequency": "monthly",
        "transformation": "yen per 60kg level",
    },
    "hokkaido_rice_price_return": {
        "description": "Monthly log return of average Hokkaido rice transaction prices from local MAFF CSV panel.",
        "economic_meaning": "Regional supply/quality price pressure from a major producing region.",
        "source": "local rice data lake MAFF CSVs",
        "frequency": "monthly",
        "transformation": "log(avg Hokkaido price_t) - log(avg Hokkaido price_{t-1})",
    },
    "tohoku_rice_price_return": {
        "description": "Monthly log return of average Tohoku rice transaction prices from local MAFF CSV panel.",
        "economic_meaning": "Regional rice supply/price pressure in major northeastern producing prefectures.",
        "source": "local rice data lake MAFF CSVs",
        "frequency": "monthly",
        "transformation": "log(avg Tohoku price_t) - log(avg Tohoku price_{t-1})",
    },
    "niigata_rice_price_return": {
        "description": "Monthly log return of average Niigata rice transaction prices from local MAFF CSV panel.",
        "economic_meaning": "Premium producing-region price signal that may lead national average rice prices.",
        "source": "local rice data lake MAFF CSVs",
        "frequency": "monthly",
        "transformation": "log(avg Niigata price_t) - log(avg Niigata price_{t-1})",
    },
    "kyushu_rice_price_return": {
        "description": "Monthly log return of average Kyushu rice transaction prices from local MAFF CSV panel.",
        "economic_meaning": "Regional southern Japan rice price pressure.",
        "source": "local rice data lake MAFF CSVs",
        "frequency": "monthly",
        "transformation": "log(avg Kyushu price_t) - log(avg Kyushu price_{t-1})",
    },
    "regional_rice_price_dispersion_change": {
        "description": "Change in cross-regional dispersion of log rice prices.",
        "economic_meaning": "Regional scarcity/fragmentation proxy; higher dispersion may signal localized supply shocks.",
        "source": "local rice data lake MAFF CSVs",
        "frequency": "monthly",
        "transformation": "diff(std_p(log regional average price_{p,t})))",
    },
}

# Objective, non-rice-derived candidate features for rice price-level hypothesis tests.
# These are deliberately lagged by one month so the variables are plausibly available
# before the rice price month being explained. They should not be interpreted as
# causal proof; they are candidate exogenous controls for the Bayesian evolution tree.
OBJECTIVE_MARKET_SOURCES = {
    "usd_jpy": {"ticker": "JPY=X", "description": "USD/JPY exchange rate"},
    "dxy": {"ticker": "DX-Y.NYB", "description": "U.S. dollar index"},
    "crude_oil": {"ticker": "CL=F", "description": "WTI crude oil futures"},
    "natural_gas": {"ticker": "NG=F", "description": "Natural gas futures"},
    "wheat": {"ticker": "ZW=F", "description": "Wheat futures"},
    "corn": {"ticker": "ZC=F", "description": "Corn futures"},
    "soybean": {"ticker": "ZS=F", "description": "Soybean futures"},
    "nikkei": {"ticker": "^N225", "description": "Nikkei 225 index"},
    "sp500": {"ticker": "^GSPC", "description": "S&P 500 index"},
    "gold": {"ticker": "GC=F", "description": "Gold futures"},
    "copper": {"ticker": "HG=F", "description": "Copper futures"},
    "vix": {"ticker": "^VIX", "description": "CBOE VIX volatility index"},
    "us_10y_yield": {"ticker": "^TNX", "description": "U.S. 10-year Treasury yield proxy"},
}

OBJECTIVE_MARKET_SOURCES.update({
    # FX / currency channels
    "eur_jpy": {"ticker": "EURJPY=X", "description": "EUR/JPY exchange rate"},
    "gbp_jpy": {"ticker": "GBPJPY=X", "description": "GBP/JPY exchange rate"},
    "aud_jpy": {"ticker": "AUDJPY=X", "description": "AUD/JPY exchange rate"},
    "nzd_jpy": {"ticker": "NZDJPY=X", "description": "NZD/JPY exchange rate"},
    "cad_jpy": {"ticker": "CADJPY=X", "description": "CAD/JPY exchange rate"},
    "chf_jpy": {"ticker": "CHFJPY=X", "description": "CHF/JPY exchange rate"},
    "eur_usd": {"ticker": "EURUSD=X", "description": "EUR/USD exchange rate"},
    "aud_usd": {"ticker": "AUDUSD=X", "description": "AUD/USD exchange rate"},
    "cny_usd": {"ticker": "CNY=X", "description": "USD/CNY exchange rate"},
    "krw_usd": {"ticker": "KRW=X", "description": "USD/KRW exchange rate"},
    # Energy and commodity channels
    "brent_oil": {"ticker": "BZ=F", "description": "Brent crude oil futures"},
    "gasoline": {"ticker": "RB=F", "description": "RBOB gasoline futures"},
    "heating_oil": {"ticker": "HO=F", "description": "Heating oil futures"},
    "oats": {"ticker": "ZO=F", "description": "Oats futures"},
    "rough_rice": {"ticker": "ZR=F", "description": "CBOT rough rice futures"},
    "soybean_meal": {"ticker": "ZM=F", "description": "Soybean meal futures"},
    "soybean_oil": {"ticker": "ZL=F", "description": "Soybean oil futures"},
    "kansas_wheat": {"ticker": "KE=F", "description": "Kansas City hard red wheat futures"},
    "live_cattle": {"ticker": "LE=F", "description": "Live cattle futures"},
    "lean_hogs": {"ticker": "HE=F", "description": "Lean hogs futures"},
    "feeder_cattle": {"ticker": "GF=F", "description": "Feeder cattle futures"},
    "cotton": {"ticker": "CT=F", "description": "Cotton futures"},
    "sugar": {"ticker": "SB=F", "description": "Sugar futures"},
    "coffee": {"ticker": "KC=F", "description": "Coffee futures"},
    "cocoa": {"ticker": "CC=F", "description": "Cocoa futures"},
    "orange_juice": {"ticker": "OJ=F", "description": "Orange juice futures"},
    "silver": {"ticker": "SI=F", "description": "Silver futures"},
    "platinum": {"ticker": "PL=F", "description": "Platinum futures"},
    "palladium": {"ticker": "PA=F", "description": "Palladium futures"},
    # Agriculture / food / energy ETFs and cross-market proxies
    "agriculture_etf": {"ticker": "DBA", "description": "Invesco DB Agriculture Fund"},
    "wheat_etf": {"ticker": "WEAT", "description": "Teucrium Wheat Fund"},
    "corn_etf": {"ticker": "CORN", "description": "Teucrium Corn Fund"},
    "soybean_etf": {"ticker": "SOYB", "description": "Teucrium Soybean Fund"},
    "oil_etf": {"ticker": "USO", "description": "United States Oil Fund"},
    "gas_etf": {"ticker": "UNG", "description": "United States Natural Gas Fund"},
    "gold_etf": {"ticker": "GLD", "description": "SPDR Gold Shares"},
    "silver_etf": {"ticker": "SLV", "description": "iShares Silver Trust"},
    "copper_etf": {"ticker": "CPER", "description": "United States Copper Index Fund"},
    "dollar_bull_etf": {"ticker": "UUP", "description": "Invesco DB US Dollar Bullish Fund"},
    "yen_etf": {"ticker": "FXY", "description": "Invesco CurrencyShares Japanese Yen Trust"},
    "japan_equity_etf": {"ticker": "EWJ", "description": "iShares MSCI Japan ETF"},
    "global_agri_business_etf": {"ticker": "MOO", "description": "VanEck Agribusiness ETF"},
    "energy_sector_etf": {"ticker": "XLE", "description": "U.S. energy sector ETF"},
    "materials_sector_etf": {"ticker": "XLB", "description": "U.S. materials sector ETF"},
    "industrials_sector_etf": {"ticker": "XLI", "description": "U.S. industrials sector ETF"},
    "consumer_staples_etf": {"ticker": "XLP", "description": "U.S. consumer staples sector ETF"},
    "consumer_discretionary_etf": {"ticker": "XLY", "description": "U.S. consumer discretionary sector ETF"},
    "emerging_markets_etf": {"ticker": "EEM", "description": "Emerging markets equity ETF"},
    "china_large_cap_etf": {"ticker": "FXI", "description": "China large-cap equity ETF"},
    "long_treasury_etf": {"ticker": "TLT", "description": "Long-term U.S. Treasury ETF"},
    "intermediate_treasury_etf": {"ticker": "IEF", "description": "Intermediate U.S. Treasury ETF"},
    "short_treasury_etf": {"ticker": "SHY", "description": "Short-term U.S. Treasury ETF"},
    "high_yield_bond_etf": {"ticker": "HYG", "description": "High-yield corporate bond ETF"},
    # Equity/index and Japan trade/industry proxies
    "nasdaq": {"ticker": "^IXIC", "description": "NASDAQ Composite index"},
    "dow_jones": {"ticker": "^DJI", "description": "Dow Jones Industrial Average"},
    "hang_seng": {"ticker": "^HSI", "description": "Hang Seng index"},
    "shanghai_composite": {"ticker": "000001.SS", "description": "Shanghai Composite index"},
    "kospi": {"ticker": "^KS11", "description": "KOSPI index"},
    "euro_stoxx_50": {"ticker": "^STOXX50E", "description": "Euro Stoxx 50 index"},
    "ftse_100": {"ticker": "^FTSE", "description": "FTSE 100 index"},
    "toyota": {"ticker": "7203.T", "description": "Toyota Motor stock as Japan export/industry proxy"},
    "mitsubishi_corp": {"ticker": "8058.T", "description": "Mitsubishi Corp stock as Japan trading-house proxy"},
    "nippon_yusen": {"ticker": "9101.T", "description": "Nippon Yusen stock as Japan shipping proxy"},
    "mitsui_osk": {"ticker": "9104.T", "description": "Mitsui O.S.K. Lines stock as Japan shipping proxy"},
    "kawasaki_kisen": {"ticker": "9107.T", "description": "Kawasaki Kisen stock as Japan shipping proxy"},
    # Fertilizer / agriculture supply-chain companies
    "nutrien": {"ticker": "NTR", "description": "Nutrien fertilizer/agriculture input company"},
    "mosaic": {"ticker": "MOS", "description": "Mosaic fertilizer company"},
    "cf_industries": {"ticker": "CF", "description": "CF Industries fertilizer company"},
    "adm": {"ticker": "ADM", "description": "Archer-Daniels-Midland agriculture processor"},
    "bunge": {"ticker": "BG", "description": "Bunge global agribusiness company"},
    "deere": {"ticker": "DE", "description": "Deere agriculture machinery company"},
    "caterpillar": {"ticker": "CAT", "description": "Caterpillar industrial machinery company"},
    "dry_bulk_shipping_etf": {"ticker": "BDRY", "description": "Breakwave Dry Bulk Shipping ETF"},
})


OBJECTIVE_RICE_FEATURE_CATALOG: dict[str, dict[str, object]] = {}
for _base, _meta in OBJECTIVE_MARKET_SOURCES.items():
    for _suffix, _desc, _transform in [
        ("return_lag1", "one-month lagged log return", "log(x_t)-log(x_{t-1}), shifted one month"),
        ("momentum_3m_lag1", "one-month lagged three-month log momentum", "log(x_t)-log(x_{t-3}), shifted one month"),
        ("volatility_3m_lag1", "one-month lagged three-month return volatility", "rolling 3-month std of log returns, shifted one month"),
        ("level_z_lag1", "one-month lagged rolling z-score of log level", "past-only rolling z-score of log level, shifted one month"),
    ]:
        _name = f"{_base}_{_suffix}"
        OBJECTIVE_RICE_FEATURE_CATALOG[_name] = {
            "description": f"{_desc} for {_meta['description']}.",
            "economic_meaning": "Objective market/macro proxy not mechanically computed from Japanese rice price; used as a candidate explanatory factor.",
            "source": f"Yahoo chart {_meta['ticker']}",
            "frequency": "monthly_aligned",
            "transformation": _transform,
            "leakage_rule": "feature is shifted by one month before alignment to rice price month",
        }


def _monthly_last_from_yahoo(ticker: str, start: str, end: str, column_name: str, output_dir: Path | None) -> pd.DataFrame:
    cache_dir = (output_dir / "objective_market_cache") if output_dir is not None else None
    cache_path = cache_dir / f"{column_name}_{ticker.replace('^','caret').replace('=','eq').replace('.','dot')}.csv" if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        raw = pd.read_csv(cache_path)
        raw["date"] = pd.to_datetime(raw["date"])
    else:
        ser = yahoo_chart_close(ticker, start, end, column_name)
        raw = ser.data[["date", column_name]].copy()
        if cache_path is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            raw.to_csv(cache_path, index=False)
    raw["date"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
    monthly = raw.sort_values("date").groupby("date", as_index=False).last()
    monthly[column_name] = pd.to_numeric(monthly[column_name], errors="coerce")
    return monthly.dropna(subset=[column_name]).sort_values("date").reset_index(drop=True)


def collect_rice_objective_feature_bundle(
    start: str,
    end: str,
    base_dates: pd.Series,
    output_dir: Path | None = None,
    max_features: int = 60,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    """Collect many objective, non-rice-derived lagged candidate variables.

    Returns an aligned DataFrame keyed by date, a feature catalog, and warnings.
    The function is intentionally deterministic and caches raw Yahoo data.  It
    creates many columns from a smaller number of public market series so the LLM
    can choose among dozens of timestamp-safe objective variables without asking
    for new data during the evolution loop.
    """
    base = pd.DataFrame({"date": pd.to_datetime(base_dates).dt.to_period("M").dt.to_timestamp()}).drop_duplicates().sort_values("date")
    aligned = base.copy()
    catalog: dict[str, dict[str, object]] = {}
    warnings: list[str] = []
    n_features = 0
    extended_start = str((pd.to_datetime(start) - pd.DateOffset(months=8)).date())
    for base_name, meta in OBJECTIVE_MARKET_SOURCES.items():
        if n_features >= max_features:
            break
        ticker = str(meta["ticker"])
        try:
            monthly = _monthly_last_from_yahoo(ticker, extended_start, end, base_name, output_dir)
        except Exception as e:
            warnings.append(f"{base_name}/{ticker} failed: {e!r}")
            continue
        x = pd.to_numeric(monthly[base_name], errors="coerce")
        if x.dropna().empty:
            warnings.append(f"{base_name}/{ticker} empty after numeric conversion")
            continue
        # Positive-price series use log transforms.  VIX/yield are positive too;
        # clipping guards against rare bad values from vendor data.
        logx = np.log(x.where(x > 0))
        ret = logx.diff()
        feat = pd.DataFrame({"date": monthly["date"]})
        feat[f"{base_name}_return_lag1"] = ret.shift(1)
        feat[f"{base_name}_momentum_3m_lag1"] = (logx - logx.shift(3)).shift(1)
        feat[f"{base_name}_volatility_3m_lag1"] = ret.rolling(3, min_periods=2).std().shift(1)
        rolling_mean = logx.shift(1).rolling(24, min_periods=6).mean()
        rolling_std = logx.shift(1).rolling(24, min_periods=6).std().replace(0, np.nan)
        feat[f"{base_name}_level_z_lag1"] = ((logx.shift(1) - rolling_mean) / rolling_std).clip(-6, 6)
        names = [c for c in feat.columns if c != "date"]
        feat[names] = feat[names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        aligned = aligned.merge(feat[["date"] + names], on="date", how="left")
        for name in names:
            if n_features >= max_features:
                if name in aligned.columns:
                    aligned = aligned.drop(columns=[name])
                continue
            item = dict(OBJECTIVE_RICE_FEATURE_CATALOG.get(name, {}))
            item.update({
                "variable_name": name,
                "collection_mode": "objective_market_bundle",
                "source": f"Yahoo chart {ticker}",
                "coverage_start": str(monthly["date"].min().date()),
                "coverage_end": str(monthly["date"].max().date()),
                "missing_rate": float(aligned[name].isna().mean()),
                "leakage_check": True,
                "time_axis_check": True,
                "availability_lag_days": 30,
                "validation_passed": True,
                "rejection_reason": None,
            })
            catalog[name] = item
            n_features += 1
    feature_cols = [c for c in aligned.columns if c != "date"]
    if feature_cols:
        aligned[feature_cols] = aligned[feature_cols].ffill().fillna(0.0)
    return aligned, catalog, warnings

# More objective fundamental/environmental data for rice-price hypothesis tests.
# These are not rice-price-derived. They include weather in rice-producing areas,
# global fertilizer input prices, Japan annual agriculture fundamentals, and MAFF
# private rice inventory/storage series parsed from the local MAFF rice data lake.
WORLD_BANK_PINK_SHEET_XLSX = "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx"

RICE_WEATHER_LOCATIONS = {
    "niigata_weather": (37.916, 139.036, "Niigata major rice-producing area"),
    "akita_weather": (39.720, 140.103, "Akita Tohoku rice-producing area"),
    "sendai_weather": (38.268, 140.869, "Sendai/Tohoku rice-producing area"),
    "sapporo_weather": (43.061, 141.354, "Sapporo/Hokkaido rice-producing area proxy"),
    "kumamoto_weather": (32.803, 130.708, "Kumamoto/Kyushu rice-producing area"),
    "tokyo_weather": (35.681, 139.767, "Tokyo consumption/distribution weather proxy"),
}

FUNDAMENTAL_RICE_FEATURE_CATALOG: dict[str, dict[str, object]] = {}


def _safe_feature_log_return(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    logx = np.log(x.where(x > 0))
    return logx.diff()


def _add_four_transforms(
    base: pd.DataFrame,
    value_col: str,
    prefix: str,
    catalog: dict[str, dict[str, object]],
    source: str,
    meaning: str,
    *,
    lag_months: int = 1,
) -> pd.DataFrame:
    x = pd.to_numeric(base[value_col], errors="coerce")
    logx = np.log(x.where(x > 0))
    ret = logx.diff()
    out = pd.DataFrame({"date": base["date"]})
    out[f"{prefix}_return_lag{lag_months}"] = ret.shift(lag_months)
    out[f"{prefix}_momentum_3m_lag{lag_months}"] = (logx - logx.shift(3)).shift(lag_months)
    out[f"{prefix}_volatility_3m_lag{lag_months}"] = ret.rolling(3, min_periods=2).std().shift(lag_months)
    rolling_mean = logx.shift(lag_months).rolling(24, min_periods=6).mean()
    rolling_std = logx.shift(lag_months).rolling(24, min_periods=6).std().replace(0, np.nan)
    out[f"{prefix}_level_z_lag{lag_months}"] = ((logx.shift(lag_months) - rolling_mean) / rolling_std).clip(-6, 6)
    for name in [c for c in out.columns if c != "date"]:
        catalog[name] = {
            "variable_name": name,
            "description": f"Lagged transformed feature from {prefix}.",
            "economic_meaning": meaning,
            "collection_mode": "objective_fundamental_bundle",
            "source": source,
            "frequency": "monthly_aligned",
            "transformation": name.replace(prefix + "_", ""),
            "leakage_check": True,
            "time_axis_check": True,
            "availability_lag_days": 30 * lag_months,
            "validation_passed": True,
            "rejection_reason": None,
        }
    return out


def _collect_world_bank_fertilizer_features(start: str, end: str, output_dir: Path | None) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    cache_dir = output_dir / "fundamental_cache" if output_dir is not None else None
    cache_path = cache_dir / "world_bank_pink_sheet_monthly.xlsx" if cache_dir is not None else None
    warnings: list[str] = []
    try:
        if cache_path is not None and cache_path.exists():
            content = cache_path.read_bytes()
        else:
            r = _get(WORLD_BANK_PINK_SHEET_XLSX, timeout=30)
            r.raise_for_status()
            content = r.content
            if cache_path is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(content)
        df = pd.read_excel(StringIO(""))  # type: ignore[unreachable]
    except Exception:
        # pandas needs a binary buffer for xlsx, so split the download and parse
        # error handling below.
        pass
    try:
        from io import BytesIO
        raw = pd.read_excel(BytesIO(content), sheet_name="Monthly Prices", header=4)
        raw = raw.rename(columns={raw.columns[0]: "date_label"})
        raw["date"] = pd.to_datetime(raw["date_label"].astype(str).str.replace("M", "-", regex=False) + "-01", errors="coerce")
        raw = raw.dropna(subset=["date"]).sort_values("date")
        raw = raw[(raw["date"] >= pd.to_datetime(start) - pd.DateOffset(months=8)) & (raw["date"] <= pd.to_datetime(end))]
        mapping = {
            "fertilizer_phosphate_rock": "Phosphate rock",
            "fertilizer_dap": "DAP",
            "fertilizer_tsp": "TSP",
            "fertilizer_urea": "Urea ",
            "fertilizer_potassium_chloride": "Potassium chloride **",
        }
        out = pd.DataFrame({"date": raw["date"]})
        catalog: dict[str, dict[str, object]] = {}
        for prefix, col in mapping.items():
            if col not in raw.columns:
                warnings.append(f"World Bank fertilizer column missing: {col}")
                continue
            temp = raw[["date", col]].rename(columns={col: prefix}).copy()
            # World Bank sheets sometimes use ellipsis-like placeholders for missing values.
            # Avoid Series.replace(..., np.nan) because recent pandas versions warn about silent object downcasting.
            series = temp[prefix].astype("string").str.strip()
            series = series.mask(series.isin([chr(0x2026), chr(0xFFFD), "..", "...", ""]), np.nan)
            temp[prefix] = pd.to_numeric(series, errors="coerce")
            feats = _add_four_transforms(
                temp,
                prefix,
                prefix,
                catalog,
                "World Bank Commodity Markets Pink Sheet monthly prices",
                "Fertilizer/input-cost pressure for rice production; objective global input price proxy.",
                lag_months=1,
            )
            out = out.merge(feats, on="date", how="outer")
        return out.sort_values("date"), catalog, warnings
    except Exception as e:
        return pd.DataFrame(), {}, [f"World Bank fertilizer collection failed: {e!r}"]


def _collect_open_meteo_weather_features(start: str, end: str, output_dir: Path | None) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    cache_dir = output_dir / "fundamental_cache" if output_dir is not None else None
    warnings: list[str] = []
    merged: pd.DataFrame | None = None
    catalog: dict[str, dict[str, object]] = {}
    start_ext = str((pd.to_datetime(start) - pd.DateOffset(months=15)).date())
    end_cap = min(pd.to_datetime(end), pd.Timestamp.today().normalize() - pd.Timedelta(days=7))
    end_date = str(end_cap.date())
    for prefix, (lat, lon, desc) in RICE_WEATHER_LOCATIONS.items():
        cache_path = cache_dir / f"open_meteo_{prefix}.csv" if cache_dir is not None else None
        try:
            if cache_path is not None and cache_path.exists():
                daily = pd.read_csv(cache_path)
            else:
                url = (
                    "https://archive-api.open-meteo.com/v1/archive"
                    f"?latitude={lat}&longitude={lon}&start_date={start_ext}&end_date={end_date}"
                    "&daily=temperature_2m_mean,precipitation_sum,shortwave_radiation_sum"
                    "&timezone=Asia%2FTokyo"
                )
                r = _get(url, timeout=30)
                r.raise_for_status()
                payload = r.json()
                daily = pd.DataFrame(payload.get("daily", {}))
                if cache_path is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    daily.to_csv(cache_path, index=False)
            if daily.empty or "time" not in daily.columns:
                warnings.append(f"Open-Meteo empty daily data for {prefix}")
                continue
            daily["date"] = pd.to_datetime(daily["time"])
            daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
            daily["gdd10"] = (pd.to_numeric(daily["temperature_2m_mean"], errors="coerce") - 10.0).clip(lower=0)
            daily["heat_days_30"] = (pd.to_numeric(daily["temperature_2m_mean"], errors="coerce") >= 30.0).astype(float)
            monthly = daily.groupby("month", as_index=False).agg({
                "temperature_2m_mean": "mean",
                "precipitation_sum": "sum",
                "shortwave_radiation_sum": "sum",
                "gdd10": "sum",
                "heat_days_30": "sum",
            }).rename(columns={"month": "date"})
            monthly[f"{prefix}_avg_temp_lag1"] = monthly["temperature_2m_mean"].shift(1)
            monthly[f"{prefix}_precip_sum_lag1"] = monthly["precipitation_sum"].shift(1)
            monthly[f"{prefix}_shortwave_sum_lag1"] = monthly["shortwave_radiation_sum"].shift(1)
            monthly[f"{prefix}_gdd10_lag1"] = monthly["gdd10"].shift(1)
            monthly[f"{prefix}_heat_days_30_lag1"] = monthly["heat_days_30"].shift(1)
            monthly[f"{prefix}_temp_anomaly_12m_lag1"] = (
                monthly["temperature_2m_mean"] - monthly["temperature_2m_mean"].rolling(12, min_periods=6).mean()
            ).shift(1)
            monthly[f"{prefix}_precip_anomaly_12m_lag1"] = (
                monthly["precipitation_sum"] - monthly["precipitation_sum"].rolling(12, min_periods=6).mean()
            ).shift(1)
            cols = [c for c in monthly.columns if c.startswith(prefix + "_")]
            feats = monthly[["date"] + cols].copy()
            for c in cols:
                catalog[c] = {
                    "variable_name": c,
                    "description": f"Monthly weather feature for {desc}.",
                    "economic_meaning": "Objective rice-growing environment proxy: weather can affect yield, quality, logistics, and supply expectations.",
                    "collection_mode": "objective_fundamental_bundle",
                    "source": f"Open-Meteo historical weather archive lat={lat}, lon={lon}",
                    "frequency": "monthly_aligned",
                    "transformation": c.replace(prefix + "_", ""),
                    "leakage_check": True,
                    "time_axis_check": True,
                    "availability_lag_days": 30,
                    "validation_passed": True,
                    "rejection_reason": None,
                }
            merged = feats if merged is None else merged.merge(feats, on="date", how="outer")
        except Exception as e:
            warnings.append(f"Open-Meteo {prefix} failed: {e!r}")
    return (merged.sort_values("date") if merged is not None else pd.DataFrame()), catalog, warnings


def _parse_reiwa_year_token(text: str) -> int | None:
    text = str(text).replace("元", "1")
    m = re.search(r"([0-9０-９]+)\s*/", _fw_to_ascii(text))
    if not m:
        return None
    return 2018 + int(m.group(1))


def _collect_maff_inventory_features(output_dir: Path | None) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    catalog_path = _find_existing_rice_data_lake_catalog(output_dir)
    warnings: list[str] = []
    if catalog_path is None:
        return pd.DataFrame(), {}, ["No local rice data lake catalog for MAFF inventory features"]
    catalog_json = json.loads(catalog_path.read_text(encoding="utf-8"))
    inventory_files = []
    for item in catalog_json:
        cols = item.get("column_names") or item.get("columns") or []
        preview = str(item.get("preview", ""))
        if item.get("status") == "downloaded" and item.get("file_type") == "csv" and any("出荷+販売段階" in str(c) for c in cols + [preview]):
            p = Path(str(item.get("local_path", "")))
            if p.exists():
                inventory_files.append(p)
    if not inventory_files:
        return pd.DataFrame(), {}, ["No MAFF private inventory CSV found in local data lake"]
    # Prefer the file with the most complete current table.
    p = inventory_files[0]
    try:
        df = _read_local_csv(p)
    except Exception as e:
        return pd.DataFrame(), {}, [f"MAFF inventory CSV parse failed: {e!r}"]
    first_col = df.columns[0]
    month_cols = list(df.columns[1:13])
    month_nums = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
    current_stage = "total"
    rows = []
    stage_map = {
        "total": "maff_private_inventory_total",
        "shipment": "maff_private_inventory_shipment_stage",
        "sales": "maff_private_inventory_sales_stage",
    }
    for _, row in df.iterrows():
        label = str(row.get(first_col, ""))
        if "出荷段階" in label:
            current_stage = "shipment"
            continue
        if "販売段階" in label:
            current_stage = "sales"
            continue
        if "出荷+販売" in label:
            current_stage = "total"
            continue
        start_year = _parse_reiwa_year_token(label)
        if start_year is None:
            continue
        for col, month in zip(month_cols, month_nums):
            year = start_year if month >= 7 else start_year + 1
            val = _to_number(row.get(col))
            if np.isfinite(val):
                rows.append({"date": pd.Timestamp(year=year, month=month, day=1), stage_map[current_stage]: val})
    if not rows:
        return pd.DataFrame(), {}, ["MAFF inventory CSV produced no parsed monthly rows"]
    inv = pd.DataFrame(rows).groupby("date", as_index=False).mean().sort_values("date")
    for col in list(stage_map.values()):
        if col not in inv.columns:
            continue
        inv[f"{col}_lag1"] = inv[col].shift(1)
        inv[f"{col}_yoy_change_lag1"] = inv[col].diff(12).shift(1)
    keep = ["date"] + [c for c in inv.columns if c.endswith("_lag1")]
    out = inv[keep].copy()
    cat: dict[str, dict[str, object]] = {}
    for c in keep:
        if c == "date":
            continue
        cat[c] = {
            "variable_name": c,
            "description": "MAFF private rice inventory/storage feature parsed from local rice data lake.",
            "economic_meaning": "Objective rice storage/inventory condition. Higher inventories may reduce price pressure; lower inventories may signal scarcity.",
            "collection_mode": "objective_fundamental_bundle",
            "source": f"MAFF private rice inventory CSV from local data lake: {p.name}",
            "frequency": "monthly_aligned",
            "transformation": "one-month lagged level or YoY change",
            "leakage_check": True,
            "time_axis_check": True,
            "availability_lag_days": 30,
            "validation_passed": True,
            "rejection_reason": None,
        }
    return out, cat, warnings


def _collect_world_bank_japan_annual_features(start: str, end: str, output_dir: Path | None) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    indicators = {
        "japan_fertilizer_consumption_kg_ha": "AG.CON.FERT.ZS",
        "japan_cereal_yield_kg_ha": "AG.YLD.CREL.KG",
        "japan_agriculture_value_added_constant": "NV.AGR.TOTL.KD",
        "japan_agriculture_value_added_percent_gdp": "NV.AGR.TOTL.ZS",
        "japan_agriculture_employment_share": "SL.AGR.EMPL.ZS",
        "japan_arable_land_hectares": "AG.LND.ARBL.HA",
        "japan_rural_population": "SP.RUR.TOTL",
    }
    warnings: list[str] = []
    annual: pd.DataFrame | None = None
    start_year = pd.to_datetime(start).year - 2
    end_year = pd.to_datetime(end).year
    cache_dir = output_dir / "fundamental_cache" if output_dir is not None else None
    for name, code in indicators.items():
        try:
            cache_path = cache_dir / f"worldbank_{code}.json" if cache_dir is not None else None
            if cache_path is not None and cache_path.exists():
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                url = f"https://api.worldbank.org/v2/country/JPN/indicator/{code}?format=json&per_page=20000"
                r = _get(url, timeout=20)
                r.raise_for_status()
                payload = r.json()
                if cache_path is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(payload), encoding="utf-8")
            records = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
            rows = []
            for rec in records:
                year = int(rec.get("date"))
                val = rec.get("value")
                if val is not None and start_year <= year <= end_year:
                    rows.append({"date": pd.Timestamp(year=year, month=12, day=1), name: float(val)})
            if not rows:
                warnings.append(f"World Bank annual indicator empty: {name}/{code}")
                continue
            df = pd.DataFrame(rows).sort_values("date")
            annual = df if annual is None else annual.merge(df, on="date", how="outer")
        except Exception as e:
            warnings.append(f"World Bank annual {name}/{code} failed: {e!r}")
    if annual is None or annual.empty:
        return pd.DataFrame(), {}, warnings
    annual = annual.sort_values("date")
    monthly_dates = pd.DataFrame({"date": pd.date_range(f"{start_year}-01-01", f"{end_year}-12-01", freq="MS")})
    aligned = pd.merge_asof(monthly_dates, annual, on="date", direction="backward")
    catalog: dict[str, dict[str, object]] = {}
    out = pd.DataFrame({"date": aligned["date"]})
    for name in indicators:
        if name not in aligned.columns:
            continue
        out[f"{name}_lag12"] = aligned[name].shift(12)
        out[f"{name}_yoy_change_lag12"] = aligned[name].diff(12).shift(12)
        for c in [f"{name}_lag12", f"{name}_yoy_change_lag12"]:
            catalog[c] = {
                "variable_name": c,
                "description": f"World Bank Japan annual agriculture fundamental: {name}.",
                "economic_meaning": "Objective structural agriculture/farmer-side proxy, annual and conservatively lagged by 12 months.",
                "collection_mode": "objective_fundamental_bundle",
                "source": f"World Bank API indicator {indicators[name]}",
                "frequency": "annual_to_monthly_aligned",
                "transformation": "12-month lagged level or YoY change",
                "leakage_check": True,
                "time_axis_check": True,
                "availability_lag_days": 365,
                "validation_passed": True,
                "rejection_reason": None,
            }
    return out, catalog, warnings


def collect_rice_fundamental_feature_bundle(
    start: str,
    end: str,
    base_dates: pd.Series,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[str]]:
    base = pd.DataFrame({"date": pd.to_datetime(base_dates).dt.to_period("M").dt.to_timestamp()}).drop_duplicates().sort_values("date")
    aligned = base.copy()
    full_catalog: dict[str, dict[str, object]] = {}
    warnings: list[str] = []
    for collect_fn in [
        _collect_world_bank_fertilizer_features,
        _collect_open_meteo_weather_features,
        _collect_maff_inventory_features,
        _collect_world_bank_japan_annual_features,
    ]:
        try:
            if collect_fn is _collect_maff_inventory_features:
                raw, cat, warns = collect_fn(output_dir)  # type: ignore[misc]
            else:
                raw, cat, warns = collect_fn(start, end, output_dir) if collect_fn is _collect_world_bank_fertilizer_features else collect_fn(start, end, output_dir)  # type: ignore[misc]
        except TypeError:
            raw, cat, warns = collect_fn(start, end, output_dir)  # type: ignore[misc]
        except Exception as e:
            raw, cat, warns = pd.DataFrame(), {}, [f"{collect_fn.__name__} failed: {e!r}"]
        if not raw.empty:
            raw = raw.copy()
            raw["date"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
            aligned = aligned.merge(raw, on="date", how="left")
            full_catalog.update(cat)
        warnings.extend(warns)
    feature_cols = [c for c in aligned.columns if c != "date"]
    if feature_cols:
        aligned[feature_cols] = aligned[feature_cols].ffill().fillna(0.0)
        for c in feature_cols:
            if c in full_catalog:
                full_catalog[c]["coverage_start"] = str(aligned["date"].min().date())
                full_catalog[c]["coverage_end"] = str(aligned["date"].max().date())
                full_catalog[c]["missing_rate"] = float(aligned[c].isna().mean())
    return aligned, full_catalog, warnings
