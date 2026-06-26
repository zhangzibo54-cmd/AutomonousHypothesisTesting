"""Local data-lake builder for rice-related source files.

This module implements:
- build_rice_data_lake: download/inspect candidate source files and write a catalog.
- compact_rice_data_lake_for_prompt: create a short source summary suitable for LLM prompts.
- Small helpers for safe filenames, HTTP download, text decoding, and table preview extraction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from io import BytesIO, StringIO
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from .source_catalog import candidate_to_dict, discover_source_candidates
from .utils import write_json


@dataclass
class RiceDataLakeEntry:
    candidate_id: str
    source_site: str
    title: str
    url: str
    status: str
    local_path: str = ""
    file_type: str = ""
    row_count: int | None = None
    column_names: list[str] | None = None
    sheet_names: list[str] | None = None
    preview: str = ""
    description: str = ""
    error: str = ""


def _safe_filename(url: str, fallback: str) -> str:
    path = urlparse(url).path
    name = Path(path).name or fallback
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    if "." not in name:
        name += ".dat"
    return name[:120]


def _get(url: str, timeout: int = 25) -> requests.Response:
    return requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})


def _decode_text(content: bytes) -> str:
    best = ""
    best_score = 10**9
    for enc in ["utf-8-sig", "utf-8", "cp932", "shift_jis", "euc_jp", "latin1"]:
        try:
            text = content.decode(enc, errors="replace")
        except Exception:
            continue
        score = text.count("\ufffd") * 10
        if score < best_score:
            best = text
            best_score = score
    return best


def _inspect_table_bytes(content: bytes, file_type: str) -> tuple[int | None, list[str], list[str], str]:
    file_type = file_type.lower()
    if file_type == "csv":
        text = _decode_text(content)
        df = pd.read_csv(StringIO(text), nrows=200)
        preview = "\n".join(text.splitlines()[:5])
        return int(len(df)), [str(c) for c in df.columns], [], preview[:1200]
    if file_type in {"xlsx", "xls"}:
        bio = BytesIO(content)
        excel = pd.ExcelFile(bio)
        sheet_names = list(excel.sheet_names)
        columns: list[str] = []
        preview_parts: list[str] = []
        for sheet in sheet_names[:3]:
            try:
                df = pd.read_excel(BytesIO(content), sheet_name=sheet, nrows=30, header=None)
                # Preserve raw rows because Japanese government Excel files often
                # have merged/multi-row headers.  This gives the LLM actual labels.
                raw_lines = []
                for _, row in df.head(8).iterrows():
                    vals = [str(x) for x in row.tolist() if str(x) != "nan"]
                    if vals:
                        raw_lines.append(" | ".join(vals[:12]))
                preview_parts.append(f"[sheet={sheet}]\n" + "\n".join(raw_lines))
                header_df = pd.read_excel(BytesIO(content), sheet_name=sheet, nrows=1)
                columns.extend([f"{sheet}:{c}" for c in header_df.columns])
            except Exception as e:
                preview_parts.append(f"[sheet={sheet}] inspect failed: {e!r}")
        return None, columns[:80], sheet_names, "\n\n".join(preview_parts)[:2000]
    return None, [], [], ""


def build_rice_data_lake(output_dir: Path, *, max_downloads: int = 120, refresh: bool = False) -> list[dict]:
    """Download/inspect rice-price-related public data candidates for LLM planning.

    This is deliberately separate from model evaluation.  It creates an
    auditable "data lake catalog" of downloaded files, columns, and candidate
    sources.  The LLM can propose variables using this catalog, while the normal
    FeatureStore/validator still decides whether a selected feature enters the
    model.
    """
    lake_dir = output_dir / "rice_data_lake"
    raw_dir = lake_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = lake_dir / "rice_data_lake_catalog.json"
    if catalog_path.exists() and not refresh:
        try:
            return __import__("json").loads(catalog_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    query_terms = [
        "rice price",
        "rice inventory",
        "rice sales quantity",
        "rice transaction quantity",
        "rice import HS1006",
        "rice weather temperature rainfall",
        "global rice price",
        "米 価格 数量 在庫 販売",
    ]
    candidates = discover_source_candidates(query_terms, scope="rice", max_per_query=5)
    entries: list[RiceDataLakeEntry] = []
    downloaded = 0
    seen_urls: set[str] = set()
    for c in candidates:
        url = c.url or ""
        lower = url.lower()
        is_downloadable = any(lower.split("?")[0].endswith(ext) for ext in [".csv", ".xlsx", ".xls"])
        if not is_downloadable:
            entries.append(RiceDataLakeEntry(
                candidate_id=c.candidate_id,
                source_site=c.source_site,
                title=c.title,
                url=url,
                status="candidate_not_downloaded",
                description=c.description,
            ))
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        if downloaded >= max_downloads:
            entries.append(RiceDataLakeEntry(
                candidate_id=c.candidate_id,
                source_site=c.source_site,
                title=c.title,
                url=url,
                status="candidate_not_downloaded_limit_reached",
                description=c.description,
            ))
            continue
        ext = lower.split("?")[0].rsplit(".", 1)[-1]
        local_name = _safe_filename(url, f"rice_candidate_{downloaded + 1}.{ext}")
        local_path = raw_dir / local_name
        try:
            if local_path.exists() and local_path.stat().st_size > 0:
                content = local_path.read_bytes()
            else:
                r = _get(url, timeout=25)
                r.raise_for_status()
                content = r.content
                # Hash prefix prevents accidental overwrites when two URLs share a name.
                h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
                local_path = raw_dir / f"{h}_{local_name}"
                local_path.write_bytes(content)
            row_count, columns, sheets, preview = _inspect_table_bytes(content, ext)
            entries.append(RiceDataLakeEntry(
                candidate_id=c.candidate_id,
                source_site=c.source_site,
                title=c.title,
                url=url,
                status="downloaded",
                local_path=str(local_path),
                file_type=ext,
                row_count=row_count,
                column_names=columns[:80],
                sheet_names=sheets[:20],
                preview=preview,
                description=c.description,
            ))
            downloaded += 1
        except Exception as e:
            entries.append(RiceDataLakeEntry(
                candidate_id=c.candidate_id,
                source_site=c.source_site,
                title=c.title,
                url=url,
                status="download_or_inspect_failed",
                file_type=ext,
                description=c.description,
                error=repr(e),
            ))

    payload = [asdict(e) for e in entries]
    write_json(catalog_path, payload)
    md_lines = [
        "# Rice Data Lake Catalog",
        "",
        "Downloaded files and not-yet-downloaded candidate sources for LLM data planning.",
        "",
        "| status | source | title | file | columns/preview | url |",
        "|---|---|---|---|---|---|",
    ]
    for e in entries[:160]:
        cols = ", ".join((e.column_names or [])[:12])
        if not cols:
            cols = (e.preview or e.description or e.error).replace("\n", " ")[:260]
        md_lines.append(
            f"| {e.status} | {e.source_site} | {e.title.replace('|', '/')} | {e.file_type} | "
            f"{cols.replace('|', '/')} | {e.url} |"
        )
    (lake_dir / "rice_data_lake_catalog.md").write_text("\n".join(md_lines), encoding="utf-8")
    # Also save raw discovered candidates for audit.
    write_json(lake_dir / "rice_discovered_candidates.json", [candidate_to_dict(c) for c in candidates])
    return payload


def _find_existing_catalog(output_dir: Path) -> Path | None:
    candidates = [
        output_dir / "rice_data_lake" / "rice_data_lake_catalog.json",
        output_dir.parent / "rice_data_lake_build" / "rice_data_lake" / "rice_data_lake_catalog.json",
        output_dir.parent / "rice_data_lake_build" / "rice_data_lake_catalog.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def compact_rice_data_lake_for_prompt(output_dir: Path, max_entries: int = 50) -> list[dict]:
    existing = _find_existing_catalog(output_dir)
    if existing is not None:
        catalog = __import__("json").loads(existing.read_text(encoding="utf-8"))
    else:
        catalog = build_rice_data_lake(output_dir, max_downloads=120, refresh=False)
    downloaded = [x for x in catalog if x.get("status") == "downloaded"]
    not_downloaded = [x for x in catalog if x.get("status") != "downloaded"]
    selected = (downloaded[:max_entries] + not_downloaded[: max(0, max_entries - len(downloaded[:max_entries]))])[:max_entries]
    compact = []
    for x in selected:
        compact.append({
            "candidate_id": x.get("candidate_id"),
            "source_site": x.get("source_site"),
            "title": x.get("title"),
            "status": x.get("status"),
            "url": x.get("url"),
            "local_path": x.get("local_path"),
            "file_type": x.get("file_type"),
            "columns": (x.get("column_names") or [])[:30],
            "sheet_names": (x.get("sheet_names") or [])[:10],
            "preview": str(x.get("preview") or x.get("description") or x.get("error") or "")[:700],
        })
    return compact
