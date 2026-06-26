"""Public-source discovery helpers for data acquisition.

This module implements:
- DataCatalogCandidate and candidate_to_dict: normalized source-candidate records.
- CKAN/data.go.jp/data.gov search helpers and official-page scrapers.
- Curated candidates for Japan macro, US macro/rates, and rice data sources.
- discover_source_candidates: route a DataRequest to relevant candidate sources.
- rank_candidates_with_openai: optional LLM reranking of source candidates.

Discovery outputs are only candidates; downstream validation still controls whether any data is accepted."""

from __future__ import annotations

import hashlib
import csv
from io import StringIO
import json
import os
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Iterable
from urllib.parse import quote_plus, urljoin

import requests


@dataclass
class DataCatalogCandidate:
    candidate_id: str
    source_site: str
    title: str
    url: str
    description: str = ""
    resource_name: str = ""
    resource_format: str = ""
    organization: str = ""
    matched_query: str = ""
    source_type: str = "catalog"


def candidate_to_dict(candidate: DataCatalogCandidate) -> dict:
    return asdict(candidate)


class _LinkExtractor(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.links: list[tuple[str, str]] = []
        self._current_href: str | None = None
        self._text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self._current_href = urljoin(self.base_url, href)
            self._text_chunks = []

    def handle_data(self, data: str):
        if self._current_href:
            self._text_chunks.append(data)

    def handle_endtag(self, tag: str):
        if tag.lower() == "a" and self._current_href:
            text = _clean_text(" ".join(self._text_chunks))
            if text:
                self.links.append((text, self._current_href))
            self._current_href = None
            self._text_chunks = []


def _clean_text(text: str, max_len: int = 500) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_len]


def _get(url: str, timeout: int = 20) -> requests.Response:
    return requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})


def _decode_japanese_html(content: bytes, fallback: str = "utf-8") -> str:
    candidates = [fallback, "utf-8", "cp932", "shift_jis", "euc_jp"]
    best = ""
    best_score = 10**9
    for enc in candidates:
        try:
            text = content.decode(enc, errors="replace")
        except LookupError:
            continue
        score = text.count("\ufffd") * 10
        if score < best_score:
            best = text
            best_score = score
    return best


def _query_id(query: str) -> str:
    return "q" + hashlib.sha1(query.encode("utf-8")).hexdigest()[:8]


def _keyword_matches(haystack: str, keyword: str) -> bool:
    keyword = keyword.strip().lower()
    if not keyword:
        return False
    if re.fullmatch(r"[a-z][a-z0-9_-]{1,12}", keyword):
        return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", haystack) is not None
    return keyword in haystack


def search_ckan_catalog(api_base: str, source_site: str, query: str, rows: int = 20) -> list[DataCatalogCandidate]:
    url = f"{api_base.rstrip('/')}/package_search?q={quote_plus(query)}&rows={rows}"
    r = _get(url, timeout=20)
    r.raise_for_status()
    payload = json.loads(r.content.decode("utf-8-sig"))
    if not payload.get("success"):
        raise ValueError(f"{source_site} CKAN search failed for {query!r}: {payload}")

    out: list[DataCatalogCandidate] = []
    for pkg_idx, package in enumerate(payload.get("result", {}).get("results", []), start=1):
        package_title = _clean_text(package.get("title") or package.get("name") or "")
        notes = _clean_text(package.get("notes") or "")
        org = package.get("organization") or {}
        organization = _clean_text(org.get("title") or org.get("name") or package.get("author") or "")
        package_url = package.get("url") or package.get("metadata_modified") or ""
        resources = package.get("resources") or []
        if not resources:
            out.append(DataCatalogCandidate(
                candidate_id=f"{source_site}:{_query_id(query)}:{pkg_idx}",
                source_site=source_site,
                title=package_title,
                url=package_url,
                description=notes,
                organization=organization,
                matched_query=query,
                source_type="dataset",
            ))
            continue
        for res_idx, resource in enumerate(resources[:5], start=1):
            out.append(DataCatalogCandidate(
                candidate_id=f"{source_site}:{_query_id(query)}:{pkg_idx}:{res_idx}",
                source_site=source_site,
                title=package_title,
                url=resource.get("url") or package_url,
                description=notes,
                resource_name=_clean_text(resource.get("name") or resource.get("description") or ""),
                resource_format=_clean_text(resource.get("format") or resource.get("mimetype") or ""),
                organization=organization,
                matched_query=query,
                source_type="resource",
            ))
    return out


def search_data_go_jp(query: str, rows: int = 20) -> list[DataCatalogCandidate]:
    return search_ckan_catalog("https://www.data.go.jp/data/api/action", "data.go.jp", query, rows)


def search_data_gov(query: str, rows: int = 20) -> list[DataCatalogCandidate]:
    return search_ckan_catalog("https://catalog.data.gov/api/3/action", "catalog.data.gov", query, rows)


def scrape_official_page_links(
    page_url: str,
    source_site: str,
    keywords: Iterable[str],
    limit: int = 30,
) -> list[DataCatalogCandidate]:
    r = _get(page_url, timeout=20)
    r.raise_for_status()
    html = _decode_japanese_html(r.content, fallback=r.encoding or r.apparent_encoding or "utf-8")
    parser = _LinkExtractor(page_url)
    parser.feed(html)
    kws = [k.lower() for k in keywords if k.strip()]
    out: list[DataCatalogCandidate] = []
    seen: set[str] = set()
    for idx, (text, href) in enumerate(parser.links, start=1):
        haystack = f"{text} {href}".lower()
        if kws and not any(_keyword_matches(haystack, kw) for kw in kws):
            continue
        if href in seen:
            continue
        seen.add(href)
        out.append(DataCatalogCandidate(
            candidate_id=f"{source_site}:{idx}",
            source_site=source_site,
            title=text,
            url=href,
            description=f"Link extracted from {page_url}",
            matched_query=", ".join(keywords),
            source_type="official_page_link",
        ))
        if len(out) >= limit:
            break
    return out


def scrape_boj_time_series_menu(keywords: Iterable[str], limit: int = 80) -> list[DataCatalogCandidate]:
    page_url = "https://www.stat-search.boj.or.jp/"
    r = _get(page_url, timeout=20)
    r.raise_for_status()
    html = _decode_japanese_html(r.content, fallback="cp932")
    kws = [k.lower() for k in keywords if k.strip()]
    pattern = re.compile(
        r'<a\s+class="childMenuItem"\s+href="(?P<href>[^"]+)">(?P<title>.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    out: list[DataCatalogCandidate] = []
    for idx, m in enumerate(pattern.finditer(html), start=1):
        title = _clean_text(re.sub(r"<.*?>", "", m.group("title")))
        href = urljoin(page_url, m.group("href"))
        haystack = f"{title} {href}".lower()
        if kws and not any(_keyword_matches(haystack, kw) for kw in kws):
            continue
        out.append(DataCatalogCandidate(
            candidate_id=f"boj_time_series_menu:{idx}",
            source_site="boj_time_series_search",
            title=title,
            url=href,
            description="BOJ Time-Series Data Search menu item. The bracketed code is the BOJ table/category code.",
            matched_query=", ".join(keywords),
            source_type="boj_time_series_menu",
        ))
        if len(out) >= limit:
            break
    return out


def curated_us_rate_candidates() -> list[DataCatalogCandidate]:
    """Stable official/routine sources for US-side interest-rate variables."""
    rows = [
        (
            "fred:DGS10",
            "FRED",
            "Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity, Quoted on an Investment Basis",
            "https://fred.stlouisfed.org/series/DGS10",
            "Daily 10-year US Treasury constant maturity yield. CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
            "DGS10",
        ),
        (
            "fred:DFF",
            "FRED",
            "Effective Federal Funds Rate",
            "https://fred.stlouisfed.org/series/DFF",
            "Daily effective federal funds rate. CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
            "DFF",
        ),
        (
            "fred:FEDFUNDS",
            "FRED",
            "Federal Funds Effective Rate",
            "https://fred.stlouisfed.org/series/FEDFUNDS",
            "Monthly federal funds effective rate. CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS",
            "FEDFUNDS",
        ),
        (
            "fred:SOFR",
            "FRED",
            "Secured Overnight Financing Rate",
            "https://fred.stlouisfed.org/series/SOFR",
            "Daily SOFR money-market rate. CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR",
            "SOFR",
        ),
        (
            "treasury:daily_rates",
            "U.S. Treasury",
            "Daily Treasury Rates",
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve",
            "Official US Treasury yield curve table; useful when FRED is slow or blocked.",
            "daily treasury yield curve",
        ),
        (
            "federalreserve:h15",
            "Federal Reserve",
            "H.15 Selected Interest Rates",
            "https://www.federalreserve.gov/releases/h15/",
            "Federal Reserve selected interest rates release; source for many Treasury and money-market rates.",
            "H.15",
        ),
    ]
    return [
        DataCatalogCandidate(
            candidate_id=candidate_id,
            source_site=source_site,
            title=title,
            url=url,
            description=description,
            resource_name=resource_name,
            resource_format="HTML/CSV",
            organization=source_site,
            matched_query="curated_us_rates",
            source_type="curated_official",
        )
        for candidate_id, source_site, title, url, description, resource_name in rows
    ]


def curated_japan_macro_candidates() -> list[DataCatalogCandidate]:
    rows = [
        (
            "boj:time_series_top",
            "BOJ",
            "BOJ Time-Series Data Search",
            "https://www.stat-search.boj.or.jp/",
            "BOJ searchable time-series portal covering rates, FX, money, prices, balance of payments, and Tankan.",
            "BOJ time-series portal",
        ),
        (
            "mof:foreign_exchange_intervention",
            "MOF Japan",
            "Foreign Exchange Intervention Operations",
            "https://www.mof.go.jp/english/policy/international_policy/reference/feio/index.html",
            "Ministry of Finance Japan foreign exchange intervention operation records.",
            "FX intervention operations",
        ),
        (
            "mof:balance_of_payments",
            "MOF Japan",
            "Balance of Payments",
            "https://www.mof.go.jp/english/policy/international_policy/reference/balance_of_payments/index.htm",
            "Japan balance of payments official reference page.",
            "balance of payments",
        ),
        (
            "cao:consumer_confidence",
            "Cabinet Office Japan",
            "Consumer Confidence",
            "https://www.esri.cao.go.jp/en/stat/shouhi/shouhi-e.html",
            "Cabinet Office consumer confidence statistics.",
            "consumer confidence",
        ),
        (
            "cao:business_conditions",
            "Cabinet Office Japan",
            "Indexes of Business Conditions",
            "https://www.esri.cao.go.jp/en/stat/di/di-e.html",
            "Cabinet Office coincident/leading economic indexes.",
            "business conditions indexes",
        ),
    ]
    return [
        DataCatalogCandidate(
            candidate_id=candidate_id,
            source_site=source_site,
            title=title,
            url=url,
            description=description,
            resource_name=resource_name,
            resource_format="HTML",
            organization=source_site,
            matched_query="curated_japan_macro",
            source_type="curated_official",
        )
        for candidate_id, source_site, title, url, description, resource_name in rows
    ]


def curated_rice_candidates() -> list[DataCatalogCandidate]:
    """Stable public entry points for Japanese rice-price determinants."""
    rows = [
        (
            "maff:rice_relative_price",
            "MAFF",
            "米の相対取引価格・数量、民間在庫等",
            "https://www.maff.go.jp/j/seisan/keikaku/soukatu/aitaikakaku.html",
            "MAFF page containing rice relative transaction price/quantity, contract/sales situation, private inventory, and rice dealer sales quantity/price CSV/XLSX links.",
            "rice price, transaction quantity, inventory, sales",
        ),
        (
            "estat:retail_price_survey",
            "e-Stat",
            "小売物価統計調査 / Retail Price Survey",
            "https://www.e-stat.go.jp/stat-search?page=1&toukei=00200571",
            "Official Japanese retail price survey; possible retail rice price alternative/validation source.",
            "retail rice price",
        ),
        (
            "maff:crop_statistics",
            "MAFF",
            "作物統計調査 / rice crop statistics",
            "https://www.maff.go.jp/j/tokei/kouhyou/sakumotu/index.html",
            "MAFF crop statistics; possible production/yield/area determinants for rice supply.",
            "rice production yield area",
        ),
        (
            "maff:rice_crop_condition",
            "MAFF",
            "水稲の作柄概況",
            "https://www.maff.go.jp/j/tokei/kouhyou/sakumotu/sakkyou_kome/index.html",
            "Rice crop condition reports; possible expected harvest/supply shock source.",
            "rice crop condition harvest forecast",
        ),
        (
            "jma:past_weather_download",
            "JMA",
            "過去の気象データ・ダウンロード",
            "https://www.data.jma.go.jp/risk/obsdl/index.php",
            "JMA historical weather download; possible temperature/rainfall/sunshine anomalies for rice-producing prefectures.",
            "weather temperature rainfall sunshine",
        ),
        (
            "customs:trade_stats",
            "Japan Customs",
            "Trade Statistics of Japan",
            "https://www.customs.go.jp/toukei/info/index_e.htm",
            "Japan Customs trade statistics; HS1006 rice import quantity/value/unit price.",
            "HS1006 rice import quantity value",
        ),
        (
            "fred:PRICENPQUSDM",
            "FRED",
            "Global price of Rice, Thailand",
            "https://fred.stlouisfed.org/series/PRICENPQUSDM",
            "Monthly global rice price series; CSV endpoint may be https://fred.stlouisfed.org/graph/fredgraph.csv?id=PRICENPQUSDM.",
            "PRICENPQUSDM",
        ),
        (
            "worldbank:pink_sheet",
            "World Bank",
            "Commodity Markets Pink Sheet",
            "https://www.worldbank.org/en/research/commodity-markets",
            "World Bank monthly commodity prices workbook; fallback for international rice price when FRED is unavailable.",
            "monthly rice commodity price",
        ),
    ]
    return [
        DataCatalogCandidate(
            candidate_id=candidate_id,
            source_site=source_site,
            title=title,
            url=url,
            description=description,
            resource_name=resource_name,
            resource_format="HTML/CSV/XLSX",
            organization=source_site,
            matched_query="curated_rice",
            source_type="curated_official",
        )
        for candidate_id, source_site, title, url, description, resource_name in rows
    ]


def _csv_header_preview(url: str, max_cols: int = 30) -> tuple[list[str], str]:
    r = _get(url, timeout=20)
    r.raise_for_status()
    text = _decode_japanese_html(r.content, fallback="utf-8-sig")
    first = next((line for line in text.splitlines() if line.strip()), "")
    try:
        cols = next(csv.reader(StringIO(first)))
    except Exception:
        cols = [c.strip() for c in first.split(",")]
    return cols[:max_cols], text[:300]


def scrape_maff_rice_csv_candidates(limit: int = 80) -> list[DataCatalogCandidate]:
    """Extract actual MAFF rice CSV links and header columns for LLM data planning."""
    page_url = "https://www.maff.go.jp/j/seisan/keikaku/soukatu/aitaikakaku.html"
    links = scrape_official_page_links(
        page_url,
        "maff_rice_page",
        ["csv", ".csv", "CSV", "価格", "数量", "在庫", "販売", "契約", "相対取引"],
        limit=limit,
    )
    out: list[DataCatalogCandidate] = []
    errors: list[str] = []
    for idx, c in enumerate(links, start=1):
        if ".csv" not in c.url.lower():
            continue
        try:
            columns, sample = _csv_header_preview(c.url, max_cols=36)
            desc = (
                f"{c.description}; actual CSV header columns: {columns}; "
                f"sample prefix: {_clean_text(sample, 240)}"
            )
        except Exception as e:
            errors.append(f"{c.url}: {e!r}")
            desc = c.description + f"; CSV header preview failed: {e!r}"
        out.append(DataCatalogCandidate(
            candidate_id=f"maff_rice_csv:{idx}",
            source_site="MAFF rice CSV",
            title=c.title,
            url=c.url,
            description=desc,
            resource_name="MAFF rice linked CSV",
            resource_format="CSV",
            organization="MAFF",
            matched_query="rice price inventory sales quantity",
            source_type="official_csv_with_columns",
        ))
    if errors:
        out.append(DataCatalogCandidate(
            candidate_id="maff_rice_csv_errors",
            source_site="system",
            title="MAFF rice CSV preview errors",
            url="",
            description="; ".join(errors[:8]),
            source_type="diagnostic",
        ))
    return out


def discover_rice_source_candidates(
    query_terms: list[str],
    max_per_query: int = 8,
    include_official_pages: bool = True,
) -> list[DataCatalogCandidate]:
    candidates: list[DataCatalogCandidate] = []
    errors: list[str] = []
    candidates.extend(curated_rice_candidates())
    if include_official_pages:
        try:
            candidates.extend(scrape_maff_rice_csv_candidates(limit=80))
        except Exception as e:
            errors.append(f"MAFF rice CSV scrape failed: {e!r}")
        official_pages = [
            ("maff_crop_stats", "https://www.maff.go.jp/j/tokei/kouhyou/sakumotu/index.html", ["水稲", "米", "収量", "作付", "収穫", "csv", "xls"]),
            ("maff_rice_crop_condition", "https://www.maff.go.jp/j/tokei/kouhyou/sakumotu/sakkyou_kome/index.html", ["水稲", "作柄", "予想収穫量", "csv", "xls"]),
            ("customs_trade_stats", "https://www.customs.go.jp/toukei/info/index_e.htm", ["trade", "statistics", "commodity", "HS", "download"]),
            ("worldbank_commodity", "https://www.worldbank.org/en/research/commodity-markets", ["pink sheet", "monthly", "xls", "commodity"]),
        ]
        for source_site, page_url, defaults in official_pages:
            try:
                candidates.extend(scrape_official_page_links(page_url, source_site, query_terms + defaults, limit=20))
            except Exception as e:
                errors.append(f"{source_site} page scrape failed: {e!r}")
    for query in query_terms[:6]:
        try:
            candidates.extend(search_data_go_jp(query, rows=max_per_query))
        except Exception as e:
            errors.append(f"data.go.jp rice query {query!r} failed: {e!r}")
    return _dedupe_with_errors(candidates, errors)


def discover_japan_source_candidates(
    query_terms: list[str],
    max_per_query: int = 12,
    include_official_pages: bool = True,
) -> list[DataCatalogCandidate]:
    candidates: list[DataCatalogCandidate] = []
    errors: list[str] = []
    candidates.extend(curated_japan_macro_candidates())
    for query in query_terms:
        try:
            candidates.extend(search_data_go_jp(query, rows=max_per_query))
        except Exception as e:
            errors.append(f"data.go.jp query {query!r} failed: {e!r}")

    if include_official_pages:
        boj_keywords = query_terms + [
            "\u91d1\u5229",  # interest rate
            "\u70ba\u66ff",  # exchange rate
            "\u56fd\u969b\u53ce\u652f",  # balance of payments
            "\u5916\u56fd\u70ba\u66ff",  # foreign exchange
            "market",
            "foreign exchange",
            "interest",
        ]
        try:
            candidates.extend(scrape_boj_time_series_menu(boj_keywords, limit=80))
        except Exception as e:
            errors.append(f"boj_time_series_menu scrape failed: {e!r}")
        official_pages = [
            ("boj_statistics", "https://www.boj.or.jp/en/statistics/index.htm", ["foreign exchange", "exchange", "market", "yield"]),
            ("mof_international_policy", "https://www.mof.go.jp/english/policy/international_policy/reference/", ["foreign exchange", "balance", "securities", "international", "yen"]),
            ("cao_statistics", "https://www.esri.cao.go.jp/en/stat/menu.html", ["business", "consumer", "gdp", "statistics", "economic"]),
        ]
        for source_site, page_url, defaults in official_pages:
            try:
                candidates.extend(scrape_official_page_links(page_url, source_site, query_terms + defaults, limit=20))
            except Exception as e:
                errors.append(f"{source_site} page scrape failed: {e!r}")
    return _dedupe_with_errors(candidates, errors)


def discover_us_source_candidates(query_terms: list[str], max_per_query: int = 10) -> list[DataCatalogCandidate]:
    candidates: list[DataCatalogCandidate] = []
    errors: list[str] = []
    candidates.extend(curated_us_rate_candidates())
    for query in query_terms:
        try:
            candidates.extend(search_data_gov(query, rows=max_per_query))
        except Exception as e:
            errors.append(f"catalog.data.gov query {query!r} failed: {e!r}")
    official_pages = [
        ("federalreserve", "https://www.federalreserve.gov/data.htm", ["interest", "rates", "h15", "exchange", "financial"]),
        ("treasury_interest_rates", "https://home.treasury.gov/resource-center/data-chart-center/interest-rates", ["daily treasury", "yield", "interest", "rates"]),
    ]
    for source_site, page_url, defaults in official_pages:
        try:
            candidates.extend(scrape_official_page_links(page_url, source_site, query_terms + defaults, limit=20))
        except Exception as e:
            errors.append(f"{source_site} page scrape failed: {e!r}")
    return _dedupe_with_errors(candidates, errors)


def discover_source_candidates(
    query_terms: list[str],
    scope: str = "all",
    max_per_query: int = 10,
) -> list[DataCatalogCandidate]:
    if scope == "rice":
        return discover_rice_source_candidates(query_terms, max_per_query=max_per_query)
    if scope == "japan":
        return discover_japan_source_candidates(query_terms, max_per_query=max_per_query)
    if scope == "us":
        return discover_us_source_candidates(query_terms, max_per_query=max_per_query)
    if scope != "all":
        raise ValueError("scope must be one of: all, japan, us, rice")
    return _dedupe_with_errors(
        discover_japan_source_candidates(query_terms, max_per_query=max_per_query)
        + discover_us_source_candidates(query_terms, max_per_query=max_per_query),
        [],
    )


def _dedupe_with_errors(candidates: list[DataCatalogCandidate], errors: list[str]) -> list[DataCatalogCandidate]:
    deduped: list[DataCatalogCandidate] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for c in candidates:
        key = (c.source_site, c.title, c.url)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(c)
    if errors:
        deduped.append(DataCatalogCandidate(
            candidate_id="discovery_errors",
            source_site="system",
            title="Discovery errors",
            url="",
            description="; ".join(errors),
            source_type="diagnostic",
        ))
    return deduped


def rank_candidates_with_openai(
    variable_name: str,
    economic_meaning: str,
    candidates: list[DataCatalogCandidate],
    model: str = "gpt-4o-mini",
    top_n: int = 8,
) -> dict:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai package is not installed or unavailable on PYTHONPATH") from e
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    compact = [
        {
            "candidate_id": c.candidate_id,
            "source_site": c.source_site,
            "title": c.title,
            "resource_name": c.resource_name,
            "resource_format": c.resource_format,
            "organization": c.organization,
            "url": c.url,
            "description": c.description[:700],
        }
        for c in candidates
        if c.source_type != "diagnostic"
    ][:120]
    prompt = f"""
We need data sources for a USD/JPY research agent.

Requested variable:
- variable_name: {variable_name}
- economic_meaning: {economic_meaning}

Below are real candidate dataset/resource names and links discovered from trusted official or public data sites.
Do not invent sources. Choose from the candidate list only.

For each selected candidate, judge:
- whether it likely contains the requested variable, a component of the requested variable, or a close proxy
- what exact series/table name to inspect
- expected frequency
- release lag / available_date caution
- why it may fail

If the variable is composite, such as a US-Japan rate spread, you may select multiple component candidates
and state which side/component each one covers.

Proxy preference rules for USD/JPY rate-differential variables:
- Prefer government-bond yields, policy rates, overnight/money-market rates, or Treasury/Fed/BOJ market-rate tables.
- Prefer daily market-rate series when the requested frequency is daily.
- Treat bank lending/deposit rates as weaker proxies unless the request explicitly asks for lending/deposit rates.
- Do not choose Bloomberg, Refinitiv, or paid/proprietary sources unless they appear as public candidates.

Return JSON only:
{{
  "variable_name": "{variable_name}",
  "is_candidate_present": true,
  "ranked_candidates": [
    {{
      "rank": 1,
      "candidate_id": "...",
      "confidence": 0.0,
      "match_type": "exact | component | close_proxy | weak_proxy",
      "component_role": "full_variable | us_side | japan_side | proxy | unknown",
      "reason": "...",
      "series_or_table_to_inspect": "...",
      "expected_frequency": "...",
      "time_axis_caution": "...",
      "failure_risk": "..."
    }}
  ],
  "if_not_present_next_search_terms": ["..."],
  "notes": ["..."]
}}

Candidates:
{json.dumps(compact, ensure_ascii=False, indent=2)}
""".strip()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful economic data-source matching assistant. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    payload = json.loads(resp.choices[0].message.content or "{}")
    ranked = payload.get("ranked_candidates", [])
    if isinstance(ranked, list):
        payload["ranked_candidates"] = ranked[:top_n]
    return payload
