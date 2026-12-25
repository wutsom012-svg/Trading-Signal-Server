# -*- coding: utf-8 -*-
"""Zero-Key + Optional Free-Tier Public Market Context (Shadow Context Only).

Provides fail-open, cached public market metadata without blocking or vetoing
any trading signal:
- Frankfurter API: USD/THB exchange rate (12h cache)
- Nager.Date API: US market holiday check in Asia/Bangkok (UTC+7) (30d cache)
- Finlight REST API v3 (opt-in via FINLIGHT_API_KEY): macro news sentiment (30m cache)
- QuickChart: Equity Curve line chart URL builder (latest <= 50 points)
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_FILE = BASE_DIR / "cache" / "public_api_cache.json"
TH_TZ = timezone(timedelta(hours=7))

HTTP_TIMEOUT_SEC = 5
USD_THB_TTL_SEC = 12 * 3600       # 12 hours
US_HOLIDAY_TTL_SEC = 30 * 86400   # 30 days
FINLIGHT_TTL_SEC = 30 * 60        # 30 minutes

FRANKFURTER_URL = "https://api.frankfurter.dev/v1/latest?base=USD&symbols=THB"
NAGER_US_HOLIDAY_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/US"
FINLIGHT_SEARCH_URL = "https://api.finlight.me/v3/articles/search"
QUICKCHART_BASE_URL = "https://quickchart.io/chart"

DEFAULT_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Trading-Signal-Server/1.0",
}


def _now_th_str() -> str:
    return datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")


def _today_th_str() -> str:
    return datetime.now(TH_TZ).strftime("%Y-%m-%d")


def _read_cache() -> dict[str, Any]:
    try:
        if not CACHE_FILE.exists():
            return {}
        raw = CACHE_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_cache(cache: dict[str, Any]) -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CACHE_FILE.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(CACHE_FILE)
    except Exception:
        pass


def _get_cache_entry(key: str, ttl_sec: int) -> tuple[bool, Any, bool]:
    """Return (is_fresh, value, has_value)."""
    cache = _read_cache()
    entry = cache.get(key)
    if not isinstance(entry, dict) or "value" not in entry:
        return False, None, False
    ts = entry.get("ts")
    try:
        age = time.time() - float(ts)
    except (TypeError, ValueError):
        return False, entry.get("value"), True
    return (0 <= age < ttl_sec), entry.get("value"), True


def _set_cache_entry(key: str, value: Any) -> None:
    cache = _read_cache()
    cache[key] = {
        "ts": time.time(),
        "updated_at_th": _now_th_str(),
        "value": value,
    }
    _write_cache(cache)


def _http_get_json(url: str, timeout: float = HTTP_TIMEOUT_SEC) -> Any:
    req = urllib.request.Request(url, headers=DEFAULT_HEADERS, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = HTTP_TIMEOUT_SEC,
) -> Any:
    merged_headers = dict(DEFAULT_HEADERS)
    merged_headers["Content-Type"] = "application/json"
    if headers:
        merged_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=merged_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
        body = resp.read().decode("utf-8")
    return json.loads(body)


def get_usd_thb_rate() -> float | None:
    """Fetch latest USD/THB rate from Frankfurter (timeout=5s, 12h cache, fail-open)."""
    cache_key = "usd_thb_rate"
    try:
        is_fresh, cached_val, has_cached = _get_cache_entry(cache_key, USD_THB_TTL_SEC)
        if is_fresh and isinstance(cached_val, (int, float)) and cached_val > 0:
            return float(cached_val)

        try:
            data = _http_get_json(FRANKFURTER_URL, timeout=HTTP_TIMEOUT_SEC)
            rates = data.get("rates") if isinstance(data, dict) else None
            raw_thb = rates.get("THB") if isinstance(rates, dict) else None
            rate = float(raw_thb)
            if rate > 0:
                rate = round(rate, 4)
                _set_cache_entry(cache_key, rate)
                return rate
        except Exception:
            pass

        if has_cached and isinstance(cached_val, (int, float)) and cached_val > 0:
            return float(cached_val)
        return None
    except Exception:
        return None


def _match_us_holiday(holidays: list[Any], target_date: str) -> tuple[bool, str | None]:
    for item in holidays:
        if not isinstance(item, dict):
            continue
        if str(item.get("date", "")).strip() != target_date:
            continue
        name = str(item.get("name") or item.get("localName") or "").strip()
        is_global = bool(item.get("global"))
        # Include federal/bank global holidays plus Good Friday (NYSE/CME market closure)
        if is_global or name.lower() == "good friday":
            return True, (name or "US Public Holiday")
    return False, None


def is_us_market_holiday(date_str: str | None = None) -> tuple[bool, str | None]:
    """Check if date_str (default today Asia/Bangkok UTC+7) is a US market holiday (30d cache, fail-open)."""
    try:
        target_date = (date_str or _today_th_str()).strip()
        try:
            parsed = datetime.strptime(target_date, "%Y-%m-%d")
        except ValueError:
            return False, None

        year = parsed.year
        cache_key = f"us_holidays_{year}"
        is_fresh, cached_val, has_cached = _get_cache_entry(cache_key, US_HOLIDAY_TTL_SEC)
        if is_fresh and isinstance(cached_val, list):
            return _match_us_holiday(cached_val, target_date)

        try:
            url = NAGER_US_HOLIDAY_URL.format(year=year)
            data = _http_get_json(url, timeout=HTTP_TIMEOUT_SEC)
            if isinstance(data, list):
                _set_cache_entry(cache_key, data)
                return _match_us_holiday(data, target_date)
        except Exception:
            pass

        if has_cached and isinstance(cached_val, list):
            return _match_us_holiday(cached_val, target_date)
        return False, None
    except Exception:
        return False, None


def _parse_finlight_article(item: dict[str, Any]) -> dict[str, Any]:
    title = str(item.get("title") or "").strip()
    sent_obj = item.get("sentiment")
    label = "neutral"
    confidence: float | None = None

    if isinstance(sent_obj, dict):
        raw_label = str(sent_obj.get("label") or "").strip().lower()
        if raw_label:
            label = raw_label
        raw_conf = sent_obj.get("confidence")
        if raw_conf is None:
            raw_conf = sent_obj.get("score")
        try:
            if raw_conf is not None:
                confidence = round(float(raw_conf), 4)
        except (TypeError, ValueError):
            confidence = None
    elif isinstance(sent_obj, str) and sent_obj.strip():
        label = sent_obj.strip().lower()
        try:
            raw_conf = item.get("confidence")
            if raw_conf is not None:
                confidence = round(float(raw_conf), 4)
        except (TypeError, ValueError):
            confidence = None

    score: float | None = None
    if confidence is not None:
        if label == "positive":
            score = confidence
        elif label == "negative":
            score = -confidence
        else:
            score = 0.0

    src = item.get("source")
    source_domain = str(src.get("domain") or "") if isinstance(src, dict) else str(src or "")

    return {
        "title": title,
        "sentiment": label,
        "confidence": confidence,
        "score": score,
        "source": source_domain,
        "published_at": str(item.get("publishedAt") or item.get("availableAt") or ""),
        "link": str(item.get("link") or ""),
    }


def get_macro_news_sentiment(
    query: str = "Fed OR CPI OR Gold OR Bitcoin",
    limit: int = 3,
) -> list[dict]:
    """Fetch macro news + sentiment from Finlight REST API v3 (opt-in via FINLIGHT_API_KEY, 30m cache, fail-open)."""
    try:
        api_key = (os.getenv("FINLIGHT_API_KEY") or "").strip()
        if not api_key:
            return []

        safe_limit = max(1, min(int(limit or 3), 20))
        cache_key = f"finlight:{query.strip()}:{safe_limit}"
        is_fresh, cached_val, has_cached = _get_cache_entry(cache_key, FINLIGHT_TTL_SEC)
        if is_fresh and isinstance(cached_val, list):
            return cached_val

        try:
            data = _http_post_json(
                FINLIGHT_SEARCH_URL,
                payload={"query": query, "limit": safe_limit},
                headers={"X-API-KEY": api_key},
                timeout=HTTP_TIMEOUT_SEC,
            )
            raw_articles = data.get("articles") if isinstance(data, dict) else None
            if isinstance(raw_articles, list):
                parsed = [
                    _parse_finlight_article(a)
                    for a in raw_articles[:safe_limit]
                    if isinstance(a, dict) and str(a.get("title") or "").strip()
                ]
                _set_cache_entry(cache_key, parsed)
                return parsed
        except Exception:
            pass

        if has_cached and isinstance(cached_val, list):
            return cached_val
        return []
    except Exception:
        return []


def build_quickchart_equity_url(labels: list[str], cum_r: list[float]) -> str | None:
    """Build a QuickChart line chart URL for Cumulative R (latest <= 50 points, fail-open)."""
    try:
        if not labels or not cum_r:
            return None

        pair_count = min(len(labels), len(cum_r))
        if pair_count <= 0:
            return None

        clean_labels: list[str] = []
        clean_values: list[float] = []
        for lbl, val in zip(labels[-pair_count:], cum_r[-pair_count:]):
            try:
                num = float(val)
                if not math.isfinite(num):
                    continue
                num = round(num, 2)
            except (TypeError, ValueError):
                continue
            clean_labels.append(str(lbl)[:16])
            clean_values.append(num)

        if not clean_values:
            return None

        clean_labels = clean_labels[-50:]
        clean_values = clean_values[-50:]

        line_color = "#16a34a" if clean_values[-1] >= 0 else "#dc2626"
        fill_color = "rgba(22,163,74,0.12)" if clean_values[-1] >= 0 else "rgba(220,38,38,0.12)"

        chart_cfg = {
            "type": "line",
            "data": {
                "labels": clean_labels,
                "datasets": [
                    {
                        "label": "Cum R",
                        "data": clean_values,
                        "fill": True,
                        "borderColor": line_color,
                        "backgroundColor": fill_color,
                        "borderWidth": 2,
                        "pointRadius": 2,
                        "tension": 0.15,
                    }
                ],
            },
            "options": {
                "plugins": {
                    "title": {
                        "display": True,
                        "text": f"Equity Curve ({clean_values[-1]:+.2f}R | {len(clean_values)} trades)",
                    },
                    "legend": {"display": False},
                },
                "scales": {
                    "y": {"title": {"display": True, "text": "Cumulative R"}},
                },
            },
        }
        compact_json = json.dumps(chart_cfg, separators=(",", ":"), ensure_ascii=False)
        encoded = urllib.parse.quote(compact_json, safe="")
        return f"{QUICKCHART_BASE_URL}?c={encoded}"
    except Exception:
        return None


def format_shadow_context_line() -> str:
    """Build a single compact Shadow Context line for Telegram alerts (strictly fail-open)."""
    try:
        parts: list[str] = []

        rate = get_usd_thb_rate()
        if rate is not None:
            parts.append(f"USD/THB {rate:.2f}")

        is_hol, hol_name = is_us_market_holiday()
        if is_hol:
            parts.append(f"🇺🇸 วันหยุดตลาด US ({hol_name or 'Holiday'})")

        if (os.getenv("FINLIGHT_API_KEY") or "").strip():
            articles = get_macro_news_sentiment()
            if articles:
                pos = sum(1 for a in articles if a.get("sentiment") == "positive")
                neg = sum(1 for a in articles if a.get("sentiment") == "negative")
                neu = len(articles) - pos - neg
                scores = [float(a["score"]) for a in articles if isinstance(a.get("score"), (int, float))]
                if scores:
                    avg_score = sum(scores) / len(scores)
                    parts.append(f"📰 Finlight: +{pos}/-{neg}/={neu} (avg {avg_score:+.2f})")
                else:
                    parts.append(f"📰 Finlight: +{pos}/-{neg}/={neu}")

        if not parts:
            return ""
        return "🌐 Shadow Context: " + " | ".join(parts)
    except Exception:
        return ""
