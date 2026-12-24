# -*- coding: utf-8 -*-
"""
V16.2 Silent News Cause-Effect & Cross-Asset Learning DB.
- Persists categorized macro/geopolitical/tech/crypto headlines permanently in cache/news_cause_effect_db.jsonl
- Snapshots full cross-asset state (PAXG, BTC, GOLD, DXY, US10Y, OIL, VIX, SP500, QQQ, NVDA) at capture time
- Auto-evaluates real +1h, +4h, +24h market reactions via OKX candles inside feedback_bot.py
- Zero Telegram spam: purely quantitative empirical memory fed into Oracle/Macro Boom decisions
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
NEWS_DB_FILE = BASE_DIR / "cache" / "news_cause_effect_db.jsonl"
TH_TZ = timezone(timedelta(hours=7))
OKX_REST = "https://www.okx.com"

CATEGORY_RULES = [
    ("TECH_SANCTION", r"\b(nvidia|nvda|chip\s*ban|export\s*ban|semiconductor|tsmc|ai\s*chip|smuggl|export\s*control|sanction.*chip|chip.*iran|chip.*russia)\b"),
    ("WAR_GEO", r"\b(war|iran|israel|russia|ukraine|drone|missile|strike|attack|middle\s*east|gaza|taiwan|tariff|trade\s*war|sanction|geopolitic)\b"),
    ("FED_RATES", r"\b(fed|federal\s*reserve|powell|fomc|rate\s*cut|rate\s*hike|interest\s*rate|treasury\s*yield|bond\s*yield)\b"),
    ("INFLATION_MACRO", r"\b(cpi|pce|ppi|inflation|gdp|nonfarm|nfp|payroll|unemployment|jobless|recession|retail\s*sales)\b"),
    ("OIL_ENERGY", r"\b(crude\s*oil|opec|brent|wti|oil\s*price|oil\s*inventor|energy\s*crisis)\b"),
    ("CRYPTO_REG", r"\b(bitcoin|btc|crypto|sec\s|etf|stablecoin|quantum|binance|coinbase|short\s*squeeze)\b"),
    ("GOLD_MACRO", r"\b(gold|xau|silver|bullion|central\s*bank|safe[- ]haven|dollar\s*strength|usd)\b"),
]


def normalize_headline_key(title: str) -> str:
    t = re.sub(r"\s*\([+-]?\d+\s*[mh](?:\s*\d+\s*[mh])?\)\s*$", "", str(title or "").strip(), flags=re.IGNORECASE)
    t = re.sub(r"\s*-\s*[A-Za-z0-9 .&']+$", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def classify_news_categories(title: str) -> list[str]:
    low = str(title or "").lower()
    cats = [cat for cat, pat in CATEGORY_RULES if re.search(pat, low, flags=re.IGNORECASE)]
    return cats


def _fetch_okx_last_price(inst_id: str) -> float | None:
    try:
        r = requests.get(f"{OKX_REST}/api/v5/market/ticker", params={"instId": inst_id}, timeout=6)
        data = r.json().get("data") or []
        if data:
            px = float(data[0].get("last", 0) or 0)
            return round(px, 2) if px > 0 else None
    except Exception:
        return None
    return None


def _fetch_okx_candles_15m(inst_id: str, limit: int = 160) -> pd.DataFrame:
    try:
        r = requests.get(f"{OKX_REST}/api/v5/market/candles", params={"instId": inst_id, "bar": "15m", "limit": str(limit)}, timeout=8)
        rows = r.json().get("data") or []
        if not rows:
            return pd.DataFrame()
        rows = list(reversed(rows))
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "volCcy", "volCcyQuote", "confirm"])
        df["ts_ms"] = pd.to_numeric(df["ts"], errors="coerce").astype("int64")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        return df.dropna(subset=["ts_ms", "close"]).sort_values("ts_ms").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _load_records(db_path: Path = NEWS_DB_FILE) -> list[dict]:
    if not db_path.exists():
        return []
    recs = []
    for raw in db_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                recs.append(obj)
        except Exception:
            continue
    return recs


def _write_records(recs: list[dict], db_path: Path = NEWS_DB_FILE):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + ("\n" if recs else ""),
        encoding="utf-8",
    )


def capture_news_events(
    headlines: list[str],
    world_snapshot: dict | None = None,
    source_tag: str = "macro",
    db_path: Path = NEWS_DB_FILE,
    price_fetcher=None,
) -> int:
    """Silently capture categorized market news + full cross-asset snapshot into permanent JSONL DB."""
    clean = [str(x).strip() for x in (headlines or []) if str(x).strip()]
    if not clean:
        return 0

    existing = _load_records(db_path)
    seen_keys = {str(r.get("key", "")) for r in existing if r.get("key")}

    new_items = []
    for title in clean:
        key = normalize_headline_key(title)
        if not key or key in seen_keys:
            continue
        cats = classify_news_categories(title)
        if not cats:
            continue
        seen_keys.add(key)
        new_items.append((title, key, cats))

    if not new_items:
        return 0

    getter = price_fetcher or _fetch_okx_last_price
    paxg_px = getter("PAXG-USDT")
    btc_px = getter("BTC-USDT-SWAP")

    assets_raw = (world_snapshot or {}).get("assets", {}) if isinstance(world_snapshot, dict) else {}
    snap_compact = {}
    for k in ("GOLD", "OIL", "DXY", "US10Y", "VIX", "SP500", "QQQ", "NVDA"):
        a = assets_raw.get(k)
        if isinstance(a, dict) and a.get("price") is not None:
            snap_compact[k] = {
                "p": a.get("price"),
                "c4h": a.get("chg_4h", 0.0),
                "c24h": a.get("chg_24h", 0.0),
            }

    now_ts = int(time.time())
    now_th = datetime.fromtimestamp(now_ts, tz=TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")

    for title, key, cats in new_items:
        existing.append({
            "key": key,
            "title": title[:220],
            "categories": cats,
            "source": source_tag,
            "captured_ts": now_ts,
            "captured_th": now_th,
            "base_prices": {"PAXG": paxg_px, "BTC": btc_px},
            "cross_assets": snap_compact,
            "outcomes": {"1h": None, "4h": None, "24h": None},
        })

    _write_records(existing, db_path)
    return len(new_items)


def _lookup_price_at_ts(df: pd.DataFrame, target_ts_sec: int) -> float | None:
    if df is None or df.empty:
        return None
    target_ms = int(target_ts_sec) * 1000
    # Find first closed candle at or after target_ts (within 45 min tolerance)
    cand = df[df["ts_ms"] >= target_ms]
    if not cand.empty:
        if int(cand.iloc[0]["ts_ms"]) - target_ms <= 45 * 60 * 1000:
            return float(cand.iloc[0]["close"])
    # Fallback: closest candle before target within 20 min
    before = df[df["ts_ms"] <= target_ms]
    if not before.empty and (target_ms - int(before.iloc[-1]["ts_ms"])) <= 20 * 60 * 1000:
        return float(before.iloc[-1]["close"])
    return None


def evaluate_pending_news_outcomes(
    db_path: Path = NEWS_DB_FILE,
    now_ts: int | None = None,
    candle_fetcher=None,
) -> dict:
    """Auto-label actual +1h, +4h, +24h PAXG & BTC returns for stored news events."""
    recs = _load_records(db_path)
    if not recs:
        return {"total": 0, "updated": 0}

    cur_ts = int(now_ts or time.time())
    horizons = (("1h", 3600), ("4h", 14400), ("24h", 86400))

    needs_eval = False
    for r in recs:
        cap_ts = int(r.get("captured_ts", 0) or 0)
        outs = r.get("outcomes") or {}
        if cap_ts <= 0 or (cur_ts - cap_ts) > 7 * 86400:
            continue
        for h_lbl, h_sec in horizons:
            if outs.get(h_lbl) is None and (cur_ts - cap_ts) >= (h_sec + 300):
                needs_eval = True
                break
        if needs_eval:
            break

    if not needs_eval:
        return {"total": len(recs), "updated": 0}

    fetcher = candle_fetcher or _fetch_okx_candles_15m
    df_paxg = fetcher("PAXG-USDT", 160)
    df_btc = fetcher("BTC-USDT-SWAP", 160)

    updated = 0
    for r in recs:
        cap_ts = int(r.get("captured_ts", 0) or 0)
        if cap_ts <= 0 or (cur_ts - cap_ts) > 7 * 86400:
            continue
        base = r.get("base_prices") or {}
        b_paxg = base.get("PAXG")
        b_btc = base.get("BTC")
        outs = r.setdefault("outcomes", {"1h": None, "4h": None, "24h": None})

        for h_lbl, h_sec in horizons:
            if outs.get(h_lbl) is not None or (cur_ts - cap_ts) < (h_sec + 300):
                continue
            t_ts = cap_ts + h_sec
            res = {}
            if b_paxg:
                p_after = _lookup_price_at_ts(df_paxg, t_ts)
                if p_after:
                    pct = round(((p_after - float(b_paxg)) / float(b_paxg)) * 100.0, 3)
                    res["paxg_pct"] = pct
                    res["paxg_dir"] = "UP" if pct > 0.05 else ("DOWN" if pct < -0.05 else "FLAT")
            if b_btc:
                b_after = _lookup_price_at_ts(df_btc, t_ts)
                if b_after:
                    pct = round(((b_after - float(b_btc)) / float(b_btc)) * 100.0, 3)
                    res["btc_pct"] = pct
                    res["btc_dir"] = "UP" if pct > 0.15 else ("DOWN" if pct < -0.15 else "FLAT")
            if res:
                outs[h_lbl] = res
                updated += 1

    if updated > 0:
        _write_records(recs, db_path)
    return {"total": len(recs), "updated": updated}


def summarize_news_cause_effect(db_path: Path = NEWS_DB_FILE, min_samples: int = 5) -> str:
    """Summarize empirical +4h post-news reactions per category for Oracle/Macro decision support."""
    recs = _load_records(db_path)
    if not recs:
        return ""

    by_cat = defaultdict(lambda: {"paxg": [], "btc": []})
    for r in recs:
        o4 = (r.get("outcomes") or {}).get("4h")
        if not isinstance(o4, dict):
            continue
        for c in (r.get("categories") or []):
            if "paxg_pct" in o4:
                by_cat[c]["paxg"].append(float(o4["paxg_pct"]))
            if "btc_pct" in o4:
                by_cat[c]["btc"].append(float(o4["btc_pct"]))

    if not by_cat:
        return f"=== EMPIRICAL NEWS CAUSE-EFFECT DB ({len(recs)} events captured, awaiting +4h outcomes) ==="

    lines = [f"=== EMPIRICAL NEWS CAUSE-EFFECT STATS (+4h Actual Market Reaction | Total DB: {len(recs)}) ==="]
    for cat, vals in sorted(by_cat.items()):
        n_g = len(vals["paxg"])
        n_b = len(vals["btc"])
        if max(n_g, n_b) == 0:
            continue
        g_txt = "N/A"
        if n_g > 0:
            up_g = sum(1 for x in vals["paxg"] if x > 0) / n_g * 100.0
            avg_g = sum(vals["paxg"]) / n_g
            g_txt = f"Gold UP {up_g:.0f}% (avg {avg_g:+.2f}%, n={n_g})"
        b_txt = "N/A"
        if n_b > 0:
            up_b = sum(1 for x in vals["btc"] if x > 0) / n_b * 100.0
            avg_b = sum(vals["btc"]) / n_b
            b_txt = f"BTC UP {up_b:.0f}% (avg {avg_b:+.2f}%, n={n_b})"
        tag = "" if max(n_g, n_b) >= min_samples else f" [LOW_SAMPLE<{min_samples}: reference only]"
        lines.append(f"- {cat}: {g_txt} | {b_txt}{tag}")
    return "\n".join(lines)
