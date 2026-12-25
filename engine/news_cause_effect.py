# -*- coding: utf-8 -*-
"""
V16.4 Silent News Cause-Effect & Cross-Asset Learning DB.
- Noise Blacklist: drops sports/entertainment false matches (e.g., Concacaf Gold Cup, FIFA, stadium, Olympics)
- Splits directional war/geopolitical news: WAR_ESCALATION vs WAR_DEESCALATION (prevents 50/50 signal dilution)
- Adds CENTRAL_BANK_GOLD category for sovereign reserve buying/selling shocks
- Auto-evaluates real +1h, +4h, +24h PAXG & BTC returns via OKX candles inside feedback_bot.py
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

NOISE_BLACKLIST_RE = re.compile(
    r"\b("
    r"gold\s*cup|concacaf|fifa|soccer|football|stadium|olympic|gold\s*medal|silver\s*medal|bronze\s*medal|"
    r"world\s*cup|premier\s*league|champions\s*league|nba|nfl|mlb|nhl|tennis|golf\s*tournament|"
    r"box\s*office|movie|film\s*festival|album|grammy|oscar|emmy|celebrity|goldfish|golden\s*retriever|"
    r"golden\s*globe|golden\s*state\s*warriors|recipe|horoscope"
    r")\b",
    flags=re.IGNORECASE,
)

WAR_DEESCALATION_RE = re.compile(
    r"\b("
    r"de-?escalat\w*|cease-?fire|truce|peace\s*talk\w*|peace\s*deal|diplomac\w*|"
    r"not\s*urgent|cut\s*off\s*funding|end\s*the\s*war|halt\s*strikes?|pause\s*strikes?|"
    r"delay\s*strikes?|avert\w*\s*war|troop\s*withdrawal|pullback\s*from|"
    r"eas(?:e|ing|ed)\s+(?:[\w-]+\s+){0,3}tensions?|"
    r"cool\w*\s+(?:[\w-]+\s+){0,3}tensions?|"
    r"rules?\s*out\s+(?:immediate\s+)?(?:[\w-]+\s+){0,2}(?:action|strike\w*|attack\w*)|"
    r"nuclear\s*deal|hostage\s*deal|resume\s*talks?|negotiat\w*"
    r")\b",
    flags=re.IGNORECASE,
)

WAR_ESCALATION_RE = re.compile(
    r"\b("
    r"escalat\w*|assassina\w*|hormuz|air-?strike\w*|missile\w*|drone\s*attack\w*|drone\s*strike\w*|"
    r"intercepted\s*\w*\s*drone|retaliat\w*|chemical\s*weapon\w*|nuclear\s*threat|"
    r"not\s*close\s*to\s*resolving|bombing|invasion|offensive|shelling|"
    r"iran|israel|russia|ukraine|gaza|taiwan|middle\s*east|war|sanction\w*|tariff\w*|trade\s*war|geopolitic\w*"
    r")\b",
    flags=re.IGNORECASE,
)

OTHER_CATEGORY_RULES = [
    ("TECH_SANCTION", r"\b(nvidia|nvda|chip\s*ban|export\s*ban|semiconductor|tsmc|ai\s*chip|smuggl\w*|export\s*control|sanction\w*.*chip|chip.*iran|chip.*russia)\b"),
    ("CENTRAL_BANK_GOLD", r"\b(central\s*bank\w*.*gold|gold\s*reserve\w*|reserve\s*bank.*gold|pboc.*gold|rba.*gold|sells?.*gold\s*reserve\w*|buys?.*gold\s*reserve\w*|bullion\s*reserve\w*)\b"),
    ("FED_RATES", r"\b(fed|federal\s*reserve|powell|fomc|rate\s*cut\w*|rate\s*hike\w*|interest\s*rate\w*|treasury\s*yield\w*|bond\s*yield\w*)\b"),
    ("INFLATION_MACRO", r"\b(cpi|pce|ppi|inflation|gdp|nonfarm|nfp|payroll\w*|unemployment|jobless|recession|retail\s*sales)\b"),
    ("OIL_ENERGY", r"\b(crude\s*oil|opec|brent|wti|oil\s*price\w*|oil\s*inventor\w*|energy\s*crisis|energy\s*world\s*order)\b"),
    ("CRYPTO_REG", r"\b(bitcoin|btc|crypto\w*|sec\s|etf|stablecoin\w*|quantum|binance|coinbase|short\s*squeeze)\b"),
    ("GOLD_MACRO", r"\b(gold\s*price\w*|gold\s*rate\w*|gold\s*near|gold\s*break\w*|gold\s*slide\w*|gold\s*surge\w*|gold\s*rally|gold\s*outlook|xau|silver|bullion|safe[- ]haven|dollar\s*strength|u\.?s\.?\s*dollar)\b"),
]


def normalize_headline_key(title: str) -> str:
    t = re.sub(r"\s*\([+-]?\d+\s*[mh](?:\s*\d+\s*[mh])?\)\s*$", "", str(title or "").strip(), flags=re.IGNORECASE)
    t = re.sub(r"\s*-\s*[A-Za-z0-9 .&']+$", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def is_noise_headline(title: str) -> bool:
    return bool(NOISE_BLACKLIST_RE.search(str(title or "")))


def classify_news_categories(title: str) -> list[str]:
    text = str(title or "").strip()
    if not text or is_noise_headline(text):
        return []

    cats = []
    # Directional War / Geopolitics (mutually exclusive: de-escalation overrides generic escalation keywords)
    if WAR_DEESCALATION_RE.search(text):
        cats.append("WAR_DEESCALATION")
    elif WAR_ESCALATION_RE.search(text):
        cats.append("WAR_ESCALATION")

    for cat, pat in OTHER_CATEGORY_RULES:
        if re.search(pat, text, flags=re.IGNORECASE):
            cats.append(cat)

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


def reclassify_and_clean_db(db_path: Path = NEWS_DB_FILE) -> dict:
    """Re-classify stored headlines with V16.4 rules and remove noise records."""
    recs = _load_records(db_path)
    if not recs:
        return {"before": 0, "after": 0, "dropped": 0}
    cleaned = []
    dropped = 0
    for r in recs:
        cats = classify_news_categories(r.get("title", ""))
        if not cats:
            dropped += 1
            continue
        r["categories"] = cats
        cleaned.append(r)
    _write_records(cleaned, db_path)
    return {"before": len(recs), "after": len(cleaned), "dropped": dropped}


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
    cand = df[df["ts_ms"] >= target_ms]
    if not cand.empty:
        if int(cand.iloc[0]["ts_ms"]) - target_ms <= 45 * 60 * 1000:
            return float(cand.iloc[0]["close"])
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
