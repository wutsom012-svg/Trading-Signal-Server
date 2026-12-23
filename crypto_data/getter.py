import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone, timedelta

TH_TZ = timezone(timedelta(hours=7))


class Config:
    SYMBOL = "BTCUSDT"
    INTERVAL = "5m"
    LIMIT = 500
    HIGHER_TIMEFRAMES = ["15m", "1h", "4h"]
    ORDERBOOK_LIMIT = 100
    TRADES_LIMIT = 500
    VOL_WINDOW = 20
    BASE_URL = "https://data-api.binance.vision"


def _is_yahoo_symbol(symbol: str) -> bool:
    s = str(symbol or "").upper().strip()
    return s in {"XAUUSD", "GOLD", "GC=F"} or s.endswith(("=F", "=X"))


def _resolve_yahoo_ticker(symbol: str) -> str:
    s = str(symbol or "").upper().strip()
    return "GC=F" if s in {"XAUUSD", "GOLD"} else s


def fetch(endpoint, params=None):
    url = f"{Config.BASE_URL}{endpoint}"
    r = requests.get(url, params=params, timeout=15)
    if r.status_code != 200:
        raise Exception(f"Binance API error {r.status_code}: {r.text}")
    data = r.json()
    if isinstance(data, dict) and "code" in data:
        raise Exception(f"Binance returned error: {data}")
    return data


def _to_utc_dt(series: pd.Series, unit=None) -> pd.Series:
    dt = pd.to_datetime(series, unit=unit, utc=True) if unit else pd.to_datetime(series)
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("UTC")
    else:
        dt = dt.dt.tz_convert("UTC")
    return dt


def _to_bangkok_dt(series: pd.Series, unit=None) -> pd.Series:
    return _to_utc_dt(series, unit=unit).dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)


def _finalize_ohlcv_df(df: pd.DataFrame, limit=None) -> pd.DataFrame:
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["close_time"] = df["time"]
    df["quote_volume"] = df["volume"] * df["close"]
    df["trades"] = df["trades"] if "trades" in df.columns else 0
    df["taker_base"] = df["taker_base"] if "taker_base" in df.columns else 0.0
    df["taker_quote"] = df["taker_quote"] if "taker_quote" in df.columns else 0.0
    df["ignore"] = 0
    cols = [
        "time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_base", "taker_quote", "ignore",
    ]
    if limit:
        df = df.tail(int(limit)).reset_index(drop=True)
    return df[cols]


def _get_yahoo_candles(symbol, interval, limit):
    """Fetch Yahoo candles, resample strictly in UTC (fixes 4H boundary drift), then convert to Asia/Bangkok."""
    ticker = _resolve_yahoo_ticker(symbol)
    tf = str(interval or "15m").lower().strip()

    resample_rule = None
    if tf == "4h":
        yf_interval, period, resample_rule = "1h", "60d", "4h"
    elif tf == "3m":
        yf_interval, period, resample_rule = "1m", "5d", "3min"
    elif tf == "10m":
        yf_interval, period, resample_rule = "5m", "15d", "10min"
    elif tf in {"1m", "2m", "5m"}:
        yf_interval, period = tf, "5d"
    elif tf in {"15m", "30m"}:
        yf_interval, period = tf, "30d"
    elif tf in {"1h", "60m"}:
        yf_interval, period = "1h", "60d"
    else:
        yf_interval, period = "1d", "1y"

    df = yf.download(ticker, interval=yf_interval, period=period, progress=False)
    if df is None or df.empty:
        raise Exception(f"Yahoo Finance returned empty data for {ticker} ({tf})")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]

    df = df.reset_index()
    time_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    df.rename(columns={time_col: "time"}, inplace=True)
    df["time"] = _to_utc_dt(df["time"])

    if resample_rule:
        df = df.set_index("time").resample(resample_rule).agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna().reset_index()

    df["time"] = df["time"].dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    return _finalize_ohlcv_df(df, limit=limit)


def _fetch_okx_spot_candles(symbol: str, base_tf: str, limit: int) -> pd.DataFrame:
    bar_map = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "2h": "2H", "4h": "4H", "1d": "1D"}
    bar = bar_map.get(base_tf.lower(), "15m")
    sym_u = str(symbol or "BTCUSDT").upper().strip()
    inst = f"{sym_u[:-4]}-USDT" if sym_u.endswith("USDT") else sym_u
    r = requests.get(
        "https://www.okx.com/api/v5/market/candles",
        params={"instId": inst, "bar": bar, "limit": str(min(max(int(limit), 50), 300))},
        timeout=12,
    )
    payload = r.json()
    if payload.get("code") != "0" or not payload.get("data"):
        raise Exception(f"OKX fallback failed for {inst} ({bar}): {payload.get('msg')}")
    rows = []
    for c in reversed(payload["data"]):
        dt_utc = pd.to_datetime(int(c[0]), unit="ms", utc=True)
        rows.append({
            "time": dt_utc,
            "open": float(c[1]), "high": float(c[2]), "low": float(c[3]),
            "close": float(c[4]), "volume": float(c[5]),
        })
    return pd.DataFrame(rows)


def get_candles(interval=None, limit=None, start_time=None, end_time=None):
    tf = str(interval or Config.INTERVAL).lower().strip()
    lim = int(limit or Config.LIMIT)

    if _is_yahoo_symbol(Config.SYMBOL):
        return _get_yahoo_candles(Config.SYMBOL, tf, lim)

    resample_map = {"2m": ("1m", "2min", 2), "10m": ("5m", "10min", 2)}
    base_tf, resample_rule, mult = resample_map.get(tf, (tf, None, 1))

    params = {"symbol": Config.SYMBOL, "interval": base_tf}
    if start_time:
        params["startTime"] = int(pd.to_datetime(start_time).timestamp() * 1000)
    if end_time:
        params["endTime"] = int(pd.to_datetime(end_time).timestamp() * 1000)
    if lim and not (start_time and end_time):
        params["limit"] = min(1000, lim * mult)

    try:
        data = fetch("/api/v3/klines", params)
        df = pd.DataFrame(
            data,
            columns=[
                "time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_base", "taker_quote", "ignore",
            ],
        )
        df["time"] = _to_utc_dt(df["time"].astype(np.int64), unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
    except Exception as bin_exc:
        print(f"⚠️ [Binance Vision] {Config.SYMBOL} ({base_tf}) failed ({bin_exc}) -> OKX fallback")
        df = _fetch_okx_spot_candles(Config.SYMBOL, base_tf, lim * mult)

    if resample_rule:
        df = df.set_index("time").resample(resample_rule).agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna().reset_index()

    df["time"] = df["time"].dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    return _finalize_ohlcv_df(df, limit=lim)


def get_multi_timeframe():
    data = {Config.INTERVAL: get_candles()}
    for tf in Config.HIGHER_TIMEFRAMES:
        data[tf] = get_candles(interval=tf)
    return data


def get_orderbook():
    data = fetch("/api/v3/depth", {"symbol": Config.SYMBOL, "limit": Config.ORDERBOOK_LIMIT})
    bids = pd.DataFrame(data["bids"], columns=["price", "qty"]).astype(float)
    asks = pd.DataFrame(data["asks"], columns=["price", "qty"]).astype(float)
    return bids, asks


def orderbook_features(bids, asks):
    bid_volume = bids["qty"].sum()
    ask_volume = asks["qty"].sum()
    spread = asks.iloc[0]["price"] - bids.iloc[0]["price"]
    imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-9)
    return {
        "bid_volume": bid_volume,
        "ask_volume": ask_volume,
        "spread": spread,
        "orderbook_imbalance": imbalance,
    }


def get_trades():
    data = fetch("/api/v3/trades", {"symbol": Config.SYMBOL, "limit": Config.TRADES_LIMIT})
    df = pd.DataFrame(data)
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float)
    return df


def trade_flow_features(trades):
    buy_volume = trades[trades["isBuyerMaker"] == False]["qty"].sum()
    sell_volume = trades[trades["isBuyerMaker"] == True]["qty"].sum()
    return {
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "buy_sell_ratio": buy_volume / (sell_volume + 1e-9),
        "trade_count": len(trades),
    }


def volatility_features(df):
    returns = np.log(df["close"]).diff()
    val = returns.rolling(Config.VOL_WINDOW).std().iloc[-1]
    return {"volatility": 0.0 if pd.isna(val) else float(val)}


def get_market_snapshot(candles):
    snapshot = {
        "price": float(candles["close"].iloc[-1]),
        "bid_volume": 0.0, "ask_volume": 0.0, "spread": 0.0, "orderbook_imbalance": 0.0,
        "buy_volume": 0.0, "sell_volume": 0.0, "buy_sell_ratio": 1.0, "trade_count": 0,
    }
    if not _is_yahoo_symbol(Config.SYMBOL):
        try:
            bids, asks = get_orderbook()
            snapshot.update(orderbook_features(bids, asks))
        except Exception as exc:
            print(f"[Binance] order book unavailable; using defaults: {exc}")
        try:
            trades = get_trades()
            snapshot.update(trade_flow_features(trades))
        except Exception as exc:
            print(f"[Binance] recent trades unavailable; using defaults: {exc}")
    snapshot.update(volatility_features(candles))
    return snapshot
