"""
Engine 1 — Weekly Swing Strategy (4H Long-Only Spot for OKX)
============================================================
Strictly causal (zero lookahead) Freqtrade IStrategy v3 implementation:
- Main Timeframe: 4h
- Informative Timeframe: 1d (causally merged via @informative("1d"))
- Entry Long:
    1. 1D trend bullish: ema20_1d > ema50_1d
    2. 4H trend bullish: ema20 > ema50
    3. Trend strength:   adx14 >= 18
    4. Pullback candle:  close < open, low <= ema20, close > ema50
- Risk & Exit Management:
    - Initial 1R Stop-Loss: max(entry * 0.010, atr14 * 2.0)
    - Take Profit:          +4.0R via custom_exit
    - Trailing Stop:        once peak profit >= +1.5R, lock +0.15R break-even
                            and trail 1.4R behind peak
- Built-in Protections (Freqtrade 2024.10+ strategy-level):
    - CooldownPeriod (2 candles)
    - StoplossGuard  (pause 12h after 3 stoplosses in 24h)
    - MaxDrawdown    (pause 24h if equity drawdown >= 8%)
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, informative, stoploss_from_absolute


logger = logging.getLogger(__name__)


def _compute_causal_atr_adx(dataframe: DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """Compute Wilder ATR and ADX strictly causally (no bfill, no negative shifts)."""
    alpha = 1.0 / float(period)
    prev_close = dataframe["close"].shift(1)
    true_range = pd.concat(
        [
            dataframe["high"] - dataframe["low"],
            (dataframe["high"] - prev_close).abs(),
            (dataframe["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=alpha, adjust=False).mean()

    up_move = dataframe["high"].diff()
    down_move = -dataframe["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    safe_atr = atr.replace(0.0, np.nan)
    plus_di = (
        100.0
        * pd.Series(plus_dm, index=dataframe.index).ewm(alpha=alpha, adjust=False).mean()
        / safe_atr
    )
    minus_di = (
        100.0
        * pd.Series(minus_dm, index=dataframe.index).ewm(alpha=alpha, adjust=False).mean()
        / safe_atr
    )
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)
    return atr, adx


class PaxgWeeklySwingStrategy(IStrategy):
    """Engine 1 — Weekly Swing, 4H Long-Only Spot strategy."""

    INTERFACE_VERSION = 3

    timeframe = "4h"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 900

    # Take profit is governed dynamically in R-multiples by custom_exit (4.0R).
    minimal_roi = {"0": 100}

    # Wide hard safety floor; custom_stoploss tightens immediately to exact 1R upon fill.
    stoploss = -0.15
    use_custom_stoploss = True
    trailing_stop = False

    # Required so Freqtrade evaluates custom_exit().
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Strategy risk parameters
    adx_threshold: float = 18.0
    min_sl_pct: float = 0.010
    atr_sl_mult: float = 2.0
    tp_r_multiple: float = 4.0
    trail_trigger_r: float = 1.5
    be_lock_r: float = 0.15
    trail_distance_r: float = 1.4
    timeframe_minutes: int = 240

    # FreqUI chart plotting configuration
    plot_config = {
        "main_plot": {
            "ema20": {"color": "#26a69a"},
            "ema50": {"color": "#ef5350"},
            "ema20_1d": {"color": "#42a5f5"},
            "ema50_1d": {"color": "#ab47bc"},
        },
        "subplots": {
            "ADX": {
                "adx14": {"color": "#ffa726"},
            },
            "ATR": {
                "atr14": {"color": "#29b6f6"},
            },
        },
    }

    @property
    def protections(self) -> list[dict]:
        """Strategy-level built-in protections (required by Freqtrade 2024.10+)."""
        return [
            {
                "method": "CooldownPeriod",
                "stop_duration_candles": 2,
            },
            {
                "method": "StoplossGuard",
                "lookback_period": 1440,  # 24 hours
                "trade_limit": 3,
                "stop_duration": 720,  # pause 12 hours
                "only_per_pair": False,
            },
            {
                "method": "MaxDrawdown",
                "lookback_period": 10080,  # 7-day rolling equity window
                "trade_limit": 2,
                "stop_duration": 1440,  # pause 24 hours
                "max_allowed_drawdown": 0.08,  # >= 8% drawdown
                "calculation_mode": "equity",
            },
        ]

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Causal 1D trend filter (Freqtrade shifts +1d automatically on merge)."""
        dataframe["ema20"] = dataframe["close"].ewm(span=20, adjust=False).mean()
        dataframe["ema50"] = dataframe["close"].ewm(span=50, adjust=False).mean()
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Populate causal 4H EMA20, EMA50, ATR14, and ADX14 indicators."""
        dataframe["ema20"] = dataframe["close"].ewm(span=20, adjust=False).mean()
        dataframe["ema50"] = dataframe["close"].ewm(span=50, adjust=False).mean()
        dataframe["atr14"], dataframe["adx14"] = _compute_causal_atr_adx(dataframe, period=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Long-only pullback entries aligned with 1D + 4H bullish trend."""
        conditions = (
            (dataframe["volume"] > 0)
            & dataframe["ema20_1d"].notna()
            & dataframe["ema50_1d"].notna()
            & (dataframe["ema20_1d"] > dataframe["ema50_1d"])
            & (dataframe["ema20"] > dataframe["ema50"])
            & (dataframe["adx14"] >= self.adx_threshold)
            & (dataframe["close"] < dataframe["open"])
            & (dataframe["low"] <= dataframe["ema20"])
            & (dataframe["close"] > dataframe["ema50"])
        )
        dataframe.loc[conditions, ["enter_long", "enter_tag"]] = (
            1,
            "weekly_swing_4h_pullback",
        )
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Exits are governed deterministically by custom_exit (4.0R) and custom_stoploss."""
        return dataframe

    def _get_trade_risk_dist(self, pair: str, trade: Trade) -> float:
        """
        Compute and cache the trade's initial 1R risk distance in quote currency:
            1R = max(entry * 0.010, entry_candle_atr14 * 2.0)

        Strictly causal: reads only the last 4H candle closed at or before trade.open_date_utc.
        """
        entry = float(trade.open_rate)
        min_sl = entry * self.min_sl_pct

        try:
            cached = trade.get_custom_data("risk_dist")
            if cached is not None and float(cached) > 0.0:
                return float(cached)
        except Exception:
            pass

        entry_atr = 0.0
        if self.dp is not None:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe is not None and not dataframe.empty and "atr14" in dataframe.columns:
                open_dt = pd.Timestamp(trade.open_date_utc)
                if open_dt.tzinfo is None:
                    open_dt = open_dt.tz_localize("UTC")
                else:
                    open_dt = open_dt.tz_convert("UTC")

                # A candle's timestamp is its OPEN time; it closes at date + timeframe.
                signal_cutoff = open_dt - timedelta(minutes=self.timeframe_minutes)
                df_dates = pd.to_datetime(dataframe["date"], utc=True)
                closed_before_entry = dataframe.loc[df_dates <= signal_cutoff]
                if not closed_before_entry.empty:
                    raw_atr = closed_before_entry.iloc[-1]["atr14"]
                    if pd.notna(raw_atr) and float(raw_atr) > 0.0:
                        entry_atr = float(raw_atr)

        risk_dist = max(min_sl, entry_atr * self.atr_sl_mult)

        try:
            trade.set_custom_data("risk_dist", float(risk_dist))
        except Exception:
            pass

        return float(risk_dist)

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> float | None:
        """
        Dynamic 1R initial stop + trailing stop:
        - Initial SL = entry - max(entry * 0.010, atr14 * 2.0)
        - Once peak profit >= +1.5R:
            lock at least +0.15R break-even and trail 1.4R behind peak.
        """
        entry = float(trade.open_rate)
        risk_dist = self._get_trade_risk_dist(pair, trade)
        if risk_dist <= 0.0 or current_rate <= 0.0:
            return None

        peak_price = max(float(trade.max_rate or 0.0), float(current_rate), entry)
        max_profit_r = (peak_price - entry) / risk_dist

        if max_profit_r >= self.trail_trigger_r:
            be_price = entry + (self.be_lock_r * risk_dist)
            trail_price = peak_price - (self.trail_distance_r * risk_dist)
            desired_stop_price = max(be_price, trail_price)
        else:
            desired_stop_price = entry - risk_dist

        rel_stop = stoploss_from_absolute(
            desired_stop_price,
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )
        return rel_stop if rel_stop > 0.0 else 0.0001

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> str | None:
        """Take profit cleanly at +4.0R."""
        entry = float(trade.open_rate)
        risk_dist = self._get_trade_risk_dist(pair, trade)
        if risk_dist <= 0.0:
            return None

        tp_price = entry + (self.tp_r_multiple * risk_dist)
        if current_rate >= tp_price:
            return "tp_4_0R"
        return None
