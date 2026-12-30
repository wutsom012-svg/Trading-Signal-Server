#!/usr/bin/env python3
"""
OKX Freqtrade Trade Ledger Exporter & Google Drive (_LIVE_SYNC) Sync
====================================================================
Pure Python (stdlib only) utility that reads Freqtrade's SQLite database
(`user_data/tradesv3.dryrun.sqlite` or `user_data/tradesv3.sqlite`) in
read-only mode and atomically writes:
  1. exports/trade_ledger.csv
  2. exports/LIVE_BOT_STATUS.txt
  3. Optional HTTP POST to GAS_SYNC_WEBHOOK_URL to sync both files into
     Google Drive `_LIVE_SYNC`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
import urllib.error
import urllib.request


CSV_COLUMNS = [
    "trade_id",
    "open_date",
    "close_date",
    "pair",
    "strategy",
    "is_short",
    "open_rate",
    "close_rate",
    "stake_amount",
    "fee_usd",
    "profit_abs",
    "profit_ratio",
    "exit_reason",
    "balance_after",
]

USD_STABLES = {"USDT", "USDC", "USD", "BUSD", "FDUSD", "TUSD", "DAI"}
TH_TZ = timezone(timedelta(hours=7))


def load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.is_file():
        return
    try:
        raw_lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(config_path: Path) -> dict[str, Any]:
    """Load Freqtrade config.json if present."""
    if not config_path.is_file():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not parse config {config_path}: {exc}", file=sys.stderr)
        return {}


def resolve_db_and_mode(
    base_dir: Path,
    explicit_db: str | None,
    config: dict[str, Any],
) -> tuple[Path, str]:
    """Determine SQLite DB path and trading mode (DRY-RUN or LIVE)."""
    config_dry_run = bool(config.get("dry_run", True))
    if explicit_db:
        db_path = Path(explicit_db).expanduser().resolve()
        name_lower = db_path.name.lower()
        if "dryrun" in name_lower:
            mode = "DRY-RUN"
        elif name_lower == "tradesv3.sqlite":
            mode = "LIVE"
        else:
            mode = "DRY-RUN" if config_dry_run else "LIVE"
        return db_path, mode

    user_data_dir = base_dir / "user_data"
    dry_db = user_data_dir / "tradesv3.dryrun.sqlite"
    live_db = user_data_dir / "tradesv3.sqlite"

    env_db_name = os.environ.get("DB_FILENAME", "").strip()
    if env_db_name:
        env_db = user_data_dir / env_db_name
        if env_db.is_file():
            mode = "DRY-RUN" if ("dryrun" in env_db.name.lower() or config_dry_run) else "LIVE"
            return env_db, mode

    if config_dry_run:
        if dry_db.is_file():
            return dry_db, "DRY-RUN"
        if live_db.is_file():
            return live_db, "DRY-RUN"
        return dry_db, "DRY-RUN"

    if live_db.is_file():
        return live_db, "LIVE"
    if dry_db.is_file():
        return dry_db, "DRY-RUN"
    return live_db, "LIVE"


def resolve_starting_balance(
    explicit_balance: float | None,
    config: dict[str, Any],
) -> float:
    """Resolve starting equity in USDT for cumulative balance and drawdown metrics."""
    if explicit_balance is not None and explicit_balance > 0:
        return float(explicit_balance)

    env_bal = os.environ.get("STARTING_BALANCE", "").strip()
    if env_bal:
        try:
            parsed = float(env_bal)
            if parsed > 0:
                return parsed
        except ValueError:
            pass

    wallet = config.get("dry_run_wallet", 100.0)
    if isinstance(wallet, (int, float)) and float(wallet) > 0:
        return float(wallet)
    if isinstance(wallet, dict):
        stake_ccy = str(config.get("stake_currency", "USDT"))
        val = wallet.get(stake_ccy)
        if isinstance(val, (int, float)) and float(val) > 0:
            return float(val)
    return 100.0


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _fmt_timestamp(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    return text[:19] if len(text) >= 19 else text


def _compute_fee_usd(row: dict[str, Any], is_open: bool) -> float:
    """Calculate total round-trip fee in USD/USDT from Freqtrade trade columns."""
    open_rate = _to_float(row.get("open_rate"), 0.0)
    close_rate = _to_float(row.get("close_rate"), 0.0)
    stake_amount = _to_float(row.get("stake_amount"), 0.0)
    amount = _to_float(row.get("amount"), 0.0)
    stake_ccy = str(row.get("stake_currency") or "USDT").upper()
    base_ccy = str(row.get("base_currency") or "").upper()
    if not base_ccy and "/" in str(row.get("pair") or ""):
        base_ccy = str(row.get("pair")).split("/", 1)[0].upper()

    # Open fee
    fee_open_cost = row.get("fee_open_cost")
    fee_open_ccy = str(row.get("fee_open_currency") or stake_ccy).upper()
    fee_open_rate = _to_float(row.get("fee_open"), 0.0)

    if fee_open_cost is not None:
        cost_val = _to_float(fee_open_cost, 0.0)
        if fee_open_ccy in USD_STABLES:
            open_fee_usd = cost_val
        elif fee_open_ccy == base_ccy and open_rate > 0:
            open_fee_usd = cost_val * open_rate
        else:
            open_fee_usd = stake_amount * fee_open_rate
    else:
        open_fee_usd = stake_amount * fee_open_rate

    # Close fee (only if closed or fee_close_cost populated)
    close_fee_usd = 0.0
    if not is_open:
        fee_close_cost = row.get("fee_close_cost")
        fee_close_ccy = str(row.get("fee_close_currency") or stake_ccy).upper()
        fee_close_rate = _to_float(row.get("fee_close"), 0.0)
        if fee_close_cost is not None:
            cost_val = _to_float(fee_close_cost, 0.0)
            if fee_close_ccy in USD_STABLES:
                close_fee_usd = cost_val
            elif fee_close_ccy == base_ccy and (close_rate or open_rate) > 0:
                close_fee_usd = cost_val * (close_rate or open_rate)
            else:
                exit_notional = (amount * close_rate) if (amount > 0 and close_rate > 0) else stake_amount
                close_fee_usd = exit_notional * fee_close_rate
        else:
            exit_notional = (amount * close_rate) if (amount > 0 and close_rate > 0) else stake_amount
            close_fee_usd = exit_notional * fee_close_rate

    return round(max(open_fee_usd + close_fee_usd, 0.0), 6)


def read_trades_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    """Read all rows from Freqtrade's `trades` table safely in read-only mode."""
    if not db_path.is_file():
        return []

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        tables = {
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "trades" not in tables:
            return []

        rows = cur.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def atomic_write_text(target: Path, content: str) -> None:
    """Write text atomically to avoid partially-written files during concurrent reads."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target)


def build_ledger_and_status(
    trades: list[dict[str, Any]],
    mode: str,
    db_path: Path,
    starting_balance: float,
) -> tuple[list[dict[str, Any]], str]:
    """Build normalized CSV rows and human/AI-readable LIVE_BOT_STATUS.txt report."""
    closed_raw = [t for t in trades if not bool(t.get("is_open", False))]
    open_raw = [t for t in trades if bool(t.get("is_open", False))]

    closed_raw.sort(
        key=lambda t: (str(t.get("close_date") or ""), int(t.get("id") or 0))
    )
    open_raw.sort(
        key=lambda t: (str(t.get("open_date") or ""), int(t.get("id") or 0))
    )

    running_balance = float(starting_balance)
    peak_balance = running_balance
    max_dd_abs = 0.0
    max_dd_pct = 0.0

    gross_profit = 0.0
    gross_loss = 0.0
    total_pnl_abs = 0.0
    total_fees_usd = 0.0
    win_count = 0
    loss_count = 0
    be_count = 0

    strategy_stats: dict[str, dict[str, float]] = {}
    csv_rows: list[dict[str, Any]] = []

    for row in closed_raw:
        trade_id = int(row.get("id") or 0)
        pair = str(row.get("pair") or "")
        strategy = str(row.get("strategy") or "Unknown")
        is_short = bool(row.get("is_short", False))
        open_rate = _to_float(row.get("open_rate"), 0.0)
        close_rate = _to_float(row.get("close_rate"), 0.0)
        stake_amount = _to_float(row.get("stake_amount"), 0.0)
        fee_usd = _compute_fee_usd(row, is_open=False)

        profit_abs_raw = row.get("close_profit_abs")
        if profit_abs_raw is None:
            profit_abs_raw = row.get("realized_profit", 0.0)
        profit_abs = _to_float(profit_abs_raw, 0.0)

        profit_ratio_raw = row.get("close_profit")
        if profit_ratio_raw is None:
            profit_ratio = (profit_abs / stake_amount) if stake_amount > 0 else 0.0
        else:
            profit_ratio = _to_float(profit_ratio_raw, 0.0)

        exit_reason = str(row.get("exit_reason") or "closed")

        running_balance += profit_abs
        total_pnl_abs += profit_abs
        total_fees_usd += fee_usd

        if running_balance > peak_balance:
            peak_balance = running_balance
        dd_abs = peak_balance - running_balance
        dd_pct = (dd_abs / peak_balance * 100.0) if peak_balance > 0 else 0.0
        if dd_abs > max_dd_abs:
            max_dd_abs = dd_abs
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        if profit_abs > 1e-9:
            win_count += 1
            gross_profit += profit_abs
        elif profit_abs < -1e-9:
            loss_count += 1
            gross_loss += abs(profit_abs)
        else:
            be_count += 1

        st = strategy_stats.setdefault(
            strategy, {"trades": 0.0, "wins": 0.0, "pnl": 0.0}
        )
        st["trades"] += 1.0
        if profit_abs > 1e-9:
            st["wins"] += 1.0
        st["pnl"] += profit_abs

        csv_rows.append(
            {
                "trade_id": trade_id,
                "open_date": _fmt_timestamp(row.get("open_date")),
                "close_date": _fmt_timestamp(row.get("close_date")),
                "pair": pair,
                "strategy": strategy,
                "is_short": is_short,
                "open_rate": f"{open_rate:.8f}".rstrip("0").rstrip(".") or "0",
                "close_rate": f"{close_rate:.8f}".rstrip("0").rstrip(".") or "0",
                "stake_amount": f"{stake_amount:.4f}",
                "fee_usd": f"{fee_usd:.6f}",
                "profit_abs": f"{profit_abs:.6f}",
                "profit_ratio": f"{profit_ratio:.6f}",
                "exit_reason": exit_reason,
                "balance_after": f"{running_balance:.4f}",
            }
        )

    # Append currently open trades at bottom of ledger with exit_reason=OPEN
    for row in open_raw:
        trade_id = int(row.get("id") or 0)
        pair = str(row.get("pair") or "")
        strategy = str(row.get("strategy") or "Unknown")
        is_short = bool(row.get("is_short", False))
        open_rate = _to_float(row.get("open_rate"), 0.0)
        stake_amount = _to_float(row.get("stake_amount"), 0.0)
        fee_usd = _compute_fee_usd(row, is_open=True)

        csv_rows.append(
            {
                "trade_id": trade_id,
                "open_date": _fmt_timestamp(row.get("open_date")),
                "close_date": "",
                "pair": pair,
                "strategy": strategy,
                "is_short": is_short,
                "open_rate": f"{open_rate:.8f}".rstrip("0").rstrip(".") or "0",
                "close_rate": "",
                "stake_amount": f"{stake_amount:.4f}",
                "fee_usd": f"{fee_usd:.6f}",
                "profit_abs": "",
                "profit_ratio": "",
                "exit_reason": "OPEN",
                "balance_after": f"{running_balance:.4f}",
            }
        )

    total_closed = len(closed_raw)
    win_rate = (win_count / total_closed * 100.0) if total_closed > 0 else 0.0
    if gross_loss > 0:
        pf_display = f"{gross_profit / gross_loss:.2f}"
    elif gross_profit > 0:
        pf_display = "INF"
    else:
        pf_display = "0.00"

    total_pnl_pct = (
        (total_pnl_abs / starting_balance * 100.0) if starting_balance > 0 else 0.0
    )
    avg_win = (gross_profit / win_count) if win_count > 0 else 0.0
    avg_loss = (-gross_loss / loss_count) if loss_count > 0 else 0.0

    now_utc = datetime.now(timezone.utc)
    now_th = now_utc.astimezone(TH_TZ)

    lines = [
        "================================================================",
        "OKX FREQTRADE AUTO-BOT — LIVE STATUS SNAPSHOT",
        f"Updated (TH):  {now_th.strftime('%Y-%m-%d %H:%M:%S +07:00')}",
        f"Updated (UTC): {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Source DB:     {db_path.name} ({'FOUND' if db_path.is_file() else 'NOT CREATED YET'})",
        "================================================================",
        "",
        "--- ACCOUNT & PERFORMANCE SUMMARY ---",
        f"Mode:             {mode}",
        f"Starting Capital: ${starting_balance:,.2f} USDT",
        f"Current Equity:   ${running_balance:,.2f} USDT",
        f"Total PnL:        {total_pnl_abs:+,.4f} USDT ({total_pnl_pct:+.2f}%)",
        f"Total Trades:     {total_closed} closed | {len(open_raw)} open",
        f"Win / Loss / BE:  {win_count}W / {loss_count}L / {be_count}BE",
        f"Win Rate:         {win_rate:.2f}%",
        f"Profit Factor:    {pf_display}",
        f"Avg Win / Loss:   ${avg_win:+.4f} / ${avg_loss:+.4f}",
        f"Total Fees Paid:  ${total_fees_usd:,.4f} USDT",
        f"Max Drawdown:     ${max_dd_abs:,.4f} ({max_dd_pct:.2f}%)",
        "",
    ]

    if strategy_stats:
        lines.append("--- STRATEGY BREAKDOWN (CLOSED TRADES) ---")
        for strat_name, st in sorted(strategy_stats.items()):
            st_trades = int(st["trades"])
            st_wr = (st["wins"] / st["trades"] * 100.0) if st["trades"] > 0 else 0.0
            lines.append(
                f"  - {strat_name}: {st_trades} trades | Win {st_wr:.1f}% | PnL {st['pnl']:+.4f} USDT"
            )
        lines.append("")

    open_stake_sum = sum(_to_float(t.get("stake_amount"), 0.0) for t in open_raw)
    lines.append(
        f"--- OPEN TRADES ({len(open_raw)} | Allocated: ${open_stake_sum:,.2f} USDT) ---"
    )
    if open_raw:
        for t in open_raw:
            tid = int(t.get("id") or 0)
            pair = str(t.get("pair") or "")
            strat = str(t.get("strategy") or "Unknown")
            side = "SHORT" if bool(t.get("is_short", False)) else "LONG"
            o_rate = _to_float(t.get("open_rate"), 0.0)
            stake = _to_float(t.get("stake_amount"), 0.0)
            sl = _to_float(t.get("stop_loss"), 0.0)
            o_date = _fmt_timestamp(t.get("open_date"))
            lines.append(
                f"  #{tid} | {pair} {side} | {strat} | Open: {o_rate:.4f} | "
                f"SL: {sl:.4f} | Stake: ${stake:.2f} | Since: {o_date}"
            )
    else:
        lines.append("  (No open positions)")
    lines.append("")

    lines.append("--- RECENT CLOSED TRADES (LAST 10) ---")
    recent_closed = [r for r in csv_rows if r["exit_reason"] != "OPEN"][-10:]
    if recent_closed:
        for r in recent_closed:
            p_abs = _to_float(r["profit_abs"], 0.0)
            p_pct = _to_float(r["profit_ratio"], 0.0) * 100.0
            lines.append(
                f"  #{r['trade_id']} | {r['close_date']} | {r['pair']} | {r['strategy']} | "
                f"PnL: {p_abs:+.4f} USDT ({p_pct:+.2f}%) | {r['exit_reason']} | Eq: ${r['balance_after']}"
            )
    else:
        lines.append("  (No closed trades yet)")
    lines.append("")

    return csv_rows, "\n".join(lines)


def serialize_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize trade rows to CSV string with exact header order."""
    from io import StringIO

    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def sync_to_gas_webhook(
    webhook_url: str,
    csv_text: str,
    status_text: str,
    mode: str,
    secret: str = "",
) -> bool:
    """POST both trade_ledger.csv and LIVE_BOT_STATUS.txt to GAS Webhook -> Drive _LIVE_SYNC."""
    now_th = datetime.now(timezone.utc).astimezone(TH_TZ).strftime("%Y-%m-%d %H:%M:%S +07:00")
    payload = {
        "secret": secret,
        "source": "okx_freqtrade_bot",
        "target_folder": "_LIVE_SYNC",
        "mode": mode,
        "synced_at_th": now_th,
        "files": {
            "trade_ledger.csv": csv_text,
            "LIVE_BOT_STATUS.txt": status_text,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "OKX-Freqtrade-Ledger-Exporter/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            print(f"[SYNC] GAS Webhook HTTP {resp.status}: {body[:200]}")
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:200]
        print(f"[WARN] GAS Webhook HTTP error {exc.code}: {err_body}", file=sys.stderr)
        return False
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[WARN] GAS Webhook sync failed: {exc}", file=sys.stderr)
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Freqtrade SQLite trades to CSV + LIVE_BOT_STATUS.txt and optionally sync to Google Drive via GAS."
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to Freqtrade SQLite DB (default: auto-detect user_data/tradesv3.dryrun.sqlite or tradesv3.sqlite).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to Freqtrade config.json (default: <bot_root>/user_data/config.json).",
    )
    parser.add_argument(
        "--exports-dir",
        default=None,
        help="Output directory for trade_ledger.csv and LIVE_BOT_STATUS.txt (default: <bot_root>/exports).",
    )
    parser.add_argument(
        "--starting-balance",
        type=float,
        default=None,
        help="Override starting balance in USDT for equity/PnL%% calculations.",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip GAS_SYNC_WEBHOOK_URL POST even if configured in environment.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bot_root = Path(__file__).resolve().parent.parent

    load_dotenv_file(bot_root / ".env")

    config_path = Path(args.config).resolve() if args.config else (bot_root / "user_data" / "config.json")
    exports_dir = Path(args.exports_dir).resolve() if args.exports_dir else (bot_root / "exports")

    config = load_config(config_path)
    db_path, mode = resolve_db_and_mode(bot_root, args.db, config)
    starting_balance = resolve_starting_balance(args.starting_balance, config)

    trades = read_trades_from_sqlite(db_path)
    csv_rows, status_text = build_ledger_and_status(
        trades=trades,
        mode=mode,
        db_path=db_path,
        starting_balance=starting_balance,
    )
    csv_text = serialize_csv(csv_rows)

    csv_path = exports_dir / "trade_ledger.csv"
    status_path = exports_dir / "LIVE_BOT_STATUS.txt"
    atomic_write_text(csv_path, csv_text)
    atomic_write_text(status_path, status_text)

    closed_count = sum(1 for r in csv_rows if r["exit_reason"] != "OPEN")
    open_count = sum(1 for r in csv_rows if r["exit_reason"] == "OPEN")
    print(
        f"[OK] Exported {closed_count} closed + {open_count} open trades ({mode}) -> "
        f"{csv_path} & {status_path}"
    )

    webhook_url = os.environ.get("GAS_SYNC_WEBHOOK_URL", "").strip()
    if webhook_url and not args.no_sync:
        secret = (
            os.environ.get("GAS_SYNC_SECRET", "").strip()
            or os.environ.get("SYNC_SECRET", "").strip()
        )
        sync_to_gas_webhook(
            webhook_url=webhook_url,
            csv_text=csv_text,
            status_text=status_text,
            mode=mode,
            secret=secret,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
