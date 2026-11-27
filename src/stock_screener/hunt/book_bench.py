"""Minervini's own chart examples, from his two books, as daily bars the detector can read.

    tests/fixtures/book_vcp/
        examples.csv            one row per example: the book's figures, and the pivot,
                                breakout and contractions measured from the bars
        bars/<TICKER>.parquet   the ticker's daily bars around every example it has

    python -m src.stock_screener.hunt.book_bench fetch     download bars/ (needs Yahoo)
    python -m src.stock_screener.hunt.book_bench report    the detector's read of each one

``expected`` is ``setup`` for a base the book bought and ``failed`` for one it shows
failing. ``data`` is ``yahoo`` when Yahoo still serves the ticker's history and
``delisted`` when it does not; a delisted row keeps the book's figures and has no bars.

The bars run past the breakout so the outcome can be measured. The detector MUST only
see them cut at the session before ``breakout_date`` (``frame``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

BOOK_DIR = _ROOT / "tests" / "fixtures" / "book_vcp"
# Enough history before the breakout for the 200-day line and a year of base, and enough
# after it for the book's longest stated outcome (21 months).
YEARS_BEFORE = 2
YEARS_AFTER = 2
# A breakout bar closing this far under the pivot is the book's largest stop.
STOP_PCT = 8.0
OUTCOME_DAYS = (20, 60, 250)


def read_examples(book: Path = BOOK_DIR) -> List[dict]:
    """Every row of ``examples.csv``, stripped, in file order."""
    with open(book / "examples.csv", newline="", encoding="utf-8") as f:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def bars_path(book: Path, ticker: str) -> Path:
    return book / "bars" / f"{ticker}.parquet"


def _window(month: str) -> tuple:
    """``(start, end)`` around ``month`` (``YYYY-MM`` or ``YYYY``)."""
    if len(month) == 4:
        lo, hi = pd.Timestamp(f"{month}-01-01"), pd.Timestamp(f"{month}-12-31")
    else:
        lo = pd.Timestamp(f"{month}-01")
        hi = lo + pd.offsets.MonthEnd(0)
    return lo - pd.DateOffset(years=YEARS_BEFORE), hi + pd.DateOffset(years=YEARS_AFTER)


def fetch(book: Path = BOOK_DIR) -> Dict[str, dict]:
    """Download auto-adjusted daily bars from Yahoo for every ``yahoo`` ticker, one file
    per ticker covering all of its examples, and write them to ``bars/``.

    Returns ``ticker -> {rows, first, last}``, or ``{error}`` when Yahoo returned nothing.
    An existing file is replaced."""
    import yfinance as yf

    from src.stock_screener.cockpit.data_feed import _clean_prices
    spans: Dict[str, list] = {}
    for r in read_examples(book):
        if r["data"] == "yahoo":
            spans.setdefault(r["ticker"], []).extend(_window(r["book_month"]))
    out = {}
    (book / "bars").mkdir(parents=True, exist_ok=True)
    for t, s in spans.items():
        raw = yf.download(t, start=min(s).strftime("%Y-%m-%d"),
                          end=max(s).strftime("%Y-%m-%d"), auto_adjust=True,
                          progress=False, threads=False)
        df = _clean_prices(raw)
        if df is None or df.empty:
            out[t] = {"error": "no data"}
            continue
        df.to_parquet(bars_path(book, t))
        out[t] = {"rows": len(df), "first": df.index[0].strftime("%Y-%m-%d"),
                  "last": df.index[-1].strftime("%Y-%m-%d")}
    return out


def frame(book: Path, ex: dict) -> Optional[pd.DataFrame]:
    """The example's bars as the detector would have seen them: everything before
    ``breakout_date``. None when the example has no bars or no breakout date."""
    p = bars_path(book, ex["ticker"])
    if not ex.get("breakout_date") or not p.exists():
        return None
    df = pd.read_parquet(p)
    return df[df.index < pd.Timestamp(ex["breakout_date"])]


def outcome(book: Path, ex: dict) -> Optional[dict]:
    """What followed the breakout, measured from the pivot: the best high within each of
    ``OUTCOME_DAYS`` sessions (``max_<n>d``, percent), and whether a close fell
    ``STOP_PCT`` under the pivot before the high first reached +20% (``stopped``).
    None without bars, a breakout date or a pivot price."""
    p = bars_path(book, ex["ticker"])
    if not (ex.get("breakout_date") and ex.get("pivot_price") and p.exists()):
        return None
    df = pd.read_parquet(p)
    after = df[df.index >= pd.Timestamp(ex["breakout_date"])]
    pivot = float(ex["pivot_price"])
    res = {f"max_{n}d": round(100 * (after["High"].iloc[:n].max() / pivot - 1), 1)
           for n in OUTCOME_DAYS if len(after)}
    hit = after.index[after["High"] >= pivot * 1.2]
    before = after[after.index < hit[0]] if len(hit) else after
    res["stopped"] = bool((before["Close"] <= pivot * (1 - STOP_PCT / 100)).any())
    return res


def read(book: Path, ex: dict) -> dict:
    """The current detector's read of one example, cut at its breakout (``frame``):
    tier, whether it calls it a VCP, its contraction depths and its pivot. ``error``
    says why there is no read (no bars, or under the 200 bars the template needs)."""
    from src.stock_screener.hunt import pipeline as pl
    df = frame(book, ex)
    if df is None:
        return {"error": "no bars" if ex["data"] != "yahoo" else "no breakout date"}
    try:
        row, payload = pl.payload_from_frame(ex["ticker"], df, 0)
    except pl.HuntError as e:
        return {"error": str(e)}
    cons = payload["vcp"].get("contractions") or []
    return {"bars": len(df), "last_bar": df.index[-1].strftime("%Y-%m-%d"),
            "tier": row["tier"], "vcp": row["vcp"],
            "depths": [round(float(c["drawdown_pct"]), 1) for c in cons],
            "pivot": row["pivot"], "quality": row["vcp_quality"]}


def report(book: Path = BOOK_DIR) -> List[dict]:
    """One dict per example: its id, what the book expects, the detector's read and the
    outcome."""
    return [{"id": ex["id"], "expected": ex["expected"], "book_depths": ex["book_depths"],
             "measured": ex["contractions"], "read": read(book, ex),
             "outcome": outcome(book, ex)} for ex in read_examples(book)]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="book_bench")
    ap.add_argument("command", choices=("fetch", "report"))
    ap.add_argument("--book", default=str(BOOK_DIR))
    args = ap.parse_args(argv)
    book = Path(args.book)
    out = fetch(book) if args.command == "fetch" else report(book)
    print(json.dumps(out, indent=2, default=str))
    return 1 if args.command == "fetch" and any("error" in v for v in out.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
