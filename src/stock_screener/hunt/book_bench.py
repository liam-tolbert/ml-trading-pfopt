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

``pivot_date`` is the day of the high the breakout clears, and ``contractions`` lists
each leg as ``peak_date>trough_date``, separated by ``;``. The pivot price and the leg
depths are read from the bars at those dates. The bars are adjusted for later splits
and dividends, so ``book_pivot``, in the book's dollars, can differ from the pivot read
from them; the depths cannot.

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
    df = _bars(book, ex)
    if df is None or not ex.get("breakout_date"):
        return None
    return df[df.index < pd.Timestamp(ex["breakout_date"])]


def _bars(book: Path, ex: dict) -> Optional[pd.DataFrame]:
    p = bars_path(book, ex["ticker"])
    return pd.read_parquet(p) if p.exists() else None


def legs(book: Path, ex: dict) -> Optional[List[dict]]:
    """Each leg in ``contractions``: its dates, its depth (peak day's high to trough
    day's low, percent) and its volume over the 50-day average before the leg. None
    without bars or contractions."""
    df = _bars(book, ex)
    if df is None or not ex.get("contractions"):
        return None
    v50 = df["Volume"].rolling(50).mean().shift(1)
    out = []
    for leg in ex["contractions"].split(";"):
        a, b = (pd.Timestamp(x) for x in leg.split(">"))
        hi, lo = float(df.at[a, "High"]), float(df.at[b, "Low"])
        base = v50.at[a]
        vol = df.loc[a:b, "Volume"].mean() / base if pd.notna(base) and base else None
        out.append({"peak": a.strftime("%Y-%m-%d"), "trough": b.strftime("%Y-%m-%d"),
                    "depth_pct": round(100 * (1 - lo / hi), 1),
                    "volume_x50": None if vol is None else round(float(vol), 2)})
    return out


def outcome(book: Path, ex: dict) -> Optional[dict]:
    """What followed the breakout, measured from the pivot (the high on ``pivot_date``):
    the breakout day's volume over its 50-day average (``breakout_volume_x50``, None
    under 50 bars), the best high within each of ``OUTCOME_DAYS`` sessions
    (``max_<n>d``, percent), and whether a close fell ``STOP_PCT`` under the pivot
    before the high first reached +20% (``stopped``). None without bars, a breakout
    date or a pivot date."""
    df = _bars(book, ex)
    if df is None or not (ex.get("breakout_date") and ex.get("pivot_date")):
        return None
    pivot = float(df.at[pd.Timestamp(ex["pivot_date"]), "High"])
    after = df[df.index >= pd.Timestamp(ex["breakout_date"])]
    v50 = df["Volume"].rolling(50).mean().shift(1).at[after.index[0]]
    res = {"pivot": round(pivot, 4),
           "breakout_volume_x50": round(float(after["Volume"].iloc[0] / v50), 2)
           if pd.notna(v50) else None}
    res.update({f"max_{n}d": round(100 * (after["High"].iloc[:n].max() / pivot - 1), 1)
           for n in OUTCOME_DAYS if len(after)})
    hit = after.index[after["High"] >= pivot * 1.2]
    before = after[after.index < hit[0]] if len(hit) else after
    res["stopped"] = bool((before["Close"] <= pivot * (1 - STOP_PCT / 100)).any())
    return res


def read(book: Path, ex: dict) -> dict:
    """The current detector's read of one example, cut at its breakout (``frame``):
    tier, whether it calls it a VCP, its contraction depths, its pivot, and the rules
    review's verdict with its codes and form answers. ``error``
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
            "pivot": row["pivot"], "quality": row["vcp_quality"],
            **_rules_verdict(ex["ticker"], row, payload)}


def _rules_verdict(t: str, row: dict, payload: dict) -> dict:
    """The rules review's verdict on one payload, as ``run_rules_review`` decides it,
    without writing a hunt folder."""
    from src.stock_screener.cockpit import base_read
    from src.stock_screener.hunt import bench as bn
    from src.stock_screener.hunt import pipeline as pl
    from src.stock_screener.hunt import reviewer as rv
    cand = pd.DataFrame([row])
    drow = pl.diagnostics(bn.bundle_of(cand, {t: payload}), cand).iloc[0].to_dict()
    v = rv.scan_read(payload)
    facts = rv.fact_sheet({**payload, "vcp": v}, drow)
    code = rv.measured_fail(facts, drow)
    if code:
        return {"verdict": "FAIL", "codes": [code], "form": None}
    form = base_read.read_form(v, facts, drow)
    form.pop("checks")
    verdict, codes, _ = rv.verdict_from_form(form, facts, drow)
    return {"verdict": verdict, "codes": codes, "form": form}


def report(book: Path = BOOK_DIR) -> List[dict]:
    """One dict per example: its id, what the book expects, the legs measured from the
    bars, the detector's read and the outcome."""
    return [{"id": ex["id"], "expected": ex["expected"], "book_depths": ex["book_depths"],
             "legs": legs(book, ex), "read": read(book, ex), "outcome": outcome(book, ex)}
            for ex in read_examples(book)]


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
