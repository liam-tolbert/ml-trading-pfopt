"""What the Hand Bench page reads and does, without Streamlit, so it is unit-testable.

The hand benchmark (``hunt/bench.py``) is a git fixture: ``manifest.csv``, ``labels.csv``
and each name's frozen frame. The page draws a frame with today's detector and takes the
user's verdict: PASS, PASS- or FAIL. The form's eight answer columns stay in labels.csv;
the page keeps whatever answers a name already has. It never edits labels.csv: verdicts
go to an overlay file under ``data/cockpit/bench/`` that ``hunt bench-merge`` folds in on
the laptop, so the same page works on the Pi, where the fixture lives inside the image and
nothing is committed.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.stock_screener.cockpit import cache
from src.stock_screener.hunt import bench as bn
from src.stock_screener.hunt import pipeline as pl
from src.stock_screener.hunt import reviewer as rv

CHART_BARS = 185          # the daily bars the hunt's review sheets show; used when no base is read
LEAD_IN_WEEKS = 8         # enough of the run before the base to see it formed after an advance
MIN_WINDOW_WEEKS = 16     # a three-week base still shows its advance and the 50-day around it
QUESTIONS = list(rv.FORM)


# ---- where things are -------------------------------------------------------- #
def bench_root() -> Path:
    """``bench.BENCH_DIR`` read at call time, so tests can patch it."""
    return bn.BENCH_DIR


def answers_path() -> Path:
    """The overlay the page writes, ``data/cockpit/bench/answers.csv``."""
    return cache.CACHE_DIR / "bench" / bn.OVERLAY_FILES[0]


# ---- the names and their answers --------------------------------------------- #
def manifest(bench: Path) -> List[dict]:
    """The manifest's rows in benchmark order, ``rs`` as int."""
    return [{**m, "rs": int(m["rs"])} for m in bn.read_manifest(bench).to_dict("records")]


def baseline(bench: Path) -> Dict[str, dict]:
    """labels.csv by ticker, every ``OVERLAY_COLUMNS`` key present."""
    return {r["ticker"]: r for r in bn.read_label_rows(bench / "labels.csv")}


def overlay(path: Path) -> Dict[str, dict]:
    """The overlay by ticker; empty when the file is missing."""
    return {r["ticker"]: r for r in bn.read_label_rows(path)}


def effective_labels(base: Dict[str, dict], over: Dict[str, dict]) -> Dict[str, dict]:
    """The baseline with the overlay's answers applied. A ticker the baseline lacks is
    left out. An applied row keeps the overlay's ``labelled_at``."""
    out = {t: dict(r) for t, r in base.items()}
    for t, r in over.items():
        if t in out:
            out[t].update({k: r[k] for k in bn.ANSWER_COLUMNS}, labelled_at=r["labelled_at"])
    return out


def labels_csv(names: List[dict], labels: Dict[str, dict]) -> str:
    """labels.csv as it would read after a merge: ``BENCH_LABEL_COLUMNS``, the names in
    benchmark order with their effective answers. For the page's download button."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=bn.BENCH_LABEL_COLUMNS, extrasaction="ignore",
                       lineterminator="\n")
    w.writeheader()
    w.writerows(labels[m["ticker"]] for m in names if m["ticker"] in labels)
    return buf.getvalue()


def is_labelled(row: dict) -> bool:
    return bool(row.get("verdict"))


def progress(labels: Dict[str, dict]) -> Tuple[int, int]:
    """``(labelled, total)``."""
    return sum(is_labelled(r) for r in labels.values()), len(labels)


def queue(names: List[dict], labels: Dict[str, dict], unlabelled_only: bool,
          scan_date: Optional[str] = None) -> List[dict]:
    """The manifest rows to step through, in benchmark order."""
    out = []
    for m in names:
        if scan_date and m["scan_date"] != scan_date:
            continue
        if unlabelled_only and is_labelled(labels.get(m["ticker"], {})):
            continue
        out.append(m)
    return out


def save_answer(bench: Path, path: Path, ticker: str, verdict: str,
                form: Optional[Dict[str, str]] = None, now: Optional[str] = None) -> None:
    """Write one name's verdict to the overlay ``path``.

    With ``form`` None the name keeps the eight answers it already has (its overlay row,
    else labels.csv); a dict sets them, a missing question reading as blank. The overlay
    is re-read from disk first, so two browsers saving different names keep each other's
    rows. The row carries ``labelled_at`` (``now`` or the UTC time). A row whose answers
    equal the baseline's is dropped: it has nothing to merge. The file is written whole,
    to a temp file renamed over the old one.

    Raises ValueError for a ticker outside the benchmark, a verdict outside
    ``pipeline.VERDICTS`` or an answer outside the form's choices; OSError on a failed
    write."""
    if verdict not in pl.VERDICTS:
        raise ValueError(f"verdict {verdict!r} is not one of {list(pl.VERDICTS)}")
    for q, a in (form or {}).items():
        if q not in rv.FORM or (a and a not in rv.FORM[q]):
            raise ValueError(f"{q}={a!r} is not one of {list(rv.FORM.get(q, ()))}")
    base = baseline(bench)
    if ticker not in base:
        raise ValueError(f"{ticker} is not in the benchmark")
    old = bn.read_label_rows(path)
    if form is None:
        form = next((r for r in old if r["ticker"] == ticker), base[ticker])
    row = {"ticker": ticker, "scan_date": base[ticker]["scan_date"], "verdict": verdict,
           **{q: form.get(q, "") for q in QUESTIONS},
           "labelled_at": now or _dt.datetime.now(_dt.timezone.utc).isoformat(
               timespec="seconds")}
    rows = [r for r in old if r["ticker"] != ticker] + [row]
    rows = [r for r in rows if not _same_answers(r, base.get(r["ticker"]))]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        bn.write_rows(tmp, bn.OVERLAY_COLUMNS, rows)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _same_answers(row: dict, base: Optional[dict]) -> bool:
    return base is not None and all(row[k] == base[k] for k in bn.ANSWER_COLUMNS)


# ---- the verdicts in plain words --------------------------------------------- #
VERDICT_NOTE = (
    "Judge the base only: the pause and its pullbacks before the buy point. Ignore where "
    "the price is today, how far it sits from the buy point, and when earnings are due. "
    "Every call is a judgement; judge each chart the way you judged the last one.")

# What each verdict means, shown under its button. The FAIL and PASS- examples follow
# the verdict table in hunt/reviewer.py. PASS asks for the overall shrink the books
# describe, which the table does not check.
VERDICT_NOTES: Dict[str, str] = {
    "PASS": ("A sound base you would buy when the price breaks above it. The pullbacks get "
             "clearly smaller overall: the last is about a third of the deepest or less, "
             "ideally halving each time (25% → 12% → 6% → 3%), and none is clearly deeper "
             "than the one before. The last few weeks are tight and quiet, with one clear "
             "level to buy through."),
    "PASS-": ("A base you would still buy, with a weakness worth noting: pullbacks that "
              "shrink only a little overall (the last more than about a third of the "
              "deepest), a loose last stretch, volume that never quiets down, no single clear "
              "buy point, or a late base (the fourth or later of the run)."),
    "FAIL": ("Not a base you would buy: no real pause, a later pullback clearly deeper than "
             "the one before, a straight V up the right side, clusters of heavy selling, "
             "daily swings wider than a sensible stop-loss, or a close below the 200-day "
             "line during the base."),
}


# ---- one name's chart -------------------------------------------------------- #
def load_name(bench: Path, m: dict) -> dict:
    """``{"df", "payload"}`` for a manifest row: the frozen frame and today's detector
    read of it (``pipeline.payload_from_frame``). ``payload`` is None when the detector
    cannot read the frame (HuntError)."""
    df = pd.read_parquet(bn.frame_path(bench, m["scan_date"], m["ticker"]))
    try:
        _, payload = pl.payload_from_frame(m["ticker"], df, int(m["rs"]))
    except pl.HuntError:
        payload = None
    return {"df": df, "payload": payload}


def lookback_days(df: pd.DataFrame, payload: Optional[dict] = None,
                  bars: int = CHART_BARS) -> Optional[int]:
    """Calendar days of daily chart to show for one name.

    With a base read in ``payload`` (its earliest contraction peak), the window runs from
    ``LEAD_IN_WEEKS`` before that peak to the last bar, and is at least
    ``MIN_WINDOW_WEEKS`` long. Without one it shows the last ``bars`` bars. Returns None
    when ``df`` is shorter than the window, so the whole frame shows."""
    if df.empty:
        return None
    peaks = [pd.Timestamp(c["peak_date"])
             for c in ((payload or {}).get("vcp") or {}).get("contractions") or []]
    if peaks:
        start = min(peaks) - pd.Timedelta(weeks=LEAD_IN_WEEKS)
        days = max(int((df.index[-1] - start).days), MIN_WINDOW_WEEKS * 7)
        return None if df.index[0] >= df.index[-1] - pd.Timedelta(days=days) else days
    if len(df) <= bars:
        return None
    return int((df.index[-1] - df.index[-bars]).days)


CHART_LEGS = 6            # build_chart draws the last six contractions


def shrink(payload: Optional[dict]) -> Optional[dict]:
    """How the drawn pullbacks shrink: ``{"depths", "steps", "last_vs_deepest"}``.

    ``depths`` are the black lines' drops in date order (the last ``CHART_LEGS``
    contractions, as ``build_chart`` draws them); ``steps`` gives each pullback as a percent
    of the one before; ``last_vs_deepest`` the last as a percent of the deepest. The deepest
    stands in for the first because the detector can count a smaller pullback from before
    the base as the first. None with fewer than two pullbacks, or one of zero depth before
    the last."""
    cons = sorted(((payload or {}).get("vcp") or {}).get("contractions") or [],
                  key=lambda c: pd.Timestamp(c["peak_date"]))[-CHART_LEGS:]
    depths = [float(c["drawdown_pct"]) for c in cons]
    if len(depths) < 2 or any(d <= 0 for d in depths[:-1]):
        return None
    return {"depths": depths,
            "steps": [b / a * 100 for a, b in zip(depths, depths[1:])],
            "last_vs_deepest": depths[-1] / max(depths) * 100}


def shrink_text(s: dict) -> str:
    """The page's line for ``shrink``'s result. A pullback deeper than the one before is
    orange."""
    steps = ", ".join(f":orange[{x:.0f}%]" if x > 100 else f"{x:.0f}%" for x in s["steps"])
    return (f"Black lines: {' → '.join(f'{d:.1f}%' for d in s['depths'])}. "
            f"Each vs the one before: {steps}. "
            f"Last vs deepest: **{s['last_vs_deepest']:.0f}%**.")


def chart_levels(payload: dict) -> dict:
    """The pivot and stop to draw. No target: the page judges the base, not the trade."""
    lv = payload.get("levels") or {}
    return {k: lv.get(k) for k in ("pivot", "stop")}
