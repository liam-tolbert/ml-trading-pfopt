"""What the Weekend Hunt page's Triage tab reads and writes, without Streamlit, so it is
unit-testable.

The hunt writes ``shortlist.csv`` into its dated folder (``hunt shortlist``): every Tier A
name with a reason when it is hidden, and a rank when it is shown. The tab steps through
the shown names one chart at a time, and the user answers each with Yes, Watch or No.
Answers go to ``decisions.csv`` beside the dated folders, which the next week's
``hunt shortlist`` reads: a No hides the name while its base is unchanged, a Watch or Yes
hides nothing. The tab never shows the rules review's verdict, so the answers stay the
user's own.
"""
from __future__ import annotations

import csv
import datetime as _dt
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.stock_screener.hunt import pipeline as pl
from src.stock_screener.hunt import shortlist as sh

SHORTLIST_CSV = "shortlist.csv"
DECISION_LABEL = {"yes": "Yes", "watch": "Watch", "no": "No"}
REASON_LABEL = {"measured": "below the 200-day in the base", "past": "past the buy zone",
                "below": "far below the pivot", "earnings": "earnings soon",
                "seen": "your No", "cap": "over the limit"}


def decisions_path() -> Path:
    """``decisions.csv`` beside the hunt folders, read at call time so tests can patch
    ``pipeline.HUNT_DIR``."""
    return pl.HUNT_DIR / sh.DECISIONS_CSV


def load_decisions() -> pd.DataFrame:
    """This machine's decisions and, on the hunt PC, the Pi's pulled copy, as
    ``shortlist.read_decisions`` merges them."""
    return sh.read_decisions([decisions_path(), pl.HUNT_DIR / sh.DECISIONS_PI_CSV])


def load_shortlist(hunt_path: Path) -> Optional[pd.DataFrame]:
    """The hunt's ``shortlist.csv``, or None when the hunt has none or it can't be read."""
    path = hunt_path / SHORTLIST_CSV
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, keep_default_na=False)
    except Exception:
        return None


def queue(sl: pd.DataFrame) -> List[dict]:
    """The shown names in rank order, as row dicts."""
    shown = sl[pd.to_numeric(sl["shown"], errors="coerce") == 1].copy()
    shown["_r"] = pd.to_numeric(shown["rank"], errors="coerce")
    return shown.sort_values(["_r", "ticker"]).drop(columns="_r").to_dict("records")


def hidden_counts(sl: pd.DataFrame) -> Dict[str, int]:
    """How many names each reason hid, keyed by ``REASON_LABEL``, for reasons that hid
    any."""
    out = {REASON_LABEL[k]: int((sl["reason"] == k).sum()) for k in sh.REASONS}
    return {k: n for k, n in out.items() if n}


def decided(decisions: pd.DataFrame, hunt_date: str) -> Dict[str, str]:
    """``ticker -> decision`` for the decisions made on ``hunt_date``'s hunt."""
    if decisions is None or decisions.empty:
        return {}
    d = decisions[decisions["hunt_date"] == hunt_date]
    return dict(zip(d["ticker"], d["decision"]))


def save_decision(path: Path, ticker: str, hunt_date: str, decision: str, pivot, n_legs,
                  now: Optional[str] = None) -> None:
    """Record ``decision`` for ``ticker`` on ``hunt_date``'s hunt, replacing an earlier
    one for the same pair, with the pivot and leg count the No rule compares against.

    Raises ``ValueError`` for a decision not in ``shortlist.DECISIONS`` or a blank ticker.
    The file is re-read just before the write, so two browsers on the Pi don't drop each
    other's answers, and it is written to a temp file and renamed over the old one."""
    if decision not in sh.DECISIONS:
        raise ValueError(f"decision must be one of {sh.DECISIONS}, not {decision!r}")
    if not str(ticker).strip():
        raise ValueError("a decision needs a ticker")
    now = now or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    rows: List[dict] = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if not (r.get("ticker") == ticker and r.get("hunt_date") == hunt_date)]
    rows.append({"ticker": ticker, "hunt_date": hunt_date, "decision": decision,
                 "pivot": "" if pivot is None else pivot,
                 "n_legs": "" if n_legs is None else n_legs, "decided_at": now})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sh.DECISION_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def area_text(final_area: str, drift: str) -> str:
    """The final area and its drift flag in words, e.g. ``'tight area, pausing'``."""
    if not final_area or final_area == "not_formed":
        return "no final tight area yet"
    if drift and drift != "not_formed":
        return f"{final_area} area, {drift}"
    return f"{final_area} area"
