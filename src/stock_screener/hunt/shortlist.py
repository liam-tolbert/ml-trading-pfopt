"""The weekly chart shortlist: which Tier A names the user sees, cut by location and
timing, never by the code's read of the base (docs/plans/2026-11-30-weekly-shortlist.md).

Every Tier A name with RS at least ``pipeline.MIN_RS`` gets one row. A name is left out,
in this order, for a measured fail (a close below the 200-day during the base,
``below_200_from``), being past
the buy zone, being too far below the pivot, earnings, or an earlier No on an unchanged
base. The rest are shown, ranked by distance to the pivot, then RS; with ``WEEKLY_CAP``
set, only that many. ``area_drift`` describes the final tight area and never changes what
is shown.

The user's Yes, Watch and No on shown names go to ``decisions.csv`` beside the dated hunt
folders (the cockpit's Triage tab writes it); ``read_decisions`` reads it with the Pi's
pulled copy. Only a No hides a name, under the rule in ``_seen``.

The score functions compare a replayed shortlist with the hand benchmark's labels. They
are pure, so the CLI only reads files and prints.
"""
from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.stock_screener.cockpit.hunt_view import PIVOT_DRIFT_PCT
from src.stock_screener.hunt import pipeline as pl

LOOK_BELOW_PCT = -5.0     # further below, a name could not trigger within about a week
NO_EXPIRY_WEEKS = 8       # a No never hides a name for good
# None: no limit. The user wants every eligible name, as long as fewer than Tier A (§6.130).
WEEKLY_CAP: Optional[int] = None
REASONS = ("measured", "past", "below", "earnings", "seen", "cap")
REASON_LABEL = {"measured": "below the 200-day in the base", "past": "past the buy zone",
                "below": "far below the pivot", "earnings": "earnings soon",
                "seen": "your No", "cap": "over the limit"}
REAL_MISS = ("cap",)      # the others come back later, cannot be bought, or are wanted out
COME_BACK = ("below", "earnings")   # reasons a hidden name is expected to return from
LOST_MAX_SHARE = 0.25     # Claude's pre-registered choice; the user can overrule it (§6.130)
LOW_COVERAGE = 15         # fewer labels than this in a group is flagged, not judged
DECISION_COLUMNS = ["ticker", "hunt_date", "decision", "pivot", "n_legs", "decided_at"]
DECISIONS = ("yes", "watch", "no")
DECISIONS_CSV = "decisions.csv"
DECISIONS_PI_CSV = "decisions.pi.csv"     # the Pi's decisions.csv, as pull_scan.sh copies it
SHORTLIST_COLUMNS = ["ticker", "shown", "reason", "rank", "vs_pivot_pct", "rs", "pivot",
                     "n_legs", "final_area", "area_drift"]


def read_decisions(paths: Iterable[Path]) -> pd.DataFrame:
    """The decisions in every file of ``paths`` that exists, ``DECISION_COLUMNS``, one row
    per ticker and hunt date: the latest ``decided_at`` wins, and on a tie the later file.
    A row whose decision is not in ``DECISIONS`` is skipped. Empty when there are none."""
    rows: Dict[tuple, dict] = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r = {k: (r.get(k) or "").strip() for k in DECISION_COLUMNS}
                if not r["ticker"] or r["decision"] not in DECISIONS:
                    continue
                key = (r["ticker"], r["hunt_date"])
                if key not in rows or r["decided_at"] >= rows[key]["decided_at"]:
                    rows[key] = r
    return pd.DataFrame(list(rows.values()), columns=DECISION_COLUMNS)


def areas_from(payloads: Dict[str, dict], tickers: Iterable[str]) -> Dict[str, tuple]:
    """``ticker -> (final_area, area_drift)`` for ``shortlist``'s ``areas``, from scan
    payloads; a ticker with no payload is left out and reads as not formed."""
    out = {}
    for t in tickers:
        p = payloads.get(t)
        if p is None:
            continue
        vcp = p.get("vcp") or {}
        out[t] = (vcp.get("final_area") or "not_formed", area_drift(p.get("df"), vcp))
    return out


def below_200_from(payloads: Dict[str, dict], tickers: Iterable[str]) -> Dict[str, bool]:
    """``ticker -> True`` for ``shortlist``'s ``below_200``: each of ``tickers`` that
    closed under its 200-day average on any day of its base. This is Minervini's
    disqualifier; base tightness is the user's to judge (§6.130).

    The base starts at the peak of its earliest pullback (the payload's ``vcp``
    ``contractions``). A ticker with no payload, no pullbacks, or no 200-day average
    inside the base is left out and reads as not below."""
    out = {}
    for t in tickers:
        p = payloads.get(t)
        if p is None or p.get("df") is None:
            continue
        peaks = [pd.Timestamp(c["peak_date"])
                 for c in ((p.get("vcp") or {}).get("contractions") or [])]
        if not peaks:
            continue
        df = p["df"]
        sma = df["Close"].rolling(200).mean()
        in_base = (df.index >= min(peaks)) & sma.notna()
        if in_base.any() and bool((df["Close"][in_base] < sma[in_base]).any()):
            out[t] = True
    return out


def area_drift(df: pd.DataFrame, vcp: Optional[dict]) -> str:
    """Whether the final tight area is pausing or sliding: ``drifting``, ``pausing`` or
    ``not_formed``.

    The area is the detector's (``vcp`` keys ``final_area``, ``area_bars``,
    ``breakout_bar_date``): the last ``area_bars`` bars, at least three, before the
    breakout bar or the end of ``df``. It is ``drifting`` when its last close sits in the
    bottom third of its high-to-low range and is below its first close; otherwise
    ``pausing``. ``not_formed`` when the detector found no area."""
    vcp = vcp or {}
    if vcp.get("final_area") in (None, "not_formed") or df is None or df.empty:
        return "not_formed"
    end = len(df)
    brk = vcp.get("breakout_bar_date")
    if brk is not None:
        end = int(df.index.searchsorted(pd.Timestamp(brk)))
    span = max(int(vcp.get("area_bars") or 0), 3)
    if end - span < 0 or end <= 0:
        return "not_formed"
    w = df.iloc[end - span:end]
    hi, lo = float(w["High"].max()), float(w["Low"].min())
    first, last = float(w["Close"].iloc[0]), float(w["Close"].iloc[-1])
    in_bottom_third = hi > lo and last <= lo + (hi - lo) / 3.0
    return "drifting" if in_bottom_third and last < first else "pausing"


def _seen(row: dict, decisions: Optional[pd.DataFrame], today: _dt.date) -> bool:
    """A No for this ticker, under ``NO_EXPIRY_WEEKS`` old, on a pivot within
    ``PIVOT_DRIFT_PCT`` of today's and the same leg count."""
    if decisions is None or decisions.empty:
        return False
    d = decisions[(decisions["ticker"] == row["ticker"]) & (decisions["decision"] == "no")]
    pivot, legs = _num(row.get("pivot")), _num(row.get("n_legs"))
    for r in d.to_dict("records"):
        when = pd.Timestamp(r["hunt_date"]).date()
        if (today - when).days >= 7 * NO_EXPIRY_WEEKS or (today - when).days < 0:
            continue
        p0, l0 = _num(r.get("pivot")), _num(r.get("n_legs"))
        if None in (pivot, p0, legs, l0) or p0 == 0:
            continue
        if abs(pivot / p0 - 1.0) * 100.0 <= PIVOT_DRIFT_PCT + 1e-9 and int(legs) == int(l0):
            return True
    return False


def shortlist(diag: pd.DataFrame, below_200: Optional[Dict[str, bool]] = None,
              decisions: Optional[pd.DataFrame] = None, today: Optional[_dt.date] = None,
              areas: Optional[Dict[str, tuple]] = None) -> pd.DataFrame:
    """One row per name in ``diag`` (the Tier A, RS-floor names), ``SHORTLIST_COLUMNS``,
    shown names first in rank order, then the rest by reason.

    ``diag`` needs ``ticker``, ``vs_pivot_pct``, ``rs``, ``pivot``, ``n_legs`` and
    ``earnings_in``; a name with no distance to its pivot counts as ``below``.
    ``below_200`` is ``below_200_from``'s result: a ticker that is True there is
    ``measured``. ``decisions`` has ``DECISION_COLUMNS``;
    ``today`` dates it (default: today). ``areas`` is ``ticker -> (final_area,
    area_drift)``; a missing ticker reads as not formed."""
    today = today or _dt.date.today()
    areas = areas or {}
    below_200 = below_200 or {}
    rows, eligible = [], []
    for r in diag.to_dict("records"):
        t = r["ticker"]
        vs = _num(r.get("vs_pivot_pct"))
        if below_200.get(t):
            reason = "measured"
        elif vs is not None and vs > pl.BUY_ZONE_MAX_PCT:
            reason = "past"
        elif vs is None or vs < LOOK_BELOW_PCT:
            reason = "below"
        elif pl._earnings_blocked(r.get("earnings_in")):
            reason = "earnings"
        elif _seen(r, decisions, today):
            reason = "seen"
        else:
            reason = ""
        fa, drift = areas.get(t, ("not_formed", "not_formed"))
        row = {"ticker": t, "shown": 0, "reason": reason, "rank": None, "vs_pivot_pct": vs,
               "rs": _num(r.get("rs")), "pivot": _num(r.get("pivot")),
               "n_legs": _num(r.get("n_legs")), "final_area": fa, "area_drift": drift}
        rows.append(row)
        if not reason:
            eligible.append(row)
    eligible.sort(key=lambda x: (abs(x["vs_pivot_pct"]), -(x["rs"] or 0), x["ticker"]))
    for i, row in enumerate(eligible):
        if WEEKLY_CAP is None or i < WEEKLY_CAP:
            row["shown"], row["rank"] = 1, i + 1
        else:
            row["reason"] = "cap"
    out = pd.DataFrame(rows, columns=SHORTLIST_COLUMNS)
    out["_order"] = [r["rank"] if r["shown"] else len(rows) + 1 + REASONS.index(r["reason"])
                     for r in rows]
    return out.sort_values(["_order", "ticker"]).drop(columns="_order").reset_index(drop=True)


# ---- scoring a replay against the hand benchmark ------------------------------ #
def join_labels(sl: pd.DataFrame, manifest: pd.DataFrame, labels: Dict[str, dict],
                scan_date: str) -> pd.DataFrame:
    """``sl`` with a ``label`` column (the benchmark verdict, blank when unlabelled) and a
    ``pick`` column (1 for a hand-picked name). Only names the manifest holds for
    ``scan_date`` get a label. A hand-picked name (``source`` starting ``hand-pick``)
    keeps a blank label: they were picked as likely PASS and would skew both groups."""
    man = manifest[manifest["scan_date"] == scan_date]
    source = dict(zip(man["ticker"], man["source"].astype(str)))
    pick = {t: s.startswith("hand-pick") for t, s in source.items()}
    out = sl.copy()
    out["label"] = [(labels.get(t, {}).get("verdict", "") or "")
                    if t in source and not pick[t] else "" for t in out["ticker"]]
    out["pick"] = [int(pick.get(t, False)) for t in out["ticker"]]
    return out


def score_week(sl: pd.DataFrame, yes: tuple) -> dict:
    """One replayed week against its labels. ``sl`` is a shortlist with a ``label``
    column (a verdict, or blank for an unlabelled name); ``yes`` the verdicts that count
    as a Yes.

    Returns ``{shown, names, reasons, labelled_shown, labelled_out, yes_shown, yes_out,
    yes_rate_shown, yes_rate_out, low_coverage, misses}``. ``misses`` lists every labelled Yes left out
    as ``{ticker, label, reason, real}``; ``real`` is True for ``REAL_MISS`` reasons. A
    rate is None for a group with no labels."""
    lab = sl[sl["label"].fillna("") != ""]
    shown, out = lab[lab["shown"] == 1], lab[lab["shown"] == 0]

    def rate(g):
        return round(float(100.0 * g["label"].isin(yes).mean()), 1) if len(g) else None

    misses = [{"ticker": r["ticker"], "label": r["label"], "reason": r["reason"],
               "real": r["reason"] in REAL_MISS}
              for r in out[out["label"].isin(yes)].to_dict("records")]
    return {"shown": int((sl["shown"] == 1).sum()), "names": len(sl),
            "reasons": {k: int((sl["reason"] == k).sum()) for k in REASONS},
            "labelled_shown": len(shown), "labelled_out": len(out),
            "yes_shown": int(shown["label"].isin(yes).sum()),
            "yes_out": int(out["label"].isin(yes).sum()),
            "yes_rate_shown": rate(shown), "yes_rate_out": rate(out),
            "low_coverage": [g for g, n in (("shown", len(shown)), ("out", len(out)))
                             if n < LOW_COVERAGE],
            "misses": misses}


def follow_hidden(weeks: Dict[str, pd.DataFrame], yes: tuple) -> List[dict]:
    """What became of each labelled Yes hidden for a ``COME_BACK`` reason. ``weeks`` maps
    scan date to that week's shortlist with labels; later weeks are read in date order.

    Returns one ``{ticker, week, reason, label, status, at}`` per name. ``status`` is the
    first of: ``shown`` (a later week shows it), ``lost`` (a later week has it ``past``
    before any showed it), ``left`` (a later week has no row for it), else
    ``still_hidden``. ``at`` is the week that decided it, or None."""
    dates = sorted(weeks)
    out = []
    for i, d in enumerate(dates):
        sl = weeks[d]
        hid = sl[(sl["shown"] == 0) & sl["reason"].isin(COME_BACK) & sl["label"].isin(yes)]
        for r in hid.to_dict("records"):
            status, at = "still_hidden", None
            for later in dates[i + 1:]:
                row = weeks[later][weeks[later]["ticker"] == r["ticker"]]
                if row.empty:
                    status, at = "left", later
                elif int(row["shown"].iloc[0]) == 1:
                    status, at = "shown", later
                elif row["reason"].iloc[0] == "past":
                    status, at = "lost", later
                else:
                    continue
                break
            out.append({"ticker": r["ticker"], "week": d, "reason": r["reason"],
                        "label": r["label"], "status": status, "at": at})
    return out


def pass_marks(weeks: Dict[str, dict], followed: List[dict]) -> dict:
    """The §6.130 pass marks over replayed ``weeks`` (scan date -> ``score_week``) and
    ``followed`` (``follow_hidden``): every week shows fewer names than it has, and at most
    ``LOST_MAX_SHARE`` of the followed names are lost. ``result`` is "pass" only when both
    hold; with nothing followed the second mark cannot hold."""
    load_ok = all(w["shown"] < w["names"] for w in weeks.values())
    counts = {k: sum(1 for f in followed if f["status"] == k)
              for k in ("shown", "lost", "left", "still_hidden")}
    lost_share = round(counts["lost"] / len(followed), 3) if followed else None
    lost_ok = lost_share is not None and lost_share <= LOST_MAX_SHARE
    n_s = sum(w["labelled_shown"] for w in weeks.values())
    n_o = sum(w["labelled_out"] for w in weeks.values())
    y_s = sum(w["yes_shown"] for w in weeks.values())
    y_o = sum(w["yes_out"] for w in weeks.values())
    return {"load": {d: [w["shown"], w["names"]] for d, w in weeks.items()},
            "load_ok": load_ok, "followed": len(followed), "status": counts,
            "lost_share": lost_share, "lost_ok": lost_ok,
            "yes_rate_shown": round(100 * y_s / n_s, 1) if n_s else None,
            "yes_rate_out": round(100 * y_o / n_o, 1) if n_o else None,
            "result": "pass" if load_ok and lost_ok else "fail"}


def carry_decisions(sl: pd.DataFrame, yes: tuple, hunt_date: str) -> pd.DataFrame:
    """The carry-over replay's decisions from one week: a ``no`` for every shown name
    whose label is not a Yes, with that week's pivot and leg count."""
    s = sl[(sl["shown"] == 1) & (sl["label"].fillna("") != "") & ~sl["label"].isin(yes)]
    return pd.DataFrame([{"ticker": r["ticker"], "hunt_date": hunt_date, "decision": "no",
                          "pivot": r["pivot"], "n_legs": r["n_legs"],
                          "decided_at": hunt_date} for r in s.to_dict("records")],
                        columns=DECISION_COLUMNS)


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f
