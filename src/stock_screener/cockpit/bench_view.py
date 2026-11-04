"""What the Hand Bench page reads and does, without Streamlit, so it is unit-testable.

The hand benchmark (``hunt/bench.py``) is a git fixture: ``manifest.csv``, ``labels.csv``
and each name's frozen frame. The page draws a frame with today's detector and takes the
user's verdict and form answers. It never edits labels.csv: answers go to an overlay
file under ``data/cockpit/bench/`` that ``hunt bench-merge`` folds in on the laptop, so
the same page works on the Pi, where the fixture lives inside the image and nothing is
committed.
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
from src.stock_screener.cockpit.vcp import EXPAND_RATIO
from src.stock_screener.hunt import bench as bn
from src.stock_screener.hunt import pipeline as pl
from src.stock_screener.hunt import reviewer as rv

CHART_BARS = 185          # the daily bars the hunt's review sheets show
BLANK = "—"               # the form's "no answer" choice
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


def save_answer(bench: Path, path: Path, ticker: str, verdict: str, form: Dict[str, str],
                now: Optional[str] = None) -> None:
    """Write one name's verdict and form answers to the overlay ``path``.

    The overlay is re-read from disk first, so two browsers saving different names keep
    each other's rows. The row carries ``labelled_at`` (``now`` or the UTC time). A row
    whose answers equal the baseline's is dropped: it has nothing to merge. The file is
    written whole, to a temp file renamed over the old one.

    Raises ValueError for a ticker outside the benchmark, a verdict outside
    ``pipeline.VERDICTS`` or an answer outside the form's choices; OSError on a failed
    write."""
    if verdict not in pl.VERDICTS:
        raise ValueError(f"verdict {verdict!r} is not one of {list(pl.VERDICTS)}")
    for q, a in form.items():
        if q not in rv.FORM or (a and a not in rv.FORM[q]):
            raise ValueError(f"{q}={a!r} is not one of {list(rv.FORM.get(q, ()))}")
    base = baseline(bench)
    if ticker not in base:
        raise ValueError(f"{ticker} is not in the benchmark")
    row = {"ticker": ticker, "scan_date": base[ticker]["scan_date"], "verdict": verdict,
           **{q: form.get(q, "") for q in QUESTIONS},
           "labelled_at": now or _dt.datetime.now(_dt.timezone.utc).isoformat(
               timespec="seconds")}
    rows = [r for r in bn.read_label_rows(path) if r["ticker"] != ticker] + [row]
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


def form_from_widgets(values: Dict[str, Optional[str]]) -> Dict[str, str]:
    """Widget values to form answers: ``BLANK`` and None read as no answer."""
    return {q: ("" if v in (None, BLANK) else str(v)) for q, v in values.items()}


# ---- the form in plain words ------------------------------------------------- #
FORM_NOTE = (
    "Every answer here is a judgement call. The only exact rule is the one with a number: "
    f"a pullback counts as wider above {EXPAND_RATIO:.2f} times the one before. For the "
    "rest, answer what you see and judge each chart the way you judged the last one. The "
    "benchmark measures whether the program agrees with you, not whether you are right.")

VERDICT_HELP = (
    "Your overall call on the base, and nothing else.\n\n"
    "- **PASS**: a sound base you would buy when the price breaks out above it.\n"
    "- **PASS-**: a base you would still buy, but with a weakness worth noting.\n"
    "- **FAIL**: not a base you would buy.\n\n"
    "Judge the base only. Ignore where the price is today, how far it sits from the buy "
    "point, and when earnings are due.")

# Each question as a plain sentence, then what it is asking.
QUESTION_TEXT: Dict[str, Tuple[str, str]] = {
    "pattern": ("What shape is the base?",
                "The base is the pause after a run-up: the stretch of pullbacks and "
                "recoveries before the next move. Name the shape it most resembles."),
    "swings_match": ("Are the black lines on the real swings?",
                     "Each black line on the chart is one pullback as the program read it, "
                     "drawn from its high to its low with the drop in percent. Say whether "
                     "those lines sit on the turning points you would pick yourself."),
    "right_side": ("How do the pullbacks change from left to right?",
                   "Compare each pullback's depth with the one before it, oldest to "
                   "newest."),
    "final_area": ("How does the last tight area look?",
                   "The last few weeks before the buy point, where the price should sit "
                   "still."),
    "volume": ("What does the volume do through the base?",
               "Volume is the bars under the price. The blue line on them is the 50-day "
               "average."),
    "pivot": ("Is there one clear level to buy through?",
              "The buy point is the top of the last tight area. Ask whether one price "
              "stands out as the level to break."),
    "character": ("How does the price behave day to day?",
                  "Look at ordinary days inside the base: how dips get bought and where "
                  "the day closes."),
    "base_count": ("Which base of the run is this?",
                   "On the weekly view, count the bases since the stock's run began. Early "
                   "bases work best; by the fourth, most buyers have already noticed the "
                   "stock."),
}

# Each choice: a short label for the button and one line on what it means.
CHOICE_TEXT: Dict[str, Dict[str, Tuple[str, str]]] = {
    "pattern": {
        "vcp": ("VCP", "Two to six pullbacks, each smaller than the last, ending in a "
                "tight area under the buy point."),
        "cup_with_handle": ("Cup with handle", "One rounded dip and recovery, then a "
                            "short shallow pullback near the old high."),
        "flat_base": ("Flat base", "Sideways in a narrow band for several weeks, with no "
                      "deep dip."),
        "double_bottom": ("Double bottom", "Two dips to about the same low with a bounce "
                          "between them, like a W."),
        "high_tight_flag": ("High tight flag", "A very fast run-up, roughly a double in a "
                            "couple of months, then a few weeks of a shallow narrow pause."),
        "no_base": ("No base", "None of the above: a stair-step climb, a straight V, "
                    "sideways chop, or no pullbacks toward a buy point."),
    },
    "swings_match": {
        "yes": ("Yes", "The lines sit on the highs and lows you see."),
        "no": ("No", "A line misses a swing, lands on a minor wiggle, or a real high or low "
               "has no line."),
    },
    "right_side": {
        "orderly_tightening": ("Each one smaller", "Each pullback is smaller than, or about "
                               "as deep as, the one before. Shrinking slowly still counts."),
        "wider_leg": ("A later one is wider", "A later pullback is clearly deeper than the "
                      f"one before it: more than {EXPAND_RATIO:.2f} times its depth."),
        "v_shape": ("A V", "The price ran straight back up the right side without pausing."),
    },
    "final_area": {
        "tight": ("Tight", "Narrow days with closes stacked close together."),
        "loose": ("Loose", "Wide days, or closes scattered up and down."),
        "not_formed": ("Not formed", "There is no tight area yet."),
    },
    "volume": {
        "drying_up": ("Drying up", "Volume fades as the pullbacks shrink and is lowest in "
                      "the final tight area."),
        "mixed": ("Mixed", "No clear fade: busy and quiet days take turns."),
        "heavy_selling": ("Heavy selling", "Clusters of heavy-volume down days: big holders "
                          "are getting out."),
    },
    "pivot": {
        "clear": ("One clear level", "One high stands out as the level to buy through."),
        "several": ("Several", "Competing highs; it is not obvious which one is the buy "
                    "point."),
        "none": ("None", "No level stands out."),
    },
    "character": {
        "quick_recoveries": ("Quick recoveries", "Dips get bought fast and the day closes in "
                             "its upper half."),
        "grinding": ("Grinding", "Recoveries are slow and heavy."),
        "wild_swings": ("Wild swings", "Ordinary days swing wider than a sensible stop-loss "
                        "would allow."),
    },
    "base_count": {
        "first_or_second": ("First or second", "An early base of the run."),
        "third": ("Third", "The run has paused twice before."),
        "fourth_or_later": ("Fourth or later", "A late base: the run is well known by now."),
        "cant_tell": ("Can't tell", "The weekly view does not make the count clear."),
    },
}

# The verdict table's codes in plain words, for the hint under the form.
CODE_TEXT = {
    "OK": "nothing against it",
    "DQ:no-base": "no base",
    "DQ:expanding": "a later pullback is wider",
    "DQ:v-shape": "a V up the right side",
    "DQ:distribution": "heavy selling",
    "DQ:bronco": "wild swings",
    "DQ:below-200": "closed below the 200-day line during the base",
    "CAV:loose": "loose final area",
    "CAV:pivot": "no single clear buy point",
    "CAV:no-dryup": "volume not drying up",
    "CAV:late": "a late base",
    "CAV:thin": "too thinly traded for a full position",
}

_EFFECT = {"FAIL": "On its own this makes the verdict FAIL.",
           "PASS-": "This counts as a weakness: the best the verdict can be is PASS-."}


def choice_label(question: str, answer: str) -> str:
    """The short plain label for one choice; ``BLANK`` and unknown answers unchanged."""
    return CHOICE_TEXT.get(question, {}).get(answer, (answer,))[0]


def question_help(question: str) -> str:
    """The tooltip for one question: what it asks, then one line per choice with what the
    choice means and, where it matters, what it does to the verdict."""
    title, what = QUESTION_TEXT[question]
    lines = [f"**{title}** {what}", ""]
    for a in rv.FORM[question]:
        label, meaning = CHOICE_TEXT[question][a]
        effect = _EFFECT.get(rv.answer_effect(question, a), "")
        lines.append(f"- **{label}**: {meaning}" + (f" {effect}" if effect else ""))
    if not any(rv.answer_effect(question, a) for a in rv.FORM[question]):
        lines += ["", "This question never changes the verdict."]
    return "\n".join(lines)


def codes_text(codes: List[str]) -> str:
    """The hint's codes in plain words, joined with commas."""
    return ", ".join(CODE_TEXT.get(c, c) for c in codes)


# ---- one name's chart and measurements --------------------------------------- #
def load_name(bench: Path, m: dict) -> dict:
    """``{"df", "row", "payload", "facts", "drow"}`` for a manifest row: the frozen frame
    read by today's detector (``pipeline.payload_from_frame``), its diagnostics row and
    the review's measured facts. When the detector cannot read the frame (HuntError),
    the frame is returned alone and the rest is None."""
    df = pd.read_parquet(bn.frame_path(bench, m["scan_date"], m["ticker"]))
    try:
        row, payload = pl.payload_from_frame(m["ticker"], df, int(m["rs"]))
    except pl.HuntError:
        return {"df": df, "row": None, "payload": None, "facts": None, "drow": None}
    cand = pd.DataFrame([row])
    diag = pl.diagnostics(bn.bundle_of(cand, {m["ticker"]: payload}), cand)
    drow = diag.iloc[0].to_dict()
    return {"df": df, "row": row, "payload": payload,
            "facts": rv.fact_sheet(payload, drow), "drow": drow}


def hint(form: Dict[str, str], facts: Optional[dict],
         drow: Optional[dict]) -> Optional[Tuple[str, List[str]]]:
    """What the verdict table gives for the user's own answers, ``(verdict, codes)``,
    once every question is answered; None before that or without measurements. The
    measured checks (a close below the 200-day, a stop inside one day) count too."""
    if facts is None or drow is None or any(not form.get(q) for q in QUESTIONS):
        return None
    verdict, codes, _ = rv.verdict_from_form(form, facts, drow)
    return verdict, codes


def lookback_days(df: pd.DataFrame, bars: int = CHART_BARS) -> Optional[int]:
    """Calendar days that show the last ``bars`` of ``df``; None when it is shorter."""
    if len(df) <= bars:
        return None
    return int((df.index[-1] - df.index[-bars]).days)


def chart_levels(payload: dict) -> dict:
    """The pivot and stop to draw. No target: the page judges the base, not the trade."""
    lv = payload.get("levels") or {}
    return {k: lv.get(k) for k in ("pivot", "stop")}
