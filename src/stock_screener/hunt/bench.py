"""The hand-label benchmark: the user's own verdicts on past charts, with each chart's price
frame frozen beside them, so the current detector's tiers can be scored against them at
any time.

    tests/fixtures/hand_bench/
        manifest.csv                         ticker, scan_date, rs, source
        labels.csv                           ticker, scan_date, verdict, the form's answers
        frames/<scan_date>/<TICKER>.parquet  the ticker's daily frame, cut at scan_date

A ticker appears once, so labels are keyed by ticker as everywhere else. The user writes
answers into labels.csv, by hand or through the cockpit's Hand Bench page; blanks are
left out of the scores.

The page never edits labels.csv: it writes an overlay file (``OVERLAY_COLUMNS``) under
``data/cockpit/bench/``, and ``merge_answers`` folds overlays into labels.csv on the
machine that commits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import pandas as pd

from src.stock_screener.cockpit import vcp as vcp_mod

from . import pipeline as pl

# The label form: each question's answers, mildest first.
FORM: Dict[str, Tuple[str, ...]] = {
    "pattern": ("vcp", "cup_with_handle", "flat_base", "double_bottom", "high_tight_flag",
                "no_base"),
    "swings_match": ("yes", "no"),
    "right_side": ("orderly_tightening", "wider_leg", "v_shape"),
    "final_area": ("tight", "loose", "not_formed"),
    "volume": ("drying_up", "mixed", "heavy_selling"),
    "pivot": ("clear", "several", "none"),
    "character": ("quick_recoveries", "grinding", "wild_swings"),
    "base_count": ("first_or_second", "third", "fourth_or_later", "cant_tell"),
}
LABEL_COLUMNS = ["ticker", "verdict", *FORM]
# A setup is a base worth buying at its pivot, caveats or not.
SETUP_VERDICTS = ("PASS", "PASS-")

BENCH_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "hand_bench"
MANIFEST_COLUMNS = ["ticker", "scan_date", "rs", "source"]
BENCH_LABEL_COLUMNS = ["ticker", "scan_date", *LABEL_COLUMNS[1:]]
OVERLAY_COLUMNS = [*BENCH_LABEL_COLUMNS, "labelled_at"]
ANSWER_COLUMNS = BENCH_LABEL_COLUMNS[2:]
# Under data/cockpit/bench/: the page's own overlay, then the Pi's as pull_scan.sh copies it.
OVERLAY_FILES = ("answers.csv", "answers.pi.csv")
# Names Windows refuses as file names, the same rule as tests/vcp_labels.fixture_filename.
_WIN_RESERVED = ({"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)}
                 | {f"LPT{i}" for i in range(1, 10)})


def label_sample(tickers: List[str], n: int, seed: str) -> List[str]:
    """``n`` of ``tickers`` picked at random from ``seed``, in their original order; all
    of them when ``n`` is 0 or at least their count. The same seed picks the same names
    on every run, so a sample can be drawn before anyone looks at the charts."""
    if n <= 0 or n >= len(tickers):
        return list(tickers)
    keep = set(random.Random(seed).sample(sorted(tickers), n))
    return [t for t in tickers if t in keep]


def read_labels(path: Path) -> Dict[str, dict]:
    """``ticker -> {column: value}`` from a labels file, blanks dropped; only
    ``LABEL_COLUMNS`` are kept. Raises HuntError when the file is missing or has no
    ticker column, or a cell holds an answer that isn't one of its question's options."""
    if not path.exists():
        raise pl.HuntError(f"{path} not found.")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "ticker" not in (reader.fieldnames or []):
            raise pl.HuntError(f"{path} needs a ticker column.")
        out = {}
        for r in reader:
            row = {k: (r.get(k) or "").strip() for k in LABEL_COLUMNS if (r.get(k) or "").strip()}
            for k, v in row.items():
                if k in FORM and v not in FORM[k]:
                    raise pl.HuntError(f"{path}: {r['ticker']} {k}={v!r} is not one of "
                                       f"{list(FORM[k])}")
                if k == "verdict" and v not in pl.VERDICTS:
                    raise pl.HuntError(f"{path}: {r['ticker']} verdict {v!r}")
            out[row.get("ticker", "")] = row
    out.pop("", None)
    return out


def frame_path(bench: Path, scan_date: str, ticker: str) -> Path:
    stem = f"{ticker}_" if ticker.upper() in _WIN_RESERVED else ticker
    return bench / "frames" / scan_date / f"{stem}.parquet"


def session(bundle: pl.ScanBundle) -> str:
    """The scan's session date, ``YYYY-MM-DD``: the last bar of its frames."""
    last = max(p["df"].index[-1] for p in bundle.result.payloads.values())
    return pd.Timestamp(last).strftime("%Y-%m-%d")


def read_manifest(bench: Path) -> pd.DataFrame:
    path = bench / "manifest.csv"
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path, dtype={"ticker": str, "scan_date": str})


def add(bench: Path, bundle: pl.ScanBundle, labels: Path, source: str,
        skip_known: bool = False) -> List[str]:
    """Add every ticker in the labels file ``labels`` to the benchmark, with its frame from
    ``bundle`` and its answers as they are. Columns outside ``BENCH_LABEL_COLUMNS``, such
    as an old ``tier``, are dropped. With ``skip_known``, tickers already in the benchmark
    are left out instead. Returns the tickers added.

    Raises HuntError, before writing anything, when a ticker is listed twice, is already
    in the benchmark (without ``skip_known``), or has no payload in the scan."""
    with open(labels, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("ticker") or "").strip()]
    read_labels(labels)                          # refuses an answer off the form's lists
    if skip_known:
        have = set(read_manifest(bench)["ticker"])
        rows = [r for r in rows if r["ticker"].strip() not in have]
    tickers = [r["ticker"].strip() for r in rows]
    _check_new(bench, tickers)
    missing = [t for t in tickers if t not in bundle.result.payloads]
    if missing:
        raise pl.HuntError(f"the scan has no payload for {', '.join(missing)}.")
    date = session(bundle)
    rs = bundle.result.candidates.set_index("ticker")["rs"]
    _write(bench, date, {t: bundle.result.payloads[t]["df"] for t in tickers},
           {t: int(rs[t]) for t in tickers}, source,
           [{**{k: (r.get(k) or "").strip() for k in BENCH_LABEL_COLUMNS},
             "ticker": t, "scan_date": date} for t, r in zip(tickers, rows)])
    return tickers


def draw(bench: Path, bundles: List[pl.ScanBundle], per_scan: int, seed: str,
         source: str) -> Tuple[pd.DataFrame, Dict[str, dict], Dict[str, int]]:
    """Draw ``per_scan`` new names from each scan's tier A with RS >= ``pl.MIN_RS``, as the
    CURRENT detector tiers it, and add them to the benchmark with blank answers.

    Scans are taken oldest first. A name already in the benchmark or drawn from an earlier
    scan is left out, so each ticker appears once. Each scan draws with its own seed,
    ``"<seed>:<session>"``. Returns the drawn candidate rows (with ``scan_date``), their
    payloads for the sheets, and each scan's pool size (``session -> count``).

    Raises HuntError, before writing anything, when a scan's remaining pool holds fewer
    than ``per_scan`` names; the message gives every pool's size."""
    taken = set(read_manifest(bench)["ticker"])
    picks, pools = [], {}
    for b in sorted(bundles, key=session):
        date = session(b)
        rows, payloads = rebuild_scan(b)
        cand = pd.DataFrame(rows)
        pool = cand[(cand["tier"] == "A") & (cand["rs"] >= pl.MIN_RS)
                    & ~cand["ticker"].isin(taken)]
        pools[date] = len(pool)
        chosen = label_sample(list(pool["ticker"]), per_scan, f"{seed}:{date}")
        taken |= set(chosen)
        picks.append((date, pool[pool["ticker"].isin(chosen)].assign(scan_date=date),
                      payloads))
    short = {d: n for d, n in pools.items() if n < per_scan}
    if short:
        raise pl.HuntError(f"too few new tier-A names for {per_scan} a scan: pools {pools}.")
    for date, rows, payloads in picks:
        _write(bench, date, {t: payloads[t]["df"] for t in rows["ticker"]},
               dict(zip(rows["ticker"], rows["rs"].astype(int))), source,
               [{"ticker": t, "scan_date": date} for t in rows["ticker"]])
    drawn = pd.concat([r for _, r, _ in picks], ignore_index=True)
    payloads = {t: p for _, r, ps in picks for t, p in ps.items() if t in set(r["ticker"])}
    return drawn, payloads, pools


def rebuild_scan(bundle: pl.ScanBundle) -> Tuple[List[dict], Dict[str, dict]]:
    """Every payload in a saved scan re-read by the current detector
    (``pl.payload_from_frame``), keeping that day's fundamentals, in scan order."""
    rows, payloads = [], {}
    for _, c in bundle.result.candidates.iterrows():
        t = c["ticker"]
        old = bundle.result.payloads[t]
        row, payloads[t] = pl.payload_from_frame(t, old["df"], int(c["rs"]), old)
        rows.append(row)
    return _scan_order(rows), payloads


def rebuild(bench: Path) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Every benchmark name read by the current detector from its frozen frame: the
    candidate rows (with ``scan_date``) in scan order, and the payloads."""
    rows, payloads = [], {}
    for m in read_manifest(bench).to_dict("records"):
        df = pd.read_parquet(frame_path(bench, m["scan_date"], m["ticker"]))
        row, payloads[m["ticker"]] = pl.payload_from_frame(m["ticker"], df, int(m["rs"]))
        rows.append({**row, "scan_date": m["scan_date"]})
    return pd.DataFrame(_scan_order(rows)), payloads


def bundle_of(cand: pd.DataFrame, payloads: Dict[str, dict]) -> pl.ScanBundle:
    """A ScanBundle around rebuilt rows, for ``pl.diagnostics`` and the sheets."""
    return pl.ScanBundle(SimpleNamespace(candidates=cand, payloads=payloads),
                         completed_wall=0.0, key=("hand_bench",))


def setups_by_tier(labels: Dict[str, dict], cand: pd.DataFrame) -> Dict[str, List[str]]:
    """The user's setups (``SETUP_VERDICTS``) under the tier the current detector gives
    them. A setup outside tier A is one the hunt would never show."""
    tier = dict(zip(cand["ticker"], cand["tier"]))
    out: Dict[str, List[str]] = {}
    for t, row in labels.items():
        if row.get("verdict") in SETUP_VERDICTS:
            out.setdefault(tier.get(t, "?"), []).append(t)
    return out


def tier_score(labels: Dict[str, dict], cand: pd.DataFrame) -> dict:
    """How the current detector's tiers split the user's verdicts. ``labels`` is
    ``read_bench_labels``'s result and ``cand`` is ``rebuild``'s rows.

    Returns ``names`` and ``labelled`` (counts), ``tiers_now`` (``tier -> names``),
    ``verdicts_by_tier_now`` (``tier -> verdict -> names``, labelled names only),
    ``setups_by_tier_now`` (``setups_by_tier``) and ``pass_outside_tier_a`` (the PASS
    names the detector puts in another tier)."""
    tier = dict(zip(cand["ticker"], cand["tier"]))
    by_tier: Dict[str, Dict[str, int]] = {}
    for t, row in labels.items():
        if "verdict" in row:
            counts = by_tier.setdefault(tier.get(t, "?"), {})
            counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    return {"names": len(cand),
            "labelled": sum("verdict" in r for r in labels.values()),
            "tiers_now": {k: int(n) for k, n in cand["tier"].value_counts().items()},
            "verdicts_by_tier_now": by_tier,
            "setups_by_tier_now": setups_by_tier(labels, cand),
            "pass_outside_tier_a": sorted(t for t, r in labels.items()
                                          if r.get("verdict") == "PASS"
                                          and tier.get(t, "?") != "A")}


def detector_hash() -> str:
    """Short hash of the detector's constants (every upper-case name in ``cockpit.vcp``).
    Two scores with the same hash were tiered by the same numbers."""
    consts = {k: getattr(vcp_mod, k) for k in dir(vcp_mod) if k.isupper()}
    blob = json.dumps(consts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _scan_order(rows: List[dict]) -> List[dict]:
    return sorted(rows, key=lambda r: (r["tier"], -r["vcp_quality"], -r["fund_score"],
                                       -r["rs"]))


def _check_new(bench: Path, tickers: List[str]) -> None:
    have = set(read_manifest(bench)["ticker"])
    dup = sorted(set(t for t in tickers if t in have)
                 | {t for t in tickers if tickers.count(t) > 1})
    if dup:
        raise pl.HuntError(f"already in the benchmark or listed twice: {', '.join(dup)}.")


def _write(bench: Path, date: str, frames: Dict[str, pd.DataFrame], rs: Dict[str, int],
           source: str, label_rows: List[dict]) -> None:
    for t, df in frames.items():
        path = frame_path(bench, date, t)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    _append(bench / "manifest.csv", MANIFEST_COLUMNS,
            [{"ticker": t, "scan_date": date, "rs": rs[t], "source": source} for t in frames])
    _append(bench / "labels.csv", BENCH_LABEL_COLUMNS, label_rows)


def _append(path: Path, columns: List[str], rows: List[dict]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def read_bench_labels(bench: Path) -> Dict[str, dict]:
    """The benchmark's answers, as ``read_labels`` reads any labels file."""
    return read_labels(bench / "labels.csv")


def read_label_rows(path: Path) -> List[dict]:
    """Every row of a labels or overlay file, in file order, with each of
    ``OVERLAY_COLUMNS`` present (blank when the file lacks it) and stripped. A row with
    no ticker is dropped. A missing file reads as no rows.

    ``read_labels`` validates the answers first, so a bad one raises HuntError here
    too; it is not used for the rows because it keeps only the form's columns."""
    if not path.exists():
        return []
    read_labels(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{k: (r.get(k) or "").strip() for k in OVERLAY_COLUMNS}
                for r in csv.DictReader(f)]
    return [r for r in rows if r["ticker"]]


def merge_answers(bench: Path, answers: List[Path]) -> dict:
    """Fold the overlay files ``answers`` into the benchmark's labels.csv, in place: row
    order and columns stay, only the answer columns of the merged tickers change. A
    ticker answered in more than one file takes the newest ``labelled_at`` (a missing
    one counts as oldest; a tie goes to the later file). Each merged file is then
    emptied to its header. A file that does not exist is skipped.

    Returns ``{"merged": tickers whose row changed, "unchanged": tickers whose answers
    matched already, "conflicts": [{ticker, kept, dropped}], "files": {path: rows read}}``.

    Raises HuntError, before writing anything, when an overlay names a ticker outside
    the manifest or gives it a scan_date other than the manifest's."""
    manifest = {m["ticker"]: m["scan_date"]
                for m in read_manifest(bench).to_dict("records")}
    files = [p for p in answers if p.exists()]
    counts = {str(p): 0 for p in files}
    best: Dict[str, Tuple[str, dict, str]] = {}
    conflicts = []
    for p in files:
        for r in read_label_rows(p):
            counts[str(p)] += 1
            t = r["ticker"]
            if t not in manifest:
                raise pl.HuntError(f"{p}: {t} is not in the benchmark.")
            if r["scan_date"] != manifest[t]:
                raise pl.HuntError(f"{p}: {t} has scan_date {r['scan_date']!r}, "
                                   f"the benchmark's is {manifest[t]!r}.")
            if t in best:
                old_at, old_row, old_src = best[t]
                if any(old_row[k] != r[k] for k in ANSWER_COLUMNS):
                    keep_new = r["labelled_at"] >= old_at
                    conflicts.append({"ticker": t,
                                      "kept": str(p) if keep_new else old_src,
                                      "dropped": old_src if keep_new else str(p)})
                    if not keep_new:
                        continue
                elif r["labelled_at"] < old_at:
                    continue
            best[t] = (r["labelled_at"], r, str(p))
    rows = read_label_rows(bench / "labels.csv")
    merged, unchanged = [], []
    for row in rows:
        hit = best.get(row["ticker"])
        if hit is None:
            continue
        new = {k: hit[1][k] for k in ANSWER_COLUMNS}
        if all(row[k] == v for k, v in new.items()):
            unchanged.append(row["ticker"])
        else:
            row.update(new)
            merged.append(row["ticker"])
    path = bench / "labels.csv"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        write_rows(tmp, BENCH_LABEL_COLUMNS, rows)
        read_labels(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    for p in files:
        write_rows(p, OVERLAY_COLUMNS, [])
    return {"merged": merged, "unchanged": unchanged, "conflicts": conflicts,
            "files": counts}


def write_rows(path: Path, columns: List[str], rows: List[dict]) -> None:
    """Write ``rows`` under ``columns`` as a whole file. LF line endings, so a merge into
    the git fixture diffs by cell."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
