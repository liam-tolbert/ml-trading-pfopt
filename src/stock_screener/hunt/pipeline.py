"""Deterministic core of the weekend hunt.

Turns the cockpit's last completed scan into the state the /weekend-hunt skill works
from: candidate diagnostics, verdict bookkeeping and the mechanical gates. The scan is
read-only here. Keeping it fresh is scan_worker's job; cockpit-eod rebuilds it every
weekday evening.

The entry rules are named constants. Their sources:

- The buy zone is the pivot to +5% (scan.py ``buy_zone``; SEPA doc "Entry within 5%
  of pivot"). The +10% in vcp.BUY_ZONE_PCT is only the Tier-A screening tolerance and
  MUST NOT be used as an entry bound.
- The RS floor is ``doctrine.RS_FLOOR``, the book's eighth trend-template criterion. The
  scan gate applies it; the hunt's filter guards against a scan from before the gate did.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.stock_screener.cockpit.cache import (ACCOUNT_JSON, CACHE_DIR,
                                              LAST_SCAN_PKL as _LAST_SCAN_PKL,
                                              SCAN_PERSIST_VERSION as _PERSIST_VERSION,
                                              WATCHLIST_JSON)
from src.stock_screener.cockpit.doctrine import (ADV_DAYS, MAX_ORDER_ADV_PCT,
                                                 EARNINGS_SOON_DAYS as EARNINGS_BLOCK_DAYS,
                                                 NO_CHASE_PCT, RS_FLOOR, VOL_AVG_DAYS,
                                                 VOL_CONFIRM_RATIO)
from src.stock_screener.cockpit.advisories import stop_room, typical_day_range
from src.stock_screener.cockpit.scan import code33_parts, inventory_flag
from src.stock_screener.cockpit.indicators import (dollar_adv, prior_volume_average,
                                                   volume_ratio)

# ---- rules (sources in the module docstring) ------------------------------ #
MIN_RS = RS_FLOOR              # the book's eighth criterion; one number everywhere
BUY_ZONE_MAX_PCT = NO_CHASE_PCT * 100.0   # pivot .. +5% = the entry range (scan.py buy_zone)
APPROACH_MIN_PCT = -3.0        # within 3% below pivot = "approaching"
MAX_SCAN_AGE_DAYS = 3.0        # the hunt MUST run off a weekend-fresh scan
MAX_ACCOUNT_AGE_DAYS = MAX_SCAN_AGE_DAYS
# The user's own sizing choice for the hunt's liquidity caveat. It is not the cockpit's
# MAX_ORDER_PCT (10%) and MUST NOT replace it.
FULL_POSITION_PCT = 0.05
# VOL_CONFIRM_RATIO, VOL_AVG_DAYS and EARNINGS_BLOCK_DAYS come from cockpit.doctrine: the
# hunt MUST enforce the same entry rules as the daily trigger job.
HUNT_DIR = CACHE_DIR / "hunt"

VERDICTS = ("PASS", "PASS-", "FAIL")

# The codes a verdict note starts with, keyed by the verdict they belong to. A FAIL names
# one book disqualifier (SEPA_METHODOLOGY §4); a PASS- names one or more caveats.
NOTE_CODES = {
    "FAIL": ("DQ:expanding", "DQ:distribution", "DQ:bronco", "DQ:v-shape",
             "DQ:below-200", "DQ:no-base"),
    "PASS-": ("CAV:loose", "CAV:no-dryup", "CAV:thin", "CAV:gaps", "CAV:pivot",
              "CAV:late"),
    "PASS": ("OK",),
}


class HuntError(RuntimeError):
    """Pipeline preconditions failed; message says what to do about it."""


@dataclass
class ScanBundle:
    result: object            # ScanResult (candidates / payloads / regime / ...)
    completed_wall: float
    key: tuple


# --------------------------------------------------------------------------- #
def load_scan(path: Optional[Path] = None,
              max_age_days: Optional[float] = MAX_SCAN_AGE_DAYS) -> ScanBundle:
    """Load the persisted last scan from ``path`` (default: the cockpit's last-scan pickle).

    Raises HuntError when the file is missing, has the wrong shape or version, or is
    older than ``max_age_days``. None skips the age check: a saved past scan is read
    as of its own session."""
    path = Path(path) if path else _LAST_SCAN_PKL
    if not path.exists():
        raise HuntError(f"{path} not found — run a scan from the cockpit first "
                        "(cockpit-eod writes it on weekday evenings — check "
                        "`systemctl status cockpit-eod`).")
    with open(path, "rb") as f:
        d = pickle.load(f)
    if not isinstance(d, dict) or d.get("version") != _PERSIST_VERSION or d.get("result") is None:
        raise HuntError(f"{path} has an unexpected shape/version — re-run the scan.")
    bundle = ScanBundle(d["result"], float(d.get("completed_wall") or 0.0),
                        tuple(d.get("key") or ()))
    age_days = (_dt.datetime.now().timestamp() - bundle.completed_wall) / 86400.0
    if max_age_days is not None and age_days > max_age_days:
        raise HuntError(f"scan is {age_days:.1f} days old (> {max_age_days:.0f}) — "
                        "refresh it from the cockpit before hunting.")
    return bundle


def status(bundle: ScanBundle) -> dict:
    cand = bundle.result.candidates
    n_tier_a = int((cand["tier"] == "A").sum()) if len(cand) else 0
    n_eligible = int(((cand["tier"] == "A") & (cand["rs"] >= MIN_RS)).sum()) if len(cand) else 0
    return {
        "scan_time": _dt.datetime.fromtimestamp(bundle.completed_wall).isoformat(sep=" "),
        "key": list(bundle.key),
        "regime": bundle.result.regime,
        "n_scanned": bundle.result.n_scanned,
        "n_passed_template": bundle.result.n_passed,
        "n_tier_a": n_tier_a,
        "n_eligible": n_eligible,      # tier A AND rs >= MIN_RS — the review set
        "min_rs": MIN_RS,
    }


def candidates(bundle: ScanBundle, min_rs: int = MIN_RS) -> pd.DataFrame:
    """Tier-A rows with ``rs >= min_rs``, in scan order (tier, quality, fund, rs)."""
    cand = bundle.result.candidates
    out = cand[(cand["tier"] == "A") & (cand["rs"] >= min_rs)].reset_index(drop=True)
    return out


def payload_from_frame(t: str, df: pd.DataFrame, rs: int,
                       old: Optional[dict] = None) -> tuple:
    """``(row, payload)`` for ``t`` as the current detector reads ``df``, a frame cut at
    the session being judged. The steps are the scan's own (``scan.screen_universe``),
    so ``tier``, ``vcp`` and ``levels`` come out as a scan on that day would give them.

    ``old`` is that day's scan payload, when there is one: its fundamentals, earnings,
    reaction and Bollinger reads are kept. Without it they are None and F is 0. ``depth``
    and ``depth_vs_spy`` are always None, because they need SPY's frame. Neither the tier
    nor the rules verdict reads them. Raises HuntError when ``df`` has under 200 bars."""
    from src.stock_screener.cockpit import scan as sc
    from src.stock_screener.cockpit.advisories import book_tightening, volume_dryup
    chain = sc.template_chain(df)
    if chain is None:
        raise HuntError(f"{t}: {len(df)} bars, the trend template needs 200.")
    tmpl, phase_info = chain
    old = old or {}
    cp = float(df["Close"].iloc[-1])
    v = sc.detect_vcp(df, cp, phase_info)
    cons = v.get("contractions") or []
    breakout = sc.detect_breakout_prior_high(df, cp, phase_info, v)
    stop = sc.calculate_stop_loss(df, cp, phase_info, phase_info.get("phase", 2))
    levels = {**(old.get("levels") or {}), **sc._entry_levels(cp, breakout, stop, phase_info),
              "rmv": sc._rmv_display(df, v)}
    dryup = volume_dryup(df, cons)
    payload = {**old, "df": df, "phase_info": phase_info, "vcp": v, "breakout": breakout,
               "levels": levels, "template": tmpl, "rs": rs, "dryup": dryup,
               "book_tightening": book_tightening(cons, v.get("base_length_weeks")),
               "depth": None}
    for k in ("fundamentals", "step2", "earnings_in", "reaction"):
        payload.setdefault(k, None)
    row = {"ticker": t, "tier": v.get("tier", "B"), "rs": rs,
           "vcp": bool(v.get("is_vcp")),
           "num_contractions": int(v.get("contraction_count", 0) or 0),
           "vcp_quality": round(float(v.get("vcp_quality", 0) or 0), 0),
           "fund_score": int((payload["step2"] or {}).get("score", 0)),
           "depth_vs_spy": None, "dryup_ratio": (dryup or {}).get("avg_ratio"),
           "breakout_today": levels["breakout_today"],
           "vol_confirmed": levels["volume_confirmed"],
           "pivot": round(levels["pivot"], 2), "stop": round(levels["stop"], 2),
           "target": round(levels["target"], 2), "day_range": v.get("median_tr_pct"),
           "earnings_in": payload["earnings_in"]}
    return row, payload


# --------------------------------------------------------------------------- #
def _watchlist_tickers() -> List[str]:
    import json
    try:
        entries = json.loads(WATCHLIST_JSON.read_text())
        return [e["ticker"] for e in entries if isinstance(e, dict) and e.get("ticker")]
    except (OSError, ValueError):
        return []


def load_equity(path: Optional[Path] = None,
                now: Optional[_dt.datetime] = None) -> Optional[float]:
    """The paper account's equity from the file the Pi writes beside the scan (default
    ``ACCOUNT_JSON``).

    Returns None when the file is missing or unreadable, holds no positive equity, or its
    ``as_of`` is older than ``MAX_ACCOUNT_AGE_DAYS``."""
    path = ACCOUNT_JSON if path is None else Path(path)
    now = now or _dt.datetime.now()
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        equity = float(d["equity"])
        as_of = _dt.datetime.fromisoformat(str(d["as_of"]))
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if equity <= 0 or (now - as_of).total_seconds() > MAX_ACCOUNT_AGE_DAYS * 86400:
        return None
    return equity


def step3_summary(dryup: Optional[dict]) -> str:
    """The review sheet's and report's short Step-3 read, e.g. ``'DU 0.62x/2'``: the final
    tight area's volume over its 50-day average / near-silent days. Empty when unknown."""
    if not dryup:
        return ""
    return f"DU {dryup['avg_ratio']:.2f}x/{dryup['quiet_days']}"


def diagnostics(bundle: ScanBundle, cand: pd.DataFrame,
                equity: Optional[float] = None) -> pd.DataFrame:
    """One row per candidate in ``cand``, with every column the review, gates and report read.

    Derived from the scan payloads alone; nothing is fetched. ``equity`` sizes a full
    position; without it ``full_position_usd`` and ``size_capped`` are None.
    """
    full = round(FULL_POSITION_PCT * equity) if equity else None
    wl = set(_watchlist_tickers())
    rows = []
    for rank, (_, c) in enumerate(cand.iterrows(), start=1):
        t = c["ticker"]
        p = bundle.result.payloads[t]
        df, lev, v = p["df"], p["levels"], p["vcp"]
        close = df["Close"].to_numpy()
        vol = df["Volume"].to_numpy()
        piv = float(lev["pivot"])
        vs_pivot = (float(close[-1]) / piv - 1.0) * 100.0

        vs50 = prior_volume_average(pd.Series(vol), VOL_AVG_DAYS).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            vr = vol[-25:] / np.where(vs50[-25:] > 0, vs50[-25:], np.nan)
        ret1 = np.diff(np.log(close))[-25:]
        dist_days = int(np.nansum((ret1 < -0.002) & (vr > 1.25)))

        opens = df["Open"].to_numpy()
        gaps = np.abs(opens[1:] / close[:-1] - 1.0)
        gaps8 = int((gaps[-120:] > 0.08).sum())

        depths = [cn["drawdown_pct"] for cn in v["contractions"]]
        # From df, not the vcp payload: older pickles lack median_tr_pct.
        dr = typical_day_range(df)
        room = stop_room(dr, lev.get("stop"), piv)
        s2 = p.get("step2") or {}
        checks = s2.get("checks") or {}
        fu = p.get("fundamentals") or {}
        adv = dollar_adv(df, ADV_DAYS)
        react = p.get("reaction") or {}
        du = p.get("dryup") or {}
        rows.append({
            "rank": rank, "ticker": t, "wl": int(t in wl),
            "q": float(c["vcp_quality"]), "rs": int(c["rs"]),
            # Row reads a scan from before they existed lacks: None, never a KeyError.
            "rs_trend": c.get("rs_trend"), "sma200_m": c.get("sma200_rising_m"),
            "depth_vs_spy": c.get("depth_vs_spy"), "industry": c.get("industry"),
            "fund": int(c["fund_score"]),
            # F's scale: the payload's check count
            "f_max": len(checks) or 8,
            "close": round(float(close[-1]), 2), "pivot": round(piv, 2),
            "stop": round(float(lev["stop"]), 2),
            "vs_pivot_pct": round(vs_pivot, 2),
            "adv_musd": round(adv / 1e6, 2) if adv else None,
            # the biggest order the liquidity rule allows
            "max_order_usd": round(MAX_ORDER_ADV_PCT * adv) if adv else None,
            "full_position_usd": full,
            # 1 when the liquidity ceiling can't take a full position
            "size_capped": (int(MAX_ORDER_ADV_PCT * adv < full) if adv and full else None),
            "dist_days": dist_days, "gaps8": gaps8,
            "depths": "->".join(f"{d:.0f}" for d in depths),
            "n_legs": len(depths),
            # stop_room: typical days between the pivot and the stop
            "day_range": round(dr * 100.0, 2) if dr else None,
            "stop_room": round(room["room_days"], 1) if room else None,
            "earnings_in": p.get("earnings_in"),
            "breakout_today": int(bool(lev.get("breakout_today"))),
            # MUST NOT come from lev["volume_ratio"]: that is the vendored detector's
            # 20-day context read, a different rule from the daily trigger job's.
            "volume_ratio": round(volume_ratio(df, VOL_AVG_DAYS) or 0.0, 2),
            # Step-2 checks as 0/1 so the CSV round-trips
            "f_rev": int(bool(checks.get("revenue_growth"))),
            "f_eps": int(bool(checks.get("eps_growth"))),
            "f_accel": int(bool(checks.get("eps_accelerating"))),
            "f_margin": int(bool(checks.get("margin_expanding"))),
            "f_code33": int(bool(checks.get("code33"))),
            "f_fy": int(bool(checks.get("annual_eps_up"))),
            "f_est": int(bool(checks.get("estimates_raised"))),
            "f_react": int(bool(checks.get("report_held"))),
            "rev_yoy": fu.get("revenue_yoy"), "eps_yoy": fu.get("eps_yoy"),
            "code33": code33_parts(fu), "inv_flag": inventory_flag(fu),
            "earn_react": react.get("day_pct"), "earn_flag": react.get("flag"),
            "est_rev_90d": fu.get("est_rev_90d"), "inst_count": fu.get("inst_count"),
            "dryup_ratio": du.get("avg_ratio"), "quiet_days": du.get("quiet_days"),
            "step3": step3_summary(du),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def bucket(vs_pivot_pct: float) -> str:
    """Bucket a close's % from its pivot by the entry rules, not the Tier-A tolerance.

    Returns ``"past_entry"``, ``"buy_zone"``, ``"approaching"`` or ``"below"``."""
    if vs_pivot_pct > BUY_ZONE_MAX_PCT:
        return "past_entry"
    if vs_pivot_pct >= 0.0:
        return "buy_zone"
    if vs_pivot_pct >= APPROACH_MIN_PCT:
        return "approaching"
    return "below"


def _earnings_blocked(earnings_in) -> bool:
    try:
        return 0 <= int(float(earnings_in)) <= EARNINGS_BLOCK_DAYS
    except (TypeError, ValueError):
        return False


def gates(diag: pd.DataFrame, verdicts: Dict[str, dict], min_fund: int = 0) -> dict:
    """Mechanical gates over the names ``verdicts`` marks PASS.

    ``min_fund`` is chosen per run. It filters the gates only and MUST NOT be applied to
    the review. Returns row lists keyed ``buy_zone``, ``approaching``, ``below``,
    ``past_entry``, ``earnings_blocked`` and ``volume_confirmed``, plus ``min_fund``. An
    earnings-blocked name is in no other list. The four zone lists are sorted by quality,
    best first."""
    out = {"buy_zone": [], "approaching": [], "below": [], "past_entry": [],
           "earnings_blocked": [], "volume_confirmed": [], "min_fund": min_fund}
    for _, r in diag.iterrows():
        v = verdicts.get(r["ticker"])
        if not v or v["verdict"] != "PASS":
            continue
        if int(r["fund"]) < min_fund:
            continue
        row = {"ticker": r["ticker"], "vs_pivot_pct": float(r["vs_pivot_pct"]),
               "fund": int(r["fund"]), "q": float(r["q"]), "rs": int(r["rs"])}
        if _earnings_blocked(r["earnings_in"]):
            out["earnings_blocked"].append({**row, "earnings_in": int(float(r["earnings_in"]))})
            continue
        b = bucket(row["vs_pivot_pct"])
        out[b].append(row)
        # Only a buy-zone name MAY be listed as confirmed. Past +5% it is a chase, however
        # heavy the volume.
        if (b == "buy_zone" and bool(r["breakout_today"])
                and float(r["volume_ratio"]) >= VOL_CONFIRM_RATIO):
            out["volume_confirmed"].append({**row, "volume_ratio": float(r["volume_ratio"])})
    for k in ("buy_zone", "approaching", "below", "past_entry"):
        out[k].sort(key=lambda x: -x["q"])
    return out


def watchlist_audit(diag: pd.DataFrame, verdicts: Dict[str, dict]) -> List[dict]:
    """One status card per watchlist name. A name not in ``diag`` (not Tier A, or under
    the RS floor) gets state ``not_eligible``."""
    by_t = {r["ticker"]: r for _, r in diag.iterrows()}
    cards = []
    for t in _watchlist_tickers():
        r = by_t.get(t)
        if r is None:
            cards.append({"ticker": t, "state": "not_eligible",
                          "note": "not Tier A with RS >= %d in this scan" % MIN_RS})
        else:
            v = verdicts.get(t) or {}
            cards.append({"ticker": t, "state": v.get("verdict", "unreviewed"),
                          "note": v.get("notes", ""),
                          "vs_pivot_pct": float(r["vs_pivot_pct"])})
    return cards


# ---- verdict bookkeeping (crash-safe: append batches, validate at the end) - #
def hunt_dir(date: Optional[str] = None) -> Path:
    d = HUNT_DIR / (date or _dt.date.today().isoformat())
    d.mkdir(parents=True, exist_ok=True)
    return d


def append_verdicts(path: Path, rows: List[dict]) -> int:
    """Append ``rows`` ({ticker, verdict, notes}) to the verdict CSV at ``path``.

    Raises HuntError, before writing anything, when a verdict is not in ``VERDICTS``.
    Returns the number of rows appended."""
    for r in rows:
        if r.get("verdict") not in VERDICTS:
            raise HuntError(f"bad verdict {r.get('verdict')!r} for {r.get('ticker')!r} "
                            f"(must be one of {VERDICTS})")
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ticker", "verdict", "notes"])
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in ("ticker", "verdict", "notes")})
    return len(rows)


def parse_note_codes(verdict: str, notes: str) -> List[str]:
    """Problems with the codes that open ``notes`` for ``verdict``; empty means valid.

    The codes come before the first semicolon, comma-joined after one prefix or each with
    its own (``CAV:loose,no-dryup; text`` or ``CAV:loose,CAV:no-dryup; text``). A note
    with no semicolon is all codes."""
    head = (notes or "").split(";", 1)[0].strip()
    if not head:
        return ["no code"]
    codes, prefix = [], ""
    for part in (x.strip() for x in head.split(",")):
        if not part:
            continue
        if ":" in part:
            prefix = part.split(":", 1)[0] + ":"
            codes.append(part)
        elif part == "OK":
            codes.append(part)
        else:
            codes.append(prefix + part)
    owner = {c: v for v, cs in NOTE_CODES.items() for c in cs}
    problems = []
    for c in codes:
        if c not in owner:
            problems.append(f"unknown code {c!r}")
        elif owner[c] != verdict:
            problems.append(f"{c} belongs to {owner[c]}, not {verdict}")
    if verdict == "FAIL" and sum(c.startswith("DQ:") for c in codes) > 1:
        problems.append("a FAIL names exactly one DQ: code")
    return problems


def append_batch(path: Path, batch: Path, diag: pd.DataFrame) -> int:
    """Append the ``ticker,verdict,notes`` CSV at ``batch`` to the verdict CSV at ``path``.

    Raises HuntError, before writing anything, when the batch is missing or lacks that
    header, repeats a ticker, names a non-candidate, names a ticker ``path`` already
    holds, carries a bad verdict, or has a note whose codes ``parse_note_codes`` rejects.
    Returns the number of rows appended."""
    if not batch.exists():
        raise HuntError(f"{batch} not found.")
    with open(batch, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["ticker", "verdict", "notes"]:
            raise HuntError(f"{batch} must start with the header `ticker,verdict,notes`.")
        rows = list(reader)
    tickers = [r["ticker"] for r in rows]
    have, expected = set(read_verdicts(path)), set(diag["ticker"])
    problems = ([f"{t}: repeated in the batch" for t in sorted({t for t in tickers
                                                                if tickers.count(t) > 1})]
                + [f"{t}: not a candidate" for t in sorted(set(tickers) - expected)]
                + [f"{t}: already has a verdict" for t in sorted(set(tickers) & have)]
                + [f"{r['ticker']}: {q}" for r in rows if r.get("verdict") in VERDICTS
                   for q in parse_note_codes(r["verdict"], r.get("notes", ""))])
    if problems:
        raise HuntError(f"{batch} rejected, nothing written — " + "; ".join(problems))
    return append_verdicts(path, rows)


def read_verdicts(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["ticker"]: r for r in csv.DictReader(f)}


def validate_verdicts(path: Path, diag: pd.DataFrame) -> List[str]:
    """Check that ``path`` holds exactly one valid verdict per candidate in ``diag``.

    Returns the problems found; an empty list means clean."""
    problems: List[str] = []
    seen: Dict[str, int] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen[r["ticker"]] = seen.get(r["ticker"], 0) + 1
                if r["verdict"] not in VERDICTS:
                    problems.append(f"{r['ticker']}: bad verdict {r['verdict']!r}")
    expected = set(diag["ticker"])
    for t in sorted(expected - set(seen)):
        problems.append(f"{t}: missing verdict")
    for t in sorted(set(seen) - expected):
        problems.append(f"{t}: verdict for a non-candidate")
    for t, n in sorted(seen.items()):
        if n > 1:
            problems.append(f"{t}: {n} verdicts (want 1)")
    return problems


def compare_verdicts(a: Dict[str, dict], b: Dict[str, dict]) -> dict:
    """How two reviews of the same charts agree (``read_verdicts`` results).

    Returns the shared ticker count, overall agreement, agreement on the tickers either
    review called PASS- or FAIL, and each changed ticker with both verdicts and notes.
    Agreement is a percentage, or None with nothing to compare."""
    shared = sorted(set(a) & set(b))
    same = [t for t in shared if a[t]["verdict"] == b[t]["verdict"]]
    line = [t for t in shared if {a[t]["verdict"], b[t]["verdict"]} & {"PASS-", "FAIL"}]

    def pct(n, d):
        return round(100.0 * n / d, 1) if d else None
    return {
        "shared": len(shared),
        "agree_pct": pct(len(same), len(shared)),
        "pass_minus_or_fail": {"n": len(line),
                               "agree_pct": pct(sum(t in same for t in line), len(line))},
        "changed": [{"ticker": t, "a": a[t]["verdict"], "b": b[t]["verdict"],
                     "a_notes": a[t].get("notes", ""), "b_notes": b[t].get("notes", "")}
                    for t in shared if t not in same],
    }
