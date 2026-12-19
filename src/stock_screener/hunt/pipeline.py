"""Deterministic core of the weekend hunt.

Turns the cockpit's last completed scan into the state the weekly shortlist
(``shortlist.py``) and the report work from: the candidates and their diagnostics, and
the entry rules as checks on a diagnostics row. The scan is read-only here. Keeping it
fresh is scan_worker's job; cockpit-eod rebuilds it every weekday evening.

The entry rules are named constants. Their sources:

- The buy zone is the pivot to +5% (scan.py ``buy_zone``; SEPA doc "Entry within 5%
  of pivot"). The +10% in vcp.BUY_ZONE_PCT is only the Tier-A screening tolerance and
  MUST NOT be used as an entry bound.
- The RS floor is ``doctrine.RS_FLOOR``, the book's eighth trend-template criterion. The
  scan gate applies it; the hunt's filter guards against a scan from before the gate did.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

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

# The user's verdict on a benchmark chart (``bench.py``); PASS- is a setup with caveats.
VERDICTS = ("PASS", "PASS-", "FAIL")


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


PAYLOADS_FILE = "payloads.pkl"     # a hunt's own copy of its shown names' scan payloads


def save_payloads(hunt_dir: Path, payloads: Dict[str, dict], tickers: Iterable[str]) -> Path:
    """Save the scan payloads of ``tickers`` in ``hunt_dir`` as ``PAYLOADS_FILE``, a
    pickled ``{ticker: payload}``. A ticker with no payload is left out. The file is
    written under another name and renamed, so a reader never sees half of it. Returns
    the path."""
    path = Path(hunt_dir) / PAYLOADS_FILE
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({t: payloads[t] for t in tickers if t in payloads}, f)
    os.replace(tmp, path)
    return path


def load_payloads(hunt_dir: Path) -> Dict[str, dict]:
    """The payloads ``save_payloads`` left in ``hunt_dir``, by ticker. ``{}`` when the
    hunt saved none or the file cannot be read. Never raises."""
    try:
        with open(Path(hunt_dir) / PAYLOADS_FILE, "rb") as f:
            d = pickle.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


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
    and ``depth_vs_spy`` are always None, because they need SPY's frame. The tier does
    not read them. Raises HuntError when ``df`` has under 200 bars."""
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
    """The chart sheet's and report's short Step-3 read, e.g. ``'DU 0.62x/2'``: the final
    tight area's volume over its 50-day average / near-silent days. Empty when unknown."""
    if not dryup:
        return ""
    return f"DU {dryup['avg_ratio']:.2f}x/{dryup['quiet_days']}"


def diagnostics(bundle: ScanBundle, cand: pd.DataFrame,
                equity: Optional[float] = None) -> pd.DataFrame:
    """One row per candidate in ``cand``, with every column the shortlist, the report and the cockpit read.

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


def volume_confirmed(row) -> bool:
    """True when a diagnostics row is a volume-confirmed breakout: the close is in the buy
    zone, it broke out today, and the day's volume is at least ``VOL_CONFIRM_RATIO`` times
    its average. Past the buy zone a name is a chase, however heavy the volume. A missing
    or unreadable number reads as not confirmed."""
    try:
        return (bucket(float(row["vs_pivot_pct"])) == "buy_zone"
                and int(float(row["breakout_today"])) == 1
                and float(row["volume_ratio"]) >= VOL_CONFIRM_RATIO)
    except (KeyError, TypeError, ValueError):
        return False


def hunt_dir(date: Optional[str] = None) -> Path:
    d = HUNT_DIR / (date or _dt.date.today().isoformat())
    d.mkdir(parents=True, exist_ok=True)
    return d
