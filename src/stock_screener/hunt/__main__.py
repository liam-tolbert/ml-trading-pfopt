"""Weekend-hunt CLI — every deterministic step, invocable without any AI.

    python -m src.stock_screener.hunt status
    python -m src.stock_screener.hunt candidates [--min-rs 70] [--date YYYY-MM-DD]
    python -m src.stock_screener.hunt shortlist [--date ...]
    python -m src.stock_screener.hunt charts [--per-fig 4] [--date ...]
    python -m src.stock_screener.hunt news [--limit 12] [--date ...]
    python -m src.stock_screener.hunt report [--date ...]
    python -m src.stock_screener.hunt bench-add --scan SCAN.pkl --labels LABELS.csv [--skip-known]
    python -m src.stock_screener.hunt bench-draw --scan SCAN.pkl [--scan ...] --per-scan N
                                                 [--seed S] --date NAME
    python -m src.stock_screener.hunt bench-score [--date NAME]
    python -m src.stock_screener.hunt bench-merge [--answers FILE ...]
    python -m src.stock_screener.hunt shortlist-replay --scan SCAN.pkl [--scan ...] [--carry] [--prefix P]
    python -m src.stock_screener.hunt shortlist-score --dir REPLAY [--dir ...] [--carry-dir ...]

Run from the repo root inside the ml-trading env; scripts/hunt/hunt.sh does both.
State lands in data/cockpit/hunt/<date>/ — diagnostics.csv, meta.json, shortlist.csv,
charts/sheet_NNN.png, news/<ticker>.json, narrative.md and catalyst.json (the last two
written by the skill), report.html.

The weekly steps run in the order above. `candidates` writes the scan's Tier A names
with RS at or over the floor. `shortlist` writes the week's shortlist (hunt/shortlist.py):
which of them the cockpit's Triage tab shows, where the user judges each chart. It reads
the user's earlier decisions from data/cockpit/hunt/decisions.csv and the Pi's copy,
decisions.pi.csv. `charts` and `news` cover the shown names. `report` builds report.html
and mirrors it and the sheets to docs/hunt/<date>/, the deliverable.

The bench-* commands keep the hand-label benchmark (hunt/bench.py): the user's verdicts on
past charts with each chart's frame frozen in tests/fixtures/hand_bench/. `bench-score`
re-reads every frame with the current detector and writes how its tiers split those
verdicts to bench_score.json. Saved scans are read whatever their age. The cockpit's Hand
Bench page writes answers to data/cockpit/bench/answers.csv (and pull_scan.sh fetches the
Pi's as answers.pi.csv); `bench-merge` folds them into labels.csv before the commit.

`shortlist-replay` replays the weekly shortlist on saved scans into
data/cockpit/hunt/replay-<scan date>/, each name joined to its benchmark label;
`shortlist-score` scores those folders against the plan's pass marks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# `python -m src.stock_screener.hunt` from the repo root already has ROOT on sys.path.
# The insert covers a launch from anywhere else.
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.stock_screener.hunt import bench as bn
from src.stock_screener.hunt import pipeline as pl


def _load_state(args):
    d = pl.hunt_dir(args.date)
    diag_path = d / "diagnostics.csv"
    if not diag_path.exists():
        raise pl.HuntError(f"{diag_path} not found — run `candidates` first.")
    return d, pd.read_csv(diag_path)


def cmd_status(args) -> int:
    print(json.dumps(pl.status(pl.load_scan()), indent=2, default=str))
    return 0


def cmd_candidates(args) -> int:
    bundle = pl.load_scan()
    cand = pl.candidates(bundle, min_rs=args.min_rs)
    equity = pl.load_equity()
    diag = pl.diagnostics(bundle, cand, equity=equity)
    d = pl.hunt_dir(args.date)
    diag.to_csv(d / "diagnostics.csv", index=False)
    meta = pl.status(bundle)
    meta["min_rs"] = args.min_rs
    meta["equity"] = equity
    meta["full_position_usd"] = round(pl.FULL_POSITION_PCT * equity) if equity else None
    if equity:
        meta["equity_as_of"] = json.loads(pl.ACCOUNT_JSON.read_text(encoding="utf-8"))["as_of"]
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"hunt_dir": str(d), "candidates": len(diag),
                      "diagnostics": str(d / "diagnostics.csv")}, indent=2))
    return 0


def _shown_rows(d: Path, diag: pd.DataFrame) -> pd.DataFrame:
    """``diag``'s rows for the names ``d``'s shortlist.csv shows, in shortlist order, with
    ``rank`` set to the shortlist's. Raises HuntError when the folder has no shortlist."""
    path = d / "shortlist.csv"
    if not path.exists():
        raise pl.HuntError(f"{path} not found — run `shortlist` first.")
    sl = pd.read_csv(path)
    sl = sl[sl["shown"] == 1].sort_values("rank")
    rank = dict(zip(sl["ticker"], sl["rank"].astype(int)))
    out = diag[diag["ticker"].isin(rank)].copy()
    out["rank"] = out["ticker"].map(rank)
    return out.sort_values("rank").reset_index(drop=True)


def cmd_charts(args) -> int:
    from src.stock_screener.hunt.charts import render_sheets   # matplotlib import stays lazy
    bundle = pl.load_scan()
    d, diag = _load_state(args)
    shown = _shown_rows(d, diag)
    paths = render_sheets(bundle, shown, d / "charts", per_fig=args.per_fig)
    print(json.dumps({"sheets": [str(p) for p in paths],
                      "tickers": len(shown), "per_fig": args.per_fig}, indent=2))
    return 0


def cmd_bench_add(args) -> int:
    bundle = pl.load_scan(Path(args.scan), max_age_days=None)
    labels = Path(args.labels)
    listed = set(bn.read_labels(labels))
    added = bn.add(Path(args.bench), bundle, labels, source=labels.as_posix(),
                   skip_known=args.skip_known)
    print(json.dumps({"added": len(added), "skipped": sorted(listed - set(added)),
                      "scan_date": bn.session(bundle), "bench": args.bench}, indent=2))
    return 0


def cmd_bench_draw(args) -> int:
    from src.stock_screener.hunt.charts import render_sheets
    d = pl.hunt_dir(args.date)
    bundles = [pl.load_scan(Path(s), max_age_days=None) for s in args.scan]
    drawn, payloads, pools = bn.draw(Path(args.bench), bundles, args.per_scan,
                                     args.seed or d.name, source=f"bench-draw {d.name}")
    bundle = bn.bundle_of(drawn, payloads)
    diag = pl.diagnostics(bundle, drawn).assign(scan_date=list(drawn["scan_date"]))
    diag.to_csv(d / "diagnostics.csv", index=False)
    render_sheets(bundle, diag, d / "charts")
    print(json.dumps({"pools": pools, "drawn": drawn.groupby("scan_date").size().to_dict(),
                      "sheets": str(d / "charts"),
                      "labels": str(Path(args.bench) / "labels.csv")}, indent=2))
    return 0


def cmd_bench_score(args) -> int:
    d = pl.hunt_dir(args.date or f"bench-{pd.Timestamp.today():%Y-%m-%d}")
    if (d / "bench_score.json").exists():
        raise pl.HuntError(f"{d} already holds a score; name a new --date.")
    bench = Path(args.bench)
    cand, payloads = bn.rebuild(bench)
    diag = pl.diagnostics(bn.bundle_of(cand, payloads), cand)
    diag.to_csv(d / "diagnostics.csv", index=False)
    out = {"detector": bn.detector_hash(), "bench": str(bench),
           **bn.tier_score(bn.read_bench_labels(bench), cand)}
    (d / "bench_score.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


def _replay_week(bundle, bench: Path, folder: str, decisions: pd.DataFrame) -> tuple:
    """One saved scan replayed into ``folder``: its Tier A names as today's detector
    reads them, the shortlist with ``decisions`` applied, and each name's benchmark label
    (picks left blank). Returns ``(scan date, shortlist)`` and writes diagnostics.csv,
    shortlist.csv and decisions.csv there."""
    from src.stock_screener.hunt import shortlist as sh
    date = bn.session(bundle)
    d = pl.hunt_dir(folder)
    rows, payloads = bn.rebuild_scan(bundle)
    cand = pl.candidates(bn.bundle_of(pd.DataFrame(rows), payloads))
    diag = pl.diagnostics(bn.bundle_of(cand, payloads), cand)
    diag.to_csv(d / "diagnostics.csv", index=False)
    tickers = diag.get("ticker", [])
    sl = sh.shortlist(diag, sh.below_200_from(payloads, tickers), decisions,
                      today=pd.Timestamp(date).date(),
                      areas=sh.areas_from(payloads, tickers))
    sl = sh.join_labels(sl, bn.read_manifest(bench), bn.read_bench_labels(bench), date)
    sl.to_csv(d / "shortlist.csv", index=False)
    decisions.to_csv(d / "decisions.csv", index=False)
    return date, sl


def cmd_shortlist_replay(args) -> int:
    from src.stock_screener.hunt import shortlist as sh
    bundles = sorted((pl.load_scan(Path(s), max_age_days=None) for s in args.scan),
                     key=bn.session)
    decisions = pd.DataFrame(columns=sh.DECISION_COLUMNS)
    out = {}
    for b in bundles:
        date = bn.session(b)
        folder = f"{args.prefix}-carry-{date}" if args.carry else f"{args.prefix}-{date}"
        _, sl = _replay_week(b, Path(args.bench), folder, decisions)
        out[date] = {"folder": str(pl.HUNT_DIR / folder), "shown": int(sl["shown"].sum()),
                     "names": len(sl),
                     "reasons": {k: int((sl["reason"] == k).sum()) for k in sh.REASONS},
                     "labelled": int((sl["label"] != "").sum())}
        new = sh.carry_decisions(sl, bn.SETUP_VERDICTS, date) if args.carry else None
        if new is not None and not new.empty:
            decisions = new if decisions.empty else pd.concat([decisions, new],
                                                              ignore_index=True)
    print(json.dumps(out, indent=2))
    return 0


def cmd_shortlist_score(args) -> int:
    from src.stock_screener.hunt import shortlist as sh
    lists, weeks = {}, {}
    for path in args.dir:
        sl = pd.read_csv(Path(path) / "shortlist.csv", keep_default_na=False)
        # the folder name ends in the scan date, whatever its prefix
        lists[Path(path).name[-10:]] = sl
        weeks[Path(path).name[-10:]] = sh.score_week(sl, bn.SETUP_VERDICTS)
    followed = sh.follow_hidden(lists, bn.SETUP_VERDICTS)
    carry = [int(pd.read_csv(Path(p) / "shortlist.csv")["shown"].sum())
             for p in (args.carry_dir or [])]
    out = {"yes": list(bn.SETUP_VERDICTS), "weeks": weeks, "carry_shown": carry,
           "followed": followed, "pass_marks": sh.pass_marks(weeks, followed)}
    dest = pl.hunt_dir(args.date or f"shortlist-score-{pd.Timestamp.today():%Y-%m-%d}")
    (dest / "shortlist_score.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


def cmd_bench_merge(args) -> int:
    paths = ([Path(p) for p in args.answers] if args.answers
             else [pl.CACHE_DIR / "bench" / f for f in bn.OVERLAY_FILES])
    out = bn.merge_answers(Path(args.bench), paths)
    print(json.dumps(out, indent=2))
    return 0


def _hunt_day(d: Path):
    """The hunt folder's date, or today for a folder not named by date."""
    try:
        return pd.Timestamp(d.name).date()
    except ValueError:
        return pd.Timestamp.today().date()


def cmd_shortlist(args) -> int:
    from src.stock_screener.hunt import shortlist as sh
    d, diag = _load_state(args)
    payloads = pl.load_scan().result.payloads
    decisions = sh.read_decisions([pl.HUNT_DIR / sh.DECISIONS_CSV,
                                   pl.HUNT_DIR / sh.DECISIONS_PI_CSV])
    sl = sh.shortlist(diag, sh.below_200_from(payloads, diag["ticker"]), decisions,
                      today=_hunt_day(d), areas=sh.areas_from(payloads, diag["ticker"]))
    sl.to_csv(d / "shortlist.csv", index=False)
    shown = _shown_rows(d, diag)
    print(json.dumps({"shortlist": str(d / "shortlist.csv"), "names": len(sl),
                      "shown": int(sl["shown"].sum()),
                      "hidden": {k: int((sl["reason"] == k).sum()) for k in sh.REASONS},
                      "volume_confirmed": [r["ticker"] for r in shown.to_dict("records")
                                           if pl.volume_confirmed(r)],
                      "decisions_read": len(decisions)}, indent=2))
    return 0


def cmd_news(args) -> int:
    from src.stock_screener.hunt.news import fetch_news, write_news
    d, diag = _load_state(args)
    tickers = list(_shown_rows(d, diag)["ticker"])
    if not tickers:
        raise pl.HuntError("the shortlist shows no names, so there is no news to read.")
    news = fetch_news(tickers, limit=args.limit)
    paths = write_news(d, news)
    print(json.dumps({"tickers": len(paths), "dir": str(d / "news"),
                      "headlines": sum(len(n["headlines"]) for n in news.values()),
                      "without_headlines": [t for t, n in news.items() if not n["headlines"]],
                      "feed_errors": sum(len(n["errors"]) for n in news.values())}, indent=2))
    return 0


def cmd_report(args) -> int:
    from src.stock_screener.hunt.report import DOCS_DIR, build_report, mirror_report
    d, _ = _load_state(args)
    out = build_report(d)
    docs = mirror_report(d, DOCS_DIR / d.name)
    print(json.dumps({"report": str(out), "docs": str(docs)}, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hunt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--date", default=None, help="hunt directory date (default: today)")

    sub.add_parser("status")
    p = sub.add_parser("candidates"); common(p)
    p.add_argument("--min-rs", type=int, default=pl.MIN_RS)
    p = sub.add_parser("charts"); common(p)
    p.add_argument("--per-fig", type=int, default=4)
    p = sub.add_parser("bench-add")
    p.add_argument("--scan", required=True, help="the saved scan the labelled names came from")
    p.add_argument("--labels", required=True, help="a labels file to add, answered or blank")
    p.add_argument("--skip-known", action="store_true",
                   help="leave out names already in the benchmark instead of refusing")
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("bench-draw"); common(p)
    p.add_argument("--scan", action="append", required=True,
                   help="a saved scan to draw from; repeat for several weeks")
    p.add_argument("--per-scan", type=int, required=True)
    p.add_argument("--seed", default=None, help="what picks the names (default: --date)")
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("bench-score"); common(p)
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("bench-merge")
    p.add_argument("--answers", action="append", default=None,
                   help="an overlay the Hand Bench page wrote; repeat for several "
                        "(default: data/cockpit/bench/answers.csv and answers.pi.csv)")
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("shortlist"); common(p)
    p = sub.add_parser("shortlist-replay")
    p.add_argument("--scan", action="append", required=True,
                   help="a saved scan to replay; repeat for several weeks")
    p.add_argument("--prefix", default="replay",
                   help="folder name before the scan date")
    p.add_argument("--carry", action="store_true",
                   help="replay in date order, each week's shown non-setups a No for later "
                        "weeks, into <prefix>-carry-<date>")
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("shortlist-score"); common(p)
    p.add_argument("--dir", action="append", required=True,
                   help="a replay folder to score; repeat for several weeks")
    p.add_argument("--carry-dir", action="append", default=None,
                   help="a carry-over replay folder, in date order, for the weekly counts")
    p = sub.add_parser("news"); common(p)
    p.add_argument("--limit", type=int, default=12, help="headlines kept per ticker")
    p = sub.add_parser("report"); common(p)

    args = ap.parse_args(argv)
    try:
        return {"status": cmd_status, "candidates": cmd_candidates, "charts": cmd_charts,
                "bench-add": cmd_bench_add, "bench-draw": cmd_bench_draw,
                "bench-score": cmd_bench_score, "bench-merge": cmd_bench_merge,
                "shortlist": cmd_shortlist, "shortlist-replay": cmd_shortlist_replay,
                "shortlist-score": cmd_shortlist_score,
                "news": cmd_news, "report": cmd_report}[args.cmd](args)
    except pl.HuntError as e:
        print(f"hunt: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
