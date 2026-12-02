"""Weekend-hunt CLI — every deterministic step, invocable without any AI.

    python -m src.stock_screener.hunt status
    python -m src.stock_screener.hunt candidates [--min-rs 70] [--date YYYY-MM-DD]
    python -m src.stock_screener.hunt charts [--limit N] [--per-fig 4] [--date ...]
    python -m src.stock_screener.hunt review-charts [--limit N] [--date ...]
    python -m src.stock_screener.hunt review [--reviewer rules|claude] [--model M] [--effort E]
                                             [--votes 3] [--jobs 4]
    python -m src.stock_screener.hunt bench-add --scan SCAN.pkl --labels LABELS.csv [--skip-known]
    python -m src.stock_screener.hunt bench-draw --scan SCAN.pkl [--scan ...] --per-scan N
                                                 [--seed S] --date NAME
    python -m src.stock_screener.hunt bench-score [--date NAME]
    python -m src.stock_screener.hunt bench-merge [--answers FILE ...]
    python -m src.stock_screener.hunt shortlist [--date ...]
    python -m src.stock_screener.hunt shortlist-replay --scan SCAN.pkl [--scan ...] [--carry] [--prefix P]
    python -m src.stock_screener.hunt shortlist-score --dir REPLAY [--dir ...] [--carry-dir ...]
    python -m src.stock_screener.hunt score --labels MINE.csv [--against THEIRS.csv] [--date ...]
    python -m src.stock_screener.hunt compare --date A --against B
    python -m src.stock_screener.hunt append-verdicts --file BATCH.csv [--date ...]
    python -m src.stock_screener.hunt validate-verdicts [--date ...]
    python -m src.stock_screener.hunt gates [--min-fund 0] [--date ...]
    python -m src.stock_screener.hunt news [--limit 12] [--date ...]
    python -m src.stock_screener.hunt report [--min-fund 0] [--date ...]

Run from the repo root inside the ml-trading env; scripts/hunt/hunt.sh does both.
State lands in data/cockpit/hunt/<date>/ — diagnostics.csv, meta.json,
charts/sheet_NNN.png, review/ (each ticker's two review charts and facts, every answer
in votes.jsonl, the combined answers in form.csv), verdicts.csv, shortlist.csv,
news/<ticker>.json, narrative.md and catalyst.json (the last two written by the skill),
report.html.

`shortlist` writes the week's shortlist (hunt/shortlist.py): which names the cockpit's
Triage tab shows. It reads the user's earlier decisions from data/cockpit/hunt/
decisions.csv and the Pi's copy, decisions.pi.csv. `news` then covers the shown names.
`report` also mirrors report.html and the sheets to docs/hunt/<date>/, the deliverable.

The bench-* commands keep the hand-label benchmark (hunt/bench.py): the user's verdicts on
past charts with each chart's frame frozen in tests/fixtures/hand_bench/. `bench-score`
re-reads every frame with the current detector and rules and scores them against those
verdicts. Saved scans are read whatever their age. The cockpit's Hand Bench page writes
answers to data/cockpit/bench/answers.csv (and pull_scan.sh fetches the Pi's as
answers.pi.csv); `bench-merge` folds them into labels.csv before the commit.

`shortlist-replay` replays the weekly shortlist (hunt/shortlist.py) on saved scans into
data/cockpit/hunt/replay-<scan date>/, each name joined to its benchmark label;
`shortlist-score` scores those folders against the plan's pass marks.

`review` answers each chart's form from the detector's numbers. With `--reviewer claude`
it calls the Claude Code CLI once per answer instead, from the images `review-charts`
drew: HUNT_CLAUDE names the executable when `claude` is not on PATH.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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
from src.stock_screener.hunt import reviewer as rv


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


def cmd_charts(args) -> int:
    from src.stock_screener.hunt.charts import render_sheets   # matplotlib import stays lazy
    bundle = pl.load_scan()
    d, diag = _load_state(args)
    if args.limit:
        diag = diag.head(args.limit)
    paths = render_sheets(bundle, diag, d / "charts", per_fig=args.per_fig)
    print(json.dumps({"sheets": [str(p) for p in paths],
                      "tickers": len(diag), "per_fig": args.per_fig}, indent=2))
    return 0


def cmd_review_charts(args) -> int:
    from src.stock_screener.hunt.charts import RENDER_VERSION, render_review_images
    bundle = pl.load_scan()
    d, diag = _load_state(args)
    if args.limit:
        diag = diag.head(args.limit)
    done = render_review_images(bundle, diag, d)
    _update_meta(d, {"review_render_version": RENDER_VERSION})
    print(json.dumps({"tickers": len(done), "dir": str(d / rv.REVIEW_SUBDIR)}, indent=2))
    return 0


def cmd_review(args) -> int:
    d, diag = _load_state(args)
    if args.reviewer == "rules":
        payloads = pl.load_scan().result.payloads
        _update_meta(d, {"review": {"reviewer": "rules", "rules": rv.rules_hash(),
                                    "table_version": rv.TABLE_VERSION}})
        out = rv.run_rules_review(d, diag, payloads, log=lambda m: print(m, file=sys.stderr))
        _update_meta(d, {"review_models_used": [rv.RULES_MODEL], "review_cost_usd": 0.0})
        print(json.dumps(out, indent=2))
        return 0
    claude = os.environ.get("HUNT_CLAUDE") or shutil.which("claude")
    if not claude:
        raise pl.HuntError("claude CLI not found: put it on PATH or set HUNT_CLAUDE.")
    try:
        frames = {t: p["df"] for t, p in pl.load_scan().result.payloads.items()}
    except pl.HuntError:
        frames = None                     # Claude's own swing points go unmeasured
    call = rv.claude_cli(claude, model=args.model, effort=args.effort,
                         cwd=d / rv.REVIEW_SUBDIR)
    _update_meta(d, {"review": {"reviewer": "claude", "model": args.model,
                                "effort": args.effort,
                                "votes": args.votes, "prompt": rv.prompt_hash(),
                                "table_version": rv.TABLE_VERSION}})
    out = rv.run_review(d, diag, call, votes=args.votes, jobs=args.jobs, frames=frames,
                        log=lambda m: print(m, file=sys.stderr))
    used = sorted({v.get("model") for v in _vote_records(d) if v.get("model")})
    cost = sum(v.get("cost_usd") or 0.0 for v in _vote_records(d))
    _update_meta(d, {"review_models_used": used, "review_cost_usd": round(cost, 2)})
    print(json.dumps(out, indent=2))
    return 1 if out["no_answer"] else 0


def _vote_records(d: Path):
    path = d / rv.REVIEW_SUBDIR / rv.VOTES_FILE
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _update_meta(d: Path, fields: dict) -> None:
    path = d / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    meta.update(fields)
    path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def cmd_bench_add(args) -> int:
    bundle = pl.load_scan(Path(args.scan), max_age_days=None)
    labels = Path(args.labels)
    listed = set(rv.read_labels(labels))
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
    if (d / "verdicts.csv").exists():
        raise pl.HuntError(f"{d} already holds a review; name a new --date.")
    bench = Path(args.bench)
    cand, payloads = bn.rebuild(bench)
    diag = pl.diagnostics(bn.bundle_of(cand, payloads), cand)
    diag.to_csv(d / "diagnostics.csv", index=False)
    _update_meta(d, {"review": {"reviewer": "rules", "rules": rv.rules_hash(),
                                "table_version": rv.TABLE_VERSION, "bench": str(bench)}})
    rv.run_rules_review(d, diag, payloads, log=lambda m: print(m, file=sys.stderr))
    mine = bn.read_bench_labels(bench)
    out = {"rules": rv.rules_hash(), "names": len(cand),
           "labelled": sum("verdict" in r for r in mine.values()),
           "tiers_now": cand["tier"].value_counts().to_dict(),
           "setups_by_tier_now": bn.setups_by_tier(mine, cand),
           **rv.score(mine, bn.reviewer_answers(d))}
    out["pass_mark"] = rv.pass_mark(out)
    (d / "bench_score.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


def _replay_week(bundle, bench: Path, folder: str, decisions: pd.DataFrame) -> tuple:
    """One saved scan replayed into ``folder``: its Tier A names as today's detector
    reads them, the rules review for the measured fails, the shortlist with ``decisions``
    applied, and each name's benchmark label (picks left blank). Returns ``(scan date,
    shortlist)`` and writes diagnostics.csv, verdicts.csv, shortlist.csv and
    decisions.csv there."""
    from src.stock_screener.hunt import shortlist as sh
    date = bn.session(bundle)
    d = pl.hunt_dir(folder)
    rows, payloads = bn.rebuild_scan(bundle)
    cand = pl.candidates(bn.bundle_of(pd.DataFrame(rows), payloads))
    diag = pl.diagnostics(bn.bundle_of(cand, payloads), cand)
    diag.to_csv(d / "diagnostics.csv", index=False)
    rv.run_rules_review(d, diag, payloads, log=lambda m: print(m, file=sys.stderr))
    areas = sh.areas_from(payloads, diag.get("ticker", []))
    sl = sh.shortlist(diag, pl.read_verdicts(d / "verdicts.csv"), decisions,
                      today=pd.Timestamp(date).date(), areas=areas)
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
        new = sh.carry_decisions(sl, rv.SETUP_VERDICTS, date) if args.carry else None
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
        weeks[Path(path).name[-10:]] = sh.score_week(sl, rv.SETUP_VERDICTS)
    followed = sh.follow_hidden(lists, rv.SETUP_VERDICTS)
    carry = [int(pd.read_csv(Path(p) / "shortlist.csv")["shown"].sum())
             for p in (args.carry_dir or [])]
    out = {"yes": list(rv.SETUP_VERDICTS), "weeks": weeks, "carry_shown": carry,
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


def cmd_score(args) -> int:
    d = pl.hunt_dir(args.date)
    theirs = Path(args.against) if args.against else d / rv.REVIEW_SUBDIR / rv.FORM_FILE
    print(json.dumps(rv.score(rv.read_labels(Path(args.labels)), rv.read_labels(theirs)),
                     indent=2))
    return 0


def cmd_compare(args) -> int:
    a = pl.read_verdicts(pl.HUNT_DIR / args.date / "verdicts.csv")
    b = pl.read_verdicts(pl.HUNT_DIR / args.against / "verdicts.csv")
    if not a or not b:
        raise pl.HuntError("both hunt folders need a verdicts.csv.")
    print(json.dumps(pl.compare_verdicts(a, b), indent=2))
    return 0


def cmd_append(args) -> int:
    d, diag = _load_state(args)
    n = pl.append_batch(d / "verdicts.csv", Path(args.file), diag)
    have = pl.read_verdicts(d / "verdicts.csv")
    print(json.dumps({"appended": n, "verdicts": len(have),
                      "remaining": len(set(diag["ticker"]) - set(have))}, indent=2))
    return 0


def cmd_validate(args) -> int:
    d, diag = _load_state(args)
    problems = pl.validate_verdicts(d / "verdicts.csv", diag)
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2))
        return 1
    print(json.dumps({"ok": True, "verdicts": len(diag)}, indent=2))
    return 0


def cmd_gates(args) -> int:
    d, diag = _load_state(args)
    verdicts = pl.read_verdicts(d / "verdicts.csv")
    out = pl.gates(diag, verdicts, min_fund=args.min_fund)
    out["watchlist"] = pl.watchlist_audit(diag, verdicts)
    print(json.dumps(out, indent=2, default=str))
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
    if not (d / "verdicts.csv").exists():
        raise pl.HuntError(f"{d / 'verdicts.csv'} not found — run `review` first.")
    payloads = pl.load_scan().result.payloads
    decisions = sh.read_decisions([pl.HUNT_DIR / sh.DECISIONS_CSV,
                                   pl.HUNT_DIR / sh.DECISIONS_PI_CSV])
    sl = sh.shortlist(diag, pl.read_verdicts(d / "verdicts.csv"), decisions,
                      today=_hunt_day(d), areas=sh.areas_from(payloads, diag["ticker"]))
    sl.to_csv(d / "shortlist.csv", index=False)
    print(json.dumps({"shortlist": str(d / "shortlist.csv"), "names": len(sl),
                      "shown": int(sl["shown"].sum()),
                      "hidden": {k: int((sl["reason"] == k).sum()) for k in sh.REASONS},
                      "decisions_read": len(decisions)}, indent=2))
    return 0


def cmd_news(args) -> int:
    from src.stock_screener.hunt.news import fetch_news, write_news
    d, diag = _load_state(args)
    if (d / "shortlist.csv").exists():
        sl = pd.read_csv(d / "shortlist.csv")
        tickers, source = list(sl.loc[sl["shown"] == 1, "ticker"]), "shortlist"
    else:
        verdicts = pl.read_verdicts(d / "verdicts.csv")
        tickers = [t for t in diag["ticker"]
                   if (verdicts.get(t) or {}).get("verdict") == "PASS"]
        source = "PASS verdicts (no shortlist.csv)"
    if not tickers:
        raise pl.HuntError(f"no names to read news for, from the {source}.")
    news = fetch_news(tickers, limit=args.limit)
    paths = write_news(d, news)
    print(json.dumps({"tickers": len(paths), "from": source, "dir": str(d / "news"),
                      "headlines": sum(len(n["headlines"]) for n in news.values()),
                      "without_headlines": [t for t, n in news.items() if not n["headlines"]],
                      "feed_errors": sum(len(n["errors"]) for n in news.values())}, indent=2))
    return 0


def cmd_report(args) -> int:
    from src.stock_screener.hunt.report import DOCS_DIR, build_report, mirror_report
    d, _ = _load_state(args)
    out = build_report(d, min_fund=args.min_fund)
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
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--per-fig", type=int, default=4)
    p = sub.add_parser("review-charts"); common(p)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("review"); common(p)
    p.add_argument("--reviewer", choices=("rules", "claude"), default="rules",
                   help="who answers each chart's form (default: rules, from the numbers)")
    p.add_argument("--model", default=rv.REVIEW_MODEL)
    p.add_argument("--effort", default=rv.REVIEW_EFFORT)
    p.add_argument("--votes", type=int, default=rv.REVIEW_VOTES)
    p.add_argument("--jobs", type=int, default=4, help="calls running at once")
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
                   help="folder name before the scan date; a new one for a changed rule, since "
                        "a folder's rules verdicts are reused")
    p.add_argument("--carry", action="store_true",
                   help="replay in date order, each week's shown non-setups a No for later "
                        "weeks, into <prefix>-carry-<date>")
    p.add_argument("--bench", default=str(bn.BENCH_DIR))
    p = sub.add_parser("shortlist-score"); common(p)
    p.add_argument("--dir", action="append", required=True,
                   help="a replay folder to score; repeat for several weeks")
    p.add_argument("--carry-dir", action="append", default=None,
                   help="a carry-over replay folder, in date order, for the weekly counts")
    p = sub.add_parser("score"); common(p)
    p.add_argument("--labels", required=True, help="your answers")
    p.add_argument("--against", default=None,
                   help="answers to score (default: the review's form.csv)")
    p = sub.add_parser("compare")
    p.add_argument("--date", required=True)
    p.add_argument("--against", required=True)
    p = sub.add_parser("append-verdicts"); common(p)
    p.add_argument("--file", required=True, help="CSV with the header ticker,verdict,notes")
    p = sub.add_parser("validate-verdicts"); common(p)
    p = sub.add_parser("gates"); common(p)
    p.add_argument("--min-fund", type=int, default=0)
    p = sub.add_parser("news"); common(p)
    p.add_argument("--limit", type=int, default=12, help="headlines kept per ticker")
    p = sub.add_parser("report"); common(p)
    p.add_argument("--min-fund", type=int, default=0)

    args = ap.parse_args(argv)
    try:
        return {"status": cmd_status, "candidates": cmd_candidates, "charts": cmd_charts,
                "review-charts": cmd_review_charts, "review": cmd_review,
                "bench-add": cmd_bench_add, "bench-draw": cmd_bench_draw,
                "bench-score": cmd_bench_score, "bench-merge": cmd_bench_merge,
                "shortlist": cmd_shortlist, "shortlist-replay": cmd_shortlist_replay,
                "shortlist-score": cmd_shortlist_score,
                "score": cmd_score,
                "compare": cmd_compare,
                "append-verdicts": cmd_append, "validate-verdicts": cmd_validate,
                "gates": cmd_gates, "news": cmd_news, "report": cmd_report}[args.cmd](args)
    except pl.HuntError as e:
        print(f"hunt: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
