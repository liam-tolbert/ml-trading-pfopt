"""Synthetic-data tests for src/stock_screener/hunt (the weekend-hunt pipeline).

Runs as a plain script (`python tests/test_hunt.py`) or under pytest, repo style.
No disk pickle, no network: a tiny fake ScanResult is built in memory. The most
important assertions are the rule boundaries — buy zone at exactly 0% / +5%,
approach at -3%, volume confirmation at 1.5x, earnings block at 21 days — since
mis-remembered boundaries are precisely why this pipeline exists.
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stock_screener.cockpit.advisories import volume_dryup  # noqa: E402
from src.stock_screener.hunt import pipeline as pl  # noqa: E402

PASSED = 0


def ok(name: str, cond: bool) -> None:
    global PASSED
    assert cond, f"FAIL  {name}"
    PASSED += 1
    print(f"  PASS  {name}")


# --------------------------------------------------------------------------- #
def _payload(pivot: float, close: float, *, last_vol_mult=0.8, breakout=False,
             earnings_in=60, n_bars=260) -> dict:
    """Minimal payload with a flat synthetic tape ending at `close`.

    Volume is FLAT except for the final bar, scaled by ``last_vol_mult`` — so the
    confirmation ratio the pipeline computes IS that multiplier, exactly. The payload
    deliberately carries no ``levels["volume_ratio"]``: the gate must compute its own
    from the frame, and reading a pre-baked field is what let the hunt drift onto a
    different window than the trigger job."""
    idx = pd.bdate_range("2025-08-01", periods=n_bars)
    c = np.linspace(close * 0.7, close, n_bars)
    vol = np.full(n_bars, 1e6)
    vol[-1] = 1e6 * last_vol_mult
    df = pd.DataFrame({"Open": c * 0.999, "High": c * 1.01, "Low": c * 0.99,
                       "Close": c, "Volume": vol}, index=idx)
    cons = [{"peak_date": idx[-40], "trough_date": idx[-35], "peak_price": close * 1.05,
             "trough_price": close * 0.95, "drawdown_pct": 9.5, "volume_ratio": 0.8,
             "duration_days": 5, "number": 1}]
    return {
        "df": df,
        "levels": {"pivot": pivot, "stop": pivot * 0.97, "breakout_today": breakout},
        "vcp": {"contractions": cons},
        "dryup": volume_dryup(df, cons),
        "step2": {"score": 2, "available": True,
                  "checks": {"revenue_growth": True, "eps_growth": True,
                             "eps_accelerating": False, "margin_expanding": False}},
        "fundamentals": {"revenue_yoy": 25.0, "eps_yoy": 30.0},
        "earnings_in": earnings_in,
    }


def _bundle():
    # AAA 2% above pivot / BBB 2% below / CCC rs 69 (filtered) / DDD confirmed
    # breakout / EEE earnings-blocked / ZZZ tier B
    payloads = {
        "AAA": _payload(100.0, 102.0),
        "BBB": _payload(100.0, 98.0),
        "CCC": _payload(50.0, 50.0),
        "DDD": _payload(20.0, 20.4, last_vol_mult=1.50, breakout=True),
        "EEE": _payload(10.0, 10.1, earnings_in=21),
        "ZZZ": _payload(30.0, 29.0),
    }
    cand = pd.DataFrame([
        {"ticker": "AAA", "tier": "A", "rs": 95, "vcp_quality": 90.0, "fund_score": 2},
        {"ticker": "BBB", "tier": "A", "rs": 80, "vcp_quality": 85.0, "fund_score": 3},
        {"ticker": "CCC", "tier": "A", "rs": 69, "vcp_quality": 99.0, "fund_score": 4},
        {"ticker": "DDD", "tier": "A", "rs": 75, "vcp_quality": 80.0, "fund_score": 1},
        {"ticker": "EEE", "tier": "A", "rs": 72, "vcp_quality": 70.0, "fund_score": 0},
        {"ticker": "ZZZ", "tier": "B", "rs": 99, "vcp_quality": 95.0, "fund_score": 4},
    ])
    result = SimpleNamespace(candidates=cand, payloads=payloads,
                             regime={"regime": "RISK-ON"}, n_scanned=6, n_passed=6)
    return pl.ScanBundle(result, completed_wall=0.0, key=("test", 8))


# --------------------------------------------------------------------------- #
def test_rs_floor_and_tier():
    b = _bundle()
    got = list(pl.candidates(b)["ticker"])
    ok("tier B excluded", "ZZZ" not in got)
    ok("rs 69 excluded by floor", "CCC" not in got)
    ok("floor keeps the rest", got == ["AAA", "BBB", "DDD", "EEE"])
    ok("min_rs is 70", pl.MIN_RS == 70)


def test_bucket_boundaries():
    ok("0% is in the buy zone", pl.bucket(0.0) == "buy_zone")
    ok("+5.0% still in the buy zone", pl.bucket(5.0) == "buy_zone")
    ok("+5.01% is past entry", pl.bucket(5.01) == "past_entry")
    ok("-0.01% is approaching, not buy zone", pl.bucket(-0.01) == "approaching")
    ok("-3.0% still approaching", pl.bucket(-3.0) == "approaching")
    ok("-3.01% is below", pl.bucket(-3.01) == "below")


def test_diagnostics_and_gates():
    b = _bundle()
    cand = pl.candidates(b)
    diag = pl.diagnostics(b, cand)
    ok("one diag row per candidate", len(diag) == 4)
    a = diag[diag.ticker == "AAA"].iloc[0]
    ok("vs_pivot computed from close/pivot", abs(a["vs_pivot_pct"] - 2.0) < 0.01)
    # §6.75: the typical day comes from the frame (H/L = ±1% -> a 2% true range), not the
    # vcp payload, so a pickle written before the payload carried it reads the same; the
    # 3%-below-pivot stop is 1.5 ordinary days away.
    ok("typical day computed from df", abs(a["day_range"] - 2.0) < 0.01)
    ok("stop room = pivot-to-stop over the typical day", abs(a["stop_room"] - 1.5) < 0.05)
    # §6.80: Step-1 reads come from the scan row; a scan from before they existed reads
    # None, never a KeyError.
    ok("step-1 reads absent from an older scan read as None",
       a["rs_trend"] is None and a["sma200_m"] is None and a["depth_vs_spy"] is None
       and a["industry"] is None)
    # §6.86: Code 33 and the inventory flag come from the payload's fundamentals
    # §6.100: the dry-up read comes from the scan payload, as the scan stored it
    ok("dry-up read from the payload",
       a["dryup_ratio"] is not None and a["step3"].startswith("DU ")
       and "dryup" not in diag.columns and "shakeout" not in diag.columns)
    ok("step3_summary empty without reads", pl.step3_summary(None) == "")
    ok("step-2 reads absent from older fundamentals read as None",
       a["code33"] is None and a["inv_flag"] is None and a["earn_react"] is None)
    # §6.87/§6.100: the reaction is the one the scan stored in the payload
    b2 = _bundle()
    b2.result.payloads["AAA"]["reaction"] = {"day_pct": 1.8, "flag": None}
    a2 = pl.diagnostics(b2, pl.candidates(b2)).set_index("ticker").loc["AAA"]
    ok("earnings reaction read from the payload", a2["earn_react"] == 1.8
       and a2["earn_flag"] is None)
    # §6.81: ADV through the shared helper, and the liquidity ceiling beside it
    _df = b.result.payloads["AAA"]["df"]
    _adv = float((_df["Close"] * _df["Volume"]).tail(20).mean())
    ok("adv_musd is the 20-day dollar volume in $M", abs(a["adv_musd"] - _adv / 1e6) < 0.01)
    ok("max_order_usd is 2% of the 20-day dollar volume",
       abs(a["max_order_usd"] - 0.02 * _adv) < 1.0)

    verdicts = {t: {"ticker": t, "verdict": "PASS", "notes": ""} for t in diag.ticker}
    g = pl.gates(diag, verdicts, min_fund=0)
    ok("AAA in buy zone", any(r["ticker"] == "AAA" for r in g["buy_zone"]))
    ok("BBB approaching", any(r["ticker"] == "BBB" for r in g["approaching"]))
    ok("DDD volume-confirmed at exactly 1.50x",
       [r["ticker"] for r in g["volume_confirmed"]] == ["DDD"])
    ok("the ratio is the prior-50 average, today's bar excluded",
       abs(float(diag[diag.ticker == "DDD"].iloc[0]["volume_ratio"]) - 1.50) < 1e-9)
    ok("hunt confirms on the shared doctrine ratio, not its own",
       pl.VOL_CONFIRM_RATIO == 1.5)
    d2 = diag.copy()
    d2.loc[d2.ticker == "DDD", "vs_pivot_pct"] = 6.0
    g_ext = pl.gates(d2, verdicts, min_fund=0)
    ok("a breakout past the buy zone is not a confirmation (no chasing)",
       g_ext["volume_confirmed"] == []
       and any(r["ticker"] == "DDD" for r in g_ext["past_entry"]))
    ok("EEE blocked at exactly 21 days",
       [r["ticker"] for r in g["earnings_blocked"]] == ["EEE"])
    ok("blocked name appears in no bucket",
       all(r["ticker"] != "EEE" for k in ("buy_zone", "approaching", "below", "past_entry")
           for r in g[k]))

    g2 = pl.gates(diag, verdicts, min_fund=2)
    ok("min_fund=2 drops DDD (F=1) from buckets",
       all(r["ticker"] != "DDD" for k in ("buy_zone", "approaching") for r in g2[k]))

    verdicts["AAA"]["verdict"] = "FAIL"
    g3 = pl.gates(diag, verdicts)
    ok("FAIL names never reach a bucket",
       all(r["ticker"] != "AAA" for r in g3["buy_zone"]))


def test_verdict_bookkeeping():
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "verdicts.csv"
        pl.append_verdicts(p, [{"ticker": "AAA", "verdict": "PASS", "notes": "x"},
                               {"ticker": "BBB", "verdict": "PASS-", "notes": "y"}])
        probs = pl.validate_verdicts(p, diag)
        ok("missing tickers reported", any("DDD" in q and "missing" in q for q in probs))
        pl.append_verdicts(p, [{"ticker": "DDD", "verdict": "FAIL", "notes": ""},
                               {"ticker": "EEE", "verdict": "FAIL", "notes": ""},
                               {"ticker": "EEE", "verdict": "FAIL", "notes": "dup"}])
        probs = pl.validate_verdicts(p, diag)
        ok("duplicate detected", any("EEE" in q and "2 verdicts" in q for q in probs))
        try:
            pl.append_verdicts(p, [{"ticker": "Q", "verdict": "BUY", "notes": ""}])
            ok("bad verdict rejected", False)
        except pl.HuntError:
            ok("bad verdict rejected", True)


def test_append_batch():
    """`append-verdicts --file` is how an unattended review records a batch: its tool
    allowlist cannot cover a free-form shell append. A rejected batch writes nothing, so
    re-running one after a crash cannot double-count a ticker."""
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        p, batch = Path(td) / "verdicts.csv", Path(td) / "verdicts_batch_01.csv"

        def rejected(text: str) -> bool:
            batch.write_text(text, encoding="utf-8")
            before = p.read_text(encoding="utf-8") if p.exists() else None
            try:
                pl.append_batch(p, batch, diag)
                return False
            except pl.HuntError:
                return before == (p.read_text(encoding="utf-8") if p.exists() else None)

        batch.write_text('ticker,verdict,notes\nAAA,PASS,"OK; tight, quiet"\n'
                         'BBB,PASS-,CAV:loose; y\n', encoding="utf-8")
        ok("batch appended", pl.append_batch(p, batch, diag) == 2)
        ok("a quoted comma survives the round trip",
           pl.read_verdicts(p)["AAA"]["notes"] == "OK; tight, quiet")
        ok("re-running a batch is rejected, nothing written",
           rejected("ticker,verdict,notes\nAAA,PASS,OK; again\nDDD,FAIL,DQ:no-base; z\n"))
        ok("a non-candidate is rejected", rejected("ticker,verdict,notes\nCCC,PASS,OK; x\n"))
        ok("a ticker repeated in the batch is rejected",
           rejected("ticker,verdict,notes\nDDD,PASS,OK; x\nDDD,FAIL,DQ:no-base; y\n"))
        ok("a bad verdict is rejected", rejected("ticker,verdict,notes\nDDD,BUY,OK; x\n"))
        ok("a note without a code is rejected", rejected("ticker,verdict,notes\nDDD,FAIL,z\n"))
        ok("a caveat on a FAIL is rejected",
           rejected("ticker,verdict,notes\nDDD,FAIL,CAV:loose; z\n"))
        ok("a batch without the header is rejected", rejected("DDD,PASS,OK; x\n"))
        ok("an empty batch is rejected", rejected(""))
        ok("a missing batch file is rejected",
           _raises(lambda: pl.append_batch(p, Path(td) / "absent.csv", diag)))
        batch.write_text("ticker,verdict,notes\nDDD,FAIL,DQ:expanding; z\n"
                         "EEE,FAIL,DQ:v-shape; w\n", encoding="utf-8")
        pl.append_batch(p, batch, diag)
        ok("batches add up to a clean validation", pl.validate_verdicts(p, diag) == [])


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except pl.HuntError:
        return True


def test_report_builds():
    import json
    from src.stock_screener.hunt.report import build_report
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        diag.to_csv(d / "diagnostics.csv", index=False)
        pl.append_verdicts(d / "verdicts.csv",
                           [{"ticker": t, "verdict": v, "notes": "n"}
                            for t, v in [("AAA", "PASS"), ("BBB", "PASS"),
                                         ("DDD", "PASS-"), ("EEE", "FAIL")]])
        (d / "meta.json").write_text(json.dumps(
            {"scan_time": "2026-08-23 15:50", "regime": {"regime": "RISK-ON",
             "phase2_pct": 30.5}, "n_scanned": 6, "n_passed_template": 6,
             "n_tier_a": 5, "n_eligible": 4, "min_rs": 70}))
        out = build_report(d, min_fund=0)
        html = out.read_text(encoding="utf-8")
        # §6.89: the fixture's step2 holds the four older checks, so F reads out of 4
        ok("F out of the payload's check count", "</b>/4</td>" in html
           and "</b>/8</td>" not in html)
        eight = diag.copy()
        eight["f_max"] = 8
        eight.to_csv(d / "diagnostics.csv", index=False)
        ok("F out of 8 on a scan with the eight checks",
           "</b>/8</td>" in build_report(d, min_fund=6).read_text(encoding="utf-8"))
        diag.to_csv(d / "diagnostics.csv", index=False)
        for frag in ("Weekend Hunt", "In the buy zone", "Approaching pivot",
                     "Volume-confirmed", "Step-2 fundamentals", "Code&nbsp;33", "Full review",
                     "RS line", "Groups among PASS names", "AAA", "EEE"):
            ok(f"report contains {frag!r}", frag in html)


def test_narrative_markdown():
    """The reviewer's narrative.md is rendered by the report's own small Markdown
    renderer: no dependency the Pi image lacks, and the text is escaped first, so a
    verdict note cannot inject markup."""
    from src.stock_screener.hunt.report import md_to_html
    html = md_to_html("# Regime\n\nA **weak** *risk-on* tape with `MU` leading.\n\n"
                      "- first\n- second\n\n1. one\n2) two\n\n"
                      "| Ticker | F |\n|---|---|\n| MU | 6 |\n\n---\n\n"
                      "<script>x</script> & done")
    for frag in ("<h3>Regime</h3>", "<b>weak</b>", "<i>risk-on</i>", "<code>MU</code>",
                 "<ul><li>first</li><li>second</li></ul>", "<ol><li>one</li><li>two</li></ol>",
                 "<th>Ticker</th>", "<td>MU</td><td>6</td>", "<hr>",
                 "&lt;script&gt;x&lt;/script&gt; &amp; done"):
        ok(f"markdown renders {frag!r}", frag in html)
    ok("a lone asterisk is not emphasis", "<i>" not in md_to_html("5 * 3 = 15"))
    ok("empty narrative renders nothing", md_to_html("\n\n") == "")


def test_report_mirror():
    """report.html is the Friday run's deliverable: the narrative under "Reviewer's read",
    the sheets under their verdicts, and a copy of the page with its sheets in the docs
    folder. None of it needs matplotlib, so this runs on the deploy gate too."""
    import json
    from src.stock_screener.hunt import report as rp
    b = _bundle()
    # The report's watchlist audit MUST NOT depend on the watchlist on this machine's disk.
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: ["AAA", "QQQ"]
    try:
        diag = pl.diagnostics(b, pl.candidates(b))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "hunt"
            d.mkdir()
            diag.to_csv(d / "diagnostics.csv", index=False)
            pl.append_verdicts(d / "verdicts.csv",
                               [{"ticker": "AAA", "verdict": "PASS", "notes": "$2M ADV caps at $40k"},
                                {"ticker": "BBB", "verdict": "PASS", "notes": "n"},
                                {"ticker": "DDD", "verdict": "PASS-", "notes": "n"}])
            (d / "meta.json").write_text(json.dumps(
                {"scan_time": "2026-08-23 15:50", "regime": {"regime": "RISK-ON"},
                 "n_scanned": 6, "n_passed_template": 6, "n_tier_a": 5, "n_eligible": 4,
                 "min_rs": 70}))
            st = rp.load_state(d, 0)
            ok("the state's buckets come from pipeline.gates",
               [r["ticker"] for r in st.buckets["buy_zone"]] == ["AAA"]
               and [r["ticker"] for r in st.buckets["approaching"]] == ["BBB"])
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("no narrative, no sheets: neither section is rendered",
               "Reviewer&rsquo;s read" not in html and 'class="sheet"' not in html)

            charts = d / "charts"
            charts.mkdir()
            for name in ("sheet_001.png", "sheet_002.png"):
                (charts / name).write_bytes(b"not a real PNG; only its name matters")
            ok("no index, sheet count off the default size: sheets kept, tickers unknown",
               [tk for _, tk in rp.review_sheets(d, st.diag_rows)] == [None, None])
            (charts / "sheets.json").write_text(json.dumps(
                {"sheet_001.png": ["AAA", "BBB", "DDD"], "sheet_002.png": ["EEE"],
                 "sheet_003.png": ["GONE"]}))
            ok("the index names each sheet's tickers; a sheet missing on disk is dropped",
               [(p.name, tk) for p, tk in rp.review_sheets(d, st.diag_rows)]
               == [("sheet_001.png", ["AAA", "BBB", "DDD"]), ("sheet_002.png", ["EEE"])])
            (d / "narrative.md").write_text("# Read\n\nTwo **names** stand out.\n",
                                            encoding="utf-8")
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("report embeds the narrative and the sheets",
               "Reviewer&rsquo;s read" in html and "<b>names</b>" in html
               and 'src="charts/sheet_001.png"' in html and "Sheet 2 of 2" in html
               and html.count('class="sheet"') == 2)
            ok("an unreviewed name on a sheet reads UNREVIEWED",
               "UNREVIEWED" in html and "KeyError" not in html)

            docs = Path(td) / "docs" / "2026-08-23"
            (docs / "charts").mkdir(parents=True)
            (docs / "charts" / "sheet_009.png").write_bytes(b"old")
            page = rp.mirror_report(d, docs)
            ok("the docs copy is the page plus the sheets it shows, and nothing stale",
               page.read_text(encoding="utf-8") == html
               and sorted(p.name for p in (docs / "charts").iterdir())
               == ["sheet_001.png", "sheet_002.png"])
            try:
                rp.mirror_report(Path(td) / "nowhere", docs)
                ok("mirroring an unbuilt report raises", False)
            except FileNotFoundError:
                ok("mirroring an unbuilt report raises", True)
    finally:
        pl._watchlist_tickers = real_watchlist


def test_load_state_tolerates_gaps():
    """A hunt dir is read on the Pi by the Weekend Hunt page, so the loader MUST accept
    what earlier hunts wrote: an empty ``adv_musd`` cell (the pipeline's None for a dead
    tape) and a diagnostics file from before the eight-check columns existed."""
    import json
    from src.stock_screener.hunt import report as rp
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: []
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "meta.json").write_text(json.dumps({"scan_time": "2026-08-23 15:50",
                                                     "regime": {}, "min_rs": 70}))
            gappy = diag.copy()
            gappy.loc[gappy.ticker == "AAA", "adv_musd"] = None
            gappy.loc[gappy.ticker == "AAA", "max_order_usd"] = None
            gappy.to_csv(d / "diagnostics.csv", index=False)
            st = rp.load_state(d)
            row = next(r for r in st.diag_rows if r["ticker"] == "AAA")
            ok("an empty ADV cell reads as None", row["adv_musd"] is None
               and row["max_order_usd"] is None)
            old = diag.drop(columns=["f_max", "f_code33", "f_fy", "f_est", "f_react",
                                     "stop", "max_order_usd", "full_position_usd",
                                     "size_capped"])
            old.to_csv(d / "diagnostics.csv", index=False)
            st = rp.load_state(d)
            row = st.diag_rows[0]
            ok("a pre-eight-check hunt loads with defaults",
               row["f_max"] == 8 and row["f_code33"] == 0 and row["stop"] is None
               and row["size_capped"] is None and row["full_position_usd"] is None)
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("and still renders a report", "Weekend Hunt" in html)
    finally:
        pl._watchlist_tickers = real_watchlist


_RSS_YAHOO = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Yahoo</title>
<item><title>Acme wins a $2B contract</title><link>https://finance.yahoo.com/a1</link>
<pubDate>Tue, 06 Oct 2026 12:30:04 +0000</pubDate>
<description>&lt;p&gt;Acme &amp;amp; Co signed&lt;/p&gt; a multi-year deal.</description></item>
<item><title>Acme (ACME) moves higher</title><link>https://finance.yahoo.com/a2</link>
<pubDate>Mon, 05 Oct 2026 09:00:00 +0000</pubDate></item>
</channel></rss>"""
_RSS_GOOGLE = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Acme wins a $2B contract - Reuters</title><link>https://news.google.com/g1</link>
<pubDate>Tue, 06 Oct 2026 13:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source>
<description>&lt;a href="x"&gt;Acme wins&lt;/a&gt;</description></item>
<item><title>Why Acme could double - Motley Fool</title><link>https://news.google.com/g2</link>
<pubDate>not a date</pubDate><source url="https://fool.com">Motley Fool</source></item>
</channel></rss>"""


def test_news_feeds():
    """The catalyst read judges from ``news/<ticker>.json`` alone, so the fetcher MUST
    yield a file per ticker whatever the feeds do: a failing feed is an error line, a
    ticker with nothing stays an empty list, and duplicate titles across feeds collapse."""
    import json
    from src.stock_screener.hunt import news as nw
    y = nw.parse_feed(_RSS_YAHOO, "Yahoo Finance")
    ok("yahoo items parse with dates, links and clean summaries",
       [h["title"] for h in y] == ["Acme wins a $2B contract", "Acme (ACME) moves higher"]
       and y[0]["date"] == "2026-10-06" and y[0]["url"] == "https://finance.yahoo.com/a1"
       and y[0]["summary"] == "Acme & Co signed a multi-year deal."
       and y[0]["publisher"] == "Yahoo Finance")
    g = nw.parse_feed(_RSS_GOOGLE, "Google News")
    ok("google items take the publisher from <source> and drop the title suffix",
       g[0]["title"] == "Acme wins a $2B contract" and g[0]["publisher"] == "Reuters"
       and g[1]["date"] == "" and g[1]["publisher"] == "Motley Fool")
    ok("a non-RSS document parses to nothing", nw.parse_feed(b"<html>no</html>", "x") == []
       and nw.parse_feed(b"\x00garbage", "x") == [])

    def fake_fetch(url):
        if "ZZZ" in url:
            raise RuntimeError("feed down")
        return _RSS_GOOGLE if "google" in url else _RSS_YAHOO

    news = nw.fetch_news(["ACME", "ZZZ"], limit=2, fetch=fake_fetch)
    acme = news["ACME"]
    ok("two feeds merge newest first, de-duplicated by title, capped at the limit",
       [h["title"] for h in acme["headlines"]] == ["Acme wins a $2B contract",
                                                   "Acme (ACME) moves higher"]
       and acme["errors"] == [])
    ok("a ticker whose feeds fail keeps an empty list and the errors, no exception",
       news["ZZZ"]["headlines"] == [] and len(news["ZZZ"]["errors"]) == 2)
    with tempfile.TemporaryDirectory() as td:
        paths = nw.write_news(Path(td), news)
        ok("one json per ticker under news/",
           sorted(p.name for p in paths) == ["ACME.json", "ZZZ.json"]
           and json.loads((Path(td) / "news" / "ACME.json").read_text(encoding="utf-8"))
           ["headlines"][0]["title"] == "Acme wins a $2B contract")


def test_report_catalyst_line():
    """The catalyst read is a label beside a PASS name, never a gate: the report shows it
    under the row's notes when ``catalyst.json`` has it and ignores a malformed file."""
    import json
    from src.stock_screener.hunt import report as rp
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: []
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            diag.to_csv(d / "diagnostics.csv", index=False)
            pl.append_verdicts(d / "verdicts.csv",
                               [{"ticker": "AAA", "verdict": "PASS", "notes": "tight"}])
            (d / "meta.json").write_text(json.dumps({"scan_time": "2026-08-23 15:50",
                                                     "regime": {}, "min_rs": 70}))
            (d / "catalyst.json").write_text(json.dumps({
                "aaa": {"category": "contract", "sentiment": "positive",
                        "summary": "A $2B award <reported> Monday.",
                        "sources": [{"title": "t", "publisher": "Reuters",
                                     "date": "2026-10-06", "url": "https://r/1"}]},
                "BBB": "not a dict"}), encoding="utf-8")
            cats = rp.load_catalysts(d)
            ok("catalysts load keyed by upper-case ticker, non-dict entries dropped",
               list(cats) == ["AAA"] and cats["AAA"]["category"] == "contract")
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("the buy-zone row carries the catalyst line, escaped",
               "contract &middot; positive" in html and "&lt;reported&gt;" in html)
            (d / "catalyst.json").write_text("{not json", encoding="utf-8")
            ok("a malformed file reads as no catalysts and the report still builds",
               rp.load_catalysts(d) == {}
               and "contract &middot;" not in rp.build_report(d).read_text(encoding="utf-8"))
            ok("a missing file reads as no catalysts",
               rp.load_catalysts(Path(td) / "nowhere") == {})
    finally:
        pl._watchlist_tickers = real_watchlist


def test_equity_and_full_position():
    """A full position is 5% of the paper equity the Pi saves beside the scan (user
    decision, 2026-10-09). The reviewer had guessed an account of about $100k, so thin
    names were marked PASS- against the wrong size. An old or missing equity reads as
    unknown, never as a stale number."""
    import datetime as dt
    import json
    now = dt.datetime(2026, 10, 10, 9, 0)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "account.json"
        ok("no file: equity unknown", pl.load_equity(f, now) is None)
        f.write_text(json.dumps({"equity": 100000.0, "as_of": "2026-10-09T16:30:00"}))
        ok("a fresh file gives its equity", pl.load_equity(f, now) == 100000.0)
        f.write_text(json.dumps({"equity": 100000.0, "as_of": "2026-10-06T16:30:00"}))
        ok("an equity older than 3 days is unknown", pl.load_equity(f, now) is None)
        f.write_text(json.dumps({"equity": 0, "as_of": "2026-10-09T16:30:00"}))
        ok("a non-positive equity is unknown", pl.load_equity(f, now) is None)
        f.write_text("{oops")
        ok("an unreadable file is unknown", pl.load_equity(f, now) is None)

    b = _bundle()
    cand = pl.candidates(b)
    base = pl.diagnostics(b, cand).set_index("ticker")
    ok("no equity: no full position and no cap flag",
       base["full_position_usd"].isna().all() and base["size_capped"].isna().all())
    cap = float(base.loc["AAA", "max_order_usd"])
    for label, equity, want in (("below", cap / 0.05 - 2000, 0), ("at", cap / 0.05, 0),
                                ("above", cap / 0.05 + 2000, 1)):
        row = pl.diagnostics(b, cand, equity=equity).set_index("ticker").loc["AAA"]
        ok(f"a full position {label} the order ceiling: size_capped={want}",
           int(row["size_capped"]) == want
           and row["full_position_usd"] == round(0.05 * equity))


def test_note_codes():
    """Each verdict note opens with codes from a fixed list, so a verdict that changes
    from one week to the next shows which reason changed."""
    ok("a good PASS", pl.parse_note_codes("PASS", "OK; 12-8-4 legs") == [])
    ok("a good PASS- with two caveats under one prefix",
       pl.parse_note_codes("PASS-", "CAV:loose,no-dryup; 12-9-9 legs, DU 1.1x") == [])
    ok("each caveat with its own prefix", pl.parse_note_codes("PASS-", "CAV:loose,CAV:late") == [])
    ok("a good FAIL", pl.parse_note_codes("FAIL", "DQ:v-shape; straight up") == [])
    ok("no code", pl.parse_note_codes("PASS", "nice base") != [])
    ok("an empty note", pl.parse_note_codes("PASS", "") == ["no code"])
    ok("an unknown code", any("unknown" in q for q in pl.parse_note_codes("FAIL", "DQ:ugly; x")))
    ok("a caveat on a FAIL", any("belongs to PASS-" in q
                                 for q in pl.parse_note_codes("FAIL", "CAV:loose; x")))
    ok("a disqualifier on a PASS-", any("belongs to FAIL" in q
                                       for q in pl.parse_note_codes("PASS-", "DQ:no-base; x")))
    ok("two disqualifiers on a FAIL", any("exactly one" in q for q in
                                          pl.parse_note_codes("FAIL", "DQ:no-base,v-shape; x")))
    ok("text after the semicolon may hold commas and colons",
       pl.parse_note_codes("PASS-", "CAV:thin; ADV $2M, cap: $40k") == [])


def test_compare_verdicts():
    a = {"AAA": {"verdict": "PASS", "notes": "OK"}, "BBB": {"verdict": "PASS-", "notes": "x"},
         "CCC": {"verdict": "FAIL", "notes": "y"}, "DDD": {"verdict": "PASS", "notes": ""}}
    b = {"AAA": {"verdict": "PASS", "notes": "OK"}, "BBB": {"verdict": "FAIL", "notes": "z"},
         "CCC": {"verdict": "FAIL", "notes": "y"}, "EEE": {"verdict": "PASS", "notes": ""}}
    c = pl.compare_verdicts(a, b)
    ok("compare counts the shared names", c["shared"] == 3)
    ok("compare overall agreement", c["agree_pct"] == 66.7)
    ok("compare agreement where either said PASS- or FAIL",
       c["pass_minus_or_fail"] == {"n": 2, "agree_pct": 50.0})
    ok("compare lists the changed name with both verdicts",
       [(x["ticker"], x["a"], x["b"]) for x in c["changed"]] == [("BBB", "PASS-", "FAIL")])
    ok("nothing shared: agreement unknown", pl.compare_verdicts(a, {})["agree_pct"] is None)


# ---- the per-ticker reviewer ---------------------------------------------- #
def _form(**kw) -> dict:
    from src.stock_screener.hunt import reviewer as rv
    f = {"pattern": "vcp", "swings_match": "yes", "right_side": "orderly_tightening",
         "final_area": "tight", "volume": "drying_up", "pivot": "clear",
         "character": "quick_recoveries", "base_count": "first_or_second",
         "swings_seen": [], "sure": True}
    f.update(kw)
    f["evidence"] = {q: f"why {q}" for q in rv.FORM}
    return f


def _facts(**kw) -> dict:
    f = {"swings": [], "legs": [{"from": "A", "to": "B", "depth_pct": 20.0},
                                {"from": "C", "to": "D", "depth_pct": 10.0},
                                {"from": "E", "to": "F", "depth_pct": 5.0}],
         "leg_ratios": [0.5, 0.5], "dryup_ratio": 0.6, "closed_below_200_in_base": False}
    f.update(kw)
    return f


def test_reviewer_form_and_schema():
    from src.stock_screener.hunt import reviewer as rv
    sch = rv.schema()
    ok("the schema asks every form question plus swings, evidence and sure",
       set(sch["required"]) == set(rv.FORM) | {"swings_seen", "evidence", "sure"}
       and all(sch["properties"][q]["enum"] == list(a) for q, a in rv.FORM.items()))
    ok("a full answer validates", rv.validate_form(_form()) == [])
    ok("an answer off the list is caught", rv.validate_form(_form(volume="dry")) != [])
    bad = _form()
    del bad["evidence"]["pivot"]
    ok("missing evidence is caught", rv.validate_form(bad) != [])
    ok("a non-object is caught", rv.validate_form(None) == ["not an object"])
    ok("the prompt hash is stable", rv.prompt_hash() == rv.prompt_hash()
       and len(rv.prompt_hash()) == 12)


def test_reviewer_facts_hide_the_gates():
    """The reviewer judges the base only. RS, F, the quality score, the distance to the
    pivot, days to earnings and dollar volume decide nothing in the verdict, so they are
    never shown to it, and neither is the ticker."""
    from src.stock_screener.hunt import reviewer as rv
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    row = diag.set_index("ticker").loc["AAA"].to_dict()
    facts = rv.fact_sheet(b.result.payloads["AAA"], row)
    ok("swings are lettered peak then trough",
       [(s["label"], s["kind"]) for s in facts["swings"]] == [("A", "peak"), ("B", "trough")])
    ok("legs carry depth, length and volume", facts["legs"][0]["depth_pct"] == 9.5
       and facts["legs"][0]["bars"] == 6 and facts["legs"][0]["volume_x50"] is not None)
    for key in ("rs", "fund", "q", "vs_pivot_pct", "earnings_in", "adv_musd", "max_order_usd",
                "size_capped", "pivot", "close"):
        ok(f"the facts leave out {key}", key not in facts)
    prompt = rv.build_prompt(Path("w.png"), Path("d.png"), facts)
    ok("the prompt names both images and not the ticker",
       "w.png" in prompt and "d.png" in prompt and "AAA" not in prompt)
    ok("the prompt shows the measured legs", "A->B  -9.5%" in prompt)
    ok("an unmeasured value is left out of the prompt",
       "Base depth over the market" not in prompt)


def test_verdict_table():
    from src.stock_screener.hunt import reviewer as rv
    v = rv.verdict_from_form
    ok("a clean form is PASS", v(_form(), _facts(), {})[:2] == ("PASS", ["OK"]))
    ok("closing below the 200-day fails whatever the form says",
       v(_form(), _facts(closed_below_200_in_base=True), {})[:2] == ("FAIL", ["DQ:below-200"]))
    ok("a stop inside one typical day is a bronco", v(_form(), _facts(), {"stop_room": 0.9})[1]
       == ["DQ:bronco"])
    ok("a stop of exactly one typical day is not", v(_form(), _facts(), {"stop_room": 1.0})[0]
       == "PASS")
    for kw, code in (({"pattern": "no_base"}, "DQ:no-base"),
                     ({"right_side": "wider_leg"}, "DQ:expanding"),
                     ({"right_side": "v_shape"}, "DQ:v-shape"),
                     ({"volume": "heavy_selling"}, "DQ:distribution"),
                     ({"character": "wild_swings"}, "DQ:bronco")):
        ok(f"{kw} fails with {code}", v(_form(**kw), _facts(), {})[:2] == ("FAIL", [code]))
    ok("several disqualifiers name the first in order",
       v(_form(pattern="no_base", volume="heavy_selling"), _facts(), {})[1] == ["DQ:no-base"])
    for kw, code in (({"final_area": "loose"}, "CAV:loose"),
                     ({"final_area": "not_formed"}, "CAV:pivot"),
                     ({"pivot": "several"}, "CAV:pivot"), ({"pivot": "none"}, "CAV:pivot"),
                     ({"volume": "mixed"}, "CAV:no-dryup"),
                     ({"base_count": "fourth_or_later"}, "CAV:late")):
        ok(f"{kw} is PASS- with {code}", v(_form(**kw), _facts(), {})[:2] == ("PASS-", [code]))
    ok("a dry-up ratio of exactly 1.0 is no dry-up",
       v(_form(), _facts(dryup_ratio=1.0), {})[1] == ["CAV:no-dryup"])
    ok("0.99 is a dry-up", v(_form(), _facts(dryup_ratio=0.99), {})[0] == "PASS")
    ok("a capped order size is thin", v(_form(), _facts(), {"size_capped": 1})[1] == ["CAV:thin"])
    ok("an unknown order size adds nothing", v(_form(), _facts(), {"size_capped": None})[0]
       == "PASS")
    ok("caveats add up, each once",
       v(_form(final_area="not_formed", pivot="none", volume="mixed"), _facts(dryup_ratio=1.2),
         {"size_capped": 1})[1] == ["CAV:pivot", "CAV:no-dryup", "CAV:thin"])
    ok("swings and character grinding change nothing",
       v(_form(swings_match="no", character="grinding"), _facts(), {})[0] == "PASS")


def test_reviewer_votes_and_checks():
    """Each question takes the majority of a ticker's answers, a three-way split takes the
    answer that weighs most against the base, and anything the user should look at is
    listed."""
    from src.stock_screener.hunt import reviewer as rv
    ok("two identical answers are settled", rv.settled([_form(), _form()]))
    ok("one differing question is not", not rv.settled([_form(), _form(pivot="several")]))
    ok("one answer is not", not rv.settled([_form()]))
    f, sure = rv.combine([_form(volume="mixed"), _form(volume="drying_up"),
                          _form(volume="mixed")])
    ok("the majority answer wins", f["volume"] == "mixed" and sure)
    f, _ = rv.combine([_form(volume="mixed"), _form(volume="drying_up"),
                       _form(volume="heavy_selling")])
    ok("a three-way split takes the worst answer", f["volume"] == "heavy_selling")
    ok("evidence comes from a vote that gave the chosen answer",
       f["evidence"]["volume"] == "why volume")

    d = rv.decide([_form()] * 3, _facts(), {})
    ok("unanimous and sure: nothing to check", d["needs_check"] == [] and d["verdict"] == "PASS")
    d = rv.decide([_form(), _form(), _form(right_side="v_shape")], _facts(), {})
    ok("one dissenting FAIL is listed as a split",
       d["verdict"] == "PASS" and d["needs_check"] == ["answers split FAIL/PASS"])
    d = rv.decide([_form(), _form(sure=False), _form()], _facts(), {})
    ok("one unsure answer is listed", "unsure" in d["needs_check"])
    d = rv.decide([_form()], _facts(), {}, wanted=3)
    ok("too few answers are listed", d["needs_check"] == ["only 1 of 3 answers"])
    def legs(*depths):
        return _facts(legs=[{"depth_pct": x} for x in depths])

    d = rv.decide([_form()] * 3, legs(20.0, 10.0, 12.0), {})
    ok("tightening against a measured leg 1.2x the one before is a conflict",
       any("clearly deeper than the one before" in c for c in d["needs_check"]))
    ok("a leg exactly 1.10x the one before is still tightening",
       rv.conflicts(_form(), legs(20.0, 10.0, 11.0)) == [])
    d = rv.decide([_form(right_side="wider_leg")] * 3, _facts(), {})
    ok("a wider leg against shrinking measured legs is a conflict",
       any("no measured leg is clearly deeper" in c for c in d["needs_check"]))
    ok("so is a wider leg against legs that barely shrink (0.99x)",
       rv.conflicts(_form(right_side="wider_leg"), legs(7.9, 7.8)) != [])
    ok("a wider leg against a leg 1.2x the one before is not",
       rv.conflicts(_form(right_side="wider_leg"), legs(10.0, 12.0)) == [])
    d = rv.decide([_form()] * 3, _facts(dryup_ratio=1.3), {})
    ok("drying up against a dry-up ratio over 1 is a conflict",
       any("1.30x its average" in c for c in d["needs_check"]))
    for fm, fc, row in ((_form(), _facts(), {}),
                        (_form(volume="mixed", pivot="several"), _facts(), {"size_capped": 1}),
                        (_form(right_side="v_shape"), _facts(), {}),
                        (_form(), _facts(closed_below_200_in_base=True), {})):
        d = rv.decide([fm, fm, dict(fm, sure=False)], fc, row)
        ok(f"the {d['verdict']} note passes the code check",
           pl.parse_note_codes(d["verdict"], d["notes"]) == [] and "Check: unsure" in d["notes"])


def test_reviewer_measures_named_swings():
    """When the reviewer says the lettered points are wrong, it names its own dates and
    the code measures the legs from them."""
    from src.stock_screener.hunt import reviewer as rv
    idx = pd.bdate_range("2026-06-01", periods=30)
    hi = np.full(30, 100.0)
    lo = np.full(30, 99.0)
    hi[5], lo[10], hi[15], lo[20] = 110.0, 88.0, 108.0, 99.0 - 1.0
    df = pd.DataFrame({"High": hi, "Low": lo, "Close": lo + 0.5}, index=idx)
    pts = [{"date": idx[4].strftime("%Y-%m-%d"), "kind": "peak"},
           {"date": idx[11].strftime("%Y-%m-%d"), "kind": "trough"},
           {"date": idx[15].strftime("%Y-%m-%d"), "kind": "peak"},
           {"date": idx[20].strftime("%Y-%m-%d"), "kind": "trough"},
           {"date": "not a date", "kind": "peak"}, {"date": "2030-01-01", "kind": "peak"}]
    legs = rv.measure_swings(df, pts)
    ok("a named date snaps to the extreme within two bars",
       legs[0]["peak_date"] == idx[5].strftime("%Y-%m-%d")
       and legs[0]["trough_date"] == idx[10].strftime("%Y-%m-%d"))
    ok("depths come from the snapped highs and lows",
       [lg["depth_pct"] for lg in legs] == [20.0, 9.3])
    ok("an unreadable or outside date is dropped", len(legs) == 2)
    form = _form(swings_match="no", swings_seen=pts[:4])
    ok("conflicts use the re-measured legs",
       rv.conflicts(form, _facts(legs=[{"depth_pct": 5.0}, {"depth_pct": 9.0}]), df) == [])


def _review_folder(td: Path):
    """A hunt folder with diagnostics and each ticker's review files, as review-charts
    leaves it (the images are stand-ins: only the caller would read them)."""
    import json
    from src.stock_screener.hunt import reviewer as rv
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    for r in diag.to_dict("records"):
        weekly, daily, facts = rv.review_paths(td, r["ticker"])
        weekly.parent.mkdir(parents=True, exist_ok=True)
        weekly.write_bytes(b"png")
        daily.write_bytes(b"png")
        facts.write_text(json.dumps(rv.fact_sheet(b.result.payloads[r["ticker"]], r)))
    return diag


def test_run_review():
    """The review loop asks each ticker until it has its answers, records every answer
    as it arrives so a rerun resumes, and writes one coded verdict per ticker."""
    import json
    from src.stock_screener.hunt import reviewer as rv
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        diag = _review_folder(d)
        (d / "review" / "BBB_daily.png").unlink()
        ok("review refuses a folder missing a review chart",
           _raises(lambda: rv.run_review(d, diag, lambda p, s: {}, log=lambda m: None)))

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        diag = _review_folder(d)
        bbb = rv.review_paths(d, "BBB")[2]
        bbb.write_text(json.dumps({**json.loads(bbb.read_text()),
                                   "closed_below_200_in_base": True}))
        script = {"AAA": [_form(base_count="third"), _form(), _form()],
                  "DDD": [_form(), _form()],
                  "EEE": [None, {"pattern": "vcp"}, _form(), _form(base_count="third"),
                          None, None]}
        calls = []

        def caller(prompt, schema):
            t = re.search(r"(\w+)_weekly\.png", prompt).group(1)
            n = calls.count(t)
            calls.append(t)
            form = script[t][n]
            if form is None:
                return {"form": None, "error": "boom"}
            return {"form": form, "model": "m", "cost_usd": 0.1}

        out = rv.run_review(d, diag, caller, votes=3, jobs=1, log=lambda m: None)
        lines = (d / "review" / rv.VOTES_FILE).read_text().splitlines()
        verdicts = pl.read_verdicts(d / "verdicts.csv")
        ok("a name a measurement fails is not asked and FAILs with its code",
           "BBB" not in calls and out["measured"] == ["BBB"]
           and verdicts["BBB"]["verdict"] == "FAIL"
           and verdicts["BBB"]["notes"].startswith("DQ:below-200;"))
        ok("two answers that agree on every question settle a name",
           calls.count("DDD") == 2)
        ok("two answers that differ get a third", calls.count("AAA") == 3)
        ok("failed calls are retried once and recorded with their error",
           calls.count("EEE") == 6 and len(lines) == 9
           and sum(1 for x in lines if json.loads(x)["error"]) == 2)
        ok("a name short of an answer is listed for a check",
           out["needs_check"]["EEE"] == ["only 2 of 3 answers"])
        ok("a settled name is not short, and a measured contradiction is listed",
           out["needs_check"]["DDD"] == ["drying up, but the final area trades 1.01x its average"]
           and "AAA" not in out["needs_check"])
        ok("the counts include the measured FAIL",
           out["verdicts"] == {"PASS": 2, "PASS-": 1, "FAIL": 1})
        ok("one verdict per ticker, valid and coded",
           pl.validate_verdicts(d / "verdicts.csv", diag) == []
           and all(pl.parse_note_codes(v["verdict"], v["notes"]) == []
                   for v in verdicts.values()))
        form = rv.read_labels(d / "review" / rv.FORM_FILE)
        ok("form.csv holds the combined answers of the names asked",
           set(form) == {"AAA", "DDD", "EEE"} and form["AAA"]["base_count"] == "first_or_second")

        calls.clear()
        out2 = rv.run_review(d, diag, caller, votes=3, jobs=2, log=lambda m: None)
        ok("a rerun asks nothing more and writes no second verdict",
           calls == [] and pl.validate_verdicts(d / "verdicts.csv", diag) == []
           and out2["no_answer"] == [])

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        diag = _review_folder(d)
        out = rv.run_review(d, diag, lambda p, s: {"form": None, "error": "down"},
                            votes=2, jobs=2, log=lambda m: None)
        ok("no answers at all: no verdicts, every ticker listed",
           sorted(out["no_answer"]) == sorted(diag["ticker"])
           and pl.read_verdicts(d / "verdicts.csv") == {})


def _rules_payloads(b):
    """The bundle's payloads with the reads the rules answer from, as a scan with the
    current detector stores them: AAA clean, DDD with an earlier wider swing, EEE with a
    loose final area."""
    out = {}
    for t, p in b.result.payloads.items():
        close = float(p["df"]["Close"].iloc[-1])
        v = {**p["vcp"], "contraction_count": 2, "final_area": "tight", "area_bars": 6,
             "zz_legs": [{"drawdown_pct": 9.5}, {"drawdown_pct": 4.0}],
             "pivot_price": close * 1.05, "area_high": close * 1.04, "median_tr_pct": 2.0,
             "recoveries": [], "swings_disagree": t == "DDD", "v_shape": None}
        if t == "EEE":
            v["final_area"] = "loose"
        out[t] = {**p, "vcp": v}
    return out


def test_run_rules_review():
    """The rules answer every chart's form from numbers: one answer per ticker, no call,
    the same verdict table and codes as Claude's answers, and a rerun adds nothing."""
    import json
    from src.stock_screener.hunt import reviewer as rv
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    diag.loc[diag.ticker == "BBB", "stop_room"] = 0.5
    payloads = _rules_payloads(b)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        out = rv.run_rules_review(d, diag, payloads, log=lambda m: None)
        verdicts = pl.read_verdicts(d / "verdicts.csv")
        ok("a name a measurement fails gets its FAIL and no answer",
           out["measured"] == ["BBB"] and verdicts["BBB"]["verdict"] == "FAIL"
           and verdicts["BBB"]["notes"].startswith("DQ:bronco;"))
        ok("a loose final area is PASS- with its caveat",
           verdicts["EEE"]["verdict"] == "PASS-"
           and verdicts["EEE"]["notes"].startswith("CAV:loose"))
        ok("an earlier wider swing sends the name to the user and nothing else does",
           list(out["needs_check"]) == ["DDD"] and out["no_answer"] == [])
        ok("one verdict per ticker, valid and coded",
           pl.validate_verdicts(d / "verdicts.csv", diag) == []
           and all(pl.parse_note_codes(v["verdict"], v["notes"]) == []
                   for v in verdicts.values()))
        lines = (d / "review" / rv.VOTES_FILE).read_text().splitlines()
        ok("one recorded answer per asked ticker, from the rules, at no cost",
           len(lines) == 3 and all(json.loads(x)["model"] == rv.RULES_MODEL
                                   and json.loads(x)["cost_usd"] == 0.0 for x in lines)
           and set(rv.read_votes(d)) == {"AAA", "DDD", "EEE"})
        form = rv.read_labels(d / "review" / rv.FORM_FILE)
        ok("form.csv holds the answers in the form the labels are scored against",
           set(form) == {"AAA", "DDD", "EEE"} and form["AAA"]["base_count"] == "cant_tell")
        ok("each answered ticker's facts are kept",
           json.loads(rv.review_paths(d, "AAA")[2].read_text())["legs"][0]["depth_pct"] == 9.5)

        before = ((d / "verdicts.csv").read_text(), (d / "review" / rv.FORM_FILE).read_text())
        rv.run_rules_review(d, diag, payloads, log=lambda m: None)
        ok("a rerun writes no new answer or verdict",
           len((d / "review" / rv.VOTES_FILE).read_text().splitlines()) == 3
           and ((d / "verdicts.csv").read_text(),
                (d / "review" / rv.FORM_FILE).read_text()) == before)
        ok("a candidate the scan no longer holds is refused",
           _raises(lambda: rv.run_rules_review(d, diag, {"AAA": payloads["AAA"]},
                                               log=lambda m: None)))


def test_rules_hash_and_scan_read():
    """The rules record which numbers decided them, and a scan saved before the detector
    returned its reads is re-read from its own prices."""
    from src.stock_screener.cockpit import vcp
    from src.stock_screener.hunt import reviewer as rv
    h = rv.rules_hash()
    ok("the rules hash is stable", h == rv.rules_hash() and len(h) == 12)
    old = vcp.AREA_RANGE_PCT
    vcp.AREA_RANGE_PCT = 0.07
    try:
        ok("changing a number the rules read changes the hash", rv.rules_hash() != h)
    finally:
        vcp.AREA_RANGE_PCT = old
    p = _bundle().result.payloads["AAA"]
    ok("an old payload is re-read with the reads", "final_area" in rv.scan_read(p))
    v = {"final_area": "tight"}
    ok("a current payload is used as stored", rv.scan_read({**p, "vcp": v}) is v)
    names = [f"T{i}" for i in range(10)]
    pick = rv.label_sample(names, 4, "2026-10-18")
    ok("the label sample is seeded and keeps the list's order",
       pick == rv.label_sample(names, 4, "2026-10-18") and len(pick) == 4
       and pick == [t for t in names if t in pick])
    ok("no sample size means every name", rv.label_sample(names, 0, "x") == names)


def test_labels_and_score():
    """Your own answers, in the same form, are how the reviewer is measured."""
    from src.stock_screener.hunt import reviewer as rv
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "labels.csv"
        path.write_text("ticker,scan_date,verdict,volume\nAAA,2026-10-16,,\nBBB,,FAIL,mixed\n")
        ok("blank answers are dropped and columns off the form are ignored",
           rv.read_labels(path) == {"AAA": {"ticker": "AAA"},
                                    "BBB": {"ticker": "BBB", "verdict": "FAIL",
                                            "volume": "mixed"}})
        path.write_text("ticker,verdict,volume\nAAA,PASS,dry\n")
        ok("an answer off the list is refused", _raises(lambda: rv.read_labels(path)))
        path.write_text("ticker,verdict\nAAA,BUY\n")
        ok("a bad verdict is refused", _raises(lambda: rv.read_labels(path)))
    mine = {"A": {"verdict": "PASS", "volume": "drying_up"},
            "B": {"verdict": "FAIL", "volume": "mixed"},
            "C": {"verdict": "PASS-"}, "D": {"verdict": "PASS"}}
    theirs = {"A": {"verdict": "PASS", "volume": "drying_up"},
              "B": {"verdict": "PASS", "volume": "drying_up"},
              "C": {"verdict": "PASS-", "volume": "mixed"}, "D": {"verdict": "FAIL"}}
    sc = rv.score(mine, theirs)
    ok("verdict agreement over the names both labelled",
       sc["questions"]["verdict"] == {"n": 4, "agree_pct": 50.0})
    ok("a question counts only names both answered",
       sc["questions"]["volume"] == {"n": 2, "agree_pct": 50.0})
    ok("an unanswered question has no agreement",
       sc["questions"]["pivot"] == {"n": 0, "agree_pct": None})
    ok("false PASS and missed PASS are named",
       sc["verdict"]["false_pass"] == ["B"] and sc["verdict"]["missed_pass"] == ["D"])
    ok("the confusion table counts mine -> theirs",
       sc["verdict"]["confusion"]["FAIL"]["PASS"] == 1
       and sc["verdict"]["confusion"]["PASS"]["PASS"] == 1)
    ok("kappa is below the raw agreement", sc["verdict"]["kappa"] == 0.2)
    ok("perfect agreement is kappa 1", rv.score(mine, mine)["verdict"]["kappa"] == 1.0)
    ok("a setup is PASS or PASS-, scored with two classes",
       sc["setup"]["mine"] == 3 and sc["setup"]["missed_setup"] == ["D"]
       and sc["setup"]["false_setup"] == ["B"])
    ok("two-class kappa is below zero when the misses outweigh chance",
       sc["setup"]["kappa"] == -0.333)
    all_fail = {t: {"verdict": "FAIL"} for t in mine}
    ok("kappa is None when chance alone predicts every name",
       rv.score(all_fail, all_fail)["setup"]["kappa"] is None)
    pm = rv.pass_mark(sc)
    ok("the pass mark fails a low kappa and a third of setups missed",
       pm["result"] == "fail" and pm["missed_setup_pct"] == 33.3 and pm["kappa"] == 0.2)
    ok("perfect agreement passes", rv.pass_mark(rv.score(mine, mine))["result"] == "pass")
    edge = {"verdict": {"kappa": 0.4}, "setup": {"mine": 20, "missed_setup": ["X"] * 3}}
    ok("the pass mark's edges count: kappa 0.4 and 15% missed pass",
       rv.pass_mark(edge)["result"] == "pass")
    edge["setup"]["missed_setup"] = ["X"] * 4
    ok("16 of 20 kept, 20% missed, fails", rv.pass_mark(edge)["result"] == "fail")
    ok("no setups is inconclusive",
       rv.pass_mark(rv.score(all_fail, all_fail))["result"] == "inconclusive")


def test_payload_from_frame_matches_scan():
    """§6.113: the hand benchmark re-reads frozen frames with a second copy of the scan's
    per-ticker steps. It MUST give what ``screen_universe`` gives, or a score would measure
    the copy instead of the detector."""
    from src.stock_screener.backtest_daily.synthetic_provider import make_synthetic
    from src.stock_screener.cockpit.scan import screen_universe
    data = make_synthetic(seed=7)
    n, same = 0, True
    for idx in (350, 420):
        t = data.price.calendar()[idx]
        prices = {data.price.ticker(p): data.price.prices(p).loc[:t]
                  for p in data.winners + data.losers + data.late}
        prices = {k: v for k, v in prices.items() if len(v) >= 200}
        res = screen_universe(list(prices), prices, data.price.spy().loc[:t])
        for c in res.candidates.to_dict("records"):
            p = res.payloads[c["ticker"]]
            row, new = pl.payload_from_frame(c["ticker"], p["df"], int(c["rs"]))
            n += 1
            same &= (row["tier"] == c["tier"] and row["pivot"] == c["pivot"]
                     and row["stop"] == c["stop"]
                     and new["vcp"]["contractions"] == p["vcp"]["contractions"]
                     and new["levels"]["buy_zone"] == p["levels"]["buy_zone"]
                     and new["dryup"] == p["dryup"])
    ok(f"a frame alone gives the scan's tier, legs and levels ({n} passers)", n >= 5 and same)
    ok("too short a frame is refused",
       _raises(lambda: pl.payload_from_frame("X", prices[next(iter(prices))].tail(150), 80)))


def _bench_bundles():
    """Two scans a session apart: the second is ``_bundle()`` cut one bar earlier."""
    b = _bundle()
    early = _bundle()
    for p in early.result.payloads.values():
        p["df"] = p["df"].iloc[:-1]
    return b, early


def test_bench_add_and_draw():
    """§6.113: labelled names join the benchmark with their frames; new names are drawn
    once each across weeks, blank and blind to the tier."""
    from src.stock_screener.hunt import bench as bn
    from src.stock_screener.hunt import reviewer as rv
    b, early = _bench_bundles()
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td) / "bench"
        labels = Path(td) / "labels.csv"
        labels.write_text("ticker,tier,verdict\nAAA,A,PASS-\nBBB,B,FAIL\n")
        bn.add(bench, b, labels, source="test")
        ok("bench-add keeps the answers and drops the tier column",
           bn.read_bench_labels(bench) == {"AAA": {"ticker": "AAA", "verdict": "PASS-"},
                                           "BBB": {"ticker": "BBB", "verdict": "FAIL"}})
        frame = pd.read_parquet(bn.frame_path(bench, bn.session(b), "AAA"))
        ok("bench-add freezes the frame as the scan held it",
           frame.equals(b.result.payloads["AAA"]["df"]))
        ok("a name already in the benchmark is refused",
           _raises(lambda: bn.add(bench, b, labels, source="test")))
        labels.write_text("ticker,verdict\nAAA,FAIL\n")
        ok("--skip-known leaves it out and keeps the first answer",
           bn.add(bench, b, labels, source="test", skip_known=True) == []
           and bn.read_bench_labels(bench)["AAA"]["verdict"] == "PASS-")

        real = pl.payload_from_frame
        pl.payload_from_frame = lambda t, df, rs, old=None: (
            {"ticker": t, "tier": "A", "rs": rs, "vcp_quality": 50.0, "fund_score": 0},
            {**(old or {}), "df": df})
        try:
            ok("a pool smaller than the draw stops before writing anything",
               _raises(lambda: bn.draw(bench, [b, early], 2, "s", source="test"))
               and len(bn.read_manifest(bench)) == 2)
            drawn, _, pools = bn.draw(bench, [b, early], 1, "s", source="test")
        finally:
            pl.payload_from_frame = real
        first = rv.label_sample(["ZZZ", "DDD", "EEE"], 1, f"s:{bn.session(early)}")[0]
        man = bn.read_manifest(bench)
        ok("the older scan draws first, with its own seed",
           list(drawn["ticker"])[0] == first and list(drawn["scan_date"])[0] == bn.session(early))
        ok("each name once: none already in the benchmark, none twice, RS under 70 left out",
           len(set(man["ticker"])) == 4 and "CCC" not in set(man["ticker"])
           and pools == {bn.session(early): 3, bn.session(b): 2})
        rows = bn.read_bench_labels(bench)
        ok("drawn names are blank in labels.csv, with no tier column",
           all(rows[t] == {"ticker": t} for t in drawn["ticker"])
           and "tier" not in (bench / "labels.csv").read_text().splitlines()[0])


def _cli():
    """The hunt CLI, or None in the Pi image, which carries neither it nor matplotlib."""
    try:
        from src.stock_screener.hunt import charts  # noqa: F401
    except ImportError:
        print("  SKIP  hunt CLI (no matplotlib)")
        return None
    from src.stock_screener.hunt import __main__ as cli
    return cli


def test_bench_score_command():
    """§6.113: bench-score re-reads every frozen frame with today's code, reviews it with
    the rules and scores the user's answers; a folder that holds a review is not reused."""
    import json
    cli = _cli()
    if cli is None:
        return
    from src.stock_screener.hunt import bench as bn
    b, _ = _bench_bundles()
    saved = pl.HUNT_DIR, pl._watchlist_tickers
    with tempfile.TemporaryDirectory() as td:
        pl.HUNT_DIR = Path(td) / "hunt"
        pl._watchlist_tickers = lambda: []
        try:
            bench = Path(td) / "bench"
            labels = Path(td) / "labels.csv"
            labels.write_text("ticker,verdict\nAAA,PASS-\nBBB,FAIL\nDDD,\n")
            bn.add(bench, b, labels, source="test")
            rc = cli.main(["bench-score", "--date", "s1", "--bench", str(bench)])
            out = json.loads((pl.HUNT_DIR / "s1" / "bench_score.json").read_text())
            now = {r["ticker"]: r["tier"] for r in bn.rebuild(bench)[0].to_dict("records")}
            ok("bench-score reviews every name and scores the labelled ones",
               rc == 0 and out["names"] == 3 and out["labelled"] == 2
               and out["verdict"]["n"] == 2 and "kappa" in out["setup"])
            ok("setups are listed under the tier the detector gives them now",
               out["setups_by_tier_now"] == {now["AAA"]: ["AAA"]})
            ok("the score carries the pass mark",
               out["pass_mark"]["result"] in ("pass", "fail", "inconclusive")
               and out["pass_mark"]["setups"] == 1)
            ok("a folder that holds a review is not reused",
               cli.main(["bench-score", "--date", "s1", "--bench", str(bench)]) == 2)
        finally:
            pl.HUNT_DIR, pl._watchlist_tickers = saved


def _overlay(path: Path, rows: list) -> Path:
    from src.stock_screener.hunt import bench as bn
    bn.write_rows(path, bn.OVERLAY_COLUMNS, rows)
    return path


def test_bench_merge_answers():
    """§6.114: the Hand Bench page's overlays fold into labels.csv in place, row order and
    columns kept; the newest answer wins a conflict; a name outside the benchmark stops
    the merge before anything is written; merged overlays end up empty."""
    from src.stock_screener.hunt import bench as bn
    b, _ = _bench_bundles()
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td) / "bench"
        labels = Path(td) / "labels.csv"
        labels.write_text("ticker,verdict\nAAA,PASS-\nBBB,FAIL\nDDD,\n")
        bn.add(bench, b, labels, source="test")
        date = bn.session(b)
        before = (bench / "labels.csv").read_text()
        o1 = _overlay(Path(td) / "o1.csv", [
            {"ticker": "DDD", "scan_date": date, "verdict": "PASS", "pattern": "vcp",
             "labelled_at": "2026-11-01T10:00:00+00:00"},
            {"ticker": "AAA", "scan_date": date, "verdict": "FAIL",
             "labelled_at": "2026-11-01T10:00:00+00:00"}])
        o2 = _overlay(Path(td) / "o2.csv", [
            {"ticker": "DDD", "scan_date": date, "verdict": "FAIL",
             "labelled_at": "2026-11-02T10:00:00+00:00"},
            {"ticker": "BBB", "scan_date": date, "verdict": "FAIL",
             "labelled_at": "2026-11-02T10:00:00+00:00"}])
        out = bn.merge_answers(bench, [o1, o2, Path(td) / "missing.csv"])
        ok("the newest answer wins and the conflict is reported",
           out["merged"] == ["AAA", "DDD"] and out["unchanged"] == ["BBB"]
           and out["conflicts"] == [{"ticker": "DDD", "kept": str(o2), "dropped": str(o1)}]
           and out["files"] == {str(o1): 2, str(o2): 2})
        after = (bench / "labels.csv").read_text().splitlines()
        ok("labels.csv keeps its header and row order, only the answers change",
           after[0] == before.splitlines()[0]
           and [r.split(",")[0] for r in after] == [r.split(",")[0] for r in before.splitlines()]
           and bn.read_bench_labels(bench) == {
               "AAA": {"ticker": "AAA", "verdict": "FAIL"},
               "BBB": {"ticker": "BBB", "verdict": "FAIL"},
               "DDD": {"ticker": "DDD", "verdict": "FAIL"}})
        ok("merged overlays are emptied to their header",
           bn.read_label_rows(o1) == [] and bn.read_label_rows(o2) == []
           and o1.read_text().startswith("ticker,scan_date,verdict"))
        kept = (bench / "labels.csv").read_text()
        o3 = _overlay(Path(td) / "o3.csv", [
            {"ticker": "QQQ", "scan_date": date, "verdict": "PASS", "labelled_at": ""}])
        o4 = _overlay(Path(td) / "o4.csv", [
            {"ticker": "AAA", "scan_date": "1999-01-01", "verdict": "PASS", "labelled_at": ""}])
        for o in (o3, o4):
            try:
                bn.merge_answers(bench, [o])
                ok(f"{o.name} is refused", False)
            except pl.HuntError:
                pass
        ok("a refused merge writes nothing",
           (bench / "labels.csv").read_text() == kept and len(bn.read_label_rows(o3)) == 1)


def test_bench_merge_command():
    """§6.114: bench-merge takes the overlays on the command line."""
    import json
    cli = _cli()
    if cli is None:
        return
    from src.stock_screener.hunt import bench as bn
    b, _ = _bench_bundles()
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td) / "bench"
        labels = Path(td) / "labels.csv"
        labels.write_text("ticker,verdict\nAAA,PASS-\nBBB,\n")
        bn.add(bench, b, labels, source="test")
        o = _overlay(Path(td) / "o.csv", [
            {"ticker": "BBB", "scan_date": bn.session(b), "verdict": "PASS", "labelled_at": ""}])
        rc = cli.main(["bench-merge", "--answers", str(o), "--bench", str(bench)])
        ok("bench-merge folds the overlay in",
           rc == 0 and bn.read_bench_labels(bench)["BBB"] == {"ticker": "BBB", "verdict": "PASS"})


def _sl_diag(rows: list) -> pd.DataFrame:
    """A hand-built diagnostics frame: each row ``(ticker, vs_pivot_pct, rs)`` plus any
    overrides in a fourth dict."""
    out = []
    for r in rows:
        t, vs, rs = r[:3]
        out.append({"ticker": t, "vs_pivot_pct": vs, "rs": rs, "pivot": 100.0, "n_legs": 3,
                    "earnings_in": 60, **(r[3] if len(r) > 3 else {})})
    return pd.DataFrame(out)


def test_shortlist_reasons():
    """Plan 2026-11-30 §3.6: each reason a name is left out, at its boundaries."""
    import datetime as dt
    from src.stock_screener.hunt import shortlist as sh
    today = dt.date(2026, 10, 23)
    diag = _sl_diag([
        ("AT5", 5.0, 80), ("OVER5", 5.01, 80), ("ATM5", -5.0, 80), ("UNDER5", -5.01, 80),
        ("NOPIV", None, 80), ("E21", 1.0, 80, {"earnings_in": 21}),
        ("E22", 1.0, 80, {"earnings_in": 22}), ("B200", 6.0, 80),
        ("SEEN", 0.5, 80, {"pivot": 100.5}), ("DRIFT", 0.5, 80, {"pivot": 100.51}),
        ("LEGS", 0.5, 80, {"n_legs": 4}), ("OLDNO", 0.5, 80), ("FRESHNO", 0.5, 80),
        ("YES", 0.5, 80)])

    def no(t, days, pivot=100.0, legs=3, decision="no"):
        when = (today - dt.timedelta(days=days)).isoformat()
        return {"ticker": t, "hunt_date": when, "decision": decision, "pivot": pivot,
                "n_legs": legs, "decided_at": when}
    decisions = pd.DataFrame([no("SEEN", 7), no("DRIFT", 7), no("LEGS", 7),
                              no("OLDNO", 7 * sh.NO_EXPIRY_WEEKS), no("FRESHNO", 55),
                              no("YES", 7, decision="yes")], columns=sh.DECISION_COLUMNS)
    sl = sh.shortlist(diag, {"B200": True, "AT5": False}, decisions, today=today)
    why = dict(zip(sl["ticker"], sl["reason"]))
    ok("exactly +5% is in the buy zone, just over is past",
       why["AT5"] == "" and why["OVER5"] == "past")
    ok("exactly -5% is close enough, just under or no pivot is below",
       why["ATM5"] == "" and why["UNDER5"] == "below" and why["NOPIV"] == "below")
    ok("earnings in 21 days is left out, in 22 days is not",
       why["E21"] == "earnings" and why["E22"] == "")
    ok("§6.130: below-200 hides a name, before past", why["B200"] == "measured")
    ok("a No on a pivot 0.5% away hides the name; 0.51% or a new leg count does not",
       why["SEEN"] == "seen" and why["DRIFT"] == "" and why["LEGS"] == "")
    ok("a No expires after NO_EXPIRY_WEEKS; a Yes never hides",
       why["OLDNO"] == "" and why["FRESHNO"] == "seen" and why["YES"] == "")
    ok("shown names come first, ranked by distance to the pivot",
       list(sl["shown"])[:int(sl["shown"].sum())] == [1] * int(sl["shown"].sum())
       and sl[sl["shown"] == 1]["rank"].tolist() == list(range(1, int(sl["shown"].sum()) + 1))
       and set(sl.columns) == set(sh.SHORTLIST_COLUMNS))


def test_shortlist_cap():
    """§6.130: with no limit every eligible name is shown, ranked by distance to the pivot
    and then RS; with a limit set, the rest are ``cap``."""
    from src.stock_screener.hunt import shortlist as sh
    rows = [(f"N{i:02d}", round(i * 0.1, 1), 80) for i in range(24)]
    rows += [("TLO", 2.4, 80), ("THI", -2.4, 90)]
    rows += [(f"F{i}", 3.0 + i * 0.1, 99) for i in range(4)]
    sl = sh.shortlist(_sl_diag(rows))
    rank = dict(zip(sl["ticker"], sl["rank"]))
    ok("no limit: all 30 eligible names are shown",
       sh.WEEKLY_CAP is None and int(sl["shown"].sum()) == 30)
    ok("a tie on distance goes to the higher RS", rank["THI"] == 25 and rank["TLO"] == 26)
    saved = sh.WEEKLY_CAP
    sh.WEEKLY_CAP = 25
    try:
        why = dict(zip(*[sh.shortlist(_sl_diag(rows))[c] for c in ("ticker", "reason")]))
    finally:
        sh.WEEKLY_CAP = saved
    ok("with a limit of 25, 30 eligible names give 5 cap and the tie stays with RS",
       list(why.values()).count("cap") == 5 and why["THI"] == "" and why["TLO"] == "cap")


def test_area_drift():
    """Plan 2026-11-30 §3.6: the final area's drift flag on flat, sliding and unformed
    areas; the area ends before the breakout bar."""
    from src.stock_screener.hunt import shortlist as sh
    idx = pd.bdate_range("2026-10-01", periods=8)

    def frame(closes):
        c = pd.Series(closes, index=idx[:len(closes)], dtype=float)
        return pd.DataFrame({"High": c + 0.5, "Low": c - 0.5, "Close": c})
    flat = frame([100, 100, 100, 101, 100, 101, 100, 100.5])
    slide = frame([106, 106, 106, 105, 104, 103, 102, 100])
    jump = frame([106, 105, 104, 103, 102, 100, 112])
    area = {"final_area": "tight", "area_bars": 5}
    ok("a flat area is pausing", sh.area_drift(flat, area) == "pausing")
    ok("a sliding area is drifting", sh.area_drift(slide, area) == "drifting")
    ok("no area is not formed",
       sh.area_drift(slide, {"final_area": "not_formed"}) == "not_formed"
       and sh.area_drift(slide, None) == "not_formed")
    ok("the area ends before the breakout bar",
       sh.area_drift(jump, {**area, "breakout_bar_date": idx[6]}) == "drifting"
       and sh.area_drift(jump, area) == "pausing")


def test_shortlist_labels_and_score():
    """Plan 2026-11-30 §3.6: the benchmark join leaves out hand picks and other scans;
    the score gives Yes rates, misses and coverage."""
    from src.stock_screener.hunt import shortlist as sh
    sl = pd.DataFrame({"ticker": ["A", "B", "C", "D", "E", "F", "G"],
                       "shown": [1, 1, 1, 0, 0, 0, 0],
                       "reason": ["", "", "", "cap", "measured", "past", "below"]})
    man = pd.DataFrame({"ticker": ["A", "B", "C", "D", "E", "F", "G"],
                        "scan_date": ["d1"] * 6 + ["d0"],
                        "source": ["bench-draw x", "hand-pick likely PASS"] + ["bench-draw x"] * 5})
    labels = {t: {"verdict": v} for t, v in
              zip("ABCDEFG", ["PASS", "PASS", "FAIL", "PASS", "PASS-", "PASS", "PASS"])}
    j = sh.join_labels(sl, man, labels, "d1")
    ok("a hand pick and a name from another scan stay unlabelled",
       j["label"].tolist() == ["PASS", "", "FAIL", "PASS", "PASS-", "PASS", ""]
       and j["pick"].tolist() == [0, 1, 0, 0, 0, 0, 0])
    w = sh.score_week(j, ("PASS", "PASS-"))
    ok("Yes rates among shown and left-out labelled names",
       w["labelled_shown"] == 2 and w["yes_rate_shown"] == 50.0
       and w["labelled_out"] == 3 and w["yes_rate_out"] == 100.0)
    ok("every left-out Yes is a miss; only cap is real",
       [(m["ticker"], m["reason"], m["real"]) for m in w["misses"]]
       == [("D", "cap", True), ("E", "measured", False), ("F", "past", False)])
    ok("groups under 15 labels are flagged", w["low_coverage"] == ["shown", "out"])
    def wk(rows):
        return pd.DataFrame(rows, columns=["ticker", "shown", "reason", "label"])
    weeks = {"d1": wk([("SH", 0, "below", "PASS"), ("LO", 0, "earnings", "PASS-"),
                       ("LE", 0, "below", "PASS"), ("ST", 0, "below", "PASS-"),
                       ("PA", 0, "past", "PASS"), ("FA", 0, "below", "FAIL")]),
             "d2": wk([("SH", 0, "below", ""), ("LO", 0, "past", ""), ("ST", 0, "below", ""),
                       ("PA", 0, "past", "")]),
             "d3": wk([("SH", 1, "", ""), ("LO", 1, "", ""), ("ST", 0, "earnings", "")])}
    got = {f["ticker"]: (f["status"], f["at"]) for f in sh.follow_hidden(weeks, ("PASS", "PASS-"))}
    ok("a hidden setup is shown later, lost to past first, left, or still hidden",
       got == {"SH": ("shown", "d3"), "LO": ("lost", "d2"), "LE": ("left", "d2"),
               "ST": ("still_hidden", None)})
    f = sh.follow_hidden(weeks, ("PASS", "PASS-"))
    pm = sh.pass_marks({"d1": {**w, "names": 7}}, f)
    ok("pass marks: fewer shown than names, and at most a quarter lost",
       pm["load_ok"] and pm["lost_share"] == 0.25 and pm["lost_ok"] and pm["result"] == "pass"
       and not sh.pass_marks({"d1": {**w, "names": 3}}, f)["load_ok"]
       and sh.pass_marks({"d1": {**w, "names": 7}}, [])["result"] == "fail")
    sl2 = pd.DataFrame({"ticker": ["A", "B"], "shown": [1, 1], "reason": ["", ""],
                        "pivot": [10.0, 20.0], "n_legs": [2, 3], "label": ["PASS-", "FAIL"]})
    ok("the carry-over replay turns shown non-Yes names into a No",
       sh.carry_decisions(sl2, ("PASS", "PASS-"), "d1")[["ticker", "decision", "pivot"]]
       .to_dict("records") == [{"ticker": "B", "decision": "no", "pivot": 20.0}])


def test_shortlist_score_command():
    """Plan 2026-11-30 §3.2: shortlist-score reads replay folders and writes the score."""
    import json
    cli = _cli()
    if cli is None:
        return
    saved = pl.HUNT_DIR
    with tempfile.TemporaryDirectory() as td:
        pl.HUNT_DIR = Path(td) / "hunt"
        try:
            dirs = []
            for name, shown, reason, labels in (
                    ("replay-2026-10-09", [1, 0], ["", "below"], ["PASS", "PASS"]),
                    ("replay-x-2026-10-16", [1, 1], ["", ""], ["PASS-", ""])):
                d = Path(td) / name
                d.mkdir()
                pd.DataFrame({"ticker": ["A", "B"], "shown": shown, "reason": reason,
                              "label": labels}).to_csv(d / "shortlist.csv", index=False)
                dirs += ["--dir", str(d)]
            rc = cli.main(["shortlist-score", "--date", "sc", *dirs])
            out = json.loads((pl.HUNT_DIR / "sc" / "shortlist_score.json").read_text())
            ok("shortlist-score scores each week, follows hidden setups and pools the rates",
               rc == 0 and set(out["weeks"]) == {"2026-10-09", "2026-10-16"}
               and out["weeks"]["2026-10-16"]["labelled_out"] == 0
               and [(f["ticker"], f["status"]) for f in out["followed"]] == [("B", "shown")]
               and out["pass_marks"]["yes_rate_shown"] == 100.0
               and out["pass_marks"]["yes_rate_out"] == 100.0
               and not out["pass_marks"]["load_ok"]
               and out["pass_marks"]["result"] == "fail")
        finally:
            pl.HUNT_DIR = saved


def test_read_decisions_and_areas():
    """Plan 2026-11-30 §4: the Triage tab's decisions and the Pi's pulled copy read as one
    table, the latest answer per ticker and hunt winning; scan payloads give each name's
    final area and drift."""
    from src.stock_screener.hunt import shortlist as sh
    cols = ",".join(sh.DECISION_COLUMNS)
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "decisions.csv", Path(td) / "decisions.pi.csv"
        a.write_text(f"{cols}\nAAA,2026-10-09,no,10,3,2026-10-10T01:00:00\n"
                     f"BBB,2026-10-09,maybe,10,3,2026-10-10T01:00:00\n", encoding="utf-8")
        b.write_text(f"{cols}\nAAA,2026-10-09,yes,10,3,2026-10-11T01:00:00\n"
                     f"CCC,2026-10-09,watch,20,2,2026-10-10T01:00:00\n", encoding="utf-8")
        d = sh.read_decisions([a, b, Path(td) / "missing.csv"])
        got = dict(zip(d["ticker"], d["decision"]))
        ok("the latest answer wins, an unknown answer and a missing file are skipped",
           got == {"AAA": "yes", "CCC": "watch"} and list(d.columns) == sh.DECISION_COLUMNS)
        ok("no files read as no decisions", sh.read_decisions([]).empty)
    b2 = _bundle()
    pay = b2.result.payloads
    pay["AAA"]["vcp"]["final_area"] = "tight"
    areas = sh.areas_from(pay, ["AAA", "NOPE"])
    ok("a payload gives its final area and drift; a ticker with none is left out",
       set(areas) == {"AAA"} and areas["AAA"][0] == "tight"
       and areas["AAA"][1] in ("pausing", "drifting", "not_formed"))


def test_below_200_from():
    """§6.130: a close under the 200-day average inside the base is the shortlist's one
    measured cut. Until 2026-12-04 the rules review computed it and the shortlist read it
    from the verdict notes; the rule is the same: the base starts at its earliest
    pullback's peak, and a base with no 200-day average yet is not below."""
    from src.stock_screener.hunt import shortlist as sh
    idx = pd.bdate_range("2025-01-01", periods=300)

    def pay(closes, peak_at):
        df = pd.DataFrame({"Close": closes}, index=idx[:len(closes)])
        later = min(peak_at + 10, len(df) - 1)
        return {"df": df, "vcp": {"contractions": [{"peak_date": df.index[later]},
                                                   {"peak_date": df.index[peak_at]}]}}
    up = [100 + 0.2 * i for i in range(300)]
    dip = up[:270] + [100.0] * 5 + up[275:]           # five closes far under the average
    pays = {"UP": pay(up, 250), "DIP": pay(dip, 250), "OLDDIP": pay(dip, 280),
            "YOUNG": pay(up[:150], 100),
            "NOLEGS": {"df": pay(dip, 250)["df"], "vcp": {"contractions": []}}}
    got = sh.below_200_from(pays, [*pays, "MISSING"])
    ok("only a close under the 200-day on or after the base's first peak counts",
       got == {"DIP": True})


def test_shortlist_command():
    """Plan 2026-11-30 §4: `hunt shortlist` writes the week's shortlist.csv, a No on an
    unchanged base hides that name next week, and `news` reads the shown names."""
    import json
    cli = _cli()
    if cli is None:
        return
    from src.stock_screener.hunt import news as nw
    from src.stock_screener.hunt import shortlist as sh
    b = _bundle()
    saved = pl.HUNT_DIR, pl.load_scan, nw.fetch_news, nw.write_news
    asked = []
    with tempfile.TemporaryDirectory() as td:
        pl.HUNT_DIR = Path(td) / "hunt"
        pl.load_scan = lambda *a, **k: b
        nw.fetch_news = lambda tickers, limit=12: (
            asked.extend(tickers) or {t: {"headlines": [], "errors": []} for t in tickers})
        nw.write_news = lambda d, news: list(news)
        try:
            d = pl.hunt_dir("2026-08-23")
            pl.diagnostics(b, pl.candidates(b)).to_csv(d / "diagnostics.csv", index=False)
            ok("shortlist runs with no verdicts.csv",
               cli.main(["shortlist", "--date", "2026-08-23"]) == 0)
            sl = pd.read_csv(d / "shortlist.csv", keep_default_na=False)
            first = sl[sl["shown"] == 1].iloc[0]
            ok("every name has a row", len(sl) == 4 and int(sl["shown"].sum()) >= 1)
            (pl.HUNT_DIR / sh.DECISIONS_CSV).write_text(
                ",".join(sh.DECISION_COLUMNS) + "\n"
                f"{first['ticker']},2026-08-16,no,{first['pivot']},{first['n_legs']},"
                "2026-08-16T20:00:00\n", encoding="utf-8")
            cli.main(["shortlist", "--date", "2026-08-23"])
            sl2 = pd.read_csv(d / "shortlist.csv", keep_default_na=False)
            why = dict(zip(sl2["ticker"], sl2["reason"]))
            ok("last week's No on the same base hides the name", why[first["ticker"]] == "seen")
            cli.main(["news", "--date", "2026-08-23"])
            ok("news reads the shown names", sorted(asked) ==
               sorted(sl2.loc[sl2["shown"] == 1, "ticker"]))
        finally:
            pl.HUNT_DIR, pl.load_scan, nw.fetch_news, nw.write_news = saved


def test_report_shortlist():
    """Plan 2026-11-30 §4: the report counts what the shortlist hid and lists the shown
    names, with the user's Yes names once their decisions are pulled."""
    import json
    from src.stock_screener.hunt import shortlist as sh
    from src.stock_screener.hunt.report import build_report
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "2026-08-23"
        d.mkdir()
        diag.to_csv(d / "diagnostics.csv", index=False)
        pl.append_verdicts(d / "verdicts.csv", [{"ticker": "AAA", "verdict": "PASS",
                                                 "notes": "n"}])
        (d / "meta.json").write_text(json.dumps({"scan_time": "2026-08-23 15:50"}))
        ok("no shortlist.csv, no Shortlist section",
           "Shortlist <span" not in build_report(d).read_text(encoding="utf-8"))
        sl = sh.shortlist(diag)
        sl.to_csv(d / "shortlist.csv", index=False)
        t = sl.loc[sl["shown"] == 1, "ticker"].iloc[0]
        (Path(td) / sh.DECISIONS_CSV).write_text(
            ",".join(sh.DECISION_COLUMNS) + f"\n{t},2026-08-23,yes,1,2,2026-08-24T10:00:00\n",
            encoding="utf-8")
        html = build_report(d).read_text(encoding="utf-8")
        ok("the Shortlist section lists the shown names and the user's Yes names",
           "Shortlist <span" in html and f"Your Yes names: <b>{t}</b>" in html
           and f"({int(sl['shown'].sum())} of {len(sl)})" in html)


def test_review_images():
    """The review charts need matplotlib, which the Pi image doesn't carry: this test
    runs where the hunt runs."""
    try:
        from src.stock_screener.hunt import charts
    except ImportError:
        print("  SKIP  review images (no matplotlib)")
        return
    import json
    from src.stock_screener.hunt import reviewer as rv
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        got = charts.render_review_images(b, diag.head(2), d)
        weekly, daily, facts = rv.review_paths(d, got[0])
        ok("each ticker gets a weekly and a daily PNG and its facts",
           got == ["AAA", "BBB"] and weekly.read_bytes()[:4] == b"\x89PNG"
           and daily.read_bytes()[:4] == b"\x89PNG"
           and json.loads(facts.read_text())["swings"][0]["label"] == "A")


if __name__ == "__main__":
    test_rs_floor_and_tier()
    test_bucket_boundaries()
    test_diagnostics_and_gates()
    test_verdict_bookkeeping()
    test_append_batch()
    test_equity_and_full_position()
    test_note_codes()
    test_compare_verdicts()
    test_reviewer_form_and_schema()
    test_reviewer_facts_hide_the_gates()
    test_verdict_table()
    test_reviewer_votes_and_checks()
    test_reviewer_measures_named_swings()
    test_run_review()
    test_run_rules_review()
    test_rules_hash_and_scan_read()
    test_labels_and_score()
    test_payload_from_frame_matches_scan()
    test_bench_add_and_draw()
    test_bench_score_command()
    test_bench_merge_answers()
    test_bench_merge_command()
    test_shortlist_reasons()
    test_shortlist_cap()
    test_area_drift()
    test_shortlist_labels_and_score()
    test_shortlist_score_command()
    test_read_decisions_and_areas()
    test_below_200_from()
    test_shortlist_command()
    test_report_shortlist()
    test_review_images()
    test_report_builds()
    test_narrative_markdown()
    test_report_mirror()
    test_load_state_tolerates_gaps()
    test_news_feeds()
    test_report_catalyst_line()
    print(f"\n{PASSED} hunt assertions passed.")
