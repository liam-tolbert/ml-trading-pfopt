"""Synthetic-data tests for src/stock_screener/hunt (the weekend-hunt pipeline).

Runs as a plain script (`python tests/test_hunt.py`) or under pytest, repo style.
No disk pickle, no network: a tiny fake ScanResult is built in memory. The most
important assertions are the rule boundaries — buy zone at exactly 0% / +5%,
approach at -3%, volume confirmation at 1.5x, earnings block at 21 days — since
mis-remembered boundaries are precisely why this pipeline exists.
"""
from __future__ import annotations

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


def test_diagnostics_and_volume_confirmation():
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

    rows = {r["ticker"]: r for r in diag.to_dict("records")}
    ddd = rows["DDD"]
    ok("DDD volume-confirmed at exactly 1.50x",
       [t for t, r in rows.items() if pl.volume_confirmed(r)] == ["DDD"])
    ok("the ratio is the prior-50 average, today's bar excluded",
       abs(float(ddd["volume_ratio"]) - 1.50) < 1e-9)
    ok("hunt confirms on the shared doctrine ratio, not its own",
       pl.VOL_CONFIRM_RATIO == 1.5)
    ok("just under 1.5x is not a confirmation",
       not pl.volume_confirmed({**ddd, "volume_ratio": 1.49}))
    ok("a breakout past the buy zone is not a confirmation (no chasing)",
       not pl.volume_confirmed({**ddd, "vs_pivot_pct": 6.0}))
    ok("heavy volume without today's breakout is not a confirmation",
       not pl.volume_confirmed({**ddd, "breakout_today": 0}))
    ok("a row read back from the CSV confirms the same way",
       pl.volume_confirmed({"vs_pivot_pct": "2.0", "breakout_today": "1",
                            "volume_ratio": "1.5"}))
    ok("a missing or empty number reads as not confirmed",
       not pl.volume_confirmed({}) and not pl.volume_confirmed({**ddd, "volume_ratio": ""}))
    ok("earnings block at exactly 21 days",
       pl._earnings_blocked(21) and not pl._earnings_blocked(22)
       and not pl._earnings_blocked(None))


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except pl.HuntError:
        return True


_META = {"scan_time": "2026-08-23 15:50", "regime": {"regime": "RISK-ON", "phase2_pct": 30.5},
         "n_scanned": 6, "n_passed_template": 6, "n_tier_a": 5, "n_eligible": 4, "min_rs": 70}


def _hunt_folder(d: Path, diag: pd.DataFrame, meta: dict = _META) -> pd.DataFrame:
    """Write diagnostics.csv, meta.json and shortlist.csv into ``d``, as `candidates` and
    `shortlist` leave them. Returns the shortlist: AAA, BBB and DDD shown, EEE hidden for
    earnings."""
    import json
    from src.stock_screener.hunt import shortlist as sh
    d.mkdir(parents=True, exist_ok=True)
    diag.to_csv(d / "diagnostics.csv", index=False)
    (d / "meta.json").write_text(json.dumps(meta))
    sl = sh.shortlist(diag)
    sl.to_csv(d / "shortlist.csv", index=False)
    return sl


def test_report_builds():
    """The report is the shortlist, the volume-confirmed names, the watchlist's status and
    the Tier A table. Until the rules review was removed (§6.134) it was built on verdicts:
    PASS tiles, buy-zone and approaching tables, a fundamentals table. It refuses a folder
    with no shortlist.csv, so a hunt from before the shortlist keeps the report it has."""
    import json
    from src.stock_screener.hunt.report import build_report
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: ["AAA", "EEE", "QQQ"]
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "2026-08-23"
            d.mkdir()
            diag.to_csv(d / "diagnostics.csv", index=False)
            (d / "meta.json").write_text(json.dumps(_META))
            (d / "report.html").write_text("the stored report", encoding="utf-8")
            ok("no shortlist.csv: the report refuses and the stored one is untouched",
               _raises(lambda: build_report(d))
               and (d / "report.html").read_text(encoding="utf-8") == "the stored report")
            sl = _hunt_folder(d, diag)
            ok("the fixture's shortlist shows AAA, BBB, DDD and hides EEE for earnings",
               sorted(sl.loc[sl["shown"] == 1, "ticker"]) == ["AAA", "BBB", "DDD"]
               and dict(zip(sl["ticker"], sl["reason"]))["EEE"] == "earnings")
            html = build_report(d).read_text(encoding="utf-8")
            # §6.89: the fixture's step2 holds the four older checks, so F reads out of 4
            ok("F out of the payload's check count", "/4</td>" in html and "/8</td>" not in html)
            eight = diag.copy()
            eight["f_max"] = 8
            eight.to_csv(d / "diagnostics.csv", index=False)
            ok("F out of 8 on a scan with the eight checks",
               "/8</td>" in build_report(d).read_text(encoding="utf-8"))
            diag.to_csv(d / "diagnostics.csv", index=False)
            for frag in ("Weekend Hunt", "Shortlist <span", "Volume-confirmed breakouts",
                         "Watchlist <span", "Tier A <span", "RS line", "Ern d", "AAA", "EEE"):
                ok(f"report contains {frag!r}", frag in html)
            for gone in ("In the buy zone", "Approaching pivot", "Step-2 fundamentals",
                         "Full review", "UNREVIEWED", "Reviewer"):
                ok(f"report no longer contains {gone!r}", gone not in html)
            ok("DDD, shown and confirmed, carries the mark and is named in its section",
               html.count('<span class="pill p">volume confirmed</span>') == 1
               and "state (1)" in html and '<p class="method">DDD</p>' in html)
            ok("each watchlist name reads shown, hidden with its reason, or not Tier A",
               '<span class="tk">AAA</span><span class="pill p">shown</span>'
               '<span class="wln">+2.0% vs pivot</span>' in html
               and '<span class="tk">EEE</span><span class="pill c">hidden: earnings soon</span>'
               in html
               and '<span class="tk">QQQ</span><span class="pill o">not Tier A</span></div>'
               in html)
            ok("the Tier A table gives every name its shortlist status",
               html.count('<td><span class="pill p">shown</span></td>') == 3
               and html.count('<td><span class="pill c">hidden: earnings soon</span></td>') == 1)
            pl._watchlist_tickers = lambda: []
            ok("an empty watchlist says so",
               "The watchlist is empty." in build_report(d).read_text(encoding="utf-8"))
    finally:
        pl._watchlist_tickers = real_watchlist


def test_narrative_markdown():
    """The skill's narrative.md is rendered by the report's own small Markdown renderer:
    no dependency the Pi image lacks, and the text is escaped first, so it cannot inject
    markup."""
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
    """report.html is the Friday run's deliverable: the narrative under "This week's read",
    each sheet under its tickers and the user's calls, and a copy of the page with its
    sheets in the docs folder. None of it needs matplotlib, so this runs on the deploy gate
    too."""
    import json
    from src.stock_screener.hunt import report as rp
    from src.stock_screener.hunt import shortlist as sh
    b = _bundle()
    # The report's watchlist status MUST NOT depend on the watchlist on this machine's disk.
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: ["AAA", "QQQ"]
    try:
        diag = pl.diagnostics(b, pl.candidates(b))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "2026-08-23"
            _hunt_folder(d, diag)
            st = rp.load_state(d)
            ok("the state is the diagnostics rows and the meta",
               [r["ticker"] for r in st.diag_rows] == list(diag["ticker"])
               and st.meta["n_tier_a"] == 5)
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("no narrative, no sheets: neither section is rendered",
               "This week&rsquo;s read" not in html and 'class="sheet"' not in html)

            charts = d / "charts"
            charts.mkdir()
            for name in ("sheet_001.png", "sheet_002.png"):
                (charts / name).write_bytes(b"not a real PNG; only its name matters")
            ok("no index, sheet count off the default size: sheets kept, tickers unknown",
               [tk for _, tk in rp.chart_sheets(d, st.diag_rows)] == [None, None])
            (charts / "sheets.json").write_text(json.dumps(
                {"sheet_001.png": ["AAA", "BBB"], "sheet_002.png": ["DDD"],
                 "sheet_003.png": ["GONE"]}))
            ok("the index names each sheet's tickers; a sheet missing on disk is dropped",
               [(p.name, tk) for p, tk in rp.chart_sheets(d, st.diag_rows)]
               == [("sheet_001.png", ["AAA", "BBB"]), ("sheet_002.png", ["DDD"])])
            (d / "narrative.md").write_text("# Read\n\nTwo **names** stand out.\n",
                                            encoding="utf-8")
            (Path(td) / sh.DECISIONS_CSV).write_text(
                ",".join(sh.DECISION_COLUMNS)
                + "\nAAA,2026-08-23,watch,100,1,2026-08-24T10:00:00\n",
                encoding="utf-8")
            html = rp.build_report(d).read_text(encoding="utf-8")
            ok("report embeds the narrative and the sheets",
               "This week&rsquo;s read" in html and "<b>names</b>" in html
               and 'src="charts/sheet_001.png"' in html and "Sheet 2 of 2" in html
               and html.count('class="sheet"') == 2)
            ok("a sheet lists its tickers, each with the user's call when there is one",
               '<span class="tk">AAA</span><span class="wln">watch</span>' in html
               and '<span class="tk">BBB</span><span class="wln"></span>' in html)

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
            d = Path(td) / "2026-08-23"
            _hunt_folder(d, diag, {"scan_time": "2026-08-23 15:50", "regime": {},
                                   "min_rs": 70})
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
    """The catalyst read is a label beside a shown name: the report puts it in the name's
    shortlist row when ``catalyst.json`` has it, and ignores a malformed file."""
    import json
    from src.stock_screener.hunt import report as rp
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    real_watchlist = pl._watchlist_tickers
    pl._watchlist_tickers = lambda: []
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "2026-08-23"
            _hunt_folder(d, diag)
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
            ok("the shown name's row carries the catalyst line, escaped",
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


# ---- the hand benchmark and the shortlist --------------------------------- #
def test_labels_and_sample():
    """The benchmark's labels are the user's own answers in the form's columns, and the
    names to label are drawn from a seed. Both lived in the reviewer, with a score of the
    reviewer's verdicts against the labels, until the rules review was removed (§6.134)."""
    from src.stock_screener.hunt import bench as bn
    names = [f"T{i}" for i in range(10)]
    pick = bn.label_sample(names, 4, "2026-10-18")
    ok("the label sample is seeded and keeps the list's order",
       pick == bn.label_sample(names, 4, "2026-10-18") and len(pick) == 4
       and pick == [t for t in names if t in pick])
    ok("no sample size means every name", bn.label_sample(names, 0, "x") == names)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "labels.csv"
        path.write_text("ticker,scan_date,verdict,volume\nAAA,2026-10-16,,\nBBB,,FAIL,mixed\n")
        ok("blank answers are dropped and columns off the form are ignored",
           bn.read_labels(path) == {"AAA": {"ticker": "AAA"},
                                    "BBB": {"ticker": "BBB", "verdict": "FAIL",
                                            "volume": "mixed"}})
        path.write_text("ticker,verdict,volume\nAAA,PASS,dry\n")
        ok("an answer off the list is refused", _raises(lambda: bn.read_labels(path)))
        path.write_text("ticker,verdict\nAAA,BUY\n")
        ok("a bad verdict is refused", _raises(lambda: bn.read_labels(path)))
        ok("a missing file is refused", _raises(lambda: bn.read_labels(Path(td) / "no.csv")))


def test_tier_score():
    """bench-score's numbers: how the detector's tiers split the user's verdicts (§6.134)."""
    from src.stock_screener.cockpit import vcp
    from src.stock_screener.hunt import bench as bn
    cand = pd.DataFrame({"ticker": ["A1", "A2", "A3", "B1", "B2", "C1"],
                         "tier": ["A", "A", "A", "B", "B", "C"]})
    labels = {"A1": {"ticker": "A1", "verdict": "PASS"},
              "A2": {"ticker": "A2", "verdict": "FAIL"},
              "A3": {"ticker": "A3"},
              "B1": {"ticker": "B1", "verdict": "PASS"},
              "B2": {"ticker": "B2", "verdict": "PASS-"},
              "C1": {"ticker": "C1", "verdict": "FAIL"}}
    sc = bn.tier_score(labels, cand)
    ok("every name is counted, and the labelled ones",
       sc["names"] == 6 and sc["labelled"] == 5)
    ok("tiers_now counts the names in each tier", sc["tiers_now"] == {"A": 3, "B": 2, "C": 1})
    ok("verdicts are counted under each tier, blanks left out",
       sc["verdicts_by_tier_now"] == {"A": {"PASS": 1, "FAIL": 1},
                                      "B": {"PASS": 1, "PASS-": 1}, "C": {"FAIL": 1}})
    ok("setups are PASS and PASS-, listed by tier",
       sc["setups_by_tier_now"] == {"A": ["A1"], "B": ["B1", "B2"]})
    ok("a PASS outside tier A is named", sc["pass_outside_tier_a"] == ["B1"])
    h = bn.detector_hash()
    ok("the detector hash is stable", h == bn.detector_hash() and len(h) == 12)
    old = vcp.AREA_RANGE_PCT
    vcp.AREA_RANGE_PCT = 0.07
    try:
        ok("changing a detector constant changes the hash", bn.detector_hash() != h)
    finally:
        vcp.AREA_RANGE_PCT = old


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
        first = bn.label_sample(["ZZZ", "DDD", "EEE"], 1, f"s:{bn.session(early)}")[0]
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
    """§6.113: bench-score re-reads every frozen frame with today's detector and writes
    how its tiers split the user's verdicts; a folder that holds a score is not reused.
    Until §6.134 it also ran the rules review on every name and scored its verdicts."""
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
            ok("bench-score tiers every name and counts the labelled ones",
               rc == 0 and out["names"] == 3 and out["labelled"] == 2
               and sum(out["tiers_now"].values()) == 3)
            ok("setups are listed under the tier the detector gives them now",
               out["setups_by_tier_now"] == {now["AAA"]: ["AAA"]})
            ok("the score records the detector's hash and the benchmark it read",
               out["detector"] == bn.detector_hash() and out["bench"] == str(bench))
            ok("no review is run: the folder holds the score and the diagnostics only",
               sorted(p.name for p in (pl.HUNT_DIR / "s1").iterdir())
               == ["bench_score.json", "diagnostics.csv"])
            ok("a folder that holds a score is not reused",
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
    import contextlib
    import io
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
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                rc = cli.main(["shortlist", "--date", "2026-08-23"])
            ok("shortlist runs with no verdicts.csv", rc == 0)
            ok("its summary names the volume-confirmed shown names",
               json.loads(printed.getvalue())["volume_confirmed"] == ["DDD"])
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
    from src.stock_screener.hunt import shortlist as sh
    from src.stock_screener.hunt.report import build_report
    b = _bundle()
    diag = pl.diagnostics(b, pl.candidates(b))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "2026-08-23"
        sl = _hunt_folder(d, diag)
        html = build_report(d).read_text(encoding="utf-8")
        ok("no decisions yet: no Yes names, and the hidden names are counted by reason",
           "Your Yes names: <b>none yet</b>" in html and "Hidden: earnings soon 1." in html)
        t = sl.loc[sl["shown"] == 1, "ticker"].iloc[0]
        (Path(td) / sh.DECISIONS_CSV).write_text(
            ",".join(sh.DECISION_COLUMNS) + f"\n{t},2026-08-23,yes,1,2,2026-08-24T10:00:00\n",
            encoding="utf-8")
        html = build_report(d).read_text(encoding="utf-8")
        ok("the Shortlist section lists the shown names and the user's Yes names",
           "Shortlist <span" in html and f"Your Yes names: <b>{t}</b>" in html
           and f"({int(sl['shown'].sum())} of {len(sl)})" in html)


def test_charts_and_report_commands():
    """`hunt charts` draws the shortlist's shown names in rank order and removes the sheets
    of an earlier run, and `hunt report` builds the page and its docs copy from them. Until
    the rules review was removed (§6.134) the sheets held every Tier A name. Both refuse a
    folder with no shortlist.csv. Drawing needs matplotlib, which the Pi image doesn't
    carry: this test runs where the hunt runs."""
    import json
    cli = _cli()
    if cli is None:
        return
    from src.stock_screener.hunt import report as rp
    b = _bundle()
    saved = pl.HUNT_DIR, pl.load_scan, rp.DOCS_DIR, pl._watchlist_tickers
    with tempfile.TemporaryDirectory() as td:
        pl.HUNT_DIR = Path(td) / "hunt"
        pl.load_scan = lambda *a, **k: b
        rp.DOCS_DIR = Path(td) / "docs"
        pl._watchlist_tickers = lambda: []
        try:
            d = pl.hunt_dir("2026-08-23")
            diag = pl.diagnostics(b, pl.candidates(b))
            diag.to_csv(d / "diagnostics.csv", index=False)
            (d / "meta.json").write_text(json.dumps(_META))
            ok("charts, news and report refuse a folder with no shortlist",
               all(cli.main([cmd, "--date", "2026-08-23"]) == 2
                   for cmd in ("charts", "news", "report"))
               and not (d / "report.html").exists())
            sl = _hunt_folder(d, diag)
            want = list(sl[sl["shown"] == 1].sort_values("rank")["ticker"])
            charts = d / "charts"
            charts.mkdir(exist_ok=True)
            (charts / "sheet_009.png").write_bytes(b"left by an earlier run")
            ok("charts runs", cli.main(["charts", "--per-fig", "2", "--date", "2026-08-23"]) == 0)
            index = json.loads((charts / "sheets.json").read_text(encoding="utf-8"))
            ok("the sheets hold the shown names in shortlist order, two to a sheet",
               list(index.values()) == [want[:2], want[2:]] and "EEE" not in want)
            ok("each sheet is a PNG and the earlier run's sheet is gone",
               sorted(p.name for p in charts.glob("sheet_*.png")) == sorted(index)
               and all((charts / n).read_bytes()[:4] == b"\x89PNG" for n in index))
            ok("report runs", cli.main(["report", "--date", "2026-08-23"]) == 0)
            html = (d / "report.html").read_text(encoding="utf-8")
            docs = rp.DOCS_DIR / "2026-08-23"
            ok("the report shows both sheets and is mirrored with them",
               html.count('class="sheet"') == 2
               and (docs / "report.html").read_text(encoding="utf-8") == html
               and sorted(p.name for p in (docs / "charts").iterdir()) == sorted(index))
        finally:
            pl.HUNT_DIR, pl.load_scan, rp.DOCS_DIR, pl._watchlist_tickers = saved


if __name__ == "__main__":
    test_rs_floor_and_tier()
    test_bucket_boundaries()
    test_diagnostics_and_volume_confirmation()
    test_equity_and_full_position()
    test_labels_and_sample()
    test_tier_score()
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
    test_charts_and_report_commands()
    test_report_builds()
    test_narrative_markdown()
    test_report_mirror()
    test_load_state_tolerates_gaps()
    test_news_feeds()
    test_report_catalyst_line()
    print(f"\n{PASSED} hunt assertions passed.")
