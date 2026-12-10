"""Weekend Hunt page and its hunt_view module.

The page reads a hunt folder the hunt PC pushed, steps through its shortlist for the
user's Yes, Watch or No, and adds a name to the watchlist. These tests build such a folder
from tests/test_hunt.py's synthetic bundle.
Nothing reaches the hunt PC: a request is a file the PC's poller reads over ssh.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tests.cockpit._common import *  # noqa: F401,F403
from tests.cockpit._common import ROOT, _rendered_text

from src.stock_screener.cockpit import bench_view, cache, hunt_view, triage_view  # noqa: E402
from src.stock_screener.cockpit.charts import build_chart  # noqa: E402
from src.stock_screener.cockpit.export import load_watchlist  # noqa: E402
from src.stock_screener.hunt import pipeline as pl  # noqa: E402
from src.stock_screener.hunt import shortlist as sh  # noqa: E402

from test_hunt import _bundle, _payload  # noqa: E402  (tests/ is on sys.path)

PAGE = ROOT / "src" / "stock_screener" / "cockpit" / "pages" / "4_Weekend_Hunt.py"
HUNT_DATE = "2026-08-23"


class _HuntDir:
    """A temp ``data/cockpit/hunt`` with one dated folder, and the patches a page needs:
    HUNT_DIR, the hunt's watchlist read, the app's watchlist path and triggers dir.
    ``shown`` is the shortlist's shown tickers in rank order: AAA, BBB, DDD (EEE is hidden
    for earnings)."""

    def __enter__(self):
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.root = root / "hunt"
        self.path = self.root / HUNT_DATE
        (self.path / "charts").mkdir(parents=True)
        (self.root / "logs").mkdir()
        self._patches = [patch.object(pl, "HUNT_DIR", self.root),
                         patch.object(pl, "_watchlist_tickers", lambda: ["AAA", "QQQ"]),
                         patch.object(cache, "WATCHLIST_JSON", root / "watchlist.json"),
                         patch.object(cache, "TRIGGERS_DIR", root / "triggers")]
        for p in self._patches:
            p.start()
        b = _bundle()
        diag = pl.diagnostics(b, pl.candidates(b))
        diag.to_csv(self.path / "diagnostics.csv", index=False)
        sl = sh.shortlist(diag)
        sl.to_csv(self.path / "shortlist.csv", index=False)
        self.shown = list(sl.loc[sl["shown"] == 1, "ticker"])
        (self.path / "meta.json").write_text(json.dumps(
            {"scan_time": "2026-08-23 15:50", "regime": {"regime": "RISK-ON"},
             "n_scanned": 6, "n_passed_template": 6, "n_tier_a": 5, "n_eligible": 4,
             "min_rs": 70}))
        from PIL import Image                      # a real PNG: st.image decodes it
        Image.new("RGB", (8, 8), "white").save(self.path / "charts" / "sheet_001.png")
        (self.path / "charts" / "sheets.json").write_text(
            json.dumps({"sheet_001.png": ["AAA", "BBB", "DDD", "EEE"]}))
        (self.path / "narrative.md").write_text("# Read\n\nThin **breadth**.\n", encoding="utf-8")
        (self.path / "report.html").write_text(
            '<title>Weekend Hunt</title><p>hi</p><img src="charts/sheet_001.png" alt="s">',
            encoding="utf-8")
        (self.path / "catalyst.json").write_text(json.dumps({
            "AAA": {"category": "contract", "sentiment": "positive",
                    "summary": "A two-billion award.",
                    "sources": [{"title": "Acme wins", "publisher": "Reuters",
                                 "date": "2026-08-22", "url": "https://r/1"}]}}),
            encoding="utf-8")
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        self._td.cleanup()


# --------------------------------------------------------------------------- #
def test_hunt_dirs_skips_logs_and_incomplete():
    """The page lists dated folders that hold a finished hunt; ``logs/``, a half-pushed
    folder and a run still in progress (no report yet) are not hunts."""
    with _HuntDir() as h:
        (h.root / "2026-09-01").mkdir()
        (h.root / "2026-09-01" / "diagnostics.csv").write_text("x")
        (h.root / "2026-09-01" / "meta.json").write_text("{}")
        (h.root / "2026-07-01").mkdir()
        for f in hunt_view.FINISHED_FILES:
            (h.root / "2026-07-01" / f).write_text("x")
        names = [p.name for p in hunt_view.hunt_dirs()]
        assert names == [HUNT_DATE, "2026-07-01"], names
        assert hunt_view.latest_hunt_dir().name == HUNT_DATE
    assert hunt_view.hunt_dirs(Path("/nowhere/at/all")) == []


def test_sheet_and_entry_numbers():
    """A name's chart sheet, its quarter of the sheet, and its Step-4 numbers. These were
    asserted with the order of the PASS names until the rules review was removed (§6.134)."""
    with _HuntDir() as h:
        state, why = hunt_view.load_state_safe(h.path)
        assert state is not None, why
        sheet = hunt_view.sheet_for(h.path, state, "DDD")
        assert sheet is not None and sheet[1:] == (1, 1, 2)
        assert hunt_view.sheet_for(h.path, state, "QQQ") is None
        # The page shows only the name's quarter of the 2×2 sheet.
        import io
        from PIL import Image
        crop = hunt_view.sheet_panel(sheet[0], 2)
        assert crop is not None and Image.open(io.BytesIO(crop)).size == (4, 4)
        assert hunt_view.sheet_panel(sheet[0], None) is None
        assert hunt_view.sheet_panel(sheet[0], 4) is None
        assert hunt_view.sheet_panel(h.path / "missing.png", 0) is None
        row = next(r for r in state.diag_rows if r["ticker"] == "AAA")
        nums = hunt_view.entry_numbers(row)
        assert nums["pivot"] == 100.0 and abs(nums["zone_hi"] - 105.0) < 1e-9
        assert nums["stop"] == 97.0 and nums["earnings_in"] == 60
        assert hunt_view.load_state_safe(h.root / "missing")[0] is None


def test_inline_report_images():
    with _HuntDir() as h:
        html = (h.path / "report.html").read_text(encoding="utf-8")
        out = hunt_view.inline_report_images(html, h.path, embed=True)
        assert 'src="data:image/png;base64,' in out and "<p>hi</p>" in out
        out = hunt_view.inline_report_images(html, h.path, embed=False)
        assert "<img" not in out and "<p>hi</p>" in out
        gone = html.replace("sheet_001", "sheet_009")
        assert "<img" not in hunt_view.inline_report_images(gone, h.path, embed=True)


def test_request_and_progress():
    """Start leaves a request file the PC's poller claims over ssh; the page's state comes
    from that file and the PC's status.json, request first. Two presses are one hunt."""
    from src.stock_screener.cockpit import hunt_request as hr
    with _HuntDir() as h:
        assert hunt_view.hunt_progress()["state"] == "idle"
        rec, created = hunt_view.request_hunt()
        assert created and rec["source"] == "cockpit" and rec["requested_at"]
        assert json.loads(hr.request_path().read_text(encoding="utf-8"))["source"] == "cockpit"
        rec2, created2 = hunt_view.request_hunt()
        assert not created2 and rec2 == rec
        assert hunt_view.hunt_progress()["state"] == "requested"
        # The PC claims it (removes the file) and reports.
        hr.request_path().unlink()
        hr._write(hr.status_path(), {"state": "running", "date": "2026-10-10",
                                     "message": "review attempt 1 of 2",
                                     "requested_at": rec["requested_at"],
                                     "updated_at": hr._now()})
        p = hunt_view.hunt_progress()
        assert p["state"] == "running" and p["message"] == "review attempt 1 of 2"
        # A running status the PC stopped updating hours ago is a dead run.
        hr._write(hr.status_path(), {"state": "running", "updated_at": "2020-01-01T00:00:00"})
        assert hunt_view.hunt_progress()["state"] == "error"
        hr.status_path().write_text("{not json", encoding="utf-8")
        assert hunt_view.hunt_progress()["state"] == "idle"
        # The Pi's Friday timer uses the CLI.
        assert hr.main(["write", "--source", "schedule"]) == 0
        assert hr.read_request()["source"] == "schedule"
        assert hr.main(["show"]) == 0
        assert not (h.root / "request.json.tmp").exists()


def test_add_to_watchlist_writes_hunt_pivot():
    """The entry freezes the hunt's pivot. Its note names the hunt and the user's own
    call when there is one; it carried the rules review's verdict and notes until §6.134."""
    with _HuntDir() as h:
        merged, added = hunt_view.add_to_watchlist(None, "AAA", 100.0, HUNT_DATE, "Yes")
        assert added and [e["ticker"] for e in merged] == ["AAA"]
        disk = load_watchlist(cache.WATCHLIST_JSON)
        assert disk[0]["judged_pivot"] == 100.0 and disk[0]["pivot_source"] == "judged"
        assert disk[0]["note"] == "weekend hunt 2026-08-23: your Yes", disk[0]["note"]
        merged2, added2 = hunt_view.add_to_watchlist(None, "AAA", 101.0, HUNT_DATE)
        assert not added2 and load_watchlist(cache.WATCHLIST_JSON)[0]["judged_pivot"] == 100.0
        # A session copy stays authoritative and gains the entry
        session = [{"ticker": "ZZZ", "judged_pivot": None}]
        merged3, added3 = hunt_view.add_to_watchlist(session, "BBB", 50.0, HUNT_DATE)
        assert added3 and [e["ticker"] for e in merged3] == ["ZZZ", "BBB"]
        assert [e["ticker"] for e in load_watchlist(cache.WATCHLIST_JSON)] == ["ZZZ", "BBB"]
        assert merged3[1]["note"] == "weekend hunt 2026-08-23", "no call, no call in the note"
        assert session == [{"ticker": "ZZZ", "judged_pivot": None}], "the caller's list is not mutated"


def test_catalyst_helpers():
    with _HuntDir() as h:
        cats = hunt_view.load_catalysts(h.path)
        assert cats["AAA"]["category"] == "contract"
        assert hunt_view.load_catalysts(h.root / "nowhere") == {}
    links = hunt_view.manual_links("BRK-B")
    assert len(links) == 4 and all("BRK-B" in url for _, url in links)


# --------------------------------------------------------------------------- #
def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as e:                  # pragma: no cover
        print(f"  SKIP (AppTest unavailable: {e})")
        return None
    return AppTest.from_file(str(PAGE), default_timeout=60)


def test_hunt_page_empty_state():
    with _HuntDir() as h:
        import shutil
        shutil.rmtree(h.path)
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        assert any("No weekend hunt yet" in str(i.value) for i in at.info), \
            [str(i.value) for i in at.info]


def test_hunt_page_renders_and_steps():
    """The click-through on the Triage tab: rank order, wrap-around, the hunt's sheet when
    the name is not in the latest scan, and the boxes under the chart. There is no Review
    tab: it showed the rules review's PASS names until §6.134."""
    with _HuntDir() as h:
        assert h.shown == ["AAA", "BBB", "DDD"], h.shown
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        assert [t.label for t in at.tabs] == ["Triage", "Narrative", "Report"]
        text = _rendered_text(at)
        assert "1 of 3 · **AAA**" in text, text[:600]
        assert "3 of 4 names shown" in text and "earnings soon 1" in text
        assert "contract" in text and "A two-billion award." in text and "Acme wins" in text
        assert "Yahoo Finance news" in text and "SEC filings (8-K)" in text
        assert "The hunt's numbers" in text, "the from-row Step-2 panel"
        assert "**Pivot** 100.00" in text and "**stop** 97.00" in text
        assert at.get("imgs") and not at.get("plotly_chart"), "the hunt's sheet panel"
        assert "Not in the latest scan" in text
        at.button(key="tri_next").click().run()
        assert "2 of 3 · **BBB**" in _rendered_text(at)
        assert "Not read for this hunt" in _rendered_text(at)
        at.button(key="tri_next").click().run()
        assert "3 of 3 · **DDD**" in _rendered_text(at)
        at.button(key="tri_next").click().run()
        assert "1 of 3 · **AAA**" in _rendered_text(at), "Next wraps"
        at.button(key="tri_prev").click().run()
        assert "3 of 3 · **DDD**" in _rendered_text(at), "Prev wraps"
        assert "Thin **breadth**." in _rendered_text(at), "narrative tab rendered"
        assert triage_view.load_decisions().empty, "stepping answers nothing"


def test_hunt_levels_and_drift():
    """§6.105(c): mid-week the detector re-anchors pivots (GH 180.90 → 191.01, SCSC
    58.80 → 66.78 on 2026-10-06), so the chart draws the hunt's levels and flags today's
    pivot apart."""
    row = {"pivot": 100.0, "stop": 92.0}
    scan = {"pivot": 113.6, "stop": 102.0, "breakout_today": True, "volume_ratio": 1.7}
    lv = hunt_view.hunt_levels(row, scan)
    assert lv["pivot"] == 100.0 and lv["stop"] == 92.0
    assert lv["buy_zone"] == (100.0, 105.0) and abs(lv["target"] - 125.0) < 1e-9
    assert lv["breakout_today"] is True and lv["volume_ratio"] == 1.7, "scan-only keys kept"
    assert scan["pivot"] == 113.6, "the scan's levels are not mutated"
    now, pct = hunt_view.pivot_drift(row, scan)
    assert now == 113.6 and abs(pct - 13.6) < 1e-9
    assert hunt_view.pivot_drift(row, {"pivot": 100.3}) is None, "under 0.5% is rounding"
    assert hunt_view.pivot_drift(row, None) is None and hunt_view.pivot_drift(row, {}) is None
    assert hunt_view.hunt_levels({"pivot": 100.0, "stop": ""}, scan)["stop"] == 102.0, \
        "a hunt row without a stop keeps the scan's"
    assert hunt_view.hunt_levels({"pivot": ""}, scan) == scan


def test_hunt_page_chart_path_when_scanned():
    """A name in the latest scan gets the scan's chart with the hunt's levels and the
    shared Step-2 panel; a pivot the scan has since moved is flagged under the chart
    (§6.105(c)). A name the scan no longer holds falls back to the hunt's sheet."""
    with _HuntDir() as h:
        payload = _payload(100.0, 102.0)
        payload["fundamentals"].update({"revenue_qoq": 5.0, "eps_qoq": 7.0,
                                        "operating_margin": 21.0, "margin_trend": 1.5})
        with patch.object(hunt_view, "latest_payloads", return_value={"AAA": payload}):
            at = _apptest()
            if at is None:
                return
            at.run()
            assert not at.exception, at.exception
            text = _rendered_text(at)
            assert "+25.0%" in text and "+5.0%" in text, text[:800]
            assert "The hunt's numbers" not in text, "the shared Step-2 panel"
            assert at.get("plotly_chart") and not at.get("imgs"), "the scan's chart"
            assert "Since the hunt" not in text, "the pivot has not moved"
        moved = _payload(110.0, 102.0)
        with patch.object(hunt_view, "latest_payloads", return_value={"AAA": moved}):
            at = _apptest()
            at.run()
            assert not at.exception, at.exception
            text = _rendered_text(at)
            assert "110.00" in text and "(+10.0%" in text, text[:900]
            assert "**Pivot** 100.00" in text, "the numbers stay the hunt's"
        (h.path / "charts" / "sheets.json").write_text(
            json.dumps({"sheet_001.png": ["BBB", "DDD", "EEE"]}))
        at = _apptest()
        at.run()
        assert not at.exception, at.exception
        assert not at.get("plotly_chart") and not at.get("imgs")
        assert any("No chart" in str(i.value) for i in at.info), "no scan and no sheet"


def test_hunt_page_add_to_watchlist():
    """Add puts the name on the watchlist with the hunt's pivot and answers nothing; an
    answer adds nothing. The two are separate buttons by the user's choice (§6.134)."""
    with _HuntDir():
        at = _apptest()
        if at is None:
            return
        at.run()
        assert at.button(key="tri_add").label == "⭐ Add · pivot 100.00"
        at.button(key="tri_add").click().run()
        assert not at.exception, at.exception
        assert any("AAA added with the pivot frozen at 100.00" in str(t.value) for t in at.toast), \
            [str(t.value) for t in at.toast]
        text = _rendered_text(at)
        assert "✓ on the watchlist" in text and "1 of 3 · **AAA**" in text, "Add stays put"
        disk = load_watchlist(cache.WATCHLIST_JSON)
        assert [e["ticker"] for e in disk] == ["AAA"] and disk[0]["judged_pivot"] == 100.0
        assert disk[0]["note"] == f"weekend hunt {HUNT_DATE}"
        assert triage_view.load_decisions().empty, "Add saves no answer"
        at.button(key="tri_next").click().run()
        at.button(key="tri_yes").click().run()
        assert not at.exception, at.exception
        made = triage_view.decided(triage_view.load_decisions(), HUNT_DATE)
        assert made == {"BBB": "yes"}, made
        assert [e["ticker"] for e in load_watchlist(cache.WATCHLIST_JSON)] == ["AAA"], \
            "a Yes adds nothing"
        # An Add after the answer records the call in the note.
        at.button(key="tri_prev").click().run()
        assert "your call: **Yes**" in _rendered_text(at)
        at.button(key="tri_add").click().run()
        notes = {e["ticker"]: e["note"] for e in load_watchlist(cache.WATCHLIST_JSON)}
        assert notes["BBB"] == f"weekend hunt {HUNT_DATE}: your Yes", notes


def test_hunt_page_start_writes_request():
    """Start leaves the request and disables itself while one is waiting."""
    from src.stock_screener.cockpit import hunt_request as hr
    with _HuntDir():
        at = _apptest()
        if at is None:
            return
        at.run()
        at.button(key="hunt_start").click().run()
        assert not at.exception, at.exception
        assert hr.read_request()["source"] == "cockpit"
        assert any("Requested." in str(i.value) for i in at.info), [str(i.value) for i in at.info]
        assert any("Waiting for the hunt PC" in str(i.value) for i in at.info)
        assert at.button(key="hunt_start").disabled, "Start stays off while a request waits"


def test_hunt_page_status_poll_done():
    """The status line follows the PC's status.json; the first sight of a finished run
    reloads the page once, and a running one is shown with the PC's message."""
    from src.stock_screener.cockpit import hunt_request as hr
    with _HuntDir():
        hr._write(hr.status_path(), {"state": "done", "date": "2026-10-10",
                                     "message": "the hunt is on the Pi",
                                     "updated_at": "2026-10-10T18:20:00"})
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["hunt_seen"] == "2026-10-10T18:20:00"
        assert not at.button(key="hunt_start").disabled
        hr._write(hr.status_path(), {"state": "running", "date": "2026-10-10",
                                     "message": "review attempt 1 of 2",
                                     "updated_at": hr._now()})
        at = _apptest()
        at.run()
        assert any("Hunt running on the PC" in str(i.value)
                   and "review attempt 1 of 2" in str(i.value) for i in at.info)
        assert at.button(key="hunt_start").disabled


# ---- the Triage tab (plan 2026-11-30 §4) ------------------------------------------- #
def test_triage_view_decisions():
    """Two names answered in turn both stay in the file; answering a name again replaces
    its row; a bad answer is refused; the queue is the shown names in rank order."""
    with _HuntDir() as h:
        shown = h.shown
        sl = triage_view.load_shortlist(h.path)
        assert [r["ticker"] for r in triage_view.queue(sl)] == shown, shown
        assert triage_view.load_shortlist(h.root / "missing") is None
        path = triage_view.decisions_path()
        assert path == h.root / "decisions.csv"
        triage_view.save_decision(path, "AAA", HUNT_DATE, "no", 100.0, 1, now="t1")
        triage_view.save_decision(path, "BBB", HUNT_DATE, "watch", 101.0, 1, now="t2")
        triage_view.save_decision(path, "AAA", HUNT_DATE, "yes", 100.0, 1, now="t3")
        made = triage_view.decided(triage_view.load_decisions(), HUNT_DATE)
        assert made == {"AAA": "yes", "BBB": "watch"}, made
        assert path.read_text(encoding="utf-8").count("AAA") == 1
        for bad in (("AAA", "maybe"), ("", "no")):
            try:
                triage_view.save_decision(path, bad[0], HUNT_DATE, bad[1], 1, 1)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{bad} was accepted")
        assert triage_view.area_text("tight", "drifting") == "tight area, drifting"
        assert triage_view.area_text("not_formed", "not_formed") == "no final tight area yet"


def test_hunt_page_triage():
    """The Triage tab steps the shown names with the scan's chart, saves Yes / Watch / No
    and moves on."""
    with _HuntDir() as h:
        shown = h.shown
        payload = _payload(100.0, 102.0)
        with patch.object(hunt_view, "latest_payloads", return_value={shown[0]: payload}):
            at = _apptest()
            if at is None:
                return
            at.run()
            assert not at.exception, at.exception
            tab = at.tabs[0]
            text = " ".join(str(m.value) for m in list(tab.markdown) + list(tab.caption))
            assert f"1 of {len(shown)} · **{shown[0]}**" in text, text[:600]
            assert "0 of" in text and "answered" in text
            assert at.get("plotly_chart"), "the scan's chart with leg lines"
            at.button(key="tri_no").click().run()
            assert not at.exception, at.exception
            made = triage_view.decided(triage_view.load_decisions(), HUNT_DATE)
            assert made == {shown[0]: "no"}, made
            text = " ".join(str(m.value) for m in list(at.tabs[0].markdown))
            assert f"2 of {len(shown)} · **{shown[1]}**" in text, text[:400]


def _candles(at) -> int:
    """How many bars the page's chart draws."""
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    return len(next(t for t in spec["data"] if t["type"] == "candlestick")["x"])


def test_triage_chart_range():
    """The Triage chart opens on the base's own window and can be widened. Until
    2026-12-09 it had no control: the bars were cut to the base window, 16 weeks for 41 of
    the 63 names shown on 2026-12-04, so the run before the base could not be seen at all.
    The user asked for a longer or adjustable chart."""
    payload = _payload(100.0, 102.0)
    df = payload["df"]
    base = bench_view.lookback_days(df, payload)
    assert triage_view.CHART_RANGES[0] == triage_view.RANGE_BASE
    assert triage_view.chart_days("Base", False, df, payload) == base and base is not None
    assert triage_view.chart_days("Base", True, df, payload) is None, "weekly: every bar"
    assert triage_view.chart_days("6M", False, df, payload) == 180
    assert triage_view.chart_days("1Y", True, df, payload) == 365
    assert triage_view.chart_days("2Y / All", False, df, payload) is None
    with _HuntDir() as h:
        with patch.object(hunt_view, "latest_payloads", return_value={h.shown[0]: payload}):
            at = _apptest()
            if at is None:
                return
            at.run()
            assert not at.exception, at.exception
            assert at.radio(key="tri_range").value == "Base"
            assert not at.radio(key="tri_range").disabled
            in_base = _candles(at)
            assert in_base < len(df), (in_base, len(df))
            at.radio(key="tri_range").set_value("2Y / All").run()
            assert not at.exception, at.exception
            assert _candles(at) == len(df), "every daily bar"
            at.toggle(key="tri_weekly").set_value(True).run()
            assert not at.exception, at.exception
            assert _candles(at) < in_base, "weekly bars"
            at.button(key="tri_next").click().run()
            assert not at.exception, at.exception
            assert at.radio(key="tri_range").disabled, "a name with no bars"
            at.button(key="tri_prev").click().run()
            assert at.radio(key="tri_range").value == "2Y / All", "the choice is kept"
            assert at.toggle(key="tri_weekly").value is True


def _day_lines(fig: dict) -> list:
    """The bar dates (``YYYY-MM-DD``) of a figure's dotted white vertical lines."""
    return [str(s["x0"])[:10] for s in fig.get("layout", {}).get("shapes", [])
            if s.get("line", {}).get("color") == "white"
            and s.get("line", {}).get("dash") == "dot" and s.get("x0") == s.get("x1")]


def test_triage_hunt_day_line():
    """The Triage chart marks the hunt's day with a dotted white line. The chart is drawn
    from the latest scan while Step 4 shows the hunt's numbers: on 2026-12-09 GFF's chart
    read 18, 9, 6, 8 against the hunt's 12, 18, 9, 6, 4 of 2026-12-04, with nothing to show
    which bars were newer than the user's answer. The user asked for the line."""
    assert triage_view.hunt_day({"scan_time": "2026-12-04 16:40:23.3"}) == \
        pd.Timestamp("2026-12-04")
    assert triage_view.hunt_day({}) is None
    assert triage_view.hunt_day({"scan_time": "soon"}) is None
    df = _payload(100.0, 102.0)["df"]
    fri = [x for x in df.index if x.dayofweek == 4][-3]
    one = lambda **kw: _day_lines(json.loads(build_chart("AAA", df, **kw).to_json()))  # noqa: E731
    assert one() == []
    assert one(day_line=fri) == [str(fri.date())]
    assert one(day_line=fri + pd.Timedelta(days=1)) == [str(fri.date())], \
        "a Saturday: the last bar before it"
    assert one(day_line=fri - pd.Timedelta(days=2), weekly=True) == [str(fri.date())], \
        "weekly: the week holding the day"
    assert one(day_line=df.index[-1] + pd.Timedelta(days=30)) == [str(df.index[-1].date())]
    assert one(day_line=df.index[0], lookback_days=30) == [], "outside the window"
    assert one(day_line=df.index[0] - pd.Timedelta(days=5)) == [], "before the first bar"
    with _HuntDir() as h:
        payload = _payload(100.0, 102.0)
        with patch.object(hunt_view, "latest_payloads", return_value={h.shown[0]: payload}):
            at = _apptest()
            if at is None:
                return
            at.run()
            assert not at.exception, at.exception
            spec = json.loads(at.get("plotly_chart")[0].proto.spec)
            assert _day_lines(spec) == [str(payload["df"].index[-1].date())], \
                "the fixture's scan is newer than its bars"


def test_triage_find_box():
    """The Triage tab's find box jumps to any shown name and follows the other controls.
    Until 2026-12-10 the only way to a name was Prev and Next, one chart at a time, through
    63 shown names on 2026-12-04; the user asked for a search or dropdown."""
    queue = [{"ticker": "AAA"}, {"ticker": "BBB"}, {"ticker": "DDD"}]
    assert triage_view.find_labels(queue, {"BBB": "watch", "DDD": "maybe"}) == {
        "AAA": "1 · AAA", "BBB": "2 · BBB · Watch", "DDD": "3 · DDD"}
    with _HuntDir() as h:
        shown = h.shown
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        box = at.selectbox(key="tri_pick")
        assert list(box.options) == [f"{i + 1} · {t}" for i, t in enumerate(shown)]
        assert box.value == shown[0]
        at.selectbox(key="tri_pick").set_value(shown[2]).run()
        assert not at.exception, at.exception
        head = " ".join(str(m.value) for m in at.tabs[0].markdown)
        assert f"3 of {len(shown)} · **{shown[2]}**" in head, head[:300]
        at.button(key="tri_watch").click().run()
        assert not at.exception, at.exception
        assert at.selectbox(key="tri_pick").value == shown[0], "the box follows an answer"
        assert f"3 · {shown[2]} · Watch" in list(at.selectbox(key="tri_pick").options)
        at.button(key="tri_next").click().run()
        assert at.selectbox(key="tri_pick").value == shown[1], "and Next"


def test_hunt_page_triage_without_shortlist():
    """A hunt from before the shortlist says so on the Triage tab; its narrative and
    stored report still open."""
    with _HuntDir() as h:
        (h.path / "shortlist.csv").unlink()
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        assert any("no shortlist" in str(i.value) for i in at.tabs[0].info)
        assert not [b for b in at.button if b.key and b.key.startswith("tri_")]
        assert "Thin **breadth**." in _rendered_text(at)
        assert not any("no report.html" in str(i.value) for i in at.info)


if __name__ == "__main__":
    from tests.cockpit._common import run_suite
    raise SystemExit(run_suite(globals(), "hunt page"))
