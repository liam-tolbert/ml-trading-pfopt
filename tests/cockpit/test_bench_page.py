"""Hand Bench page and its bench_view module.

The page labels the hand benchmark's frozen frames; answers go to an overlay under
data/cockpit/bench/ and never into labels.csv. These tests build a three-name benchmark
from the synthetic market, so the real fixture is never read or written.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tests.cockpit._common import *  # noqa: F401,F403
from tests.cockpit._common import ROOT, _rendered_text, _synthetic_slice

from src.stock_screener.cockpit import bench_view, cache  # noqa: E402
from src.stock_screener.cockpit.charts import build_chart  # noqa: E402
from src.stock_screener.hunt import bench as bn  # noqa: E402
from src.stock_screener.hunt import pipeline as pl  # noqa: E402
from src.stock_screener.hunt import reviewer as rv  # noqa: E402

PAGE = ROOT / "src" / "stock_screener" / "cockpit" / "pages" / "5_Hand_Bench.py"
NOW = "2026-11-03T10:00:00+00:00"


class _BenchDir:
    """A temp benchmark of three synthetic names, the first answered PASS-, and the
    patches the page needs: BENCH_DIR, CACHE_DIR (the overlay's root) and the hunt's
    watchlist read."""

    def __enter__(self):
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.bench = root / "bench"
        self.answers = root / "data" / "bench" / "answers.csv"
        prices, _, _ = _synthetic_slice()
        self.tickers = sorted(prices)[:3]
        frames = {t: prices[t] for t in self.tickers}
        self.date = max(df.index[-1] for df in frames.values()).strftime("%Y-%m-%d")
        rows = [{"ticker": t, "scan_date": self.date} for t in self.tickers]
        rows[0]["verdict"] = "PASS-"
        bn._write(self.bench, self.date, frames, {t: 90 for t in self.tickers}, "test", rows)
        self._patches = [patch.object(bn, "BENCH_DIR", self.bench),
                         patch.object(cache, "CACHE_DIR", root / "data"),
                         patch.object(pl, "_watchlist_tickers", lambda: [])]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        self._td.cleanup()


def _full_form(first: bool = True) -> dict:
    return {q: rv.FORM[q][0 if first else -1] for q in bench_view.QUESTIONS}


# ---- bench_view ------------------------------------------------------------ #
def test_bench_view_read_is_baseline_plus_overlay():
    """What the page shows is labels.csv with the overlay's rows on top; the queue
    skips answered names and keeps benchmark order."""
    with _BenchDir() as h:
        t0, t1, t2 = h.tickers
        names = bench_view.manifest(h.bench)
        base = bench_view.baseline(h.bench)
        assert bench_view.overlay(h.answers) == {}, "no overlay reads as empty"
        bench_view.save_answer(h.bench, h.answers, t1, "FAIL", {"pattern": "no_base"},
                               now=NOW)
        over = bench_view.overlay(h.answers)
        labels = bench_view.effective_labels(base, over)
        assert labels[t0]["verdict"] == "PASS-" and labels[t1]["verdict"] == "FAIL"
        assert labels[t1]["pattern"] == "no_base" and labels[t1]["labelled_at"] == NOW
        assert not labels[t2]["verdict"] and bench_view.progress(labels) == (2, 3)
        assert [m["ticker"] for m in bench_view.queue(names, labels, True)] == [t2]
        assert [m["ticker"] for m in bench_view.queue(names, labels, False)] == h.tickers
        assert bench_view.queue(names, labels, False, "1999-01-01") == []


def test_bench_view_labels_csv_is_the_merged_file():
    """The download is labels.csv with the overlay applied, in benchmark order, so what
    the page hands out is what a merge would commit."""
    with _BenchDir() as h:
        t0, t1, t2 = h.tickers
        bench_view.save_answer(h.bench, h.answers, t2, "PASS", {"volume": "drying_up"},
                               now=NOW)
        names = bench_view.manifest(h.bench)
        labels = bench_view.effective_labels(bench_view.baseline(h.bench),
                                             bench_view.overlay(h.answers))
        text = bench_view.labels_csv(names, labels)
        lines = text.splitlines()
        assert lines[0] == ",".join(bn.BENCH_LABEL_COLUMNS) and "labelled_at" not in text
        assert lines[1:] == [f"{t0},{h.date},PASS-,,,,,,,,", f"{t1},{h.date},,,,,,,,,",
                             f"{t2},{h.date},PASS,,,,,drying_up,,,"]
        assert "\r" not in text


def test_bench_view_save_prunes_identical_rows():
    """An answer equal to the baseline's has nothing to merge and leaves no overlay row;
    a changed one is one row, re-saving the baseline's answer removes it again."""
    with _BenchDir() as h:
        t0 = h.tickers[0]
        bench_view.save_answer(h.bench, h.answers, t0, "PASS-", {}, now=NOW)
        assert h.answers.exists() and bn.read_label_rows(h.answers) == []
        bench_view.save_answer(h.bench, h.answers, t0, "FAIL", {}, now=NOW)
        rows = bn.read_label_rows(h.answers)
        assert len(rows) == 1 and rows[0]["verdict"] == "FAIL"
        assert rows[0]["scan_date"] == h.date and rows[0]["labelled_at"] == NOW
        bench_view.save_answer(h.bench, h.answers, t0, "PASS-", {}, now=NOW)
        assert bn.read_label_rows(h.answers) == []


def test_bench_view_save_refuses_bad_answers():
    with _BenchDir() as h:
        t0 = h.tickers[0]
        for args in ((t0, "MAYBE", {}), (t0, "PASS", {"pattern": "cup"}),
                     (t0, "PASS", {"colour": "red"}), ("QQQ", "PASS", {})):
            try:
                bench_view.save_answer(h.bench, h.answers, *args, now=NOW)
                assert False, f"accepted {args}"
            except ValueError:
                pass
        assert not h.answers.exists(), "a refused save writes nothing"


def test_bench_view_hint_needs_all_eight():
    """The verdict table's read of the user's own answers shows only once every question
    is answered; blanks from the widgets read as no answer."""
    with _BenchDir() as h:
        name = bench_view.load_name(h.bench, bench_view.manifest(h.bench)[0])
        assert name["payload"] is not None and name["drow"]["stop_room"] is not None
        form = _full_form()
        got = bench_view.hint(form, name["facts"], name["drow"])
        assert got is not None and got[0] in pl.VERDICTS and got[1]
        assert bench_view.hint({**form, "pivot": ""}, name["facts"], name["drow"]) is None
        assert bench_view.hint(form, None, None) is None
        assert bench_view.form_from_widgets({"pattern": bench_view.BLANK, "volume": None,
                                             "pivot": "clear"}) == {
            "pattern": "", "volume": "", "pivot": "clear"}


def test_bench_view_form_text_covers_every_choice():
    """Every question and every choice has plain wording; a question's tooltip names each
    choice's label and says what a disqualifier or caveat does to the verdict."""
    for q in bench_view.QUESTIONS:
        assert set(bench_view.CHOICE_TEXT[q]) == set(rv.FORM[q]), q
        title, what = bench_view.QUESTION_TEXT[q]
        assert title.endswith("?") and what, q
        tip = bench_view.question_help(q)
        for a in rv.FORM[q]:
            label, meaning = bench_view.CHOICE_TEXT[q][a]
            assert label and meaning and f"**{label}**: {meaning}" in tip, (q, a)
            assert "_" not in label, (q, a)
            assert bench_view.choice_label(q, a) == label
    assert bench_view.choice_label("pattern", bench_view.BLANK) == bench_view.BLANK
    assert "makes the verdict FAIL" in bench_view.question_help("pattern")
    assert "the best the verdict can be is PASS-" in bench_view.question_help("pivot")
    assert "never changes the verdict" in bench_view.question_help("swings_match")
    assert "never changes the verdict" not in bench_view.question_help("volume")
    codes = {c for _, _, c in rv._DQ} | {c for _, _, c in rv._CAV} | set(rv._MEASURED)
    assert codes | {"OK", "CAV:no-dryup", "CAV:thin"} <= set(bench_view.CODE_TEXT)
    assert bench_view.codes_text(["CAV:pivot", "CAV:thin"]) == (
        "no single clear buy point, too thinly traded for a full position")
    assert "PASS-" in bench_view.VERDICT_HELP and "FAIL" in bench_view.VERDICT_HELP


def test_bench_view_leg_lines():
    """``build_chart(leg_lines=True)`` draws each contraction in the window as a black
    peak-to-trough line with its depth at the trough, in the daily and weekly views."""
    prices, _, _ = _synthetic_slice()
    best = None
    for t, df in prices.items():
        _, payload = pl.payload_from_frame(t, df, 90)
        cons = payload["vcp"].get("contractions") or []
        if best is None or len(cons) > len(best[2]):
            best = (t, df, cons, payload)
    t, df, cons, payload = best
    assert cons, "the synthetic market holds at least one contraction"
    days = bench_view.lookback_days(df)
    fig = build_chart(t, df, vcp=payload["vcp"], levels=bench_view.chart_levels(payload),
                      lookback_days=days, leg_lines=True)
    legs = [tr for tr in fig.data if getattr(tr, "mode", None) == "lines+markers+text"]
    start = df.index[-1] - pd.Timedelta(days=days) if days else df.index[0]
    want = [c for c in cons[-6:] if c["trough_date"] >= start]
    assert len(legs) == len(want) and all(tr.line.color == "black" for tr in legs)
    assert [tr.text[1] for tr in legs] == [f"{c['drawdown_pct']:.0f}%" for c in want]
    plain = build_chart(t, df, vcp=payload["vcp"], lookback_days=days)
    assert not [tr for tr in plain.data if getattr(tr, "mode", None) == "lines+markers+text"]
    weekly = build_chart(t, df, vcp=payload["vcp"], weekly=True, leg_lines=True)
    wlegs = [tr for tr in weekly.data if getattr(tr, "mode", None) == "lines+markers+text"]
    widx = set(weekly.data[0].x)
    assert len(wlegs) == len(cons[-6:]) and all(x in widx for tr in wlegs for x in tr.x), \
        "weekly legs end on plotted bars"


# ---- the page ---------------------------------------------------------------- #
def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as e:                  # pragma: no cover
        print(f"  SKIP (AppTest unavailable: {e})")
        return None
    return AppTest.from_file(str(PAGE), default_timeout=120)


def test_bench_page_empty_state():
    """Without the fixture (the Pi before the image carries it) the page says so."""
    with tempfile.TemporaryDirectory() as td:
        with patch.object(bn, "BENCH_DIR", Path(td) / "none"):
            at = _apptest()
            if at is None:
                return
            at.run()
            assert not at.exception, at.exception
            assert len(at.info) == 1 and "manifest.csv" in at.info[0].value
            assert not at.get("plotly_chart")


def test_bench_page_save_advances_queue():
    """Every name queues by default, labelled ones with their verdict shown. With
    "unlabelled only" the queue starts at the first unlabelled name; Save writes the
    overlay, the name leaves the queue and the next one shows; the counts follow."""
    with _BenchDir() as h:
        t0, t1, t2 = h.tickers
        at = _apptest()
        if at is None:
            return
        at.run()
        assert not at.exception, at.exception
        text = _rendered_text(at)
        assert "1 of 3 labelled" in text and f"**{t0}**" in text and "1 of 3" in text
        assert "your verdict" in text and "judgement call" in text
        at.checkbox(key="hb_unlabelled").set_value(True).run()
        text = _rendered_text(at)
        assert f"**{t1}**" in text and "1 of 2" in text
        assert at.get("plotly_chart"), "the chart is drawn"
        assert "tier" not in text.lower() and "DQ:" not in text and "CAV:" not in text, \
            "nothing of the program's verdict or tier shows"
        at.radio(key=f"hb_verdict_{t1}").set_value("FAIL").run()
        at.radio(key=f"hb_pattern_{t1}").set_value("no_base").run()
        at.button(key="hb_save").click().run()
        assert not at.exception, at.exception
        rows = bn.read_label_rows(h.answers)
        assert len(rows) == 1 and rows[0]["ticker"] == t1 and rows[0]["verdict"] == "FAIL"
        assert rows[0]["pattern"] == "no_base" and rows[0]["labelled_at"]
        text = _rendered_text(at)
        assert "2 of 3 labelled" in text and "1 waiting to be merged" in text
        assert f"**{t2}**" in text and "1 of 1" in text
        assert (h.bench / "labels.csv").read_text().count("FAIL") == 0, \
            "labels.csv is never written by the page"
        at.radio(key=f"hb_verdict_{t2}").set_value("PASS").run()
        at.button(key="hb_save").click().run()
        assert len(at.info) == 1 and "labelled" in at.info[0].value, "an empty queue"


def test_bench_page_hint_only_when_complete():
    """The verdict table's read appears once all eight questions are answered, orange when
    it differs from the chosen verdict."""
    with _BenchDir() as h:
        t1 = h.tickers[1]
        at = _apptest()
        if at is None:
            return
        at.run()
        at.checkbox(key="hb_unlabelled").set_value(True).run()
        form = _full_form()
        for q, a in list(form.items())[:-1]:
            at.radio(key=f"hb_{q}_{t1}").set_value(a)
        at.run()
        assert "verdict table says" not in _rendered_text(at)
        last = list(form)[-1]
        at.radio(key=f"hb_{last}_{t1}").set_value(form[last]).run()
        assert not at.exception, at.exception
        text = _rendered_text(at)
        assert "verdict table says" in text
        name = bench_view.load_name(h.bench, bench_view.manifest(h.bench)[1])
        want, codes = bench_view.hint(form, name["facts"], name["drow"])
        assert f"**{want}**" in text
        assert bench_view.codes_text(codes) in text, "the hint speaks plain words"
        assert "CAV:" not in text and "DQ:" not in text, "no codes on the page"
        assert at.radio(key=f"hb_pattern_{t1}").label == "What shape is the base?"
        other = next(v for v in pl.VERDICTS if v != want)
        at.radio(key=f"hb_verdict_{t1}").set_value(other).run()
        assert ":orange[" in _rendered_text(at), "a mismatch is flagged"


def test_bench_page_weekly_and_overlays_toggle():
    with _BenchDir() as h:
        at = _apptest()
        if at is None:
            return
        at.run()
        at.toggle(key="hb_weekly").set_value(True).run()
        assert not at.exception and at.get("plotly_chart")
        at.checkbox(key="hb_overlays").set_value(False).run()
        assert not at.exception and at.get("plotly_chart")
        assert "1 of 3" in _rendered_text(at), "all names queue by default"
        at.button(key="hb_next").click().run()
        assert "2 of 3" in _rendered_text(at)
        at.radio(key=f"hb_verdict_{h.tickers[1]}").set_value("PASS").run()
        at.button(key="hb_save").click().run()
        assert not at.exception, at.exception
        assert "3 of 3" in _rendered_text(at), "a save with every name queued steps forward"
