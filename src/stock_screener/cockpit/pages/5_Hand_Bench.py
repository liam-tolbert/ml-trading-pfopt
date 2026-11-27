"""Hand Bench page: label the hand benchmark's charts in the browser, on the Pi or the
laptop.

The benchmark (hunt/bench.py, tests/fixtures/hand_bench/) is the user's own verdicts on
frozen charts; ``hunt bench-score`` scores the detector and rules against them. This page
draws each frozen frame with today's detector, shows nothing of the program's verdict or
tier, and takes the user's verdict and form answers. They go to
data/cockpit/bench/answers.csv; ``hunt bench-merge`` on the laptop folds them into
labels.csv for the commit.

Run the app from the project root: ``streamlit run src/stock_screener/cockpit/app.py`` and
pick "Hand Bench" from the page nav.
"""
from __future__ import annotations

import sys
from pathlib import Path

# The cockpit imports need the repo root on sys.path. From pages/: pages=0, cockpit=1,
# stock_screener=2, src=3, root=4.
ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.stock_screener.cockpit import bench_view  # noqa: E402 (module import: tests can patch it)
from src.stock_screener.cockpit import scan_worker  # noqa: E402
from src.stock_screener.cockpit.charts import build_chart  # noqa: E402
from src.stock_screener.hunt import pipeline as pl  # noqa: E402

# Does nothing under AppTest.
scan_worker.autostart()

st.set_page_config(page_title="Hand Bench", page_icon="🏷️", layout="wide")
# Same reduced padding as app.py, so the first row isn't hidden under Streamlit's header.
st.markdown(
    "<style>.block-container{padding-top:4rem;padding-bottom:1rem;}"
    'div[data-testid="stVerticalBlock"]{gap:0.4rem;}</style>',
    unsafe_allow_html=True)

CHART_HEIGHT = 560
_VERDICT_COLOR = {"PASS": "green", "PASS-": "orange", "FAIL": "red"}


# ---- callbacks: a click MUST change state before the header renders ------------------ #
def _go(delta: int, n: int) -> None:
    st.session_state["hb_idx"] = (int(st.session_state.get("hb_idx", 0)) + delta) % n


def _reset_idx() -> None:
    st.session_state["hb_idx"] = 0


def _jump() -> None:
    # The box counts from 1, as the header does.
    st.session_state["hb_idx"] = int(st.session_state["hb_jump"]) - 1


def _pick(tickers: list) -> None:
    st.session_state["hb_idx"] = tickers.index(st.session_state["hb_pick"])


def _save_cb(ticker: str) -> None:
    verdict = st.session_state.get(f"hb_verdict_{ticker}")
    try:
        bench_view.save_answer(bench_view.bench_root(), bench_view.answers_path(),
                               ticker, verdict)
    except (OSError, ValueError) as e:
        st.session_state["hb_msg"] = f"Could not save {ticker}: {e}"
        return
    st.session_state["hb_msg"] = f"Saved {ticker}: {verdict}"
    # With "unlabelled only" the saved name leaves the queue and the next one takes its
    # place; otherwise step forward.
    if not st.session_state.get("hb_unlabelled", False):
        st.session_state["hb_idx"] = int(st.session_state.get("hb_idx", 0)) + 1


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False)
def _manifest(path: str, mtime: float) -> list:
    # The same for every visitor; the mtime key refreshes it after a bench-draw.
    return bench_view.manifest(Path(path))


# ---- the benchmark ------------------------------------------------------------------- #
bench = bench_view.bench_root()
if not (bench / "manifest.csv").exists():
    st.info("No hand benchmark on this machine: tests/fixtures/hand_bench/ has no "
            "manifest.csv.")
    st.stop()

names = _manifest(str(bench), _mtime(bench / "manifest.csv"))
base = bench_view.baseline(bench)
over = bench_view.overlay(bench_view.answers_path())
labels = bench_view.effective_labels(base, over)
done, total = bench_view.progress(labels)
dates = sorted({m["scan_date"] for m in names})

tcol, pcol, ucol, dcol, xcol = st.columns([2.2, 2, 1.2, 1.2, 1.2], vertical_alignment="center")
tcol.markdown("### 🏷️ Hand Bench",
              help="Your own verdict on each frozen chart. The detector's legs, pivot and "
                   "stop are drawn as hints; its verdict and tier are not shown. Answers "
                   "wait in data/cockpit/bench/answers.csv until `hunt bench-merge` folds "
                   "them into the benchmark.")
pcol.markdown(f"**{done} of {total} labelled**"
              + (f" · {len(over)} waiting to be merged" if over else ""))
unlabelled_only = ucol.checkbox("Unlabelled only", value=False, key="hb_unlabelled",
                                on_change=_reset_idx)
date = dcol.selectbox("Scan", ["all", *dates], key="hb_date", label_visibility="collapsed",
                      on_change=_reset_idx)
xcol.download_button("⬇ labels.csv", data=bench_view.labels_csv(names, labels),
                     file_name="labels.csv", mime="text/csv", key="hb_download",
                     width="stretch",
                     help="labels.csv as a merge would leave it: the benchmark's answers "
                          "with this machine's unmerged ones applied.")
if st.session_state.get("hb_msg"):
    st.toast(st.session_state.pop("hb_msg"), icon="🏷️")

q = bench_view.queue(names, labels, unlabelled_only, None if date == "all" else date)
if not q:
    st.info("Every name here is labelled." if unlabelled_only
            else "No benchmark name matches these filters.")
    st.stop()

n = len(q)
idx = int(st.session_state.get("hb_idx", 0)) % n
m = q[idx]
t = m["ticker"]
cur = labels.get(t, {})

# ---- one name: chart left, verdict right -------------------------------------------- #
loaded = st.session_state.setdefault("hb_names", {})
key = (t, _mtime(bench / "manifest.csv"))
if key not in loaded:
    loaded[key] = bench_view.load_name(bench, m)
name = loaded[key]
df, payload = name["df"], name["payload"]

pcol2, jcol, scol, hcol, ncol = st.columns([1, 0.9, 1.7, 4.4, 1], vertical_alignment="center")
pcol2.button("◀ Prev", key="hb_prev", on_click=_go, args=(-1, n), width="stretch")
# Both boxes MUST show the current name after Prev, Next or a save moved it.
st.session_state["hb_jump"] = idx + 1
st.session_state["hb_pick"] = t
jcol.number_input("Go to", min_value=1, max_value=n, step=1, key="hb_jump",
                  on_change=_jump, label_visibility="collapsed",
                  help=f"Type a position from 1 to {n} and press Enter to jump to it.")
tickers = [x["ticker"] for x in q]
pos = {x: i + 1 for i, x in enumerate(tickers)}
scol.selectbox("Find a ticker", tickers, key="hb_pick", on_change=_pick, args=(tickers,),
               label_visibility="collapsed",
               format_func=lambda x: " · ".join(
                   [str(pos[x]), x, *([labels[x]["verdict"]]
                                      if labels.get(x, {}).get("verdict") else [])]),
               help="Type to search the list by ticker, position or verdict.")
ncol.button("Next ▶", key="hb_next", on_click=_go, args=(1, n), width="stretch")
head = f"#### {idx + 1} of {n} · **{t}** · scan {m['scan_date']} · RS {m['rs']}"
if cur.get("verdict"):
    head += f" · your verdict :{_VERDICT_COLOR[cur['verdict']]}-background[{cur['verdict']}]"
hcol.markdown(head)

colChart, colVerdict = st.columns([2.2, 1])
with colChart:
    o1, o2, _ = st.columns([1, 1.6, 3])
    weekly = o1.toggle("Weekly", key="hb_weekly")
    overlays = o2.checkbox("Detector overlays", value=True, key="hb_overlays")
    window = None if weekly else bench_view.lookback_days(df, payload)
    if payload is not None:
        fig = build_chart(t, df, vcp=payload.get("vcp"),
                          levels=bench_view.chart_levels(payload), show_overlays=overlays,
                          weekly=weekly, lookback_days=window, leg_lines=True)
    else:
        fig = build_chart(t, df, weekly=weekly, lookback_days=window)
        st.caption(":orange[The detector could not read this frame; plain bars only.]")
    fig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=24, t=30, b=6))
    st.plotly_chart(fig, width="stretch")

with colVerdict:
    st.caption(bench_view.VERDICT_NOTE)
    # The numbers come from the black lines, so they show only when the lines do.
    shrunk = bench_view.shrink(payload) if overlays else None
    if shrunk is not None:
        st.markdown(bench_view.shrink_text(shrunk),
                    help="Arithmetic on the black lines, which are the detector's read of "
                         "the swings. Where a line sits on a one-day spike or misses a "
                         "swing, judge by eye instead.")
    vopts = list(pl.VERDICTS)
    vidx = vopts.index(cur["verdict"]) if cur.get("verdict") in vopts else None
    verdict = st.radio("Verdict", vopts, index=vidx, key=f"hb_verdict_{t}",
                       captions=[bench_view.VERDICT_NOTES[v] for v in vopts])
    st.button("💾 Save", key="hb_save", on_click=_save_cb, args=(t,),
              disabled=verdict is None, width="stretch")
