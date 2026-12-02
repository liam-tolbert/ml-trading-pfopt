"""Weekend Hunt page: start a hunt (the weekend review of the scan's candidate charts) on
the hunt PC and review its picks one at a time.

The hunt itself runs on the Windows PC (scripts/hunt/), which copies each result folder
to ``data/cockpit/hunt/<date>/`` on the Raspberry Pi. Start writes a request file
(``hunt_request``) that a script on the PC checks for over ssh. This page reads those
folders. The Triage tab steps through the hunt's shortlist one chart at a time for the
user's Yes, Watch or No (``triage_view``), with no rules verdict in sight. The Review tab
shows every PASS ticker, group by group, with the chart, the verdict, the Step-2
fundamentals, the entry numbers and the catalyst summary, and an Add-to-watchlist button.
Step 4 stays with the user: nothing here places or submits an order.

Run the app from the project root: ``streamlit run src/stock_screener/cockpit/app.py`` and
pick "Weekend Hunt" from the page nav.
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
import streamlit.components.v1 as components  # noqa: E402
from streamlit.errors import StreamlitAPIException  # noqa: E402

from src.stock_screener.cockpit import advisories  # noqa: E402 (chart marks)
from src.stock_screener.cockpit import bench_view  # noqa: E402 (the chart window)
from src.stock_screener.cockpit import hunt_view  # noqa: E402 (module import: tests can replace it)
from src.stock_screener.cockpit import scan_worker  # noqa: E402
from src.stock_screener.cockpit import triage_view  # noqa: E402
from src.stock_screener.cockpit.charts import build_chart  # noqa: E402
from src.stock_screener.cockpit.export import load_watchlist, watchlist_tickers  # noqa: E402
from src.stock_screener.cockpit import cache  # noqa: E402
from src.stock_screener.cockpit.panels import (render_step2_from_hunt_row,  # noqa: E402
                                               render_step2_panel, step_badge)

# Start the stock scan in the background, so the charts here come from the latest
# scan. Does nothing under AppTest.
scan_worker.autostart()

st.set_page_config(page_title="Weekend Hunt", page_icon="🔭", layout="wide")
# Same reduced padding as app.py, so the first row isn't hidden under Streamlit's header.
# Tighter gaps and slightly smaller body text than the other pages: this one is read a
# ticker at a time and MUST show the most per screen.
st.markdown(
    "<style>.block-container{padding-top:4rem;padding-bottom:1rem;}"
    'div[data-testid="stVerticalBlock"]{gap:0.4rem;}'
    'div[data-testid="stMarkdownContainer"] p,div[data-testid="stMarkdownContainer"] li'
    "{font-size:0.9rem;line-height:1.4;}</style>",
    unsafe_allow_html=True)

_VERDICT_COLOR = {"PASS": "green", "PASS-": "orange", "FAIL": "red"}
# The page MUST fit a ticker's chart, verdict and entry numbers on one laptop screen
# without scrolling; the scan page keeps the full 720 px chart.
CHART_HEIGHT = 500
SHEET_WIDTH = 560          # the ticker's panel of the hunt's review sheet
REPORT_HEIGHT = 820        # the iframe scrolls itself; the page does not


def _rerun_app() -> None:
    """Rerun the whole app from inside an ``st.fragment``. AppTest runs fragments as part
    of the page and rejects ``scope="app"``, so fall back to a plain rerun there."""
    try:
        st.rerun(scope="app")
    except StreamlitAPIException:
        st.rerun()


# ---- callbacks: a click MUST change state before the header renders ------------------ #
def _go(delta: int, n: int) -> None:
    st.session_state["hunt_idx"] = (int(st.session_state.get("hunt_idx", 0)) + delta) % n


def _tri_go(delta: int, n: int) -> None:
    st.session_state["tri_idx"] = (int(st.session_state.get("tri_idx", 0)) + delta) % n


def _tri_cb(decision: str, row: dict, hunt_date: str, n: int) -> None:
    try:
        triage_view.save_decision(triage_view.decisions_path(), row["ticker"], hunt_date,
                                  decision, row.get("pivot"), row.get("n_legs"))
    except (OSError, ValueError) as e:
        st.session_state["tri_msg"] = f"Could not save the answer: {e}"
        return
    st.session_state["tri_idx"] = (int(st.session_state.get("tri_idx", 0)) + 1) % n


def _start_cb() -> None:
    try:
        _, created = hunt_view.request_hunt()
    except OSError as e:
        st.session_state["hunt_msg"] = f"Could not write the request: {e}"
        return
    st.session_state["hunt_msg"] = ("Requested. The hunt PC picks it up within seconds "
                                    "when it is awake; asleep, it runs it when it next wakes."
                                    if created else "A request is already waiting for the PC.")


def _wl_add_cb(pick: hunt_view.Pick, hunt_date: str) -> None:
    merged, added = hunt_view.add_to_watchlist(
        st.session_state.get("watchlist"), pick.ticker, pick.row.get("pivot"),
        hunt_date, pick.verdict, pick.notes)
    if "watchlist" in st.session_state:
        st.session_state["watchlist"] = merged
    # A trade plan built for the old list is out of date once the list changes (app.py
    # does the same).
    st.session_state.pop("trade_plan", None)
    st.session_state.pop("trade_result", None)
    st.session_state["hunt_wl_msg"] = (f"{pick.ticker} added with the pivot frozen at "
                                       f"{float(pick.row.get('pivot') or 0):.2f}."
                                       if added else f"{pick.ticker} is already on the watchlist.")


# ---- header: one row — title, which hunt, Start ---------------------------------------- #
dirs = hunt_view.hunt_dirs()
date_names = [d.name for d in dirs]
progress = hunt_view.hunt_progress()
_active = progress["state"] in ("requested", "claimed", "running")
tcol, dcol, scol = st.columns([2, 2, 1.3], vertical_alignment="center")
tcol.markdown("### 🔭 Weekend Hunt",
              help="Every Tier-A (top-grade) base from the scan, reviewed on the hunt PC; the "
                   "stocks that PASS show here, one at a time. Step 4 — the buy — is yours.")
if date_names:
    if st.session_state.get("hunt_date") not in date_names:
        st.session_state["hunt_date"] = date_names[0]
    hunt_date = dcol.selectbox(
        "Hunt", date_names, key="hunt_date", label_visibility="collapsed",
        format_func=lambda d: f"Hunt of {d}" + (" (latest)" if d == date_names[0] else ""))
scol.button("▶ Start weekend hunt", key="hunt_start", on_click=_start_cb,
            disabled=_active, width="stretch",
            help="The hunt PC watches for requests while awake; asleep, it runs the request "
                 "when it next wakes. The Friday 18:00 hunt is requested by the Raspberry Pi "
                 "itself.")
if st.session_state.get("hunt_msg"):
    st.info(st.session_state.pop("hunt_msg"))

_iv = "10s" if _active else None


@st.fragment(run_every=_iv)
def _hunt_status_line() -> None:
    """The request's progress, re-read every 10 s while one is pending. The first time it
    sees a finished or failed run, it reruns the app so the new folder shows."""
    p = hunt_view.hunt_progress()
    state = p["state"]
    if state == "requested":
        st.info(f"Waiting for the hunt PC to pick up the request made "
                f"{p.get('requested_at') or '?'} (it must be awake).")
    elif state in ("claimed", "running"):
        st.info(f"Hunt running on the PC · {p.get('message') or 'starting'} …")
    elif state in ("done", "error") and st.session_state.get("hunt_seen") != p.get("updated_at"):
        st.session_state["hunt_seen"] = p.get("updated_at")
        if state == "done":
            st.success("The hunt finished and is on the Pi; loading it.")
        else:
            st.error(f"The hunt failed on the PC: {p.get('message') or 'see its log'}")
        _rerun_app()


_hunt_status_line()

if not dirs:
    st.info("No weekend hunt yet. Run one from the hunt PC, or press Start.")
    st.stop()

hunt_path = dirs[date_names.index(hunt_date)]
state, why = hunt_view.load_state_safe(hunt_path)
if state is None:
    st.error(f"This hunt folder could not be read: {why}")
    st.stop()

meta = state.meta
regime = (meta.get("regime") or {}).get("regime", "?")
# The verdict counts stay on the Review tab: the Triage tab MUST NOT show the rules' view.
st.caption(f"Scan of **{str(meta.get('scan_time', ''))[:10]}** · market **{regime}** · "
           f"{meta.get('n_eligible', len(state.diag_rows))} Tier A names")

tab_triage, tab_review, tab_narr, tab_report = st.tabs(
    ["Triage", "Review", "Narrative", "Report"])

# ---- Triage: the shortlist, one chart at a time, for Yes / Watch / No ------------------ #
with tab_triage:
    sl = triage_view.load_shortlist(hunt_path)
    if sl is None:
        st.info("This hunt has no shortlist. Its PASS names are under Review.")
    else:
        tq = triage_view.queue(sl)
        made = triage_view.decided(triage_view.load_decisions(), hunt_date)
        hid = triage_view.hidden_counts(sl)
        n_made = sum(1 for r in tq if r["ticker"] in made)
        st.caption(f"{len(tq)} of {len(sl)} names shown · "
                   + (("hidden: " + " · ".join(f"{k} {v}" for k, v in hid.items()) + " · ")
                      if hid else "")
                   + f"{n_made} of {len(tq)} answered",
                   help="A name is hidden when it closed under its 200-day during the base, "
                        "is over 5% past the pivot or over 5% below it, has earnings within "
                        "21 days, or got your No on the same base in the last 8 weeks. Yes "
                        "and Watch hide nothing; a No hides the name until its base changes.")
        if st.session_state.get("tri_msg"):
            st.error(st.session_state.pop("tri_msg"))
        if not tq:
            st.info("Nothing to look at this week: every name was hidden.")
        else:
            if st.session_state.get("tri_idx_date") != hunt_date:
                st.session_state["tri_idx"] = 0
                st.session_state["tri_idx_date"] = hunt_date
            tn = len(tq)
            ti = int(st.session_state.get("tri_idx", 0)) % tn
            trow = tq[ti]
            tt = trow["ticker"]
            drow = next((r for r in state.diag_rows if r["ticker"] == tt), trow)
            tnums = hunt_view.entry_numbers(drow)
            tvs = tnums["vs_pivot_pct"]
            call = triage_view.DECISION_LABEL.get(made.get(tt, ""), "")
            c_prev, c_head, c_yes, c_watch, c_no, c_next = st.columns(
                [1, 5, 1, 1, 1, 1], vertical_alignment="center")
            c_prev.button("◀ Prev", key="tri_prev", on_click=_tri_go, args=(-1, tn),
                          width="stretch")
            c_head.markdown(f"#### {ti + 1} of {tn} · **{tt}**"
                            + (f" {tvs:+.1f}% vs pivot" if tvs is not None else "")
                            + (f" · your call: **{call}**" if call else ""))
            for col, dec, label in ((c_yes, "yes", "✅ Yes"), (c_watch, "watch", "👀 Watch"),
                                    (c_no, "no", "✖ No")):
                col.button(label, key=f"tri_{dec}", on_click=_tri_cb,
                           args=(dec, trow, hunt_date, tn), width="stretch",
                           type="primary" if made.get(tt) == dec else "secondary")
            c_next.button("Next ▶", key="tri_next", on_click=_tri_go, args=(1, tn),
                          width="stretch")
            area = triage_view.area_text(str(trow.get("final_area") or ""),
                                         str(trow.get("area_drift") or ""))
            ern, trs, tpiv = tnums["earnings_in"], tnums["rs"], tnums["pivot"]
            st.caption(" · ".join([
                area,
                "earnings n/a" if ern is None else f"earnings in {ern}d",
                "RS n/a" if trs is None else f"RS {trs:.0f}",
                "pivot n/a" if tpiv is None else f"pivot {tpiv:.2f}"]))
            tpay = hunt_view.latest_payloads().get(tt)
            if tpay is not None and tpay.get("df") is not None:
                tfig = build_chart(tt, tpay["df"], vcp=tpay.get("vcp"),
                                   levels=hunt_view.hunt_levels(drow, tpay.get("levels")),
                                   leg_lines=True,
                                   lookback_days=bench_view.lookback_days(tpay["df"], tpay))
                tfig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=24, t=30, b=6))
                st.plotly_chart(tfig, width="stretch", key="tri_chart")
            else:
                tsheet = hunt_view.sheet_for(hunt_path, state, tt)
                if tsheet:
                    tpanel = hunt_view.sheet_panel(tsheet[0], tsheet[3])
                    st.image(tpanel if tpanel is not None else str(tsheet[0]),
                             width=SHEET_WIDTH)
                    st.caption("Not in the latest scan: the hunt's chart.")
                else:
                    st.info("No chart: this stock is not in the latest scan and the hunt "
                            "left no sheet for it.")

# ---- Review: one PASS ticker at a time ----------------------------------------------- #
with tab_review:
    st.caption(f":green[PASS {state.n['PASS']}] · :orange[PASS- {state.n['PASS-']}] · "
               f":red[FAIL {state.n['FAIL']}] · the rules review's verdicts")
    picks = hunt_view.ordered_picks(state)
    if not picks:
        st.info("No PASS stocks in this hunt.")
    else:
        if st.session_state.get("hunt_idx_date") != hunt_date:
            st.session_state["hunt_idx"] = 0
            st.session_state["hunt_idx_date"] = hunt_date
        n = len(picks)
        idx = int(st.session_state.get("hunt_idx", 0)) % n
        pick = picks[idx]
        catalysts = hunt_view.load_catalysts(hunt_path)
        payloads = hunt_view.latest_payloads()
        payload = payloads.get(pick.ticker)
        nums = hunt_view.entry_numbers(pick.row)

        _fmt = lambda v, f="{:.2f}": "n/a" if v is None else f.format(v)  # noqa: E731
        wl_now = st.session_state.get("watchlist")
        on_list = pick.ticker in watchlist_tickers(
            wl_now if wl_now is not None else load_watchlist(cache.WATCHLIST_JSON))

        # One row: where you are, the verdict, and every control, so no control sits below
        # the chart.
        pcol, hcol2, wcol, ncol = st.columns([1, 6, 2.6, 1], vertical_alignment="center")
        pcol.button("◀ Prev", key="hunt_prev", on_click=_go, args=(-1, n), width="stretch")
        ncol.button("Next ▶", key="hunt_next", on_click=_go, args=(1, n), width="stretch")
        color = _VERDICT_COLOR.get(pick.verdict, "blue")
        vs = nums["vs_pivot_pct"]
        head = (f"#### {idx + 1} of {n} · {hunt_view.BUCKET_LABEL[pick.bucket]} · "
                f"**{pick.ticker}** :{color}-background[{pick.verdict}]"
                + (f" {vs:+.1f}% vs pivot" if vs is not None else ""))
        hcol2.markdown(head)
        if on_list:
            wcol.markdown(f"✓ {pick.ticker} is on the watchlist.")
        else:
            wcol.button(f"⭐ Add {pick.ticker} · pivot {_fmt(nums['pivot'])}",
                        key="hunt_wl_add", on_click=_wl_add_cb, args=(pick, hunt_date),
                        width="stretch")
        if pick.blocked:
            st.caption(f":orange[⚠︎ Earnings in {pick.earnings_in}d — the hunt allows no buy "
                       f"this close to a report.]")
        if st.session_state.get("hunt_wl_msg"):
            st.toast(st.session_state.pop("hunt_wl_msg"), icon="⭐")

        # Row 1: the chart and the verdict with its entry numbers, side by side.
        colChart, colSide = st.columns([2.4, 1])
        with colChart:
            scan_lv = payload.get("levels") if payload is not None else None
            drift = hunt_view.pivot_drift(pick.row, scan_lv)
            drift_note = ("" if not drift else
                          f":orange[Since the hunt the scan finds the pivot at {drift[0]:.2f} "
                          f"({drift[1]:+.1f}% vs the hunt's {_fmt(nums['pivot'])}).] The "
                          "levels drawn, the numbers and ⭐ Add use the hunt's pivot; save the "
                          "new one with 📌 on the scan page if you think it is right.")
            # The hunt's own chart is the one the verdict was made on, so it comes first.
            sheet = hunt_view.sheet_for(hunt_path, state, pick.ticker)
            if sheet:
                png, k, total, j = sheet
                panel = hunt_view.sheet_panel(png, j)
                st.image(panel if panel is not None else str(png), width=SHEET_WIDTH)
                st.caption(drift_note or f"The hunt's chart, from review sheet {k} of {total} "
                                         f"({hunt_view.panel_name(j)}).")
            elif payload is not None and payload.get("df") is not None:
                fig = build_chart(pick.ticker, payload["df"], vcp=payload.get("vcp"),
                                  levels=hunt_view.hunt_levels(pick.row, scan_lv),
                                  marks=advisories.step3_marks(payload))
                fig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=24, t=30, b=6))
                if drift:
                    fig.add_hline(y=drift[0], row=1, col=1, line_dash="dot", line_width=1,
                                  line_color="#9e9e9e", annotation_text="today's pivot",
                                  annotation_position="top left",
                                  annotation_font_color="#9e9e9e")
                st.plotly_chart(fig, width="stretch")
                st.caption(drift_note or "The hunt left no review sheet for this stock: "
                                         "today's price bars, with the hunt's levels.")
            else:
                st.info("No chart: the hunt left no review sheet for this stock and it is "
                        "not in the latest scan.")

        with colSide:
            with st.container(border=True):
                st.markdown(step_badge("Step 3", "The hunt's verdict"))
                if pick.notes:
                    st.markdown(pick.notes)
                if nums["depths"] or nums["step3"]:
                    st.caption(" · ".join(x for x in (f"contractions {nums['depths']}"
                                                      if nums["depths"] else "",
                                                      nums["step3"]) if x))
            with st.container(border=True):
                st.markdown(step_badge("Step 4", "Entry numbers as of the hunt"))
                st.markdown(f"**Pivot** {_fmt(nums['pivot'])} · buy zone to "
                            f"{_fmt(nums['zone_hi'])} · **stop** {_fmt(nums['stop'])}")
                # Two bare dollar signs in one markdown string render as math.
                st.markdown(f"**ADV** {_fmt(nums['adv_musd'], r'\${:.1f}M')} · max order "
                            f"{_fmt(nums['max_order_usd'], r'\${:,.0f}')}")
                ern = nums["earnings_in"]
                st.markdown(f"**Earnings** {'n/a' if ern is None else f'in {ern}d'} · "
                            f"heavy down days {_fmt(nums['dist_days'], '{:.0f}')} · RS "
                            f"{_fmt(nums['rs'], '{:.0f}')} · VCP score "
                            f"{_fmt(nums['q'], '{:.0f}')} · "
                            f"fundamentals {_fmt(nums['fund'], '{:.0f}')}/{int(nums['f_max'])}")

        # Row 2: Step 2 and the catalyst, side by side.
        colFund, colCat = st.columns(2)
        with colFund:
            if payload is not None:
                render_step2_panel(payload, help_popover=False)
            else:
                render_step2_from_hunt_row(pick.row, help_popover=False)
        # The catalyst (the news reason buyers might want the stock), the books' third
        # element, summarised from the hunt's headlines.
        with colCat, st.container(border=True):
            st.markdown(step_badge("Catalyst", "why would institutions want it now?"),
                        help="For information only: the catalyst never changes a verdict.")
            cat = catalysts.get(pick.ticker)
            if not cat:
                st.caption("Not read for this hunt.")
            else:
                sent = str(cat.get("sentiment") or "")
                scol_ = {"positive": "green", "negative": "red", "mixed": "orange"}.get(sent, "blue")
                st.markdown(f":blue-background[{cat.get('category') or '?'}] "
                            f":{scol_}-background[{sent or '?'}]  "
                            + str(cat.get("summary") or ""))
                srcs = [s for s in (cat.get("sources") or []) if isinstance(s, dict)]
                if srcs:
                    st.caption("  \n".join(
                        f"{s.get('date') or ''} · [{s.get('title') or s.get('url')}]"
                        f"({s.get('url') or '#'}) — {s.get('publisher') or ''}"
                        for s in srcs))
            st.caption("**Look further:** " + " · ".join(
                f"[{label}]({url})" for label, url in hunt_view.manual_links(pick.ticker)))

# ---- Narrative ---------------------------------------------------------------------- #
with tab_narr:
    narrative = hunt_view.read_text(hunt_path / "narrative.md")
    if narrative:
        st.markdown(narrative)
    else:
        st.info("This hunt left no narrative.")
    summary = hunt_view.read_text(hunt_path / "summary.md")
    if summary:
        with st.expander("The reviewer's closing summary"):
            st.markdown(summary)

# ---- Report ------------------------------------------------------------------------- #
with tab_report:
    html = hunt_view.read_text(hunt_path / "report.html")
    if not html:
        st.info("This hunt left no report.html.")
    else:
        embed = st.checkbox("Show the review sheet images (slow on a Pi)", key="hunt_embed_sheets",
                            value=False)
        components.html(hunt_view.inline_report_images(html, hunt_path, embed),
                        height=REPORT_HEIGHT, scrolling=True)
