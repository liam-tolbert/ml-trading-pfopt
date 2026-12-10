"""Weekend Hunt page: start a hunt (the weekend cut of the scan's Tier A names to a
shortlist) on the hunt PC and judge its charts one at a time.

The hunt itself runs on the Windows PC (scripts/hunt/), which copies each result folder
to ``data/cockpit/hunt/<date>/`` on the Raspberry Pi. Start writes a request file
(``hunt_request``) that a script on the PC checks for over ssh. This page reads those
folders. The Triage tab steps through the hunt's shortlist one chart at a time for the
user's Yes, Watch or No (``triage_view``). Under the chart it shows the entry numbers, the
Step-2 fundamentals and the catalyst summary, and it has an Add-to-watchlist button.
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

# Shorter than the scan page's 720 px chart, so the boxes under it start on the same
# laptop screen.
CHART_HEIGHT = 500
SHEET_WIDTH = 560          # the ticker's panel of the hunt's chart sheet
REPORT_HEIGHT = 820        # the iframe scrolls itself; the page does not


def _rerun_app() -> None:
    """Rerun the whole app from inside an ``st.fragment``. AppTest runs fragments as part
    of the page and rejects ``scope="app"``, so fall back to a plain rerun there."""
    try:
        st.rerun(scope="app")
    except StreamlitAPIException:
        st.rerun()


# ---- callbacks: a click MUST change state before the header renders ------------------ #
def _tri_go(delta: int, n: int) -> None:
    st.session_state["tri_idx"] = (int(st.session_state.get("tri_idx", 0)) + delta) % n


def _tri_pick(tickers: list) -> None:
    st.session_state["tri_idx"] = tickers.index(st.session_state["tri_pick"])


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


def _wl_add_cb(ticker: str, pivot, hunt_date: str, call: str) -> None:
    merged, added = hunt_view.add_to_watchlist(
        st.session_state.get("watchlist"), ticker, pivot, hunt_date, call)
    if "watchlist" in st.session_state:
        st.session_state["watchlist"] = merged
    # A trade plan built for the old list is out of date once the list changes (app.py
    # does the same).
    st.session_state.pop("trade_plan", None)
    st.session_state.pop("trade_result", None)
    st.session_state["hunt_wl_msg"] = (f"{ticker} added with the pivot frozen at "
                                       f"{float(pivot or 0):.2f}."
                                       if added else f"{ticker} is already on the watchlist.")


# ---- header: one row — title, which hunt, Start ---------------------------------------- #
dirs = hunt_view.hunt_dirs()
date_names = [d.name for d in dirs]
progress = hunt_view.hunt_progress()
_active = progress["state"] in ("requested", "claimed", "running")
tcol, dcol, scol = st.columns([2, 2, 1.3], vertical_alignment="center")
tcol.markdown("### 🔭 Weekend Hunt",
              help="The hunt PC cuts the scan's Tier-A (top-grade) bases to this week's "
                   "shortlist; you judge each chart here, one at a time. Step 4 — the buy — "
                   "is yours.")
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
st.caption(f"Scan of **{str(meta.get('scan_time', ''))[:10]}** · market **{regime}** · "
           f"{meta.get('n_eligible', len(state.diag_rows))} Tier A names")

tab_triage, tab_narr, tab_report = st.tabs(["Triage", "Narrative", "Report"])

# ---- Triage: the shortlist, one chart at a time, for Yes / Watch / No ------------------ #
with tab_triage:
    sl = triage_view.load_shortlist(hunt_path)
    if sl is None:
        st.info("This hunt has no shortlist. Its stored report is on the Report tab.")
    else:
        tq = triage_view.queue(sl)
        made = triage_view.decided(triage_view.load_decisions(), hunt_date)
        hid = triage_view.hidden_counts(sl)
        n_made = sum(1 for r in tq if r["ticker"] in made)
        # The find box shares the count's row; it is filled once the current name is known.
        c_count, c_find = st.columns([4.2, 1.6], vertical_alignment="center")
        c_count.caption(
            f"{len(tq)} of {len(sl)} names shown · "
            + (("hidden: " + " · ".join(f"{k} {v}" for k, v in hid.items()) + " · ")
               if hid else "")
            + f"{n_made} of {len(tq)} answered",
            help="A name is hidden when it closed under its 200-day during the base, "
                 "is over 5% past the pivot or over 5% below it, or has earnings within "
                 "21 days. Your Yes, Watch and No hide nothing.")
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
            tickers = [r["ticker"] for r in tq]
            find = triage_view.find_labels(tq, made)
            # Set before the box is drawn, so it follows Prev, Next and the three answers.
            st.session_state["tri_pick"] = tt
            c_find.selectbox("Find a ticker", tickers, key="tri_pick", on_change=_tri_pick,
                             args=(tickers,), label_visibility="collapsed",
                             format_func=find.get,
                             help="Type to search the shown names by ticker, position or "
                                  "your call.")
            drow = next((r for r in state.diag_rows if r["ticker"] == tt), trow)
            tnums = hunt_view.entry_numbers(drow)
            tvs = tnums["vs_pivot_pct"]
            call = triage_view.DECISION_LABEL.get(made.get(tt, ""), "")
            _fmt = lambda v, f="{:.2f}": "n/a" if v is None else f.format(v)  # noqa: E731
            wl_now = st.session_state.get("watchlist")
            on_list = tt in watchlist_tickers(
                wl_now if wl_now is not None else load_watchlist(cache.WATCHLIST_JSON))

            # One row holds every control, so none sits below the chart.
            c_prev, c_head, c_yes, c_watch, c_no, c_add, c_next = st.columns(
                [1, 3.4, 1, 1.2, 1, 2.2, 1], vertical_alignment="center")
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
            # Add and the three answers are separate: neither does the other's job.
            if on_list:
                c_add.markdown("✓ on the watchlist")
            else:
                c_add.button(f"⭐ Add · pivot {_fmt(tnums['pivot'])}", key="tri_add",
                             on_click=_wl_add_cb,
                             args=(tt, tnums["pivot"], hunt_date, call), width="stretch",
                             disabled=tnums["pivot"] is None,
                             help="Adds the stock to the watchlist with the hunt's pivot. "
                                  "It does not answer Yes, Watch or No.")
            c_next.button("Next ▶", key="tri_next", on_click=_tri_go, args=(1, tn),
                          width="stretch")
            if st.session_state.get("hunt_wl_msg"):
                st.toast(st.session_state.pop("hunt_wl_msg"), icon="⭐")
            area = triage_view.area_text(str(trow.get("final_area") or ""),
                                         str(trow.get("area_drift") or ""))
            ern, trs, tpiv = tnums["earnings_in"], tnums["rs"], tnums["pivot"]
            tpay = hunt_view.latest_payloads().get(tt)
            scan_lv = tpay.get("levels") if tpay is not None else None
            drift = hunt_view.pivot_drift(drow, scan_lv)
            has_bars = tpay is not None and tpay.get("df") is not None
            # The range controls share the caption's row, so the chart starts no lower.
            # They are disabled, not left out, for a name with no bars: a widget that is
            # not drawn loses its value.
            c_cap, c_range, c_week = st.columns([3.4, 2.6, 1], vertical_alignment="center")
            c_cap.caption(" · ".join([
                area,
                "earnings n/a" if ern is None else f"earnings in {ern}d",
                "RS n/a" if trs is None else f"RS {trs:.0f}",
                "pivot n/a" if tpiv is None else f"pivot {tpiv:.2f}"]))
            rsel = c_range.radio("Chart range", triage_view.CHART_RANGES, key="tri_range",
                                 horizontal=True, label_visibility="collapsed",
                                 disabled=not has_bars)
            weekly = c_week.toggle("Weekly", key="tri_weekly", disabled=not has_bars,
                                   help="Weekly bars. With Base, the whole history shows. "
                                        "The dotted white line is the hunt's day: bars "
                                        "after it are newer than your answer.")
            if has_bars:
                tfig = build_chart(tt, tpay["df"], vcp=tpay.get("vcp"),
                                   levels=hunt_view.hunt_levels(drow, scan_lv),
                                   leg_lines=True, weekly=weekly,
                                   lookback_days=triage_view.chart_days(
                                       rsel, weekly, tpay["df"], tpay),
                                   day_line=triage_view.hunt_day(meta))
                tfig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=24, t=30, b=6))
                if drift:
                    tfig.add_hline(y=drift[0], row=1, col=1, line_dash="dot", line_width=1,
                                   line_color="#9e9e9e", annotation_text="today's pivot",
                                   annotation_position="top left",
                                   annotation_font_color="#9e9e9e")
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
            if drift:
                st.caption(f":orange[Since the hunt the scan finds the pivot at {drift[0]:.2f} "
                           f"({drift[1]:+.1f}% vs the hunt's {_fmt(tnums['pivot'])}).] The "
                           "levels drawn, the numbers and ⭐ Add use the hunt's pivot; save "
                           "the new one with 📌 on the scan page if you think it is right.")

            # Under the chart: the entry numbers, Step 2 and the catalyst, side by side.
            colNum, colFund, colCat = st.columns([1, 1.2, 1.2])
            with colNum, st.container(border=True):
                st.markdown(step_badge("Step 4", "Entry numbers as of the hunt"))
                st.markdown(f"**Pivot** {_fmt(tnums['pivot'])} · buy zone to "
                            f"{_fmt(tnums['zone_hi'])} · **stop** {_fmt(tnums['stop'])}")
                # Two bare dollar signs in one markdown string render as math.
                st.markdown(f"**ADV** {_fmt(tnums['adv_musd'], r'\${:.1f}M')} · max order "
                            f"{_fmt(tnums['max_order_usd'], r'\${:,.0f}')}")
                st.markdown(f"**Earnings** {'n/a' if ern is None else f'in {ern}d'} · "
                            f"heavy down days {_fmt(tnums['dist_days'], '{:.0f}')} · RS "
                            f"{_fmt(tnums['rs'], '{:.0f}')} · VCP score "
                            f"{_fmt(tnums['q'], '{:.0f}')} · "
                            f"fundamentals {_fmt(tnums['fund'], '{:.0f}')}/{int(tnums['f_max'])}")
                if tnums["depths"]:
                    st.caption(f"contractions {tnums['depths']}")
            with colFund:
                if tpay is not None:
                    render_step2_panel(tpay, help_popover=False)
                else:
                    render_step2_from_hunt_row(drow, help_popover=False)
            # The catalyst (the news reason buyers might want the stock), the books' third
            # element, summarised from the hunt's headlines.
            with colCat, st.container(border=True):
                st.markdown(step_badge("Catalyst", "why would institutions want it now?"),
                            help="For information only: read from the hunt's headlines.")
                cat = hunt_view.load_catalysts(hunt_path).get(tt)
                if not cat:
                    st.caption("Not read for this hunt.")
                else:
                    sent = str(cat.get("sentiment") or "")
                    scol_ = {"positive": "green", "negative": "red",
                             "mixed": "orange"}.get(sent, "blue")
                    st.markdown(f":blue-background[{cat.get('category') or '?'}] "
                                f":{scol_}-background[{sent or '?'}]  "
                                + str(cat.get("summary") or ""))
                    srcs = [x for x in (cat.get("sources") or []) if isinstance(x, dict)]
                    if srcs:
                        st.caption("  \n".join(
                            f"{x.get('date') or ''} · [{x.get('title') or x.get('url')}]"
                            f"({x.get('url') or '#'}) — {x.get('publisher') or ''}"
                            for x in srcs))
                st.caption("**Look further:** " + " · ".join(
                    f"[{label}]({url})" for label, url in hunt_view.manual_links(tt)))

# ---- Narrative ---------------------------------------------------------------------- #
with tab_narr:
    narrative = hunt_view.read_text(hunt_path / "narrative.md")
    if narrative:
        st.markdown(narrative)
    else:
        st.info("This hunt left no narrative.")
    summary = hunt_view.read_text(hunt_path / "summary.md")
    if summary:
        with st.expander("The run's closing summary"):
            st.markdown(summary)

# ---- Report ------------------------------------------------------------------------- #
with tab_report:
    html = hunt_view.read_text(hunt_path / "report.html")
    if not html:
        st.info("This hunt left no report.html.")
    else:
        embed = st.checkbox("Show the chart sheet images (slow on a Pi)", key="hunt_embed_sheets",
                            value=False)
        components.html(hunt_view.inline_report_images(html, hunt_path, embed),
                        height=REPORT_HEIGHT, scrolling=True)
