"""Weekend-hunt HTML report, built from a hunt directory's persisted state
(diagnostics.csv + shortlist.csv + meta.json). Self-contained single file:
Google-Fonts faces with real fallbacks, light/dark via tokens, no JS.

The page shows the week's shortlist (the names the cockpit's Triage tab shows, with the
user's decisions once they are pulled), every Tier A name with why it is shown or hidden,
and where each watchlist name stands. Three optional inputs extend it: ``narrative.md``
(the skill's written read of the week), ``catalyst.json`` (its catalyst reads) and
``charts/`` (the shown names' chart sheets).
``mirror_report`` copies the finished page and its sheets to the deliverable folder,
``docs/hunt/<date>/`` by default. The print stylesheet lays the page out for a browser's
own print.
"""
from __future__ import annotations

import csv
import html as _html
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import pipeline as pl

DOCS_DIR = Path(__file__).resolve().parents[3] / "docs" / "hunt"
NARRATIVE_MD = "narrative.md"
CATALYST_JSON = "catalyst.json"  # written by the skill from the hunt's news/ files
SHEETS_JSON = "sheets.json"     # written by charts.render_sheets: sheet file -> tickers
PER_FIG = 4                     # tickers per chart sheet; charts.render_sheets reads it here


def _esc(s) -> str:
    return _html.escape(str(s), quote=True)


# ---- the narrative's Markdown --------------------------------------------- #
_INLINE = ((re.compile(r"\*\*(.+?)\*\*"), r"<b>\1</b>"),
           (re.compile(r"`([^`]+)`"), r"<code>\1</code>"),
           (re.compile(r"(?<![\w*])\*([^*\n]+?)\*(?!\w)"), r"<i>\1</i>"))
_TABLE_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _inline(s: str) -> str:
    s = _esc(s)
    for rx, rep in _INLINE:
        s = rx.sub(rep, s)
    return s


def md_to_html(text: str) -> str:
    """Render the Markdown subset the narrative uses: ``#``/``##``/``###`` headings
    (as h3/h4/h5), paragraphs, ``-``/``*`` bullets, ``1.`` lists, pipe tables, ``---``,
    and inline ``**bold**``, ``*em*`` and ``code``. Text is escaped first, so the
    narrative cannot carry markup of its own."""
    out: List[str] = []
    para: List[str] = []
    table: List[str] = []
    lst: Optional[str] = None

    def flush_para():
        if para:
            out.append(f"<p>{' '.join(_inline(x) for x in para)}</p>")
            para.clear()

    def flush_list():
        nonlocal lst
        if lst:
            out.append(f"</{lst}>")
            lst = None

    def flush_table():
        if not table:
            return
        rows = [[c.strip() for c in r.strip().strip("|").split("|")]
                for r in table if not _TABLE_RULE.match(r)]
        head, body = rows[0], rows[1:]
        cells = "".join(f"<th>{_inline(c)}</th>" for c in head)
        trs = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>"
                      for r in body)
        out.append(f'<div class="scroll"><table><tr>{cells}</tr>{trs}</table></div>')
        table.clear()

    for line in text.splitlines():
        s = line.rstrip()
        if not s.strip():
            flush_para(); flush_list(); flush_table()
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            flush_para(); flush_list(); flush_table()
            level = len(m.group(1)) + 2
            out.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
            continue
        if re.match(r"^-{3,}$", s.strip()):
            flush_para(); flush_list(); flush_table()
            out.append("<hr>")
            continue
        m = re.match(r"^\s*[-*]\s+(.*)$", s)
        kind = "ul" if m else None
        if not m:
            m = re.match(r"^\s*\d+[.)]\s+(.*)$", s)
            kind = "ol" if m else None
        if m:
            flush_para(); flush_table()
            if lst != kind:
                flush_list()
                out.append(f"<{kind}>")
                lst = kind
            out.append(f"<li>{_inline(m.group(1))}</li>")
            continue
        if s.lstrip().startswith("|"):
            flush_para(); flush_list()
            table.append(s)
            continue
        flush_list(); flush_table()
        para.append(s.strip())
    flush_para(); flush_list(); flush_table()
    return "".join(out)


def chart_sheets(hunt_path: Path, diag_rows: List[dict]) -> List[Tuple[Path, Optional[List[str]]]]:
    """``(png, tickers)`` per chart sheet in ``charts/``, in sheet order. ``tickers`` is
    None when the sheet's contents cannot be established: no ``sheets.json`` and a sheet
    count the default sheet size does not account for."""
    charts = hunt_path / "charts"
    index = charts / SHEETS_JSON
    if index.exists():
        named: Dict[str, List[str]] = json.loads(index.read_text(encoding="utf-8"))
        return [(charts / name, tk) for name, tk in named.items() if (charts / name).exists()]
    pngs = sorted(charts.glob("sheet_*.png"))
    tickers = [r["ticker"] for r in diag_rows]
    if len(pngs) != -(-len(tickers) // PER_FIG):
        return [(p, None) for p in pngs]
    return [(p, tickers[i * PER_FIG:(i + 1) * PER_FIG]) for i, p in enumerate(pngs)]


def _f(x, fmt="{:.2f}", dash="-"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return dash


def _opt_float(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_catalysts(hunt_path: Path) -> Dict[str, dict]:
    """The skill's catalyst reads from ``catalyst.json``: ``{ticker: {category,
    sentiment, summary, sources, read_at}}``. A missing, unreadable or malformed file
    reads as ``{}``; an entry that is not a dict is dropped. Never raises."""
    try:
        data = json.loads((hunt_path / CATALYST_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(t).upper(): v for t, v in data.items() if isinstance(v, dict)}


def _catalyst_html(c: Optional[dict]) -> str:
    """One line for a shortlist row: category, sentiment and the summary."""
    if not c:
        return ""
    head = " &middot; ".join(_esc(x) for x in (c.get("category"), c.get("sentiment")) if x)
    body = _esc(c.get("summary") or "")
    sep = " &mdash; " if head and body else ""
    return f'<div class="cat"><b>{head}</b>{sep}{body}</div>' if head or body else ""


_BUCKET_WORDS = {"buy_zone": "buy zone", "approaching": "approaching",
                 "below": "below pivot", "past_entry": "past entry"}


def _shortlist_html(rows: List[dict], calls: Dict[str, str], catalysts: Dict[str, dict],
                    confirmed: List[str]) -> str:
    """The "Shortlist" section: how many names each reason hid, the user's Yes names, and
    one row per shown name with its position, RS, final area, the user's call and the
    catalyst. ``rows`` is shortlist.csv as read, ``calls`` is ``ticker -> decision`` for
    this hunt, and a ticker in ``confirmed`` gets the volume-confirmed mark."""
    from . import shortlist as sh
    shown = _shown(rows)
    hidden = " &middot; ".join(f"{_esc(sh.REASON_LABEL[k])} {n}" for k in sh.REASONS
                               if (n := sum(1 for r in rows if r.get("reason") == k)))
    yes = [r["ticker"] for r in shown if calls.get(r["ticker"]) == "yes"]
    tr = []
    for r in shown:
        vs = _opt_float(r.get("vs_pivot_pct"))
        area = r.get("final_area") or "not_formed"
        drift = r.get("area_drift") or ""
        mark = (' <span class="pill p">volume confirmed</span>'
                if r["ticker"] in confirmed else "")
        tr.append(
            f'<tr><td class="n dim">{_esc(str(int(float(r["rank"]))))}</td>'
            f'<td class="tk">{_esc(r["ticker"])}</td>'
            f'<td class="n">{"-" if vs is None else f"{vs:+.1f}%"}</td>'
            f'<td>{_BUCKET_WORDS[pl.bucket(vs)] if vs is not None else "-"}{mark}</td>'
            f'<td class="n">{_f(r.get("rs"), "{:.0f}")}</td>'
            f'<td>{_esc(area.replace("_", " "))}'
            f'{", " + _esc(drift) if drift and drift != "not_formed" else ""}</td>'
            f'<td>{_esc(calls.get(r["ticker"], ""))}</td>'
            f'<td class="note">{_catalyst_html(catalysts.get(r["ticker"]))}</td></tr>')
    head = ('<tr><th class="n">#</th><th>Ticker</th><th class="n">vs piv</th><th>Position</th>'
            '<th class="n">RS</th><th>Final area</th><th>Your call</th><th>Catalyst</th></tr>')
    body = "".join(tr) or '<tr><td colspan="8" class="dim">none</td></tr>'
    return (f'<h2>Shortlist <span class="cnt">&middot; the charts the Triage tab shows '
            f'({len(shown)} of {len(rows)})</span></h2>'
            f'<p class="method">Hidden: {hidden or "none"}. Your Yes names: '
            f'<b>{", ".join(_esc(t) for t in yes) or "none yet"}</b> (from the cockpit&rsquo;s '
            f'Triage tab, once pulled).</p>'
            f'<div class="scroll"><table>{head}{body}</table></div>')


def _shown(rows: List[dict]) -> List[dict]:
    """shortlist.csv's shown rows in rank order."""
    return sorted((r for r in rows if r.get("shown") == "1"),
                  key=lambda r: float(r.get("rank") or 0))


def _status(row: Optional[dict]) -> Tuple[str, str]:
    """``(words, pill class)`` for a shortlist.csv row: ``shown``, ``hidden: <why>``, or
    ``not Tier A`` when the name has no row."""
    from . import shortlist as sh
    if row is None:
        return "not Tier A", "o"
    if row.get("shown") == "1":
        return "shown", "p"
    why = row.get("reason") or ""
    return f"hidden: {sh.REASON_LABEL.get(why, why or '?')}", "c"


@dataclass
class HuntState:
    diag_rows: List[dict]           # diagnostics.csv rows, numeric columns coerced
    meta: dict


def load_state(hunt_path: Path) -> HuntState:
    """Read a hunt directory's diagnostics.csv and meta.json. Both MUST exist."""
    with open(hunt_path / "diagnostics.csv", encoding="utf-8") as f:
        diag_rows = list(csv.DictReader(f))
    meta = json.loads((hunt_path / "meta.json").read_text(encoding="utf-8"))

    # Numeric round-trip from CSV. An empty cell is a None the pipeline wrote (no ADV on a
    # dead tape) and MUST read back as None. A hunt dir from before the eight-check columns
    # existed MUST still load: the missing checks read as not passed.
    for r in diag_rows:
        for k in ("q", "close", "pivot", "vs_pivot_pct", "volume_ratio"):
            r[k] = float(r[k])
        for k in ("adv_musd", "stop", "max_order_usd", "full_position_usd", "size_capped"):
            r[k] = _opt_float(r.get(k))
        for k in ("rs", "fund", "wl", "dist_days", "breakout_today",
                  "f_rev", "f_eps", "f_accel", "f_margin"):
            r[k] = int(float(r[k]))
        for k, default in (("f_max", 8), ("f_code33", 0), ("f_fy", 0), ("f_est", 0),
                           ("f_react", 0)):
            r[k] = int(float(r.get(k) or default))
    return HuntState(diag_rows=diag_rows, meta=meta)


def build_report(hunt_path: Path) -> Path:
    """Write ``report.html`` into ``hunt_path`` and return its path.

    Raises HuntError when the folder has no ``shortlist.csv``: a hunt from before the
    shortlist keeps the report it already has."""
    from collections import Counter

    from . import shortlist as sh
    sl_path = hunt_path / "shortlist.csv"
    if not sl_path.exists():
        raise pl.HuntError(f"{sl_path} not found — run `shortlist` first.")
    st = load_state(hunt_path)
    diag_rows, meta = st.diag_rows, st.meta
    by_t = {r["ticker"]: r for r in diag_rows}
    with open(sl_path, newline="", encoding="utf-8") as f:
        sl_rows = list(csv.DictReader(f))
    sl_by_t = {r["ticker"]: r for r in sl_rows}
    shown = _shown(sl_rows)
    confirmed = [r["ticker"] for r in shown if pl.volume_confirmed(by_t.get(r["ticker"]) or {})]
    dec = sh.read_decisions([hunt_path.parent / sh.DECISIONS_CSV,
                             hunt_path.parent / sh.DECISIONS_PI_CSV])
    dec = dec[dec["hunt_date"] == hunt_path.name]
    calls = dict(zip(dec["ticker"], dec["decision"]))
    catalysts = load_catalysts(hunt_path)

    # ---- fragments -------------------------------------------------------- #
    def wl_card(t: str) -> str:
        words, cls = _status(sl_by_t.get(t))
        vs = (by_t.get(t) or {}).get("vs_pivot_pct")
        where = f'<span class="wln">{vs:+.1f}% vs pivot</span>' if vs is not None else ""
        return (f'<div class="wlc"><span class="tk">{_esc(t)}</span>'
                f'<span class="pill {cls}">{_esc(words)}</span>{where}</div>')
    wl_cards = ("".join(wl_card(t) for t in pl._watchlist_tickers())
                or '<p class="method dim">The watchlist is empty.</p>')

    def full_row(r: dict) -> str:
        words, cls = _status(sl_by_t.get(r["ticker"]))
        return (
            f'<tr><td class="n dim">{r["rank"]}</td>'
            f'<td class="tk">{_esc(r["ticker"])}{" &#9733;" if r["wl"] else ""}</td>'
            f'<td class="dim">{_esc(r.get("industry") or "-")}</td>'
            f'<td><span class="pill {cls}">{_esc(words)}</span></td>'
            f'<td class="n">{_f(r["q"], "{:.0f}")}</td><td class="n">{r["rs"]}</td>'
            f'<td>{_esc(r.get("rs_trend") or "-")}</td>'
            f'<td class="n">{_f(r.get("sma200_m"), "{:.1f}")}</td>'
            f'<td class="n">{r["fund"]}/{r["f_max"]}</td>'
            f'<td class="n">{_f(r["close"])}</td><td class="n">{_f(r["pivot"])}</td>'
            f'<td class="n {"pos" if r["vs_pivot_pct"] >= 0 else "neg"}">'
            f'{r["vs_pivot_pct"]:+.1f}%</td>'
            f'<td class="n">{_f(r.get("earnings_in"), "{:.0f}")}</td>'
            f'<td class="n">{_f(r["adv_musd"], "{:.1f}")}</td>'
            f'<td class="n">{_f(r.get("max_order_usd"), "{:,.0f}")}'
            f'{" cap" if r.get("size_capped") == 1 else ""}</td>'
            f'<td class="n">{r["dist_days"]}</td>'
            f'<td class="mono dim">{_esc(r["depths"])}</td>'
            f'<td class="n">{_f(r.get("depth_vs_spy"), "{:.1f}")}</td>'
            f'<td class="mono dim">{_esc(r.get("step3") or "-")}</td></tr>')
    full_tr = "".join(full_row(r) for r in diag_rows)

    groups = Counter(by_t[r["ticker"]].get("industry") for r in shown
                     if r["ticker"] in by_t and by_t[r["ticker"]].get("industry"))
    groups_line = (" &middot; ".join(f"{_esc(k)} {v}" for k, v in groups.most_common(6))
                   if groups else "no industry labels in this scan")

    narrative_path = hunt_path / NARRATIVE_MD
    narrative = ""
    if narrative_path.exists():
        narrative = ('<h2>This week&rsquo;s read</h2><div class="narr">'
                     + md_to_html(narrative_path.read_text(encoding="utf-8")) + "</div>")

    sheets = chart_sheets(hunt_path, diag_rows)
    sheet_blocks = []
    for i, (png, tickers) in enumerate(sheets, start=1):
        strip = "".join(
            f'<div class="sl"><span class="tk">{_esc(t)}</span>'
            f'<span class="wln">{_esc(calls.get(t, ""))}</span></div>'
            for t in (tickers or []))
        sheet_blocks.append(
            f'<div class="sheet"><div class="eyebrow">Sheet {i} of {len(sheets)}</div>'
            f'<div class="strip">{strip}</div>'
            f'<img src="charts/{_esc(png.name)}" alt="{_esc(png.stem)}" loading="lazy"></div>')
    sheets_html = ""
    if sheet_blocks:
        sheets_html = (f'<h2 class="sheets-h">Chart sheets <span class="cnt">&middot; '
                       f'{len(sheets)}, the shown names in shortlist order</span></h2>'
                       + "".join(sheet_blocks))

    regime = meta.get("regime") or {}
    page = _TEMPLATE.format(
        date=_esc(meta.get("scan_time", "")[:10]),
        regime=_esc(str(regime.get("regime", "?"))),
        breadth=_f(regime.get("phase2_pct"), "{:.1f}"),
        nhnl=(f'{regime["new_highs"]}/{regime.get("new_lows")}'
              if regime.get("new_highs") is not None else "-"),
        n_scanned=meta.get("n_scanned", "?"), n_tmpl=meta.get("n_passed_template", "?"),
        n_tier_a=meta.get("n_tier_a", "?"), n_elig=meta.get("n_eligible", len(diag_rows)),
        min_rs=meta.get("min_rs", pl.MIN_RS),
        n_shown=len(shown), n_hidden=len(sl_rows) - len(shown),
        n_yes=sum(1 for r in shown if calls.get(r["ticker"]) == "yes"),
        zone_max=f"{pl.BUY_ZONE_MAX_PCT:.0f}", appr_min=f"{abs(pl.APPROACH_MIN_PCT):.0f}",
        look_below=f"{abs(sh.LOOK_BELOW_PCT):.0f}", no_weeks=sh.NO_EXPIRY_WEEKS,
        vol_ratio=f"{pl.VOL_CONFIRM_RATIO:.1f}", ern_days=pl.EARNINGS_BLOCK_DAYS,
        n_conf=len(confirmed),
        conf_line=(", ".join(_esc(t) for t in confirmed) if confirmed
                   else "none &mdash; every cross so far is on below-average volume; "
                        "the intraday trigger job is the confirmation watch"),
        groups_line=groups_line, wl_cards=wl_cards, full_tr=full_tr, n_all=len(diag_rows),
        narrative=narrative, sheets=sheets_html,
        shortlist=_shortlist_html(sl_rows, calls, catalysts, confirmed),
    )
    out = hunt_path / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


def mirror_report(hunt_path: Path, dest: Path) -> Path:
    """Copy ``report.html`` and the sheets it shows from ``hunt_path`` into ``dest``.

    ``dest/charts`` is replaced, so a sheet the report no longer shows does not linger.
    Returns the copied page's path. Raises FileNotFoundError when the report is not built."""
    page = hunt_path / "report.html"
    if not page.exists():
        raise FileNotFoundError(f"{page} not found — run `report` first.")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(page, dest / "report.html")
    charts = dest / "charts"
    shutil.rmtree(charts, ignore_errors=True)
    sheets = chart_sheets(hunt_path, [])
    if sheets:
        charts.mkdir()
        for png, _ in sheets:
            shutil.copy2(png, charts / png.name)
    return dest / "report.html"


_TEMPLATE = """<title>Weekend Hunt &middot; {date}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@500;600;700&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>
:root {{
  --bg:#F7F8F6; --panel:#FFFFFF; --ink:#182119; --mut:#5D6B61; --line:#D9DFD9;
  --acc:#2E6E4E; --acc-ink:#FFFFFF;
  --pass:#2E6E4E; --pass-bg:#E2EFE6; --cav:#A87A1C; --cav-bg:#F5ECD7;
  --oth:#5D6B61; --oth-bg:#E7EAE6;
  --pos:#2E6E4E; --neg:#A63A30; --hover:#EEF2EE;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg:#111614; --panel:#181F1B; --ink:#E3EAE4; --mut:#93A198; --line:#2A332D;
    --acc:#63A983; --acc-ink:#0C120E;
    --pass:#74B892; --pass-bg:#1C2B22; --cav:#D9A544; --cav-bg:#2C2515;
    --oth:#93A198; --oth-bg:#202722;
    --pos:#74B892; --neg:#D9695E; --hover:#1E2621;
  }}
}}
:root[data-theme="dark"] {{
  --bg:#111614; --panel:#181F1B; --ink:#E3EAE4; --mut:#93A198; --line:#2A332D;
  --acc:#63A983; --acc-ink:#0C120E;
  --pass:#74B892; --pass-bg:#1C2B22; --cav:#D9A544; --cav-bg:#2C2515;
  --oth:#93A198; --oth-bg:#202722;
  --pos:#74B892; --neg:#D9695E; --hover:#1E2621;
}}
* {{ box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--ink); margin:0;
  font:16px/1.55 "Source Sans 3", "Segoe UI", system-ui, sans-serif; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:32px 24px 80px; }}
h1,h2 {{ font-family:"Archivo Narrow", "Arial Narrow", sans-serif; text-wrap:balance; margin:0; }}
h1 {{ font-size:2.3rem; font-weight:700; }}
h2 {{ font-size:1.35rem; font-weight:600; margin:40px 0 8px; }}
h2 .cnt {{ color:var(--mut); font-weight:500; }}
.sub {{ color:var(--mut); margin:2px 0 0; }}
.eyebrow {{ font-family:"IBM Plex Mono", monospace; font-size:.72rem; letter-spacing:.14em;
  text-transform:uppercase; color:var(--acc); font-weight:600; }}
.statrow {{ display:flex; flex-wrap:wrap; gap:10px; margin:20px 0 0; }}
.stat {{ background:var(--panel); border:1px solid var(--line); border-radius:6px;
  padding:10px 16px; min-width:130px; }}
.stat b {{ display:block; font-family:"IBM Plex Mono",monospace; font-size:1.25rem;
  font-variant-numeric:tabular-nums; font-weight:600; }}
.stat span {{ font-size:.78rem; color:var(--mut); }}
.funnel {{ font-family:"IBM Plex Mono",monospace; font-size:.85rem; color:var(--mut); margin-top:14px; }}
.funnel b {{ color:var(--ink); }}
p.method {{ max-width:68ch; }}
.scroll {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--panel); }}
table {{ border-collapse:collapse; width:100%; font-size:.86rem; }}
th {{ font-family:"IBM Plex Mono",monospace; font-size:.68rem; letter-spacing:.09em;
  text-transform:uppercase; color:var(--mut); text-align:left; font-weight:500;
  padding:9px 10px; border-bottom:1px solid var(--line); white-space:nowrap;
  position:sticky; top:0; background:var(--panel); z-index:1; }}
td {{ padding:7px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
tr:last-child td {{ border-bottom:none; }}
.scroll tr:hover td {{ background:var(--hover); }}
.tk {{ font-family:"IBM Plex Mono",monospace; font-weight:600; white-space:nowrap; }}
.n {{ font-family:"IBM Plex Mono",monospace; font-variant-numeric:tabular-nums;
  text-align:right; white-space:nowrap; }}
th.n {{ text-align:right; }}
.mono {{ font-family:"IBM Plex Mono",monospace; white-space:nowrap; }}
.dim {{ color:var(--mut); }}
.pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }}
.note {{ min-width:290px; }}
.cat {{ color:var(--mut); font-size:.8rem; margin-top:4px; }}
.cat b {{ color:var(--acc); font-weight:600; }}
.pill {{ font-family:"IBM Plex Mono",monospace; font-size:.68rem; font-weight:600;
  border-radius:4px; padding:2px 7px; white-space:nowrap; }}
.pill.p {{ color:var(--pass); background:var(--pass-bg); }}
.pill.c {{ color:var(--cav); background:var(--cav-bg); }}
.pill.o {{ color:var(--oth); background:var(--oth-bg); }}
.wlgrid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:10px; }}
.wlc {{ background:var(--panel); border:1px solid var(--line); border-radius:6px;
  padding:10px 14px; display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }}
.wlc .wln {{ font-size:.82rem; color:var(--mut); flex-basis:100%; }}
.foot {{ margin-top:48px; font-size:.78rem; color:var(--mut); max-width:75ch; }}
.narr {{ max-width:80ch; }}
.narr h3 {{ font-family:"Archivo Narrow", "Arial Narrow", sans-serif; font-size:1.15rem; margin:22px 0 6px; }}
.narr h4, .narr h5 {{ font-size:1rem; margin:18px 0 4px; }}
.narr p, .narr li {{ margin:6px 0; }}
.narr ul, .narr ol {{ padding-left:1.4em; }}
.narr code {{ font-family:"IBM Plex Mono",monospace; font-size:.85em; }}
.narr .scroll {{ margin:10px 0; }}
.narr hr {{ border:0; border-top:1px solid var(--line); margin:18px 0; }}
.sheet {{ margin-top:28px; }}
.sheet .strip {{ margin:6px 0 10px; display:flex; flex-wrap:wrap; gap:4px 22px; }}
.sheet .sl {{ display:flex; gap:10px; align-items:baseline; font-size:.86rem; }}
.sheet .sl .wln {{ color:var(--mut); }}
.sheet img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:6px; background:#fff; }}
@page {{ size:letter landscape; margin:.45in; }}
@page sheet {{ size:letter portrait; }}
@media print {{
  /* Paper is light whatever the OS theme: the selectors MUST outrank the dark-mode ones. */
  :root, :root:not([data-theme="light"]), :root[data-theme="dark"] {{
    --bg:#FFFFFF; --panel:#FFFFFF; --ink:#182119; --mut:#5D6B61; --line:#D9DFD9;
    --acc:#2E6E4E; --acc-ink:#FFFFFF;
    --pass:#2E6E4E; --pass-bg:#E2EFE6; --cav:#A87A1C; --cav-bg:#F5ECD7;
    --oth:#5D6B61; --oth-bg:#E7EAE6;
    --pos:#2E6E4E; --neg:#A63A30; --hover:#FFFFFF;
  }}
  body {{ font-size:12px; }}
  .wrap {{ max-width:none; padding:0; }}
  .scroll {{ overflow:visible; border:none; }}
  .scroll[style] {{ max-height:none !important; overflow:visible !important; }}
  table {{ font-size:.72rem; }}
  th {{ position:static; }}
  td, th {{ padding:4px 6px; }}
  h2 {{ break-after:avoid; margin-top:26px; }}
  tr, .wlc, .sl {{ break-inside:avoid; }}
  .sheets-h {{ break-before:page; }}
  .sheet {{ page:sheet; break-before:page; margin-top:0; }}
  .sheet img {{ border:none; }}
}}
</style>
<div class="wrap">
  <div class="eyebrow">SEPA Cockpit &middot; Weekend Hunt</div>
  <h1>Weekend Hunt &middot; {date}</h1>
  <p class="sub">The week&rsquo;s shortlist from the scan&rsquo;s Tier&nbsp;A names with RS&nbsp;&ge;&nbsp;{min_rs}; the chart calls are yours</p>

  <div class="statrow">
    <div class="stat"><b style="color:var(--pass)">{regime}</b>
      <span>regime &middot; breadth {breadth}% &middot; NH/NL {nhnl}</span></div>
    <div class="stat"><b>{n_elig}</b><span>Tier A &middot; RS &ge; {min_rs}</span></div>
    <div class="stat"><b style="color:var(--pass)">{n_shown}</b><span>shown on the Triage tab</span></div>
    <div class="stat"><b style="color:var(--cav)">{n_hidden}</b><span>hidden this week</span></div>
    <div class="stat"><b>{n_yes}</b><span>your Yes so far</span></div>
  </div>
  <div class="funnel">{n_scanned} scanned &rarr; {n_tmpl} passed 8/8 template &rarr; {n_tier_a} Tier&nbsp;A
  &rarr; <b>{n_elig} with RS&nbsp;&ge;&nbsp;{min_rs}</b> &rarr; <b>{n_shown} shown</b></div>

  {narrative}

  {shortlist}

  <h2>How to read this</h2>
  <p class="method">The shortlist cuts Tier&nbsp;A by position and timing only. A name is hidden when it closed
  under its 200-day during the base, is over {zone_max}% past its pivot or over {look_below}% below it, has
  earnings within {ern_days} days, or got your No on the same base in the last {no_weeks} weeks. Whether a
  chart is a setup is your call, on the cockpit&rsquo;s Triage tab. Buy zone = pivot to +{zone_max}% (no
  chasing); approaching = within {appr_min}% below the pivot; volume confirmed = a close in the buy zone,
  above the pivot, on &ge;{vol_ratio}&times; average volume. Step-4 &mdash; entries, stops, sizing &mdash;
  stays with you.</p>

  <h2>Volume-confirmed breakouts <span class="cnt">&middot; shown names, the only &ldquo;buy now&rdquo; state ({n_conf})</span></h2>
  <p class="method">{conf_line}</p>
  <p class="method">Groups among the shown names: {groups_line}</p>

  <h2>Watchlist <span class="cnt">&middot; where each name stands this week</span></h2>
  <div class="wlgrid">{wl_cards}</div>

  <h2>Tier A <span class="cnt">&middot; all {n_all}, scan order</span></h2>
  <div class="scroll" style="max-height:72vh; overflow-y:auto;">
  <table><thead>
    <tr><th class="n">#</th><th>Ticker</th><th>Industry</th><th>Shortlist</th><th class="n">Q</th>
    <th class="n">RS</th>
    <th>RS line</th><th class="n">200d mo</th>
    <th class="n">F</th><th class="n">Close</th><th class="n">Pivot</th><th class="n">vs piv</th>
    <th class="n">Ern d</th>
    <th class="n">ADV$M</th><th class="n">Max order $</th><th class="n">DD</th><th>Legs %</th>
    <th class="n">Depth&times;mkt</th><th>Base reads</th></tr>
  </thead><tbody>{full_tr}</tbody></table>
  </div>

  {sheets}

  <p class="foot">Q = mechanical VCP quality &middot; RS = relative strength &middot; F = fundamental
  checks passed &middot; vs piv = close relative to detected pivot &middot; Ern d = days to earnings
  &middot; ADV$M = 20-day average dollar volume &middot; DD = distribution days, last 25 sessions &middot;
  Base reads: DU = the final tight area's volume over its 50-day average / near-silent days &middot;
  Legs = detected contraction sequence, oldest first &middot; &#9733; = watchlist name. The shortlist is a
  cut by position and timing, not a judgment of the chart and not a trade instruction.</p>
</div>
"""
