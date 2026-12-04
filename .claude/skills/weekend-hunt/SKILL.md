---
name: weekend-hunt
description: Run the SEPA weekend hunt — have the hunt CLI shortlist the Tier A candidates from the latest cockpit scan, then read catalysts, write the narrative and produce the report. Use when the user asks to run the weekend hunt / weekend workflow / Sunday review.
---

# Weekend Hunt

You run a pipeline whose numbers are computed by code. The library
(`src/stock_screener/hunt/`) computes everything: `candidates` lists the scan's Tier A
names, and `shortlist` picks the ones worth a look this week by where each sits against
its pivot and by timing. Nobody in this pipeline judges a chart. The user does that in the
cockpit's Triage tab, answering each shown chart with Yes, Watch or No. You MUST NOT
write a verdict on a base, and MUST NOT call a name a buy. Your judgment goes into the
catalyst reads and the narrative. The books' rules are in
`src/stock_screener/SEPA_METHODOLOGY.md`. Do not re-derive rules ad hoc — two of them
were fumbled when this was improvised:

- **Buy zone = pivot to +5%** (`scan.py buy_zone`, "no chasing"). The +10% in
  `vcp.py BUY_ZONE_PCT` is the Tier-A *screening* tolerance, never an entry bound.
  Names below the pivot are NOT in the buy zone — they are approaching/watch.
- **RS floor = 70** (Step-1). The raw scan holds sub-70 Tier A rows; the hunt
  excludes them.
- "Buy now" exists only as a **volume-confirmed breakout**: close above pivot on
  ≥1.5× the prior 50-day average volume, today's bar excluded (`shortlist` lists these
  under `volume_confirmed`; do not infer it from price alone).

Every command runs from the repo root, through the wrapper that puts the `ml-trading`
env on PATH:

```
bash scripts/hunt/hunt.sh <cmd>
```

## Procedure

1. **`status`** — confirm the scan is fresh (the tool refuses > 3 days old) and
   report the regime line to the user. If it errors, stop and relay the message.
2. **`candidates`** — writes `diagnostics.csv` + `meta.json` under
   `data/cockpit/hunt/<date>/`. Note the candidate count, and whether `meta.json` has an
   `equity` (without one, full positions are unknown and no name is marked thin).
3. **`shortlist`** — writes `shortlist.csv`: every candidate, shown or hidden with a
   reason. A name is hidden when it closed under its 200-day during the base, is more than
   5% past or 5% below its pivot, has earnings within 21 days, or got the user's No on the
   same base in the last 8 weeks (from `data/cockpit/hunt/decisions.csv` and the Pi's copy
   `decisions.pi.csv`, which `pull_scan.sh` fetches). Every other name is shown, closest to
   its pivot first. Note how many are shown, the count for each reason, and the
   `volume_confirmed` names.
4. **`charts`** — renders the shown names' chart sheets (4 tickers per PNG, in shortlist
   order) into `data/cockpit/hunt/<date>/charts/`. It MUST run after `shortlist`.
5. **`news`** — fetches the recent headlines of every shown name (public RSS feeds)
   into `data/cockpit/hunt/<date>/news/<ticker>.json`: `{title, publisher, date,
   url, summary}` each, newest first. The command reports names without any. When the
   shortlist shows no names, skip this step and the next.
6. **Read the catalyst** of every shown name from its `news/<ticker>.json` alone
   (`SEPA_METHODOLOGY.md` §3: the books' third element). Write
   `data/cockpit/hunt/<date>/catalyst.json`, one object keyed by ticker:
   - `category`: one of `product`, `contract or approval`, `management`,
     `industry shift`, `earnings`, `none found`;
   - `sentiment`: one of `positive`, `mixed`, `neutral`, `negative` — how the
     headlines read, which is a different fact from the category;
   - `summary`: two to four sentences on why institutions would want the name
     now, from the headlines only. Analyst-opinion pieces and price-move
     stories are not catalysts; say so when that is all there is;
   - `sources`: the headlines you relied on, each `{title, publisher, date, url}`
     copied from the news file; `read_at`: today's date.
   No headlines, or nothing but noise, is `none found` with a one-line summary
   saying so. A catalyst is a label beside the chart and says nothing about the base.
7. **Write the narrative** to `data/cockpit/hunt/<date>/narrative.md`. This is
   your read of the week, in Markdown (headings, paragraphs, bullets, pipe
   tables; nothing fancier renders), 300–700 words:
   - the regime and what the breadth numbers mean for taking entries;
   - the shortlist: how many charts are shown and what hid the rest;
   - what stands out among the shown names — groups, themes, where they sit against
     their pivots;
   - the shown names already in the buy zone, one line each: distance to the pivot, RS,
     the volume read, the catalyst from step 6, what would confirm it;
   - any `volume_confirmed` name, said plainly, and "none" when there are none;
   - names hidden for earnings that sit near their pivot, to revisit after the report;
   - the watchlist: which of its names are shown, hidden (and why) or no longer Tier A.
     The watchlist is `data/cockpit/watchlist.json`; a missing or empty file is an empty
     watchlist;
   - caveats: thin data, and whether full positions were known.
   Numbers come from `diagnostics.csv` and `shortlist.csv`; do not restate the tables.
   Describe where a name sits and what the headlines say. Leave the quality of each base
   to the user.
8. **`report`** — writes `report.html` in the hunt dir: the shortlist with each shown
   name's catalyst, the narrative under "This week's read", the watchlist's status, the
   full Tier A table, and the chart sheets. It mirrors the report with its `charts/`
   to **`docs/hunt/<date>/`**. Summarize in chat: candidates, how many are shown and
   what hid the rest, the buy-zone names, volume-confirmation status (usually
   "none — waiting on Monday volume"), and the watchlist's status.
   The hunt folder itself is what the cockpit's Weekend Hunt page reads once the
   task has pushed it to the Pi; the push is the task's job, never yours.
9. **Publish the artifact** (in a session, never unattended): the Artifact tool
   with `file_path` = `docs/hunt/<date>/report.html`, `root` = that folder,
   `files` = every `charts/sheet_NNN.png` mapped to itself, icon `chart`.
   Re-publish to the same URL when re-running in one session. To publish a
   past unattended run, the same call on that date's folder is all it takes.
   Printing an artifact from the claude.ai viewer cuts it off; a browser's own
   print of `report.html` does not, so never suggest the former.

## Unattended run

The hunt PC's poller (`scripts/hunt/hunt_poller.ps1`) starts this skill with nobody at
the keyboard, on a request the Pi left: the cockpit's Start button, or the Pi's Friday
timer. The task has already pulled the Pi's scan and checked it, and it pushes the
finished folder to the Pi afterwards. When the prompt says the run is unattended:

- Ask nothing.
- The runner has already done steps 1–4. Start at step 5. `shortlist.csv` holds what
  step 3 printed: count its `shown` and `reason` columns.
- Run steps 5–8 and skip step 9 (no Artifact tool here): the hunt folder,
  reviewed on the cockpit's Weekend Hunt page, is the deliverable, and the
  narrative and the catalyst reads are where your judgment goes — write them
  with care.
- Only the hunt CLI, file reads, and writes inside `data/cockpit/hunt/` are
  permitted. Do not try ssh, scp or any other command; a refusal is not a
  reason to look for a workaround.
- Your final message is saved as `summary.md` in the hunt dir. Make it the chat
  summary from step 8, in Markdown, and nothing else.
- If a step fails, stop and make the final message the command and its error.

## Boundaries

- Never arm entries, modify `watchlist.json`, or place/cancel orders — the hunt
  ends at the report; the chart verdict and Step 4 are the user's, in the cockpit.
- Never write `decisions.csv`: it holds the user's own answers.
- Read the scan pickle only through the CLI (it validates freshness/version).
- A step can be run again: each one rewrites its own files. `charts`, `news` and
  `report` follow the `shortlist.csv` on disk.
