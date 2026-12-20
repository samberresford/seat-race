"""The coach's selection report: one printable page per side, built from the same fit the
Selection page shows.

Each page holds, for one side:
  * the ranking, with how far each athlete is from the last seat in and a 95% range on that gap;
  * the chance each athlete is quicker than the one ranked just below them;
  * the close calls around the cut-off, with how many more pieces would settle each one;
  * what to race next;
  * the date, the squad, and the half-life the fit used.

It is plain HTML with print styling, not a PDF, so it needs nothing beyond what the app already
uses: open it in a browser and print, or "save as PDF" from the print dialog.

All speeds are seconds per 500 m for one rower, positive = quicker. The work is split in two so
it can be tested without a browser: report_data() works out every number, report_html() only
lays them out.
"""
import html
import math
from datetime import date

from model import BOATS, chance_faster, describe_confidence, gap_on_water, show_chance, to_seconds
from session_design import STANDARD_RUNS

SIDE_NAMES = {"S": "Stroke side", "B": "Bow side"}

# 1.96 standard deviations either side of the best guess hold 95% of a bell curve: the same
# width the Learning page uses for its 95% ranges.
Z95 = 1.959964

HOW_TO_READ = ("How to read this: gaps are seconds per 500 m for one rower (positive = quicker), "
               "the 95% range is where the true gap almost certainly lies, and a chance of 50% is "
               "a coin toss while 90% or more is a firm call.")


def pieces_needed_text(info):
    """What session_design.pieces_needed found for one pair, in words a coach can act on.
    `info` is one entry of its answer: pieces is 0 when already settled, None when even four
    more sessions would not separate them."""
    if info["pieces"] == 0:
        return "already settled"
    if info["pieces"] is None:
        return (f"too close to call: even 4 more sessions could only separate a gap of "
                f"{info['callable_gap']:.2f} s/500 or more")
    sessions = "session" if info["sessions"] == 1 else "sessions"
    return f"about {info['pieces']} more pieces ({info['sessions']} {sessions})"


def side_order(learned, squad, side):
    """One side's athletes, quickest first, ranked exactly as the Selection page ranks them: by
    estimated speed on the water, -erg_weight x split + boat-moving score."""
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    erg_weight = learned["erg_weight"] if learned else 1.0
    scores = (dict(zip(learned["scores"]["athlete"], learned["scores"]["boat_moving"]))
              if learned else {})
    names = list(squad[squad["side"] == side]["name"])
    return sorted(names, key=lambda n: -(-erg_weight * split[n] + scores.get(n, 0.0)))


def near_cut_pairs(ranked, seats):
    """The neighbouring pairs either side of the cut-off - the last two in and the first two out,
    each against the athlete next to them - the same pairs the Selection page works out pieces
    for. Each pair is (higher ranked, lower ranked)."""
    if len(ranked) <= seats:
        return []
    return [(ranked[r - 1], ranked[r])
            for r in range(max(1, seats - 2), min(len(ranked) - 1, seats + 2) + 1)]


def report_data(learned, squad, boat_class, half_life, needs=None, squad_name="Squad",
                on=None, target=0.90, robust=True):
    """Every number the report shows, side by side, as plain Python values.

    `learned` is fit_learning's answer (None before any racing: then it is the erg order, and the
    ranges say how little that is worth). `needs` is pieces_needed's answer for the pairs around
    the cut-off, or None if it couldn't be worked out (too small a squad for a rotation).
    `target` is the confidence the coach asks for before calling a seat."""
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    seats = BOATS[boat_class] // 2
    rowed = (dict(zip(learned["scores"]["athlete"], learned["scores"]["races"]))
             if learned else {})
    sides = {}
    for side in ("S", "B"):
        ranked = side_order(learned, squad, side)
        if not ranked:
            continue
        # The reference everyone is measured against is the last seat in: "how far above or
        # below the line is each athlete", which is the question selection asks.
        cut = ranked[min(seats, len(ranked)) - 1]
        rows = []
        for i, name in enumerate(ranked):
            row = {"rank": i + 1, "athlete": name, "in": i < seats,
                   "pieces": int(rowed.get(name, 0)), "is_cut": name == cut}
            if name == cut:
                row.update(gap=0.0, low=None, high=None)
            else:
                gap, sd = gap_on_water(learned, split, name, cut)
                row.update(gap=gap, low=gap - Z95 * sd, high=gap + Z95 * sd)
            # the chance this athlete is genuinely quicker than the one ranked just below
            row["chance_next"] = (chance_faster(learned, split, name, ranked[i + 1])
                                  if i + 1 < len(ranked) else None)
            rows.append(row)

        close = []
        for a, b in near_cut_pairs(ranked, seats):
            p = chance_faster(learned, split, a, b)
            info = needs.get((a, b)) if needs else None
            close.append({"a": a, "b": b, "chance": p, "settled": p >= target,
                          "meaning": describe_confidence(p),
                          "pieces": info["pieces"] if info else None,
                          "needed": pieces_needed_text(info) if info else
                          ("settled" if p >= target else "not worked out (squad too small "
                                                         "for a four-boat rotation)")})
        sides[side] = {"name": SIDE_NAMES[side], "seats": seats, "ranked": rows, "cut": cut,
                       "close": close, "suggestions": suggestions(close, target)}
    return {"date": (on or date.today()).isoformat(), "squad": squad_name,
            "boat_class": boat_class, "half_life": half_life, "target": target,
            "robust": robust,
            "evidence": (f"{learned['pieces_used']} pieces and {learned['margins_used']} older "
                         f"results" if learned else "no racing yet: erg order only"),
            "sides": sides}


def suggestions(close, target):
    """What to race next, from the close calls: each open pair raced head to head, and how much
    of a standard session that would take for the slowest of them to settle."""
    out = []
    open_calls = [c for c in close if not c["settled"]]
    if not open_calls:
        return ["Every seat on the line is already a firm call. No more racing is needed to "
                "pick this side; race only to check anyone you have doubts about."]
    for c in open_calls:
        out.append(f"Race {c['a']} against {c['b']}: put them in opposite boats, then swap them "
                   f"({show_chance(c['chance'])} sure now).")
    counted = [c["pieces"] for c in open_calls if c["pieces"]]
    if counted:
        most = max(counted)
        sessions = math.ceil(most / STANDARD_RUNS)
        out.append(f"Next session: a four-boat rotation (Plan page, multi-boat session) with "
                   f"these athletes in it. About {most} pieces ({sessions} session"
                   f"{'' if sessions == 1 else 's'} of {STANDARD_RUNS}) should get every callable pair here to "
                   f"{target:.0%} sure.")
    if any(c["pieces"] is None and "too close" in c["needed"] for c in open_calls):
        out.append("A pair marked too close to call may simply be as quick as each other: "
                   "pick on other grounds (seat, technique, availability) rather than race on.")
    return out


# ---- Laying it out --------------------------------------------------------------------------
def _range_text(row):
    if row["is_cut"]:
        return "the cut-off"
    return f"{row['gap']:+.2f} ({row['low']:+.2f} to {row['high']:+.2f})"


STYLE = """
@page { size: A4; margin: 12mm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; color: #111; margin: 0; }
.page { page-break-after: always; break-after: page; padding: 8px 4px; }
.page:last-child { page-break-after: auto; break-after: auto; }
h1 { font-size: 16pt; margin: 0 0 2px; }
h2 { font-size: 12pt; margin: 14px 0 4px; }
.meta, .how { color: #444; margin: 2px 0; }
.how { font-style: italic; }
table { border-collapse: collapse; width: 100%; margin-top: 4px; }
th, td { border-bottom: 1px solid #ccc; padding: 3px 6px; text-align: left; }
th { background: #f0f0f0; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.cut td { border-bottom: 2px solid #111; }
tr.out td { color: #555; }
ul { margin: 4px 0; padding-left: 18px; }
.noprint { margin: 8px 4px; }
@media print { .noprint { display: none; } }
"""


def report_html(data):
    """The report as one self-contained HTML page: one printed page per side."""
    e = html.escape
    wild = ("pieces that don't fit are down-weighted automatically" if data["robust"]
            else "every piece counts in full")
    fade = (f"results lose half their weight every {data['half_life']:g} days"
            if data["half_life"] else "all results count equally (no fading)")
    pages = []
    for side in data["sides"].values():
        rows = []
        for r in side["ranked"]:
            classes = " ".join(c for c in ("cut" if r["is_cut"] else "", "" if r["in"] else "out") if c)
            chance = "-" if r["chance_next"] is None else show_chance(r["chance_next"])
            rows.append(f"<tr class='{classes}'><td class='num'>{r['rank']}</td>"
                        f"<td>{e(r['athlete'])}</td><td>{'In' if r['in'] else 'Out'}</td>"
                        f"<td class='num'>{_range_text(r)}</td><td class='num'>{chance}</td>"
                        f"<td class='num'>{r['pieces']}</td></tr>")
        close = "".join(
            f"<tr><td>{e(c['a'])} over {e(c['b'])}</td><td class='num'>{show_chance(c['chance'])}"
            f"</td><td>{e(c['meaning'])}</td><td>{e(c['needed'])}</td></tr>" for c in side["close"])
        close_block = (f"<table><tr><th>Pair</th><th>Chance</th><th>What that means</th>"
                       f"<th>Pieces still needed</th></tr>{close}</table>" if close else
                       "<p>No more athletes than seats: everyone is in.</p>")
        ideas = "".join(f"<li>{e(s)}</li>" for s in side["suggestions"])
        pages.append(f"""<section class="page">
<h1>Selection report: {e(side['name'])}, {e(data['boat_class'])}</h1>
<p class="meta">{e(data['date'])} &middot; {e(data['squad'])} &middot; {side['seats']} seats on this side
&middot; based on {e(data['evidence'])} &middot; {e(fade)} &middot; {e(wild)}
&middot; a seat is called at {data['target']:.0%} sure</p>
<p class="how">{e(HOW_TO_READ)}</p>
<h2>Ranking</h2>
<table><tr><th>#</th><th>Athlete</th><th></th><th>Gap to the last seat in, s/500 (95% range)</th>
<th>Chance quicker than the next</th><th>Pieces rowed</th></tr>
{''.join(rows)}</table>
<h2>Close calls at the cut-off</h2>
{close_block}
<h2>What to race next</h2>
<ul>{ideas}</ul>
</section>""")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Selection report {e(data['date'])}</title>
<style>{STYLE}</style></head><body>
<div class="noprint"><button onclick="window.print()">Print, or save as PDF</button></div>
{''.join(pages)}
</body></html>"""
