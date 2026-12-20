import base64
from itertools import combinations
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from model import (BOATS, TECH_SPREAD, fit_learning, load_results, opposing_pieces,
                   short_name, to_seconds)
from recording import load_plan, make_plan, multi_boat_plan
from session_design import check_entry, crew_order, design_session
from storage import (load_half_life, load_json, load_margins, load_pieces, load_robust, load_squad,
                     require_password, save_json)

require_password()


@st.cache_data(show_spinner="Trying thousands of sessions...")
def design_cached(squad, stroke_side, bow_side, boats, boat_class, piece_length, runs, seed,
                  candidates=2000, priorities=()):
    """The session designer, remembered between reruns.

    Streamlit re-runs the whole page on every click, and a 2,000 session search takes a second
    or two, so without this a coach would wait again every time they touched anything. The
    sides come in as tuples because the cache has to be able to tell one set of inputs from
    another. `priorities` is a tuple of (a, b, extra weight) for the same reason."""
    return design_session(squad, list(stroke_side), list(bow_side), boats, boat_class,
                          piece_length, runs=runs, seed=seed, candidates=candidates,
                          priorities={(a, b): weight for a, b, weight in priorities})

st.title("Plan")
st.caption("Plans the swaps a coach would want: close calls, unanswered questions and people who "
           "haven't raced much, picked with some randomness so nobody can predict the next swap.")

squad = load_squad()
if squad.empty:
    st.info("No athletes yet. Add your squad on the Squad page first.")
    st.stop()
split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))

# ---- What we know so far -----------------------------------------------------
# ability = how quick someone is on the water, in s/500 for one rower (bigger = faster).
# Before any results it's just the erg; the learning model adds each athlete's boat-moving score.
recorded = load_pieces()
remembered = load_margins()
learned = (fit_learning(recorded, squad, margins=remembered, half_life=load_half_life(),
                        robust=load_robust())
           if not (recorded.empty and remembered.empty) else None)
# "have these two raced?" is answered by head-to-heads from consecutive single-swap pieces, and
# by the older results that are remembered only as a margin - both are a race between two named
# athletes, which is what the planner needs to know.
results = load_results()
erg_weight = learned["erg_weight"] if learned else 1.0
boat_moving = dict(zip(learned["scores"]["athlete"], learned["scores"]["boat_moving"])) if learned else {}
unsure = dict(zip(learned["scores"]["athlete"], learned["scores"]["plus_minus"])) if learned else {}
ability = {n: -erg_weight * split[n] + boat_moving.get(n, 0.0) for n in split}
# anyone with no pieces gets the spread the model itself assumes before any racing
uncertainty = {n: unsure.get(n, 1.96 * TECH_SPREAD) for n in split}
stroke_eff = dict(zip(learned["strokes"]["athlete"], learned["strokes"]["stroke_effect"])) if learned else {}
stroke_unsure = dict(zip(learned["strokes"]["athlete"], learned["strokes"]["plus_minus"])) if learned else {}

# head-to-heads already raced, and whether each one was clear
direct = {}
stroke_pairs = set()                    # pairs of strokes that have already swapped boats
if not results.empty:
    for r in results.itertuples():
        if not r.stroke_swap:
            key = frozenset((r.athlete_a, r.athlete_b))
            direct.setdefault(key, []).append(r.difference * 500 / r.piece_length)
        elif getattr(r, "strokes_swapped", False):
            stroke_pairs.add(frozenset((r.athlete_a, r.athlete_b)))

# pairs the Selection page asked for: race these first
must_race = {frozenset(pair) for pair in (load_json("must_race") or [])}

# pieces where two athletes were in opposite boats, whether or not a swap ever lined them up
faced = opposing_pieces(recorded)

def answered(a, b, clear=0.5):
    """Has 'which of these two is quicker?' been settled already?

    A straight swap between them settles it if the margin is clear. Failing that, they may still
    have raced each other in opposite boats - the only way a pair gets compared when half a crew
    rotates or three boats race. That counts too, but only when the fit's answer is clear of its
    own error bars: being in opposite boats once proves nothing, and the error bars are what say
    so. The uncertainties here are 95% ranges, so the range on the gap between two athletes is
    the two added in quadrature."""
    margins = direct.get(frozenset((a, b)), [])
    if margins:
        return abs(np.mean(margins)) >= clear
    if not faced.get(frozenset((a, b)), 0):
        return False
    gap = abs(ability[a] - ability[b])
    return gap >= clear and gap > float(np.hypot(uncertainty[a], uncertainty[b]))

# ---- Settings ----------------------------------------------------------------
c1, c2, c3 = st.columns(3)
select_for = c1.selectbox("Selecting for", list(BOATS.keys()))
race_in = c2.selectbox("Racing in", list(BOATS.keys()), index=1)
piece_m = c3.number_input("Piece (m)", 500, 2000, 1000, 250)

per_side_cut = BOATS[select_for] // 2
need = BOATS[race_in]
seats = BOATS[race_in]

side_rank = {}
for side in "SB":
    ordered = sorted([n for n in split if squad.set_index("name").loc[n, "side"] == side],
                     key=lambda n: ability[n], reverse=True)
    side_rank.update({n: i + 1 for i, n in enumerate(ordered)})
# Only the athletes a coach has actually ranked. A blank coach_rank is a number nobody has
# given yet, not a rank of nought: left in it arrives here as NaN, and NaN spreads through
# every swap score until the planner is choosing between probabilities that are all NaN.
coach_rank = {name: float(rank) for name, rank in zip(squad["name"], squad.get("coach_rank", []))
              if pd.notna(rank)}

def cut_distance(n):
    """How close someone is to the selection cut (0 = right on it).

    A coach's own ranking counts for half, where there is one; where there isn't, the order the
    results put them in counts for all of it."""
    blended = (side_rank[n] + coach_rank.get(n, side_rank[n])) / 2
    return abs(blended - (per_side_cut + 0.5))

# ---- Multi-boat session ------------------------------------------------------
# Sits above the two-boat planner on purpose: that planner stops the page when its own crew
# numbers don't add up, and anything below the stop would vanish the moment a coach deselected
# somebody. Every name here is prefixed mb_ so nothing leaks into the planner below.
with st.expander("Multi-boat session: everyone racing, 2-4 boats", expanded=False):
    st.caption("Puts the whole group on the water at once and rotates them, instead of swapping "
               "one athlete at a time. It tries thousands of valid sessions and keeps the one "
               "whose comparisons would come out tightest - which it can work out before anyone "
               "pushes off, because the error bars depend on who races whom, not on the margins.")
    mb_seats = BOATS[race_in]
    mb_a, mb_b, mb_c = st.columns(3)
    mb_boats = mb_a.number_input("Boats", 2, 4, 2, help="Each boat keeps its hull and cox all session.")
    mb_runs = mb_b.number_input("Runs", 2, 20, 8, help="How many pieces the session is made of.")
    mb_seed = mb_c.number_input("Seed", 1, 9999, 1, help="The same seed always gives the same session.")
    mb_want = int(mb_boats) * (mb_seats // 2)

    mb_names = {}
    mb_s, mb_bs = st.columns(2)
    for mb_col, mb_side, mb_label in [(mb_s, "S", "Stroke side"), (mb_bs, "B", "Bow side")]:
        mb_options = sorted(squad[squad["side"] == mb_side]["name"], key=lambda n: side_rank[n])
        mb_names[mb_side] = mb_col.multiselect(f"{mb_label} ({mb_want} needed)", mb_options,
                                               default=mb_options[:mb_want], key=f"mb_{mb_side}")

    mb_trouble = check_entry(mb_names["S"], mb_names["B"], int(mb_boats), mb_seats)
    if mb_trouble:
        st.warning(f"These athletes can't fill {int(mb_boats)} x {race_in}: {mb_trouble}. "
                   "Everybody races every run and every boat takes half its crew from each side, "
                   "so the numbers have to come out exactly.")
    elif not st.toggle("Design the session", value=False, key="mb_on",
                       help="Searches 2,000 line-ups; takes a second or two."):
        st.info(f"Ready: {mb_want} a side in {int(mb_boats)} x {race_in} over {int(mb_runs)} runs. "
                "Turn this on to design it.")
    else:
        # Pairs the Selection page found still need racing (saved there as need_racing): the
        # designer counts them extra, so the session leans towards pinning these athletes down.
        mb_here = set(mb_names["S"]) | set(mb_names["B"])
        mb_priorities = tuple((a, b, float(w)) for a, b, w in (load_json("need_racing") or [])
                              if a in mb_here and b in mb_here)
        if mb_priorities:
            st.caption(f"Favouring {len(mb_priorities)} close call(s) the Selection page asked "
                       "for: " + ", ".join(f"{a} v {b}" for a, b, _ in mb_priorities[:4])
                       + (" ..." if len(mb_priorities) > 4 else "") + ".")
        mb_out = design_cached(squad, tuple(mb_names["S"]), tuple(mb_names["B"]), int(mb_boats),
                               race_in, int(piece_m), int(mb_runs), int(mb_seed),
                               priorities=mb_priorities)

        # ---- What the session would be worth -------------------------------------
        # The headline is the average 95% range on a same-side comparison: how precisely the
        # session would answer "which of these two is quicker?", the question a swap is for.
        mb_gain = 100 * (1 - mb_out["mean_pm"] / mb_out["one_swap_median"])
        mb_m1, mb_m2, mb_m3 = st.columns(3)
        mb_m1.metric("Average ± per comparison", f"{mb_out['mean_pm']:.2f} s/500")
        mb_m2.metric("One swap per run", f"{mb_out['one_swap_median']:.2f} s/500",
                     f"{mb_gain:+.0f}% wider", delta_color="inverse")
        mb_m3.metric("Comparisons covered",
                     f"{len(mb_out['pairs']) - len(mb_out['unraced'])} of {len(mb_out['pairs'])}")
        st.caption(
            f"Both figures are 95% ranges in seconds per 500 m for one rower, averaged over every "
            f"same-side pair. The comparison is the session the club runs now - one same-side swap "
            f"between runs, same athletes, same boats, same number of runs - taken as the median of "
            f"{mb_out['baselines']} random ones, because current practice isn't optimised "
            f"(its luckiest was {mb_out['one_swap_best']:.2f}). Chosen from "
            f"{mb_out['candidates']} valid sessions in {mb_out['seconds']:.1f} s.")
        if mb_out["unraced"]:
            st.warning(f"{len(mb_out['unraced'])} same-side pair(s) never meet in opposite boats, "
                       "so this session can't compare them: "
                       + ", ".join(f"{a} v {b}" for a, b in mb_out["unraced"][:6])
                       + ". More runs, or more boats, would fix it.")

        # ---- The run sheet -------------------------------------------------------
        mb_rows = []
        for mb_n, mb_run in enumerate(mb_out["schedule"], start=1):
            mb_before = mb_out["schedule"][mb_n - 2] if mb_n > 1 else None
            for mb_j, mb_boat in enumerate(mb_run, start=1):
                mb_crew = crew_order(mb_boat)
                mb_was = set(crew_order(mb_before[mb_j - 1])) if mb_before else set()
                mb_rows.append({
                    "Run": mb_n,
                    "Boat": mb_j,
                    "Crew (stroke → bow)": ", ".join(short_name(n) for n in mb_crew),
                    "Joining": ", ".join(short_name(n) for n in mb_crew if n not in mb_was)
                               if mb_before else "start crews",
                })
        mb_sheet = pd.DataFrame(mb_rows)
        st.dataframe(mb_sheet, hide_index=True, width="stretch")
        st.download_button("Download the session (CSV)", mb_sheet.to_csv(index=False),
                           "multi_boat_session.csv", key="mb_csv")

        with st.expander("Print-friendly view"):
            # a plain table with no app furniture, for printing from the browser
            mb_html = ["<table style='border-collapse:collapse;width:100%;font-size:13px'>",
                       "<tr><th style='text-align:left;border-bottom:2px solid #333;padding:4px'>Run</th>"
                       "<th style='text-align:left;border-bottom:2px solid #333;padding:4px'>Boat</th>"
                       "<th style='text-align:left;border-bottom:2px solid #333;padding:4px'>"
                       "Crew (stroke &rarr; bow)</th></tr>"]
            for mb_row in mb_rows:
                mb_edge = "2px solid #333" if mb_row["Boat"] == 1 else "1px solid #ccc"
                mb_html.append(
                    f"<tr><td style='padding:4px;border-top:{mb_edge}'>{mb_row['Run']}</td>"
                    f"<td style='padding:4px;border-top:{mb_edge}'>{mb_row['Boat']}</td>"
                    f"<td style='padding:4px;border-top:{mb_edge}'>"
                    f"{escape(mb_row['Crew (stroke → bow)'])}</td></tr>")
            mb_html.append("</table>")
            st.markdown(f"**{int(mb_boats)} x {race_in}, {int(piece_m)} m, {int(mb_runs)} runs** "
                        f"(seed {int(mb_seed)})", unsafe_allow_html=False)
            st.markdown("".join(mb_html), unsafe_allow_html=True)

        with st.expander("± on every comparison, widest first"):
            st.caption("What each 'which of these two is quicker?' would come out to, in seconds "
                       "per 500 m, 95% range. A pair the session separates well comes out low.")
            st.dataframe(pd.DataFrame(
                [{"Athlete": a, "v": b, "± s/500": round(pm, 2)}
                 for (a, b), pm in sorted(mb_out["spread"].items(), key=lambda kv: -kv[1])],
            ), hide_index=True, width="stretch")

        st.caption("Boats keep their lanes, hulls and coxes all session, so each boat's own bias "
                   "cancels out of the fit. Time every boat on every run and record each run as "
                   "one piece with all the boats in it on Enter Piece.")

        # ---- Save it for the launch ----------------------------------------------
        # Enter Piece then shows each run's crews already filled in, so the coach only types
        # each boat's time. The date goes on when it is rowed, not now.
        if st.button("Use this session: save it for recording on Enter Piece", type="primary",
                     key="mb_save"):
            save_json("saved_plan", multi_boat_plan(mb_out["schedule"], race_in, int(piece_m)))
            st.success(f"Saved: {int(mb_boats)} x {race_in}, {int(mb_runs)} runs of {int(piece_m)} m. "
                       "Open Enter Piece on the launch to record it run by run.")
        mb_current = load_plan(load_json("saved_plan"))
        if mb_current:
            st.caption(f"Saving replaces the plan saved for recording now "
                       f"({', '.join(s['tag'] for s in mb_current['sessions'])}).")

# ---- Who's racing ------------------------------------------------------------
racers = {}
with st.expander(f"Who's racing ({need} per side)", expanded=True):
    col_s, col_b = st.columns(2)
    for col, side, label in [(col_s, "S", "Stroke side"), (col_b, "B", "Bow side")]:
        options = sorted(squad[squad["side"] == side]["name"], key=lambda n: side_rank[n])
        default = sorted(options, key=cut_distance)[:need]
        racers[side] = col.multiselect(label, options, default=default)

for side, label in [("S", "stroke side"), ("B", "bow side")]:
    if len(racers[side]) != need:
        st.warning(f"Pick exactly {need} on {label} (you have {len(racers[side])}).")
        st.stop()

# the two strokes only ever swap with each other, so both boats always have one of them stroking
s1, s2 = st.columns(2)
stroke1 = s1.selectbox("Stroke, Boat 1", racers["S"], index=0)
stroke2 = s2.selectbox("Stroke, Boat 2", [n for n in racers["S"] if n != stroke1], index=0)
stroke_swaps = st.checkbox("Include a stroke swap in each session (the two strokes swap boats)", value=True,
                           help="Measures how much each stroke lifts a crew. Kept to one per session.")

# ---- Sessions ----------------------------------------------------------------
max_per_session = max(3, min(6, round(5000 / piece_m)))
swappable = {"S": [n for n in racers["S"] if n not in (stroke1, stroke2)], "B": racers["B"]}
possible = sum((need // 2 - (1 if side == "S" else 0)) ** 2 for side in "SB")   # swaps available per session
st.subheader("Sessions")
g1, g2 = st.columns(2)
per_session = g1.number_input("Pieces per session", 2, 8, max_per_session,
                              help=f"About 5 km of racing at {piece_m} m keeps fatigue from skewing the later pieces.")
n_sessions = g2.number_input("Sessions", 1, 6, 2)

if "plan_seed" not in st.session_state:
    st.session_state.plan_seed = 1
if st.button("New plan (reshuffle)"):
    st.session_state.plan_seed += 1
rng = np.random.default_rng(st.session_state.plan_seed)

# ---- Building the plan ---------------------------------------------------------
def copy_crews(c):
    return {b: {s: list(c[b][s]) for s in "SB"} for b in (1, 2)}

def boat_ability(boat):
    return sum(ability[n] for side in "SB" for n in boat[side]) + stroke_eff.get(boat["S"][0], 0.0)

def predicted_margin(c):
    """Boat 1's predicted lead in seconds over the piece."""
    return (boat_ability(c[1]) - boat_ability(c[2])) / seats * piece_m / 500

def pick(options, weights, temperature=1.0):
    """Choose among good options at random, favouring the better ones (not always the best)."""
    w = np.exp((np.array(weights) - max(weights)) / temperature)
    return options[rng.choice(len(options), p=w / w.sum())]

def swap_value(a, b, raced_today, count):
    """How much a coach would want this swap: close calls, unanswered questions,
    people near the cut, people the app is unsure about, and people who haven't raced much."""
    if frozenset((a, b)) in raced_today:
        return None
    value = 0.0
    value += 3.0 if not answered(a, b) else 0.0                 # question not yet answered
    value += 5.0 if frozenset((a, b)) in must_race else 0.0      # Selection page asked for this
    value -= 1.0 * abs(ability[a] - ability[b])                  # close calls tell you the most
    value -= 0.7 * (cut_distance(a) + cut_distance(b))          # seats being decided
    value += 0.5 * (uncertainty[a] + uncertainty[b])            # athletes the app knows least about
    value -= 1.5 * (count[a] + count[b])                         # spread the racing fairly
    return value

def setup_session(raced_today):
    """Fresh crews: strokes fixed, people who still need racing put in opposite boats,
    boats roughly even, and a random pick among the good options."""
    options, scores = [], []
    rest_s = [n for n in racers["S"] if n not in (stroke1, stroke2)]
    for s_half in combinations(rest_s, need // 2 - 1):
        for b_half in combinations(racers["B"], need // 2):
            c = {1: {"S": [stroke1] + list(s_half), "B": list(b_half)},
                 2: {"S": [stroke2] + [n for n in rest_s if n not in s_half],
                     "B": [n for n in racers["B"] if n not in b_half]}}
            fresh = sum((3 if frozenset((a, b)) in must_race else 1)
                        * (not answered(a, b) and frozenset((a, b)) not in raced_today)
                        for side in "SB" for a in c[1][side] for b in c[2][side]
                        if a not in (stroke1, stroke2) and b not in (stroke1, stroke2))
            balance = abs(boat_ability(c[1]) - boat_ability(c[2])) / seats
            options.append(c)
            scores.append(2.0 * fresh - 4.0 * balance)
    return copy_crews(pick(options, scores, temperature=1.5))

count = {n: 0 for side in "SB" for n in racers[side]}
raced_today = set()
sessions = []
for _ in range(int(n_sessions)):
    current = setup_session(raced_today)
    pieces = [{"crews": copy_crews(current), "swap": None}]          # baseline piece
    stroke_done = not stroke_swaps
    stroke_at = int(rng.integers(2, per_session + 1))               # which piece gets the stroke swap
    while len(pieces) < per_session:
        candidates, values = [], []
        for side in "SB":
            for i, a in enumerate(current[1][side]):
                for j, b in enumerate(current[2][side]):
                    if a in (stroke1, stroke2) or b in (stroke1, stroke2):
                        continue                                       # never swap the strokes
                    v = swap_value(a, b, raced_today, count)
                    if v is not None:
                        candidates.append((side, i, j, a, b))
                        values.append(v)
        # the strokes swap boats once a session, on a randomly chosen piece so it can't be predicted
        a0, b0 = current[1]["S"][0], current[2]["S"][0]
        if not stroke_done and len(pieces) + 1 == stroke_at:
            candidates, values = [("stroke", 0, 0, a0, b0)], [0.0]
        if not candidates:
            break
        side, i, j, a, b = pick(candidates, values)
        if side == "stroke":
            stroke_done = True
            current[1]["S"][0], current[2]["S"][0] = b, a
        else:
            current[1][side][i], current[2][side][j] = b, a
        count[a] += 1
        count[b] += 1
        raced_today.add(frozenset((a, b)))
        pieces.append({"crews": copy_crews(current), "swap": (a, b, side, i, j)})
    if len(pieces) == 1:
        break
    for piece in pieces:
        piece["margin"] = predicted_margin(piece["crews"])
    sessions.append(pieces)

if not sessions:
    st.info("Every useful swap between these athletes has been raced. Pick different athletes or strokes.")
    st.stop()

basis = (f"Using what's been learned from {learned['results_used']} measured margins." if learned
         else "No results yet, so predictions use ergs only. They'll improve as results come in.")
st.write(basis)

# ---- Boat diagram ----------------------------------------------------------
SIDE_FILL = {"S": "#dce8f6", "B": "#f6e7d4"}
SIDE_LINE = {"S": "#2f6aa6", "B": "#a8692b"}
SWAP = "#d1495b"

def seat_layout(boat):
    """Seats from stern (left) to bow (right). Even seats are stroke side."""
    n = len(boat["S"]) + len(boat["B"])
    s_iter, b_iter = iter(boat["S"]), iter(boat["B"])
    return [(k, "S" if k % 2 == 0 else "B", next(s_iter) if k % 2 == 0 else next(b_iter))
            for k in range(n, 0, -1)]

def piece_svg(c, swapped=()):
    n = len(c[1]["S"]) * 2
    seat_w, x0 = 112, 125
    width = x0 + n * seat_w + 80
    centres = {1: 95, 2: 285}
    parts = [f'<svg viewBox="0 0 {width} 380" xmlns="http://www.w3.org/2000/svg" '
             f'style="width:100%;height:auto;font-family:system-ui,sans-serif">',
             f'<rect x="0" y="0" width="{width}" height="380" rx="14" fill="#f7f8fa"/>']
    seat_xy = {}
    for boat in (1, 2):
        yc = centres[boat]
        sx, bx = x0 - 20, x0 + n * seat_w + 50
        parts.append(f'<text x="18" y="{yc + 5}" font-size="16" font-weight="700" fill="#33404d">Boat {boat}</text>')
        for k, side, name in seat_layout(c[boat]):
            cx = x0 + (n - k) * seat_w + seat_w / 2
            seat_xy[name] = (cx, yc)
            dy = -1 if side == "S" else 1           # stroke side blades on top, bow side below
            parts.append(f'<line x1="{cx}" y1="{yc + dy * 14}" x2="{cx - 30}" y2="{yc + dy * 66}" '
                         f'stroke="#9aa5b1" stroke-width="3" stroke-linecap="round"/>')
            parts.append(f'<rect x="{cx - 44}" y="{yc + dy * 66 - 5}" width="22" height="10" rx="3" '
                         f'fill="{SIDE_LINE[side]}" opacity="0.8"/>')
        parts.append(f'<path d="M{sx},{yc - 24} L{bx - 80},{yc - 24} Q{bx - 15},{yc - 18} {bx},{yc} '
                     f'Q{bx - 15},{yc + 18} {bx - 80},{yc + 24} L{sx},{yc + 24} Q{sx - 14},{yc} {sx},{yc - 24} Z" '
                     f'fill="#ffffff" stroke="#7b8794" stroke-width="2"/>')
        for k, side, name in seat_layout(c[boat]):
            cx, _ = seat_xy[name]
            hot = name in swapped
            parts.append(f'<rect x="{cx - 50}" y="{yc - 17}" width="100" height="34" rx="8" '
                         f'fill="{SIDE_FILL[side]}" stroke="{SWAP if hot else SIDE_LINE[side]}" '
                         f'stroke-width="{3.5 if hot else 1.5}"/>')
            parts.append(f'<text x="{cx}" y="{yc + 5}" font-size="14" text-anchor="middle" '
                         f'font-weight="{700 if hot else 500}" fill="#1f2933">{short_name(name)}</text>')
            seat_label = "Str" if k == n else ("Bow" if k == 1 else str(k))
            parts.append(f'<text x="{cx + 32}" y="{yc - 32}" font-size="11" '
                         f'text-anchor="middle" fill="#616e7c">{seat_label} · {side}</text>')
    if len(swapped) == 2:
        (x1, y1), (x2, y2) = seat_xy[swapped[0]], seat_xy[swapped[1]]
        top, bottom = (x1, y1 + 19), (x2, y2 - 19)
        if y1 > y2:
            top, bottom = (x2, y2 + 19), (x1, y1 - 19)
        parts.append(f'<defs><marker id="h" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                     f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{SWAP}"/></marker></defs>')
        parts.append(f'<line x1="{top[0]}" y1="{top[1]}" x2="{bottom[0]}" y2="{bottom[1]}" stroke="{SWAP}" '
                     f'stroke-width="3" stroke-dasharray="7 5" marker-start="url(#h)" marker-end="url(#h)"/>')
    parts.append('</svg>')
    return "".join(parts)

# ---- Run sheet -------------------------------------------------------------
def crew_text(boat):
    return ", ".join(short_name(name) for _, _, name in seat_layout(boat))

rows = []
for n_s, pieces in enumerate(sessions, start=1):
    for k, piece in enumerate(pieces, start=1):
        swap = piece["swap"]
        rows.append({
            "Session": n_s,
            "Piece": k,
            "Swap before piece": "Start crews" if swap is None else f"{swap[0]} ↔ {swap[1]}",
            "Boat 1 (stroke → bow)": crew_text(piece["crews"][1]),
            "Boat 2 (stroke → bow)": crew_text(piece["crews"][2]),
            "Predicted margin (Boat 1)": f"{piece['margin']:+.1f} s",
        })
run_sheet = pd.DataFrame(rows)

# ---- Save the plan for recording on the launch -------------------------------
if st.button("Use this plan: save it for recording results", type="primary"):
    # Each session is saved without a date ("S1", "S2"): Enter Piece adds the day it is rowed.
    plan = make_plan(race_in, piece_m, [
        (f"S{n_s}", [{
            "crews": [[name for _, _, name in seat_layout(p["crews"][boat])]   # stroke to bow
                      for boat in (1, 2)],
            "swap": "Start crews" if p["swap"] is None else f"{p['swap'][0]} ↔ {p['swap'][1]}",
        } for p in pieces])
        for n_s, pieces in enumerate(sessions, start=1)])
    save_json("saved_plan", plan)
    st.success("Plan saved. Open Enter Piece to record each piece as it's rowed.")

# ---- Show the plan -----------------------------------------------------------
# on a shared screen, hide the rest of the plan so athletes can't see the swaps coming
coach_view = st.toggle("Coach view: show the whole plan", value=True)

def draw(svg):
    """Shows a diagram as an image (newer Streamlit versions strip drawings out of HTML)."""
    data = base64.b64encode(svg.encode()).decode()
    st.markdown(f'<img src="data:image/svg+xml;base64,{data}" style="width:100%" alt="Crews for this piece">',
                unsafe_allow_html=True)

def show_piece(pieces, k):
    piece = pieces[k - 1]
    swap = piece["swap"]
    with st.container(border=True):
        if swap is None:
            st.markdown(f"**Piece {k}: start crews** (baseline). Predicted: Boat 1 {piece['margin']:+.1f} s")
            draw(piece_svg(piece["crews"]))
        else:
            a, b, side, _, _ = swap
            side_word = {"S": "stroke side", "B": "bow side", "stroke": "the strokes swap boats"}[side]
            swing = pieces[k - 2]["margin"] - piece["margin"]
            leader = a if swing >= 0 else b
            st.markdown(f"**Piece {k}: swap {a} ↔ {b}** ({side_word}). Predicted: Boat 1 {piece['margin']:+.1f} s")
            draw(piece_svg(piece["crews"], swapped=(b, a)))
            if coach_view:
                st.caption(f"Model expects {leader} by about {abs(swing) / 2:.1f} s.")

if coach_view:
    st.subheader("Run sheet")
    st.write(f"{piece_m} m pieces, racing in {race_in}. Positive margin = Boat 1 ahead. "
             "Predicted margins are a rough guide.")
    st.download_button("Download full run sheet (CSV)", run_sheet.to_csv(index=False), "seat_race_plan.csv")
    tabs = st.tabs([f"Session {n}" for n in range(1, len(sessions) + 1)])
    for n_s, (tab, pieces) in enumerate(zip(tabs, sessions), start=1):
        with tab:
            st.dataframe(run_sheet[run_sheet["Session"] == n_s].drop(columns="Session"), hide_index=True)
            for k in range(1, len(pieces) + 1):
                show_piece(pieces, k)
else:
    order = [(n_s, k) for n_s, pieces in enumerate(sessions) for k in range(1, len(pieces) + 1)]
    if "plan_step" not in st.session_state:
        st.session_state.plan_step = 0
    step = min(st.session_state.plan_step, len(order) - 1)
    n_s, k = order[step]
    st.subheader(f"Session {n_s + 1}, piece {k}")
    show_piece(sessions[n_s], k)
    b1, b2 = st.columns(2)
    if b1.button("Back", disabled=step == 0):
        st.session_state.plan_step = step - 1
        st.rerun()
    if b2.button("Next piece", disabled=step == len(order) - 1):
        st.session_state.plan_step = step + 1
        st.rerun()

with st.expander("Running it fairly"):
    st.markdown(
        "- Same piece length, rate cap and rest every time; start every piece level.\n"
        "- Coxes and lanes stay with their boat, so lane differences cancel out between pieces.\n"
        "- One timer (or GPS) for every piece, and decide before you start what margin counts.\n"
        "- One result can be noise. Re-race the closest call in a later session.\n"
        "- Leave proper rest between sessions (ideally a few hours) and keep the baseline piece: conditions change.\n"
        "- Treat it as one input alongside ergs and what you see on the water."
    )
