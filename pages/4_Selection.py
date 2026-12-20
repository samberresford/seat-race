import numpy as np
import pandas as pd
import streamlit as st
from model import (BOATS, chance_faster, describe_confidence, fit_learning, load_results,
                   opposing_pieces, show_chance, to_seconds)
from selection_report import pieces_needed_text, report_data, report_html
from session_design import need_priorities, pieces_needed, rotation_roster
from storage import (current_squad, demo, load_half_life, load_margins, load_pieces, load_robust,
                     load_squad, require_password, save_json, save_robust)

require_password()

st.title("Selection")
st.caption("Who's in, who's out, how sure the evidence is, and which pieces would settle the rest.")

squad = load_squad()
if squad.empty:
    st.info("No athletes yet. Add your squad on the Squad page first.")
    st.stop()
split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
side_of = dict(zip(squad["name"], squad["side"]))

# the learning model reads every piece; the direct-race check below still needs head-to-heads
recorded = load_pieces()
remembered = load_margins()
half_life = load_half_life()
robust = load_robust()          # switched on and off under "Results that don't fit" below
learned = (fit_learning(recorded, squad, margins=remembered, half_life=half_life, robust=robust)
           if not (recorded.empty and remembered.empty) else None)
# Both sources count as a direct race here: a result remembered only as a margin is still two
# named athletes swapped against each other, which is exactly what this page asks about.
results = load_results()

# ---- Everyone's estimated speed on the water, with how sure we are ------------
erg_weight = learned["erg_weight"] if learned else 1.0
known = learned["scores"].set_index("athlete") if learned else pd.DataFrame(columns=["boat_moving", "plus_minus", "races"])
table = pd.DataFrame({"athlete": list(split)})
table["side"] = table["athlete"].map(side_of)
table["boat_moving"] = table["athlete"].map(known["boat_moving"]).fillna(0.0)
table["pieces"] = table["athlete"].map(known["races"]).fillna(0).astype(int)   # pieces rowed
table["on_water"] = -erg_weight * table["athlete"].map(split) + table["boat_moving"]

def chance_better(a, b):
    """Probability a is genuinely quicker on the water than b, given the evidence so far.

    Worked out from the fit's whole covariance, not from two separate error bars: two athletes
    who raced against each other, or whose scores both lean on the same erg weight, share some
    of their doubt, and that shared part cancels in the comparison (see model.chance_faster)."""
    return chance_faster(learned, split, a, b)

# direct head-to-heads, in seconds per 500 m (+ = first named athlete quicker)
direct = {}
if not results.empty:
    # ordinary swaps, plus the two strokes swapping boats (a fair test between those two)
    usable = ~results["stroke_swap"].astype(bool) | results.get("strokes_swapped", False)
    for r in results[usable].itertuples():
        direct.setdefault(frozenset((r.athlete_a, r.athlete_b)), []).append(
            (r.athlete_a, r.difference * 500 / r.piece_length))

def direct_margin(a, b):
    found = direct.get(frozenset((a, b)), [])
    if not found:
        return None, 0
    margins = [m if first == a else -m for first, m in found]
    return float(np.mean(margins)), len(margins)

# pieces where two athletes were in opposite boats: a weaker comparison than a swap, and the only
# one there is when half a crew rotates or three or four boats race (no head-to-head can form)
faced = opposing_pieces(recorded)

def times_faced(a, b):
    return faced.get(frozenset((a, b)), 0)

# ---- Settings ------------------------------------------------------------------
c1, c2, c3 = st.columns(3)
select_for = c1.selectbox("Selecting for", list(BOATS.keys()))
sure_enough = c2.slider("Confidence needed", 0.70, 0.99, 0.90, 0.01,
                        help="How sure the evidence must be before a seat is called.")
clear = c3.slider("Clear direct margin (s/500)", 0.1, 1.0, 0.3, 0.1)
per_side = BOATS[select_for] // 2

with st.expander("What do the percentages mean?"):
    st.markdown(
        "Each percentage is **how sure the evidence is that one athlete is genuinely quicker "
        "than the other** on the water. It is not how often they would win a race: even a "
        "clearly quicker athlete loses an occasional piece to wind and steering.\n\n"
        "- **50-60%: a toss-up.** The racing so far barely separates them. Don't pick on this.\n"
        "- **60-80%: a lean, not a call.** The evidence tips one way. If you made calls like "
        "this all season you would get roughly 1 in 4 to 1 in 2.5 of them wrong.\n"
        "- **80-90%: fairly sure.** Worth acting on if the seat has to be decided today.\n"
        "- **95%: firm.** You would expect to be wrong about 1 time in 20.\n\n"
        "These come from the learning model, so they are only as good as the margins behind "
        "them, and until pieces say otherwise they lean on the erg order. More racing moves "
        "the percentage towards 0% or 100%; it does not make a true tie any clearer.")
if half_life:
    st.caption(f"Recent racing counts more: a result loses half its weight every "
               f"{half_life:g} days (change this on the Learning page).")

if learned:
    from_where = (f"{learned['pieces_used']} pieces and {learned['margins_used']} older results"
                  if learned["margins_used"] else f"{learned['pieces_used']} pieces")
    st.write(f"Based on {learned['results_used']} measured margins from {from_where}. "
             f"Ergs explain about {learned['erg_share']:.0%} of the differences on the water so far.")
else:
    st.info("No seat racing results yet, so this is the erg order only. Every seat is undecided.")

def confidence_colour(p):
    """A cell's background in the grid: green for a firm yes, red for a firm no, white for a toss-up."""
    if p is None or pd.isna(p):
        return ""
    strength = abs(p - 0.5) * 2                  # 0 at a toss-up, 1 at a certainty
    channel = int(255 - 140 * strength)
    return (f"background-color: rgb({channel}, 235, {channel})" if p >= 0.5
            else f"background-color: rgb(245, {channel}, {channel})")

needed = []                                     # pairs that would settle a seat
for side, label in [("S", "Stroke side"), ("B", "Bow side")]:
    st.subheader(label)
    group = table[table["side"] == side].sort_values("on_water", ascending=False).reset_index(drop=True)
    group["position"] = np.where(group.index < per_side, "In", "Out")
    st.dataframe(group[["athlete", "position", "boat_moving", "pieces"]].round(2).rename(
        columns={"boat_moving": "boat-moving (s/500)", "pieces": "pieces rowed"}), hide_index=True)

    # every same-side pair: the chance the athlete in the row is quicker than the one in the column
    names = list(group["athlete"])
    if len(names) > 1:
        with st.expander(f"{label}: chance each athlete is quicker than each other"):
            grid = pd.DataFrame([[None if a == b else chance_better(a, b) for b in names]
                                 for a in names], index=names, columns=names)
            st.caption("Read across: the number is the chance the athlete on the left is quicker "
                       "than the one at the top. Green is a firm call for the row, red a firm call "
                       "against; pale means the evidence doesn't separate them.")
            st.dataframe(grid.style.format(show_chance, na_rep="").map(confidence_colour))

    if len(group) <= per_side:
        st.write(f"Only {len(group)} athletes for {per_side} seats: everyone is in.")
        continue

    # the seat on the line: last one in against each of the first two out
    last_in = group.loc[per_side - 1, "athlete"]
    for k in range(per_side, min(per_side + 2, len(group))):
        first_out = group.loc[k, "athlete"]
        p = chance_better(last_in, first_out)
        margin, n = direct_margin(last_in, first_out)
        st.progress(min(p, 0.999), text=f"{last_in} over {first_out}: {show_chance(p)} sure")
        st.caption(f"{show_chance(p)} that {last_in} is quicker than {first_out}: {describe_confidence(p)}.")
        together = times_faced(last_in, first_out)
        if margin is None and not together:
            st.warning(f"Not decided: {last_in} and {first_out} have never raced each other.")
            needed.append((last_in, first_out))
        elif margin is None and p < sure_enough:
            st.warning(f"Too close: {last_in} and {first_out} have raced in opposite boats over "
                       f"{together} piece(s) but never swapped, so there's no margin between just "
                       f"the two of them, and the overall evidence is only {show_chance(p)} sure. Race again.")
            needed.append((last_in, first_out))
        elif margin is None:
            st.success(f"Decided: {last_in} and {first_out} have raced in opposite boats over "
                       f"{together} piece(s), never as a straight swap, and the evidence from all "
                       f"the pieces together is {show_chance(p)} sure.")
        elif margin < 0:
            st.warning(f"Conflict: {first_out} won their direct race by {-margin:.2f} s/500, "
                       f"but other results put {last_in} ahead. Re-race them.")
            needed.append((last_in, first_out))
        elif margin < clear or p < sure_enough:
            st.warning(f"Too close: {last_in} leads {first_out} by {margin:.2f} s/500 directly "
                       f"over {n} race(s), {show_chance(p)} sure. Race again.")
            needed.append((last_in, first_out))
        else:
            st.success(f"Decided: {last_in} beat {first_out} directly by {margin:.2f} s/500 "
                       f"over {n} race(s), and the overall evidence is {show_chance(p)} sure.")

# ---- Surprising results --------------------------------------------------------
if learned:
    st.subheader("Results that don't fit")
    # The setting is saved for every page, like the half-life. Changing it here saves it and
    # reruns the page, so the fit at the top is redone with the new setting.
    robust_now = st.toggle(
        "Down-weight results that don't fit automatically", value=robust,
        help="On: a piece that misses everything else by far more than the stopwatch's usual "
             "wobble (a crab, a steering mistake, a watch started late) gets less say in every "
             "score, worked out by the fit itself. Off: every piece counts in full unless you "
             "mark it 'check' or 'void' yourself. Your own marks apply either way.")
    if robust_now != robust:
        save_robust(robust_now)
        st.rerun()
    checked = learned["checked"]
    # shown if the margin is far from what everything else predicts, or the fit has doubted it
    odd = checked[(checked["surprise"] > 2.5) | (checked["auto_weight"] < 0.5)]
    if odd.empty:
        st.write("Every margin is within what the stopwatch's usual wobble would explain.")
    else:
        st.write("These margins disagree strongly with everything else. Check the timing, "
                 "or re-race: one bad piece shouldn't decide a seat.")
        columns = ["session", "piece", "boat", "actual_per_500", "expected_per_500", "crew_other"]
        if robust:
            columns.insert(3, "auto_weight")       # before the long crew names, so it is in view
            st.caption("**Automatic weight** is how much say the fit gave that piece: 1 is full, "
                       "0.5 half, near 0 almost none. Every margin of one piece shares it, as "
                       "they were all timed against Boat 1. It is on top of any 'check' or "
                       "'void' you have marked, so voiding a bad run still removes it entirely.")
        st.dataframe(odd[columns].round(2).rename(
                         columns={"boat": "boat against Boat 1", "crew_other": "that crew",
                                  "actual_per_500": "actual (s/500)",
                                  "expected_per_500": "expected (s/500)",
                                  "auto_weight": "automatic weight"}),
                     hide_index=True)

# ---- How much more racing would settle each close call ------------------------
@st.cache_data(show_spinner="Working out how much more racing each call needs...")
def needs_cached(recorded, remembered, squad, pairs, roster, half_life, target, robust):
    """pieces_needed, remembered between reruns: it refits the model and tries up to five
    rotations of four sessions, so it shouldn't repeat every time a slider moves."""
    fitted = (fit_learning(recorded, squad, margins=remembered, half_life=half_life, robust=robust)
              if not (recorded.empty and remembered.empty) else None)
    return pieces_needed(fitted, recorded, remembered, squad, list(pairs), roster,
                         half_life=half_life, target=target)

near_pairs, closeness, sorted_sides = [], {}, {}
for side in ("S", "B"):
    ranked = list(table[table["side"] == side].sort_values("on_water", ascending=False)["athlete"])
    sorted_sides[side] = ranked
    for rank, name in enumerate(ranked, start=1):
        closeness[name] = abs(rank - (per_side + 0.5))
    if len(ranked) > per_side:
        # the last two in and the first two out, each against the athlete next to them either side
        for rank in range(max(1, per_side - 2), min(len(ranked) - 1, per_side + 2) + 1):
            near_pairs.append((ranked[rank - 1], ranked[rank]))

st.subheader("How much more racing would settle each call")
roster = rotation_roster(squad, near_pairs, closeness) if near_pairs else None
estimates = None                                 # pieces_needed's answer, kept for the report
if not near_pairs:
    st.write("Nobody is on a cut-off: there are no more athletes than seats.")
elif roster is None:
    st.info("The squad is too small, or too lopsided between sides, for a four-boat rotation, "
            "so the amount of racing needed can't be estimated.")
else:
    estimates = needs_cached(recorded, remembered, squad, tuple(near_pairs),
                             (tuple(roster[0]), tuple(roster[1])), half_life, sure_enough, robust)

    def settled_text(a, b):
        info = estimates[(a, b)]
        return f"{show_chance(info['sure_now'])} sure: {pieces_needed_text(info)}"

    near_rows = []
    for side in ("S", "B"):
        ranked = sorted_sides[side]
        if len(ranked) <= per_side:
            continue
        for rank in range(max(1, per_side - 1), min(len(ranked), per_side + 2) + 1):
            row = {"athlete": ranked[rank - 1], "side": side,
                   "position": "In" if rank <= per_side else "Out"}
            row["against the next above"] = (settled_text(ranked[rank - 2], ranked[rank - 1])
                                             if rank > 1 else "-")
            row["against the next below"] = (settled_text(ranked[rank - 1], ranked[rank])
                                             if rank < len(ranked) else "-")
            near_rows.append(row)
    st.dataframe(pd.DataFrame(near_rows), hide_index=True)
    st.caption(f"'More pieces' means pieces of a standard session - four fours, eight pieces of "
               f"1000 m, one stroke-sider and one bow-sider swapping out of every boat - added "
               f"on top of what's already been raced, until the comparison is "
               f"{sure_enough:.0%} sure. It assumes each gap stays about where it is now; if it "
               f"shrinks, the answer grows. A typical answer of several sessions is normal: "
               f"the middle of a squad is separated by tenths of a second. 'Too close to call' "
               f"is the honest answer for two athletes who really are about as quick as each other.")
    if st.button("Favour these in the multi-boat session designer"):
        save_json("need_racing", [[a, b, w] for (a, b), w in
                                  need_priorities({pair: estimates[pair] for pair in near_pairs}).items()])
        st.success("Saved. The multi-boat session on the Plan page will lean towards pinning "
                   "these athletes down.")

# ---- Pieces still needed -------------------------------------------------------
st.subheader("Pieces still needed")
if not needed:
    st.success("Every seat on the line is decided.")
else:
    for a, b in needed:
        st.write(f"- {a} v {b}")
    st.caption("If both athletes in a pair are your strokes, the plan races them by swapping the strokes between boats.")
    if st.button("Prioritise these in the next plan", type="primary"):
        save_json("must_race", [list(pair) for pair in needed])
        st.success("Saved. The Seat Racing plan will put these pairs in opposite boats and race them first.")

# ---- The coach's printable report ----------------------------------------------
st.subheader("Selection report")
st.caption("One printable page per side: the ranking with 95% ranges, the chance each athlete is "
           "quicker than the next, the close calls at the cut-off and what to race next. Open "
           "it in a browser and print it, or choose \"Save as PDF\" in the print dialog.")
report = report_data(learned, squad, select_for, half_life, needs=estimates,
                     squad_name=current_squad() or ("Demo squad (made-up athletes)" if demo()
                                                    else "This squad"),
                     target=sure_enough, robust=robust)
st.download_button("Download the selection report", report_html(report),
                   file_name=f"selection-report-{report['date']}.html", mime="text/html",
                   type="primary")
