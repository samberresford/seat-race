from datetime import date

import pandas as pd
import streamlit as st
from model import head_to_heads
from recording import (add_piece, crew_problems, default_rowed, load_plan, mark_void,
                       margins_from_times, next_run, piece_record, relabel, run_progress,
                       session_label, unmark_void)
from storage import load_json, load_pieces, load_squad, require_password, save_json, save_pieces

require_password()

st.title("Enter a piece")

squad = load_squad()
if squad.empty:
    st.info("No athletes yet. Add your squad on the Squad page first.")
    st.stop()
SEATS = {"8+": 8, "4- / 4+": 4, "2-": 2}
pieces_so_far = load_pieces()

def recorded(session):
    """Piece numbers already saved for a session."""
    return set(pieces_so_far.loc[pieces_so_far["session"] == session, "piece"].dropna().astype(int))

def save_piece(session, boat_class, piece_length, crews, margins, lane1, conditions, piece_no=None):
    """crews is a list of 2 to 4 crews; margins maps a boat number (2, 3, 4) to its gap to Boat 1."""
    if piece_no is None:                                   # by hand: the next number after the last one
        piece_no = max(recorded(session), default=0) + 1
    row = piece_record(session, piece_no, boat_class, piece_length, crews, margins, lane1, conditions)
    save_pieces(add_piece(pieces_so_far, row))
    return piece_no

def lane_and_conditions(session, key):
    """Boats keep their lanes all session; a change means those two pieces aren't compared."""
    earlier = pieces_so_far[pieces_so_far["session"] == session]
    last_lane = earlier["lane1"].dropna().iloc[-1] if "lane1" in earlier and earlier["lane1"].notna().any() else "Lane A"
    c1, c2 = st.columns(2)
    lane1 = c1.radio("Boat 1 is in", ["Lane A", "Lane B"], index=["Lane A", "Lane B"].index(last_lane),
                     horizontal=True, key=f"lane{key}")
    conditions = c2.text_input("Conditions (optional)", placeholder="e.g. headwind, choppy", key=f"cond{key}")
    if not earlier.empty and lane1 != last_lane:
        st.warning("Boats have changed lanes, so this piece won't be compared with the one before.")
    return lane1, conditions

def to_seconds(text):
    """'3:21.4' or '201.4' -> 201.4 seconds"""
    text = text.strip().replace(",", ".")
    if ":" in text:
        mins, secs = text.split(":")
        return int(mins) * 60 + float(secs)
    return float(text)

def margin_input(key, boats=2):
    """Every boat's gap to Boat 1, as {2: margin} (and 3, 4 when there are more boats).
    Returns None if the coach hasn't finished typing.

    With two boats the margin can be typed straight in. With three or four, times are the only
    input: margins worked out from one set of times can't contradict each other, whereas three
    margins typed by hand easily can."""
    if boats == 2:
        how = st.radio("Enter the result as", ["Margin", "Each boat's time"], horizontal=True, key=f"how{key}")
        if how == "Margin":
            return {2: st.number_input("Margin (s): positive = Boat 1 ahead, negative = Boat 2 ahead",
                                       value=0.0, step=0.1, format="%.1f", key=f"m{key}")}
    else:
        st.write("Each boat's time over the piece. Margins are worked out from them.")
    columns = st.columns(boats)
    times = []
    for boat in range(1, boats + 1):
        times.append(columns[boat - 1].text_input(f"Boat {boat} time", placeholder="3:21.4",
                                                 key=f"t{boat}{key}"))
    try:
        seconds = [to_seconds(t) for t in times]
    except ValueError:
        st.write("Type every boat's time, e.g. 3:21.4")
        return None
    margins = margins_from_times(seconds)
    st.write("  \n".join(f"Boat {boat}: {'behind' if m >= 0 else 'ahead of'} Boat 1 by {abs(m):.1f} s"
                         for boat, m in margins.items()))
    return margins

# ---- From the saved plan ------------------------------------------------------
# A plan from either planner on the Plan page: two boats swapping one athlete at a time, or the
# multi-boat designer's 2-4 boats rotating. Old two-boat plans load too (recording.load_plan).
plan = load_plan(load_json("saved_plan"))

mode = st.radio("How are you entering this?", ["From the saved plan", "Crews by hand"],
                horizontal=True, index=0 if plan else 1, disabled=plan is None)

def seat_names(size):
    """Seat names from stroke to bow, the order crews are stored in."""
    return ["Stroke"] + [str(k) for k in range(size - 1, 1, -1)] + ["Bow"] if size > 1 else ["Seat"]

def crew_editor(crews, key):
    """The planned crews as pickers, for when somebody got into the wrong boat on the water.

    Every seat starts on the planned athlete, so only the seats that went wrong need touching.
    A seat offers everyone on that side of the squad, plus whoever was planned there (in case
    they have since left the squad list)."""
    size = len(crews[0])
    names = seat_names(size)
    fixed = []
    for boat, (crew, column) in enumerate(zip(crews, st.columns(len(crews))), start=1):
        with column:
            st.markdown(f"**Boat {boat}**")
            picked = []
            for i, planned_name in enumerate(crew):
                side = "S" if i % 2 == 0 else "B"            # stroke is stroke side; sides alternate
                options = squad[squad["side"] == side]["name"].tolist()
                if planned_name not in options:
                    options = [planned_name] + options
                picked.append(st.selectbox(f"{names[i]} ({side})", options,
                                           index=options.index(planned_name),
                                           key=f"fix-{key}-b{boat}s{i}"))
            fixed.append(picked)
    return fixed

if mode == "From the saved plan" and plan:
    tags = [f"{s['tag']} ({s['boats']} boats, {len(s['pieces'])} runs)" for s in plan["sessions"]]
    which = st.selectbox("Planned session", range(len(tags)), format_func=lambda i: tags[i])
    planned = plan["sessions"][which]
    boat_class = planned.get("boat_class", plan["boat_class"])
    piece_length = planned.get("piece_length", plan["piece_length"])

    # The session is named with the day it is rowed, not the day it was planned: recency.py reads
    # that date to decide how much the results count.
    sessions_seen = set(pieces_so_far["session"].astype(str))
    rowed_before = default_rowed(planned, sessions_seen)
    rowed = st.date_input("Date rowed", rowed_before, key=f"rowed{which}",
                          help="Saved in the session's name. The Selection page fades older racing "
                               "by this date.")
    session = session_label(rowed, planned["tag"])
    old_session = planned.get("legacy_name") if planned.get("legacy_name") in sessions_seen \
        else session_label(rowed_before, planned["tag"])
    already = recorded(old_session) if old_session != session else set()
    if already:
        # one session's runs under two names would be read as two sessions: offer to move them
        st.warning(f"{len(already)} run(s) of this session are saved as **{old_session}**. "
                   f"Move them to {rowed} so the session stays in one piece?")
        if st.button(f"Move them to {rowed}"):
            save_pieces(relabel(pieces_so_far, old_session, session))
            planned["rowed"] = str(rowed)
            save_json("saved_plan", plan)
            st.rerun()
        st.stop()
    st.caption(f"Recording as **{session}** · {boat_class}, {piece_length} m")

    states = run_progress(planned, recorded(session))
    upcoming = next_run(planned, recorded(session))
    marks = {"recorded": "✓", "void": "void", "to do": ""}
    st.dataframe(pd.DataFrame([{"Run": k, "Status": "next" if k == upcoming else marks[state],
                                "Before it": planned["pieces"][k - 1]["swap"]}
                               for k, state in enumerate(states, start=1)]),
                 hide_index=True, width="stretch", height=min(38 + 35 * len(states), 330))

    open_runs = [k for k, state in enumerate(states, start=1) if state != "recorded"]
    if not open_runs:
        voided = states.count("void")
        st.success(f"All {len(states)} runs of {session} are done"
                   + (f" ({voided} void)." if voided else "."))
    else:
        number = st.selectbox("Run to record", open_runs,
                              index=open_runs.index(upcoming) if upcoming in open_runs else 0,
                              format_func=lambda k: f"Run {k}" + (" (void)" if states[k - 1] == "void"
                                                                  else " (next)" if k == upcoming else ""),
                              key=f"run{which}")
        p = planned["pieces"][number - 1]
        st.subheader(f"Run {number} of {len(states)}")
        if states[number - 1] == "void":
            reason = planned["void"].get(str(number)) or "no reason given"
            st.info(f"Run {number} was marked void ({reason}). Recording it now un-voids it.")

        key = f"{which}-{number}"
        correcting = st.toggle("Someone sat in the wrong seat: correct the crews", key=f"fixing{key}")
        if correcting:
            crews = crew_editor(p["crews"], key)
            st.caption("The run is saved with the crews as they actually rowed, not as planned.")
        else:
            crews = p["crews"]
            size = len(crews[0])
            st.table(pd.DataFrame({"Seat": seat_names(size),
                                   **{f"Boat {j}": crew for j, crew in enumerate(crews, start=1)}}))
        problems = crew_problems(crews)
        for problem in problems:
            st.warning(problem.capitalize() + ". Each athlete can only row once per run.")

        margins = margin_input(f"plan{key}", len(crews))
        lane1, conditions = lane_and_conditions(session, f"plan{key}")
        c1, c2 = st.columns([1, 2])
        if c1.button(f"Save run {number}", type="primary", disabled=margins is None or bool(problems)):
            save_piece(session, boat_class, piece_length, crews, margins, lane1, conditions,
                       piece_no=number)
            saved_plan = unmark_void(plan, which, number)
            saved_plan["sessions"][which]["rowed"] = str(rowed)
            save_json("saved_plan", saved_plan)
            st.session_state.pop(f"run{which}", None)          # so the next run comes up
            st.toast(f"Saved run {number} of {session}")
            st.rerun()
        with c2.popover(f"Mark run {number} void"):
            st.write("For a run that can't be used: a crashed start, a crab, a failed timer. "
                     "Nothing is saved for it and the next run comes up.")
            why = st.text_input("Why (optional)", key=f"why{key}")
            if st.button(f"Run {number} is void", key=f"void{key}"):
                saved_plan = mark_void(plan, which, number, why)
                saved_plan["sessions"][which]["rowed"] = str(rowed)
                save_json("saved_plan", saved_plan)
                st.session_state.pop(f"run{which}", None)      # a void run stays pickable: move on
                st.rerun()

# ---- By hand ------------------------------------------------------------------
else:
    c1, c2, c3, c4 = st.columns(4)
    session = c1.text_input("Session", str(date.today()))
    boat_class = c2.selectbox("Boat", list(SEATS.keys()), index=1)
    piece_length = c3.number_input("Piece (m)", 250, 2000, 1000, 250)
    how_many = c4.selectbox("Boats racing", [2, 3, 4], index=0,
                            help="Three or four boats are recorded as each boat's gap to Boat 1.")
    n = SEATS[boat_class]

    def crew_picker(boat, start):
        st.subheader(f"Boat {boat}")
        crew = []
        for seat in range(n, 0, -1):
            side = "S" if seat % 2 == 0 else "B"
            label = "Stroke" if seat == n else ("Bow" if seat == 1 else f"Seat {seat}")
            options = squad[squad["side"] == side]["name"].tolist()
            crew.append(st.selectbox(f"{label} ({side})", options,
                                     index=(start + (seat - 1) // 2) % len(options),
                                     key=f"{boat_class}-b{boat}s{seat}"))
        return crew

    crews = []
    for boat, column in zip(range(1, how_many + 1), st.columns(how_many)):
        with column:
            crews.append(crew_picker(boat, (boat - 1) * (n // 2)))

    margins = margin_input("hand", how_many)
    lane1, conditions = lane_and_conditions(session, "hand")
    everyone = [name for crew in crews for name in crew]
    if len(set(everyone)) < len(everyone):
        st.warning("Someone is in more than one seat. Each athlete can only row once per piece.")
    elif st.button("Save piece", type="primary", disabled=margins is None):
        k = save_piece(session, boat_class, piece_length, crews, margins, lane1, conditions)
        st.toast(f"Saved piece {k} of {session}")
        st.rerun()

# ---- This session so far --------------------------------------------------
this_session = pieces_so_far[pieces_so_far["session"] == session]
if not this_session.empty:
    st.subheader(f"{session} so far")
    st.dataframe(this_session, hide_index=True)

    swaps = head_to_heads(this_session)
    st.subheader("Swaps found")
    if swaps.empty:
        st.write("None yet. A head-to-head needs two consecutive two-boat pieces with exactly one "
                 "athlete swapped. The learning model uses every piece either way.")
    else:
        for r in swaps.itertuples():
            winner, loser = (r.athlete_a, r.athlete_b) if r.difference > 0 else (r.athlete_b, r.athlete_a)
            note = (" (boats changed lanes, not used)" if r.lanes_changed else
                    " (strokes swapped boats)" if r.strokes_swapped else
                    " (stroke change, not used)" if r.stroke_swap else "")
            st.write(f"Pieces {r.pieces}: {winner} beat {loser} by {abs(r.difference):.1f} s{note}")

# ---- Delete one piece (only one at a time, and only after you've checked it) ------------
if not pieces_so_far.empty:
    with st.expander("Delete a piece entered by mistake"):
        sessions = list(pieces_so_far["session"].unique())
        which_session = st.selectbox("Session", sessions, key="del_session")
        options = pieces_so_far[pieces_so_far["session"] == which_session]
        which = st.selectbox("Piece", options.index, key="del_piece",
                             format_func=lambda i: f"Piece {int(options.loc[i, 'piece'])}: margin "
                                                   f"{options.loc[i, 'margin']:+.1f} s")
        chosen = options.loc[which]
        for boat in ["boat1", "boat2", "boat3", "boat4"]:
            crew = chosen.get(boat)
            if isinstance(crew, str) and crew:
                st.write(f"Boat {boat[-1]}: {crew.replace('|', ', ')}")
        sure = st.checkbox(f"Yes, delete piece {int(chosen['piece'])} of {which_session}. This can't be undone.",
                           key="del_sure")
        if st.button("Delete this piece", disabled=not sure):
            save_pieces(pieces_so_far.drop(index=which))
            st.session_state.pop("del_sure", None)
            st.toast("Piece deleted")
            st.rerun()
