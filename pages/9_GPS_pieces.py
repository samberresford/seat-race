"""
GPS pieces: find and time the pieces in a phone's GPS track, one file per boat, and once every
boat of a piece is matched to a session, piece and boat, save the margins as results.

The files a coach uploads are never saved. They stay in this browser session's memory
(Streamlit keeps uploads in memory, never on disk) and vanish when the tab is closed, because a
GPS track says where people were and when. What can be saved, and only after the coach presses
the confirm button, is a row of the pieces table per piece: the crews, the margins, the length
of water they were timed over, each boat's heading and the wind the coach typed in. Nothing in
that row says where anybody was.
"""
import math

import pandas as pd
import streamlit as st

import gps
from gps_results import WIND_UNITS, gps_piece_record, headwind, shared_stretch
from model import BOATS, crew
from recency import session_date
from recording import add_piece, crew_problems, load_plan, session_label
from storage import demo, load_json, load_pieces, load_squad, require_password, save_pieces

require_password()

st.title("GPS pieces")
st.write("Upload the GPS track from a phone in each boat: GPX from Gpx2go (iPhone) or CSV from "
         "GPSLogger (Android). The app finds the pieces - stretches rowed well above paddling "
         "speed for at least a minute - and times each one from the phone's own speed readings.")
st.caption("Your files are only held in memory while this tab is open and are never saved. "
           "Margins are added to your pieces only when you press the confirm button at the end.")


def seconds_from_split(text):
    """'2:15' or '2:15.0' -> 135.0 seconds per 500 m, or None if it can't be read."""
    try:
        if ":" in text:
            minutes, seconds = text.strip().split(":")
            return int(minutes) * 60 + float(seconds)
        return float(text)
    except ValueError:
        return None


def clock(seconds):
    """217.4 -> '3:37.4' (a duration)."""
    if seconds is None or not math.isfinite(seconds):
        return "-"
    return f"{int(seconds // 60)}:{seconds - 60 * int(seconds // 60):04.1f}"


def latlon(text):
    """'52.0123, 0.1234' -> (52.0123, 0.1234), or None."""
    try:
        lat, lon = (float(part) for part in text.replace(";", ",").split(","))
    except ValueError:
        return None
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


# ---- The files --------------------------------------------------------------------------------
uploads = st.file_uploader("GPS files, one per boat", type=["gpx", "csv", "fit"],
                           accept_multiple_files=True)
made_up = st.toggle("Try it with a made-up outing (two boats)", value=not uploads,
                    help="Two pretend boats on a pretend stretch of water: a warm-up with two "
                         "short bursts, then three pieces of about 1000 m.")

tracks = {}
for upload in uploads or []:
    try:
        tracks[upload.name] = gps.read_track(upload.name, upload.getvalue())
    except Exception as problem:                     # a file we can't read shouldn't stop the rest
        st.error(f"{upload.name}: couldn't read it ({problem}).")
if made_up:
    tracks["Made-up boat 1"] = gps.example_track(seed=1, speeds=(4.60, 4.50, 4.70))
    tracks["Made-up boat 2"] = gps.example_track(seed=2, speeds=(4.52, 4.55, 4.62))
if not tracks:
    st.info("Upload a track, or try the made-up outing.")
    st.stop()

# ---- Settings ---------------------------------------------------------------------------------
with st.expander("How pieces are found", expanded=False):
    c1, c2, c3 = st.columns(3)
    threshold_text = c1.text_input("A piece is quicker than (per 500 m)", "2:15",
                                   help="Well above paddling speed. A boat split, not one rower's.")
    min_seconds = c2.number_input("For at least (s)", 10, 600, int(gps.MIN_PIECE_SECONDS), 10)
    max_dip = c3.number_input("Ignoring dips shorter than (s)", 0, 30, int(gps.MAX_DIP_SECONDS), 1,
                              help="A bad stroke or a GPS blip doesn't end a piece.")
    c4, c5 = st.columns(2)
    max_accuracy = c4.number_input("Drop points less accurate than (m)", 1.0, 100.0,
                                   gps.MAX_ACCURACY, 1.0,
                                   help="The phone says how sure it is of each position. A point "
                                        "that far out usually has a speed just as wrong.")
    smooth_seconds = c5.number_input("Smooth the speed over (s)", 1, 30, int(gps.SMOOTH_SECONDS), 1,
                                     help="A running median: one wild reading is ignored "
                                          "rather than averaged in.")
threshold_split = seconds_from_split(threshold_text)
if not threshold_split or threshold_split <= 0:
    st.warning("Type the split as minutes:seconds, e.g. 2:15.")
    st.stop()
threshold = 500 / threshold_split

with st.expander("Time between two gates (optional)", expanded=False):
    st.caption("Two fixed points on the course, as latitude, longitude. Every crew is then timed "
               "over exactly the same water, however it wound up. Whichever gate a boat reaches "
               "first is its start, so pieces can go either way.")
    g1, g2, g3 = st.columns([2, 2, 1])
    gate_a = latlon(g1.text_input("Gate A", placeholder="52.012345, 0.123456"))
    gate_b = latlon(g2.text_input("Gate B", placeholder="52.013456, 0.137890"))
    radius = g3.number_input("Within (m)", 5.0, 200.0, gps.GATE_RADIUS, 5.0,
                             help="How close the track must pass a gate to count as through it.")
    if gate_a and gate_b:
        x, y = gps.to_metres([gate_b[0]], [gate_b[1]], origin=gate_a)
        st.write(f"The gates are {math.hypot(x[0], y[0]):.0f} m apart in a straight line.")
gates = (gate_a, gate_b) if gate_a and gate_b else None

# ---- Each file --------------------------------------------------------------------------------
found, cleaned_tracks = [], {}
for number, (name, track) in enumerate(tracks.items(), start=1):
    if track.empty:
        st.warning(f"{name}: no track points with a time and a position in it.")
        continue
    cleaned, dropped = gps.clean(track, max_accuracy=max_accuracy, smooth_seconds=smooth_seconds)
    cleaned_tracks[name] = cleaned                  # in memory only, for timing the shared water
    pieces = gps.find_pieces(cleaned, threshold=threshold, min_seconds=min_seconds, max_dip=max_dip)
    with st.container(border=True):
        st.markdown(f"**{name}**: {len(track)} points over "
                    f"{clock((track['time'].iloc[-1] - track['time'].iloc[0]).total_seconds())}"
                    f" · {len(pieces)} piece(s) found")
        notes = []
        if dropped:
            notes.append(f"{dropped} point(s) dropped as less accurate than {max_accuracy:.0f} m")
        if track["accuracy"].isna().all():
            notes.append("this file has no accuracy readings, so no points could be dropped")
        if not cleaned.empty and cleaned["speed_from_positions"].iloc[0]:
            notes.append("this file has no speed readings, so speed is worked out from the "
                         "positions, which is noisier")
        if notes:
            st.caption("; ".join(notes).capitalize() + ".")
        if not cleaned.empty:
            chart = pd.DataFrame({"minutes": cleaned["seconds"] / 60,
                                  "speed (m/s)": cleaned["smooth"],
                                  "piece threshold": threshold}).set_index("minutes")
            st.line_chart(chart, height=180)
    if pieces.empty:
        continue
    if gates:
        pieces = pieces.merge(gps.time_between_gates(cleaned, pieces, gates[0], gates[1], radius),
                              on="piece")
    pieces.insert(0, "file", name)
    pieces["boat"] = min(number, 4)
    found.append(pieces)

if not found:
    st.info("No pieces found. Try a slower threshold or a shorter minimum length.")
    st.stop()
everything = pd.concat(found, ignore_index=True)

# ---- The pieces -------------------------------------------------------------------------------
st.subheader("Pieces found")
st.caption("Distance and split come from the phone's speed readings added up over time, not the "
           "straight line between start and finish. The ± is a 95% range from the scatter in "
           "those readings.")
shown = pd.DataFrame({
    "File": everything["file"],
    "#": everything["piece"],
    "Start (UTC)": everything["start_time"].dt.strftime("%H:%M:%S"),
    "Time": everything["duration"].map(clock),
    "Distance (m)": everything["distance"].round(0),
    "Speed (m/s)": everything["speed"].round(2),
    "Split /500 m": everything["split"].map(gps.split_text),
    "± s/500": everything["split_pm"].map(lambda pm: f"{pm:.1f}" if math.isfinite(pm) else "-"),
})
if gates:
    shown["Gate to gate"] = [clock(t) + (f" ± {pm:.1f}" if math.isfinite(pm) else "")
                             if math.isfinite(t) else "-"
                             for t, pm in zip(everything["gate_time"], everything["gate_time_pm"])]
    shown["Gate split"] = everything["gate_split"].map(gps.split_text)
    shown["Gate metres"] = everything["gate_distance"].round(0)
    shown["Gates"] = everything["gate_note"]
st.dataframe(shown, hide_index=True, width="stretch")

# ---- Matching pieces to a session -------------------------------------------------------------
st.subheader("Match them to a session")
st.caption("Say which session, piece and boat each one was. Use the session's name from the "
           "Plan page (e.g. Multi-boat) to fill in the crews from the saved plan. Nothing is added "
           "to your pieces until you confirm at the end.")
# the made-up outing comes already matched, so the comparison below shows straight away
matching = pd.DataFrame({"File": everything["file"], "#": everything["piece"],
                         "Session": ["Made-up outing" if f.startswith("Made-up") else ""
                                     for f in everything["file"]],
                         "Piece": everything["piece"].astype(int),
                         "Boat": everything["boat"].astype(int)})
matched = st.data_editor(
    matching, hide_index=True, width="stretch", disabled=["File", "#"],
    column_config={
        "Session": st.column_config.TextColumn("Session", help="e.g. 2026-01-10 Sat"),
        "Piece": st.column_config.NumberColumn("Piece", min_value=1, step=1),
        "Boat": st.column_config.NumberColumn("Boat", min_value=1, max_value=4, step=1),
    })

chosen = everything.assign(session=matched["Session"].fillna("").astype(str).str.strip(),
                           match_piece=matched["Piece"], match_boat=matched["Boat"])
chosen = chosen[chosen["session"] != ""]
if chosen.empty:
    st.caption("Type a session name against the pieces to see them side by side.")
    st.stop()

twice = chosen.duplicated(["session", "match_piece", "match_boat"], keep=False)
if twice.any():
    st.warning("Two pieces are matched to the same session, piece and boat. Check the table above.")

use_gates = gates is not None and chosen["gate_time"].notna().all()
if gates and not use_gates:
    st.caption("Some matched pieces missed a gate, so these are compared on their whole pieces.")
compared = gps.compare_boats(chosen, use_gates)
st.dataframe(pd.DataFrame({
    "Session": compared["session"], "Piece": compared["piece"], "Boat": compared["boat"],
    "File": compared["file"], "Time": compared["time"].map(clock),
    "Split /500 m": compared["split"].map(gps.split_text),
    "Behind first boat (s/500)": ["first boat" if not math.isfinite(gap) else f"{gap:+.1f} ± {pm:.1f}"
                                  for gap, pm in zip(compared["gap"], compared["gap_pm"])],
}), hide_index=True, width="stretch")
st.caption(("Timed between the gates. " if use_gates else
            "Each boat timed over its own detected piece, so the gaps are in seconds per 500 m: "
            "without gates the boats weren't timed over the same water. ")
           + "Positive means slower than the lowest-numbered boat. Splits are for the whole boat.")

# ---- Saving them as results ---------------------------------------------------------------------
st.subheader("Save as results")
st.caption("For each piece, every boat is timed over the same water - between the gates if you "
           "set them, otherwise the stretch all the boats' pieces cover - from its average GPS "
           "speed across it, which is steadier than timing the two ends from positions. The "
           "margins are then saved like any other piece, marked as from GPS.")

squad = load_squad()
names = set(squad["name"])
plan = load_plan(load_json("saved_plan"))
# The made-up outing may only be saved against the made-up squad: made-up margins must never mix
# with a real club's results.
made_up_squad = bool(len(squad)) and squad["name"].astype(str).str.fullmatch(r"Athlete \d+").all()

boat_classes = list(BOATS)
boat_class = st.selectbox("Boat class", boat_classes,
                          index=boat_classes.index(plan["boat_class"])
                          if plan and plan.get("boat_class") in boat_classes else 1)
seats = BOATS[boat_class]


def label_for(session, group):
    """The session as the pieces table names it: its date first. A name typed without a date
    gets the day of the outing from the GPS clock, which is what the half-life fading reads."""
    if session_date(session):
        return session
    return session_label(group["start_time"].min().date().isoformat(), session)


def planned_crew(session, piece, boat):
    """The crew the saved plan has in this boat for this piece, stroke to bow, or []."""
    if plan:
        tag = session.split(" ", 1)[1] if session_date(session) and " " in session else session
        for planned in plan["sessions"]:
            if planned["tag"] == tag and 1 <= piece <= len(planned["pieces"]):
                crews = planned["pieces"][piece - 1]["crews"]
                if boat <= len(crews):
                    return list(crews[boat - 1])
    return []


def made_up_crew(piece, boat):
    """For the made-up outing on the made-up squad: crews from the squad, half of each swapping
    boats every piece, so a demo has something to save."""
    sides = [sorted(squad[squad["side"] == side]["name"])[:seats] for side in ("S", "B")]
    if any(len(people) < seats for people in sides):
        return []
    half = seats // 2
    shift = (piece - 1) % 2
    stroke = sides[0][half * ((boat - 1 + shift) % 2):][:half]
    bow = sides[1][half * (boat - 1):][:half]
    return [name for pair in zip(stroke, bow) for name in pair]


groups = list(chosen.groupby(["session", "match_piece"], sort=True))
crew_rows = []
for (session, piece), group in groups:
    for boat in sorted(group["match_boat"].astype(int)):
        made_up = group[group["match_boat"] == boat]["file"].iloc[0].startswith("Made-up")
        filled = planned_crew(session, int(piece), boat) or (
            made_up_crew(int(piece), boat) if made_up and made_up_squad else [])
        crew_rows.append({"Session": session, "Piece": int(piece), "Boat": boat,
                          "Crew (stroke to bow)": "|".join(filled)})
st.caption("Check each boat's crew, stroke to bow, names separated by |. Correct anyone who sat "
           "somewhere else on the day.")
crews_typed = st.data_editor(pd.DataFrame(crew_rows), hide_index=True, width="stretch",
                             disabled=["Session", "Piece", "Boat"], key="gps_crews")

with st.expander("Wind for the session (optional, from a forecast)"):
    st.caption("Stored with each piece next to every boat's heading, so the wind can be looked at "
               "later. It doesn't change any score: boats racing side by side feel nearly the "
               "same wind, so it mostly cancels out of a margin.")
    w1, w2, w3 = st.columns(3)
    wind_typed = w1.number_input("Wind speed", 0.0, 100.0, 0.0, 0.5)
    wind_unit = w2.selectbox("Unit", list(WIND_UNITS))
    wind_from = w3.number_input("Blowing from (degrees)", 0, 359, 0, 5,
                                help="As a forecast gives it: where the wind comes FROM. "
                                     "0 = north, 90 = east, 180 = south, 270 = west.")
    wind_on = st.checkbox("Save this wind with the pieces", value=False)
wind_speed = wind_typed * WIND_UNITS[wind_unit] if wind_on else None
wind_dir = float(wind_from) if wind_on else None

rows, preview, blocked = [], [], []
for (session, piece), group in groups:
    where = f"{session}, piece {int(piece)}"
    boats = sorted(group["match_boat"].astype(int))
    if boats != list(range(1, len(boats) + 1)) or len(boats) < 2:
        blocked.append(f"{where}: needs Boat 1, Boat 2 and so on, each once")
        continue
    if group["file"].str.startswith("Made-up").any() and not made_up_squad:
        blocked.append(f"{where}: the made-up outing can only be saved against the made-up squad")
        continue
    typed = crews_typed[(crews_typed["Session"] == session) & (crews_typed["Piece"] == int(piece))]
    crews = [crew(typed[typed["Boat"] == b]["Crew (stroke to bow)"].iloc[0]) for b in boats]
    troubles = [f"Boat {b} needs {seats} names, not {len(c)}" for b, c in zip(boats, crews)
                if len(c) != seats]
    unknown = sorted({n for c in crews for n in c} - names)
    if unknown:
        troubles.append(f"not in the squad: {', '.join(unknown)}")
    troubles += crew_problems(crews)
    boat_tracks = {int(r.match_boat): (cleaned_tracks[r.file], float(r.start), float(r.end))
                   for r in group.itertuples()}
    timed = shared_stretch(boat_tracks, gates=gates, radius=radius)
    troubles += timed["problems"]
    if troubles:
        blocked.append(f"{where}: " + "; ".join(troubles))
        continue
    label = label_for(session, group)
    row = gps_piece_record(label, int(piece), boat_class, crews, timed, wind_speed, wind_dir)
    rows.append(row)
    for b in boats:
        info = timed["boats"][b]
        wind_here = headwind(wind_speed, wind_dir, info["heading"]) if wind_on else float("nan")
        preview.append({
            "Session": label, "Piece": int(piece), "Boat": b,
            "Over (m)": round(timed["distance"]),
            "By": "gates" if timed["method"] == "gates" else "shared water",
            "Time": clock(info["time"]),
            "Margin to Boat 1 (s)": "-" if b == 1 else f"{row['margin' if b == 2 else f'margin{b}']:+.1f}",
            "Heading (°)": f"{info['heading']:.0f}" if math.isfinite(info["heading"]) else "-",
            "Headwind (m/s)": f"{wind_here:+.1f}" if math.isfinite(wind_here) else "-",
        })

for reason in blocked:
    st.warning(f"Can't save {reason}.")
if preview:
    st.dataframe(pd.DataFrame(preview), hide_index=True, width="stretch")
    st.caption("A margin is positive when Boat 1 was ahead, in seconds over the length of water "
               "shown, which is the length saved with the piece. Each margin is good to about "
               "half a second from the GPS alone. A headwind is the part of the wind blowing "
               "straight into the bows; negative is a tailwind.")
    existing = load_pieces()
    already = {(str(s), int(p)) for s, p in zip(existing["session"], existing["piece"])
               if pd.notna(p)}
    replacing = [f"{r['session']} piece {r['piece']}" for r in rows
                 if (str(r["session"]), r["piece"]) in already]
    if replacing:
        st.info("Already in your pieces, and would be replaced: " + ", ".join(replacing) + ".")
    if st.button(f"Confirm and save {len(rows)} piece(s) to your results", type="primary"):
        table = existing
        for row in rows:
            table = add_piece(table, row)
        save_pieces(table)
        st.success(f"Saved {len(rows)} piece(s), marked as from GPS. They count on the Selection "
                   f"and Learning pages from now on." + (" (Demo: only in this tab.)" if demo() else ""))
