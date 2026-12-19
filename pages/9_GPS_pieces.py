"""
GPS pieces: find and time the pieces in a phone's GPS track, one file per boat.

Nothing on this page is saved. The files a coach uploads stay in this browser session's memory
(Streamlit keeps uploads in memory, never on disk) and vanish when the tab is closed, because a
GPS track says where people were and when. Nothing is written to the pieces table yet either:
the page shows what the tracks say, and matching them to a session is only for reading here.
"""
import math

import pandas as pd
import streamlit as st

import gps
from storage import require_password

require_password()

st.title("GPS pieces")
st.write("Upload the GPS track from a phone in each boat: GPX from Gpx2go (iPhone) or CSV from "
         "GPSLogger (Android). The app finds the pieces - stretches rowed well above paddling "
         "speed for at least a minute - and times each one from the phone's own speed readings.")
st.caption("Your files are only held in memory while this tab is open. They are never saved, "
           "and nothing here is added to your pieces yet.")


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
found = []
for number, (name, track) in enumerate(tracks.items(), start=1):
    if track.empty:
        st.warning(f"{name}: no track points with a time and a position in it.")
        continue
    cleaned, dropped = gps.clean(track, max_accuracy=max_accuracy, smooth_seconds=smooth_seconds)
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
st.caption("Say which session, piece and boat each one was. For now this only shows the result "
           "below: nothing is added to your pieces.")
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
