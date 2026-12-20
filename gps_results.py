"""
Turning GPS pieces into results the model can use: every boat timed over the same water, the
times turned into margins, and the margins written as rows of the pieces table.

gps.py finds and times pieces in one boat's track. This file takes the boats of one piece
together - the coach has said which detected piece in which file was which boat - and asks the
question seat racing needs: over the SAME stretch of water, how much longer did each boat take
than Boat 1?

THE SAME WATER
--------------
Each boat's detected piece starts wherever that crew got up to speed, so two boats' detected
pieces cover different water. Two ways to pick a stretch every boat rowed:

  * Gates. If the coach has given two fixed points, the stretch is the water between them.
  * The shared overlap. Otherwise, every boat's track is laid along Boat 1's: each point gets a
    "chainage", how far along Boat 1's piece it sits (the distance from the start of Boat 1's
    piece to the point of Boat 1's track nearest to it). The shared stretch runs from the
    furthest-on start to the earliest finish, so every boat rowed all of it.

THE TIME OVER IT
----------------
Each boat's time over the shared stretch comes from its AVERAGE GPS SPEED across it, not from the
two moments it passed the ends:

    time = shared distance / average speed over the stretch

The speed a phone reports comes from the Doppler shift of the satellite signals and is steady to
a few centimetres per second; a position is only good to a few metres, which at 4.5 m/s is about a
second at each end. Locating the ends a few metres out barely changes the average speed, so the
time is good to a few tenths of a second where timing the ends from positions would not be.
The shared distance is measured once (from Boat 1's speed readings, or for gates the median of
every boat's), so every boat is timed over exactly the same number of metres.

UNITS. Speeds in m/s, distances in metres, times and margins in seconds over the stretch, a
margin positive when Boat 1 was ahead (as everywhere in the pieces table). Headings and wind
directions are compass degrees: 0 north, 90 east. A wind direction is where it blows FROM, as
forecasts give it; a heading is where the boat is going.

PRIVACY. Nothing here writes anything. A track goes in as a table already in memory and only
the margins, headings and the stretch's length come out - nothing that says where anyone was.
"""
import math

import numpy as np

from gps import distance_between, gate_crossing, to_metres
from recording import margins_from_times, piece_record

# The shared stretch has to be long enough to be a seat race, not a sprint between two buoys.
MIN_SHARED_METRES = 250.0

# Wind as forecasts give it, in any of these units, turned into m/s.
WIND_UNITS = {"m/s": 1.0, "km/h": 1 / 3.6, "mph": 0.44704, "knots": 0.514444}


# ---- Headings ----------------------------------------------------------------------------------
def heading(track, start, end):
    """Which way the boat was going between `start` and `end` (seconds into its track), in compass
    degrees.

    The average of the phone's own course readings, averaged as directions (as arrows, so 350 and
    10 average to 0, not 180). A track with no course readings gets the direction from where the
    stretch started to where it ended instead."""
    inside = track[(track["seconds"] >= start) & (track["seconds"] <= end)]
    course = inside["course"].dropna().to_numpy(dtype=float)
    if len(course):
        east, north = np.sin(np.radians(course)).mean(), np.cos(np.radians(course)).mean()
    else:
        if len(inside) < 2:
            return float("nan")
        x, y = to_metres(inside["lat"].to_numpy(), inside["lon"].to_numpy())
        east, north = x[-1] - x[0], y[-1] - y[0]
    return float(math.degrees(math.atan2(east, north)) % 360)


def headwind(wind_speed, wind_from, boat_heading):
    """How much of the wind blows straight into the boat's bows, in m/s (negative = tailwind).

    A wind from the direction the boat is heading is all headwind; from behind, all tailwind; from
    the side, none: speed x cos(angle between where it comes from and where the boat is going)."""
    if any(v is None or not math.isfinite(v) for v in (wind_speed, wind_from, boat_heading)):
        return float("nan")
    return float(wind_speed * math.cos(math.radians(wind_from - boat_heading)))


# ---- Laying one track along another ------------------------------------------------------------
def _along(track, start, end, origin):
    """The points of `track` between `start` and `end` seconds: their times, positions in metres
    from `origin`, and the distance covered from `start` up to each one (from the speed readings,
    the steady measure of distance)."""
    inside = track[(track["seconds"] >= start) & (track["seconds"] <= end)]
    t = inside["seconds"].to_numpy(dtype=float)
    x, y = to_metres(inside["lat"].to_numpy(), inside["lon"].to_numpy(), origin=origin)
    v = inside["speed"].to_numpy(dtype=float)
    covered = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]) if len(t) else t
    return t, x, y, covered


def chainage(ref_x, ref_y, ref_covered, x, y):
    """How far along the reference path each point (x, y) sits, in metres: the distance covered
    along the reference up to its point nearest (x, y). A boat in the next lane is a few metres to
    the side of the reference but at the same chainage, which is what "the same water" means
    here. Points beyond either end of the reference get the end's chainage."""
    gaps = (np.asarray(x)[:, None] - ref_x[None, :]) ** 2 + (np.asarray(y)[:, None] - ref_y[None, :]) ** 2
    return ref_covered[np.argmin(gaps, axis=1)]


def _first_reach(t, c, level):
    """The first time the chainage `c` reaches `level`, interpolating between points, or None."""
    above = np.nonzero(c >= level)[0]
    if not len(above):
        return None
    i = above[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - c[i - 1]) / (c[i] - c[i - 1]) * (t[i] - t[i - 1]))


# ---- Timing every boat over the same water -----------------------------------------------------
def shared_stretch(boats, gates=None, radius=25.0, margin=60.0):
    """Every boat of one piece timed over the same water.

    `boats` is {boat number: (cleaned track, start, end)}, the start and end of that boat's
    detected piece in seconds into its own track. `gates` is (gate A, gate B) as (lat, lon), or
    None to use the shared overlap of the tracks.

    Returns {"distance": shared metres, "method": "gates" or "overlap", "boats": {number:
    {"start", "end", "speed", "time", "heading"}}, "problems": [sentences]}. With any problem the
    times can't be trusted, and the page doesn't offer to save them."""
    numbers = sorted(boats)
    out = {"distance": float("nan"), "method": "gates" if gates else "overlap", "boats": {},
           "problems": []}
    if len(numbers) < 2:
        out["problems"].append("a piece needs at least two boats")
        return out
    windows = {}
    if gates:
        lengths, directions = [], {}
        for n in numbers:
            track, start, end = boats[n]
            a = gate_crossing(track, gates[0], start - margin, end + margin, radius)
            b = gate_crossing(track, gates[1], start - margin, end + margin, radius)
            if a is None or b is None:
                out["problems"].append(f"Boat {n} didn't pass within {radius:.0f} m of both gates")
                continue
            windows[n] = (min(a[0], b[0]), max(a[0], b[0]))
            directions[n] = a[0] < b[0]
            lengths.append(distance_between(track, *windows[n]))
        if len(set(directions.values())) > 1:
            out["problems"].append("the boats went through the gates in different directions")
        distance = float(np.median(lengths)) if lengths else float("nan")
    else:
        track1, start1, end1 = boats[numbers[0]]
        first = track1[track1["seconds"] >= start1].iloc[0]
        origin = (float(first["lat"]), float(first["lon"]))
        # Boat 1's path, from a minute before its piece to a minute after, so a boat that got up
        # to speed further back (or finished further on) still lands on it rather than off an
        # end. Chainage is counted from where Boat 1's piece started: negative before it.
        rt, rx, ry, rc = _along(track1, start1 - margin, end1 + margin, origin)
        rc = rc - np.interp(start1, rt, rc)
        reach = {}
        for n in numbers:
            track, start, end = boats[n]
            t, x, y, _ = _along(track, start, end, origin)
            if len(t) < 2:
                out["problems"].append(f"Boat {n}'s piece has too few points")
                continue
            c = chainage(rx, ry, rc, x, y)
            if c[-1] <= c[0]:
                out["problems"].append(f"Boat {n} went the other way along the course from Boat 1")
                continue
            reach[n] = (t, c)
        if out["problems"]:
            return out
        # From the furthest-on start to the earliest finish: water every boat rowed at speed.
        # (Each end is read from the first or last quarter of the piece, so one stray position
        # in the middle can't set it.)
        low = max(float(np.min(c[: max(1, len(c) // 4)])) for t, c in reach.values())
        high = min(float(np.max(c[-max(1, len(c) // 4):])) for t, c in reach.values())
        distance = high - low
        if not distance >= MIN_SHARED_METRES:
            out["problems"].append(f"the boats' pieces share only {max(distance, 0):.0f} m of water "
                                   f"(at least {MIN_SHARED_METRES:.0f} m is needed)")
            return out
        for n, (t, c) in reach.items():
            begin, finish = _first_reach(t, c, low), _first_reach(t, c, high)
            if begin is None or finish is None or finish <= begin:
                out["problems"].append(f"Boat {n} couldn't be placed on the shared water")
                continue
            windows[n] = (begin, finish)
    out["distance"] = distance
    for n, (begin, finish) in windows.items():
        track = boats[n][0]
        speed = distance_between(track, begin, finish) / (finish - begin)
        out["boats"][n] = {"start": begin, "end": finish, "speed": speed,
                           "time": distance / speed if speed > 0 else float("nan"),
                           "heading": heading(track, begin, finish)}
    if len(out["boats"]) < len(numbers) and not out["problems"]:
        out["problems"].append("not every boat could be timed")
    return out


# ---- Into the pieces table ---------------------------------------------------------------------
GPS_COLUMNS = ["source", "wind_speed", "wind_from", "heading1", "heading2", "heading3", "heading4"]


def gps_piece_record(label, number, boat_class, crews, timed, wind_speed=None, wind_from=None,
                     conditions=""):
    """One row of the pieces table from a piece timed by shared_stretch.

    The piece length is the shared stretch, to the metre, because that is the water the margins
    were timed over: the model reads a margin as seconds over that length (see model.piece_rows).
    The row is marked source = "gps", carries the wind the coach entered (m/s, and the compass
    direction it blows from) and each boat's heading, so a later look at wind has what it needs.
    The wind is stored only; the model doesn't use it (see scripts/wind_study.py for why not)."""
    numbers = sorted(timed["boats"])
    if numbers != list(range(1, len(crews) + 1)):
        raise ValueError("every boat from 1 up needs a time and a crew")
    times = [timed["boats"][n]["time"] for n in numbers]
    row = piece_record(label, number, boat_class, int(round(timed["distance"])), crews,
                       margins_from_times(times), conditions=conditions)
    row["source"] = "gps"
    row["wind_speed"] = None if wind_speed is None else round(float(wind_speed), 1)
    row["wind_from"] = None if wind_from is None else round(float(wind_from)) % 360
    for n in (1, 2, 3, 4):
        h = timed["boats"].get(n, {}).get("heading")
        row[f"heading{n}"] = round(h) % 360 if h is not None and math.isfinite(h) else None
    return row
