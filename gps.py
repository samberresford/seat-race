"""
Finding and timing pieces in a GPS track from a phone in the boat.

A phone in a boat logs, about once a second, where it is, how fast it is going, which way it is
pointing, and how sure it is of its position. From that track this file finds the pieces - the
stretches rowed hard - and times them, so a coach can see each crew's split without a stopwatch.

Two apps' files are read:

  * GPX from Gpx2go (iPhone): an XML file of track points with a time, a position and, inside
    each point, the speed (m/s), the course (degrees) and the horizontal accuracy (metres).
  * CSV from GPSLogger (Android): one row per point, with columns time, lat, lon, accuracy,
    bearing and speed (m/s).

Both are turned into the same table, one row per point: time (UTC), lat, lon, speed in m/s,
course in degrees and accuracy in metres. Anything an app didn't record is left blank.

UNITS. Speeds are metres per second, as the phones record them. A split is seconds per 500 m
for the BOAT (not one rower, unlike the scores elsewhere in the app): 500 / speed. Distances are
metres and times are seconds. Every uncertainty shown is a 95% range.

PRIVACY. A GPS track says where people were and when. Nothing here writes to disk: every
function takes the file's bytes, already in memory, and returns tables. The GPS page keeps it
that way (see pages/9_GPS_pieces.py), and tools/real_data_guard.py stops a track being committed.

HOW A PIECE IS FOUND
--------------------
1. Points the phone itself was unsure of (accuracy worse than 10 m by default) are dropped:
   a position that far out usually comes with a speed that is just as wrong.
2. The speed is smoothed with a running median over a few seconds, which ignores a single wild
   reading altogether, where an average would be dragged by it.
3. A piece is a stretch where the smoothed speed stays above a threshold - well above paddling
   speed - for at least about a minute. A dip below the threshold shorter than a few seconds
   (a blip, a bad stroke) doesn't end the piece.
4. The distance is the GPS speed readings added up over time (speed x time between points),
   not the straight line between where the piece started and ended. On a bending river the
   straight line is short; and the speed the phone reports comes from the Doppler shift of the
   satellite signals, which is much steadier than the difference between two noisy positions.

GATES
-----
A detected piece starts wherever the boat got above the threshold speed, which depends on how
quickly each crew wound up. To time every crew over exactly the same water, the coach can give
two fixed points on the course: the time between passing the first gate and passing the second
is then the piece, rolling start or not.
"""
import io
import math
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

TRACK_COLUMNS = ["time", "lat", "lon", "speed", "course", "accuracy"]

# Settings a coach can change on the page; these are where they start.
MAX_ACCURACY = 10.0      # metres: points less sure of themselves than this are dropped
SMOOTH_SECONDS = 5.0     # length of the running median on speed
MIN_PIECE_SECONDS = 60.0 # a piece lasts at least this long
MAX_DIP_SECONDS = 5.0    # a drop below the threshold shorter than this doesn't end a piece
DEFAULT_THRESHOLD = 500 / 135.0   # m/s: quicker than 2:15 per 500 m counts as a piece
GATE_RADIUS = 25.0       # metres: how close to a gate the track must pass to count as through it

EARTH_RADIUS = 6_371_000.0   # metres
# A 2-D error equally likely in any direction lands inside 1.515 standard deviations (of the
# error along one line) 68% of the time: the factor between a phone's "accuracy" and the error
# along the course.
RADIUS_68_IN_SD = 1.515

# The names a point's accuracy goes by in the files we have seen or expect to see (lower case).
_ACCURACY_NAMES = {"accuracy", "hacc", "horizontalaccuracy", "horizontal_accuracy", "horacc"}
_SPEED_NAMES = {"speed"}
_COURSE_NAMES = {"course", "bearing", "heading"}


# ---- Reading files ---------------------------------------------------------------------------
def _local(tag):
    """An XML tag without its namespace: '{http://www.topografix.com/GPX/1/1}trkpt' -> 'trkpt'."""
    return tag.rsplit("}", 1)[-1].lower()


def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return np.nan
    return value if math.isfinite(value) else np.nan


def _tidy(table):
    """Put a freshly read track in the shared shape: the columns in order, numbers as numbers,
    times in UTC, sorted, one point per time.

    iPhones report a speed or course of -1 when they don't know it; that becomes blank, as does
    a negative accuracy."""
    for column in TRACK_COLUMNS:
        if column not in table:
            table[column] = np.nan
    table = table[TRACK_COLUMNS].copy()
    table["time"] = pd.to_datetime(table["time"], utc=True, errors="coerce", format="ISO8601")
    for column in ["lat", "lon", "speed", "course", "accuracy"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
        if column in ("speed", "course", "accuracy"):
            table.loc[table[column] < 0, column] = np.nan
    table = table.dropna(subset=["time", "lat", "lon"])
    table = table.sort_values("time").drop_duplicates("time", keep="first")
    return table.reset_index(drop=True)


def read_gpx(data):
    """A GPX file's track points as a track table. `data` is the file's bytes (or text).

    Every track point is read, whatever namespace its file uses. The speed, course and accuracy
    can sit directly in the point or inside its <extensions>; both are found."""
    if isinstance(data, str):
        data = data.encode()
    root = ET.parse(io.BytesIO(data)).getroot()
    rows = []
    for point in root.iter():
        if _local(point.tag) != "trkpt":
            continue
        row = {"lat": _number(point.get("lat")), "lon": _number(point.get("lon"))}
        for part in point.iter():
            name = _local(part.tag)
            if name == "time":
                row["time"] = (part.text or "").strip()
            elif name in _SPEED_NAMES:
                row["speed"] = _number(part.text)
            elif name in _COURSE_NAMES:
                row["course"] = _number(part.text)
            elif name in _ACCURACY_NAMES:
                row["accuracy"] = _number(part.text)
        rows.append(row)
    return _tidy(pd.DataFrame(rows, columns=None if rows else TRACK_COLUMNS))


# GPSLogger's own column names, and the other names the same thing goes by in other loggers.
_CSV_NAMES = {
    "time": "time", "date time": "time", "datetime": "time", "timestamp": "time",
    "lat": "lat", "latitude": "lat",
    "lon": "lon", "lng": "lon", "longitude": "lon",
    "speed": "speed", "speed(m/s)": "speed",
    "bearing": "course", "course": "course",
    "accuracy": "accuracy", "accuracy(m)": "accuracy", "hacc": "accuracy",
}


def read_gps_csv(data):
    """A GPSLogger CSV file as a track table. `data` is the file's bytes (or text).

    Speeds are taken as metres per second, which is what GPSLogger writes."""
    if isinstance(data, str):
        data = data.encode()
    raw = pd.read_csv(io.BytesIO(data))
    renamed = {}
    for column in raw.columns:
        name = _CSV_NAMES.get(str(column).strip().lower())
        if name and name not in renamed.values():
            renamed[column] = name
    if not {"time", "lat", "lon"} <= set(renamed.values()):
        raise ValueError("this CSV has no time, lat and lon columns, so it isn't a GPS track")
    return _tidy(raw.rename(columns=renamed))


def read_track(name, data):
    """Read a GPS file by its name: .gpx or .csv. A .fit file is recognised but can't be read
    yet - reading one needs a library the app doesn't have - so it raises a clear error."""
    lowered = name.lower()
    if lowered.endswith(".gpx"):
        return read_gpx(data)
    if lowered.endswith(".csv"):
        return read_gps_csv(data)
    if lowered.endswith(".fit"):
        raise ValueError(".fit files can't be read yet: export the track as GPX or CSV instead")
    raise ValueError(f"{name} isn't a GPX or CSV file")


# ---- Cleaning ----------------------------------------------------------------------------------
def clean(track, max_accuracy=MAX_ACCURACY, smooth_seconds=SMOOTH_SECONDS):
    """Drop points the phone wasn't sure of, and add a smoothed speed.

    Returns (cleaned track, how many points were dropped). A point with no accuracy reading at
    all is kept: there's nothing to judge it by, and dropping every point of a file that never
    records accuracy would leave nothing.

    The cleaned track gains three columns:
      * `seconds` - time since the first point, in seconds;
      * `speed` - filled in from the positions where the phone gave no speed (see below);
      * `smooth` - the running median of speed over `smooth_seconds`, used to find pieces.

    A file with no speed readings at all gets one from consecutive positions (distance between
    neighbouring points / time between them). That is noisier than a phone's own speed, which
    is why it is only a fallback; `speed_from_positions` in the result says it happened."""
    track = track.copy()
    unsure = track["accuracy"].notna() & (track["accuracy"] > max_accuracy)
    dropped = int(unsure.sum())
    track = track[~unsure].reset_index(drop=True)
    if track.empty:
        return track.assign(seconds=[], smooth=[], speed_from_positions=[]), dropped

    track["seconds"] = (track["time"] - track["time"].iloc[0]).dt.total_seconds()
    from_positions = track["speed"].isna().all()
    if from_positions:
        x, y = to_metres(track["lat"].to_numpy(), track["lon"].to_numpy())
        step = np.hypot(np.diff(x), np.diff(y))
        dt = np.diff(track["seconds"].to_numpy())
        speed = np.divide(step, dt, out=np.full_like(step, np.nan), where=dt > 0)
        track["speed"] = np.concatenate([[speed[0] if len(speed) else np.nan], speed])
    track["speed"] = track["speed"].interpolate(limit_direction="both")
    track["speed_from_positions"] = from_positions

    # running median over a time window, centred, so a piece's start isn't shifted later
    timed = track.set_index("time")["speed"]
    track["smooth"] = timed.rolling(pd.Timedelta(seconds=smooth_seconds), center=True,
                                    min_periods=1).median().to_numpy()
    return track, dropped


# ---- Finding pieces ----------------------------------------------------------------------------
def _runs(flags):
    """(first, last) index of each unbroken run of True."""
    runs, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))
    return runs


def distance_between(track, start, end):
    """Metres covered between two times (seconds since the track began), from the speed
    readings: the area under the speed-time curve, worked out with the trapezium rule and with
    the speed at each end interpolated, so a piece can start and finish between two points."""
    t = track["seconds"].to_numpy()
    v = track["speed"].to_numpy()
    inside = (t > start) & (t < end)
    times = np.concatenate([[start], t[inside], [end]])
    speeds = np.concatenate([[np.interp(start, t, v)], v[inside], [np.interp(end, t, v)]])
    return float(np.sum((speeds[1:] + speeds[:-1]) / 2 * np.diff(times)))


def split_text(seconds_per_500):
    """96.3 -> '1:36.3' (a split per 500 m)."""
    if seconds_per_500 is None or not math.isfinite(seconds_per_500):
        return "-"
    minutes = int(seconds_per_500 // 60)
    return f"{minutes}:{seconds_per_500 - 60 * minutes:04.1f}"


def _summary(track, start, end):
    """Duration, distance, average speed and split for the stretch from `start` to `end`.

    The ± on the split is how far it could be out from wobble in the speed readings alone: the
    readings' scatter about the smoothed speed, divided by the square root of how many
    independent readings the stretch holds. Readings closer together than the smoothing window
    are counted as one, because neighbouring GPS readings tend to be wrong in the same direction.
    It is a 95% range and leaves out anything the whole phone gets wrong together."""
    duration = end - start
    distance = distance_between(track, start, end)
    speed = distance / duration if duration > 0 else np.nan
    split = 500 / speed if speed and speed > 0 else np.nan
    inside = track[(track["seconds"] >= start) & (track["seconds"] <= end)]
    scatter = float((inside["speed"] - inside["smooth"]).std()) if len(inside) > 2 else np.nan
    independent = max(1.0, duration / max(SMOOTH_SECONDS, 1.0))
    speed_pm = 1.96 * scatter / math.sqrt(independent) if math.isfinite(scatter) else np.nan
    split_pm = 500 / speed ** 2 * speed_pm if speed and math.isfinite(speed_pm) else np.nan
    return {"duration": duration, "distance": distance, "speed": speed,
            "split": split, "split_pm": split_pm}


def find_pieces(track, threshold=DEFAULT_THRESHOLD, min_seconds=MIN_PIECE_SECONDS,
                max_dip=MAX_DIP_SECONDS):
    """The pieces in a cleaned track, as a table, one row per piece, in time order.

    `threshold` is a speed in m/s: a piece is a stretch where the smoothed speed is at or above
    it for at least `min_seconds`. A dip below it lasting less than `max_dip` seconds is bridged
    over. Each row has the piece's number, start (clock time and seconds into the track), end,
    duration (s), distance (m, from the speed readings), average speed (m/s), split (s/500 m)
    and the ± on that split."""
    columns = ["piece", "start_time", "start", "end", "duration", "distance", "speed", "split",
               "split_pm"]
    if track.empty:
        return pd.DataFrame(columns=columns)
    t = track["seconds"].to_numpy()
    fast = (track["smooth"].to_numpy() >= threshold)

    # Bridge short dips: a slow stretch with fast on both sides, where the last fast point
    # before it and the first fast point after it are no more than max_dip seconds apart.
    for first, last in _runs(~fast):
        if first > 0 and last < len(fast) - 1 and t[last + 1] - t[first - 1] <= max_dip:
            fast[first:last + 1] = True

    rows = []
    for first, last in _runs(fast):
        start, end = float(t[first]), float(t[last])
        if end - start < min_seconds:
            continue
        rows.append({"piece": len(rows) + 1, "start_time": track["time"].iloc[first],
                     "start": start, "end": end, **_summary(track, start, end)})
    return pd.DataFrame(rows, columns=columns)


# ---- Gates -------------------------------------------------------------------------------------
def to_metres(lat, lon, origin=None):
    """Positions as metres east (x) and north (y) of `origin` (lat, lon), by default the first
    point. Over the few kilometres of a rowing course the earth is flat to well under a metre,
    so this simple stretch of the grid is all that's needed."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0, lon0 = origin if origin is not None else (float(lat.flat[0]), float(lon.flat[0]))
    x = np.radians(lon - lon0) * EARTH_RADIUS * math.cos(math.radians(lat0))
    y = np.radians(lat - lat0) * EARTH_RADIUS
    return x, y


def gate_crossing(track, gate, start, end, radius=GATE_RADIUS):
    """When the track passes closest to `gate` (lat, lon) between `start` and `end` (seconds),
    or None if it never comes within `radius` metres.

    The closest approach is found on the straight line between neighbouring points, not just at
    the points themselves, so at 5 m/s and one point a second the time is good to much better
    than a second. Returns (seconds, how close it came in metres)."""
    window = track[(track["seconds"] >= start) & (track["seconds"] <= end)]
    if len(window) < 2:
        return None
    x, y = to_metres(window["lat"], window["lon"], origin=gate)
    t = window["seconds"].to_numpy()
    best = None
    for i in range(len(t) - 1):
        dx, dy = x[i + 1] - x[i], y[i + 1] - y[i]
        length2 = dx * dx + dy * dy
        along = 0.0 if length2 == 0 else min(1.0, max(0.0, -(x[i] * dx + y[i] * dy) / length2))
        miss = math.hypot(x[i] + along * dx, y[i] + along * dy)
        if best is None or miss < best[1]:
            best = (t[i] + along * (t[i + 1] - t[i]), miss)
    if best is None or best[1] > radius:
        return None
    return best


def time_between_gates(track, pieces, gate_a, gate_b, radius=GATE_RADIUS, margin=60.0):
    """Each piece re-timed between two fixed points on the course.

    The gates are looked for from `margin` seconds before the piece was detected to `margin`
    seconds after, because a gate can sit a little outside the stretch the speed threshold
    found. Whichever gate the boat reaches first is the start, so a piece can be rowed in either
    direction. A piece that misses a gate gets blanks and a note saying which.

    The ± on the time comes from the phone's own accuracy at the two gates. A phone's accuracy
    is the radius it is 68% sure the boat is inside; for an error that is equally likely in any
    direction that radius is about 1.5 standard deviations of the error along any one line, such
    as the course. So one gate's timing is out by about (accuracy / 1.5) / speed seconds (one
    standard deviation); the two gates are added in quadrature and the result shown as a 95%
    range. It only counts what the phone knows it got wrong."""
    rows = []
    for piece in pieces.itertuples():
        start, end = piece.start - margin, piece.end + margin
        a = gate_crossing(track, gate_a, start, end, radius)
        b = gate_crossing(track, gate_b, start, end, radius)
        row = {"piece": piece.piece, "gate_start": np.nan, "gate_time": np.nan,
               "gate_time_pm": np.nan, "gate_distance": np.nan, "gate_speed": np.nan,
               "gate_split": np.nan, "gate_split_pm": np.nan, "gate_note": ""}
        if a is None or b is None:
            missed = [name for name, found in (("A", a), ("B", b)) if found is None]
            row["gate_note"] = f"didn't pass within {radius:.0f} m of gate {' or '.join(missed)}"
            rows.append(row)
            continue
        (first, _), (second, _) = sorted([a, b])
        summary = _summary(track, first, second)
        near = track[(track["seconds"] - first).abs().le(2) | (track["seconds"] - second).abs().le(2)]
        accuracy = float(near["accuracy"].median()) if near["accuracy"].notna().any() else np.nan
        time_pm = (1.96 * math.sqrt(2) * (accuracy / RADIUS_68_IN_SD) / summary["speed"]
                   if math.isfinite(accuracy) and summary["speed"] else np.nan)
        split_pm = time_pm * 500 / summary["distance"] if summary["distance"] else np.nan
        row.update({"gate_start": first, "gate_time": summary["duration"], "gate_time_pm": time_pm,
                    "gate_distance": summary["distance"], "gate_speed": summary["speed"],
                    "gate_split": summary["split"],
                    "gate_split_pm": float(np.hypot(split_pm, summary["split_pm"]))
                    if math.isfinite(split_pm) else summary["split_pm"],
                    "gate_note": "A to B" if a[0] < b[0] else "B to A"})
        rows.append(row)
    return pd.DataFrame(rows)


# ---- Boats side by side ----------------------------------------------------------------------
def compare_boats(matched, use_gates=False):
    """Pieces the coach has matched to a session, piece and boat, set side by side.

    `matched` has one row per detected piece with the coach's `session`, `match_piece` and
    `match_boat` filled in, plus what find_pieces (and time_between_gates, with gates) measured.
    For each session and piece, every boat is compared with the lowest-numbered boat in it:
    `gap` is how many seconds per 500 m slower it went (negative = quicker), and `gap_pm` the
    95% range on that, the two boats' ranges added in quadrature.

    Without gates each boat was timed over its own detected stretch, not the same water, so the
    gap is given per 500 m rather than as seconds over the piece."""
    time_column, split_column, pm_column = (("gate_time", "gate_split", "gate_split_pm") if use_gates
                                            else ("duration", "split", "split_pm"))
    rows = []
    for (session, piece), group in matched.groupby(["session", "match_piece"], sort=True):
        group = group.sort_values("match_boat")
        first = group.iloc[0]
        for row in group.itertuples():
            split, pm = getattr(row, split_column), getattr(row, pm_column)
            leader = row.Index == first.name
            rows.append({
                "session": session, "piece": int(piece), "boat": int(row.match_boat),
                "file": getattr(row, "file", ""), "time": getattr(row, time_column),
                "split": split, "split_pm": pm,
                "gap": np.nan if leader else split - first[split_column],
                "gap_pm": np.nan if leader else float(np.hypot(pm, first[pm_column])),
            })
    return pd.DataFrame(rows, columns=["session", "piece", "boat", "file", "time", "split",
                                       "split_pm", "gap", "gap_pm"])


# ---- A made-up outing, for trying the page without a real file ----------------------------------
def example_track(seed=1, lat0=52.0, lon0=0.0, speeds=(4.6, 4.5, 4.7)):
    """A made-up outing on a straight stretch of water: a ten-minute warm-up with two short
    bursts, then three pieces of about 1000 m with easy paddling between, logged once a second
    with a little noise and a few bad points. Nothing about it is real, so the GPS page can show
    what it does without anybody's whereabouts in it. Returns a track table."""
    rng = np.random.default_rng(seed)
    # (seconds, m/s): warm-up paddling with two 20-second bursts, then each piece and its rest
    plan = [(200, 3.0), (20, 4.4), (180, 3.0), (20, 4.4), (180, 3.0)]
    for speed in speeds:
        plan += [(round(1000 / speed), speed), (240, 2.6)]
    rows, x = [], 0.0
    clock = pd.Timestamp("2026-01-10 08:00:00", tz="UTC")
    second = 0
    for duration, speed in plan:
        for _ in range(int(duration)):
            true = speed + rng.normal(0, 0.08)
            x += true
            reading = true + rng.normal(0, 0.12)
            accuracy = abs(rng.normal(4, 1)) + 1
            bad = rng.random() < 0.01
            if bad:                                        # the odd point the phone is unsure of
                reading, accuracy = reading + rng.normal(0, 4), 20 + 20 * rng.random()
            lat = lat0 + rng.normal(0, 2 if not bad else 20) / EARTH_RADIUS * 180 / math.pi
            lon = lon0 + (x + rng.normal(0, 2 if not bad else 20)) / (
                EARTH_RADIUS * math.cos(math.radians(lat0))) * 180 / math.pi
            rows.append({"time": clock + pd.Timedelta(seconds=second), "lat": lat, "lon": lon,
                         "speed": max(0.0, reading), "course": 90.0, "accuracy": accuracy})
            second += 1
    return _tidy(pd.DataFrame(rows))
