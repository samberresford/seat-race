"""
Tests for finding and timing pieces in a GPS track (gps.py), and for keeping tracks off GitHub.

Run them either way:
    python tests/test_gps.py
    pytest tests

Every track here is made up in code: a straight stretch of water, a boat logged once a second,
a warm-up with two short bursts, three pieces and easy paddling between them. No real GPS file
is ever read - a real track says where real people were. The made-up tracks are written out as
GPX and CSV text in memory, in the shape the two phone apps write, so the readers are tested too.

What is checked: both file types read the same; the three pieces are found and the bursts are
not; durations, distances and splits come out right; points the phone was unsure of are dropped
(and leaving them in would have found a piece that never happened); gates time the same stretch
of water whatever the rolling start, in either direction; and the commit guard refuses tracks.
"""
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.chdir(ROOT)

import gps                                                                 # noqa: E402
from real_data_guard import is_protected                                   # noqa: E402

SAID = []
LAT0, LON0 = 52.0, 0.0          # a made-up spot; nothing here is anybody's real water


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


# ---- A made-up outing --------------------------------------------------------------------------
def position(x):
    """(lat, lon) of a point x metres east of the start, on a straight east-west course."""
    lat = LAT0
    lon = LON0 + math.degrees(x / (gps.EARTH_RADIUS * math.cos(math.radians(LAT0))))
    return lat, lon


def outing(segments, seed=0, speed_noise=0.1, position_noise=2.0, bad=()):
    """A track logged once a second, plus the truth about it.

    `segments` is a list of (seconds, speed at the start, speed at the end, direction), with
    speeds in m/s and direction +1 (east) or -1 (west); the speed changes steadily from the first
    to the second, which is how a rolling start is made. `bad` is a list of (second, speed,
    accuracy) points to overwrite with readings the phone wasn't sure of.

    Returns (track table, list of (start second, end second, metres travelled) per segment, and
    a function giving the true x position at any second)."""
    rng = np.random.default_rng(seed)
    rows, truth, xs = [], [], [0.0]
    clock = pd.Timestamp("2026-01-10 08:00:00", tz="UTC")
    second, x = 0, 0.0
    for duration, v0, v1, direction in segments:
        begun, x_begun = second, x
        for k in range(duration):
            speed = v0 + (v1 - v0) * (k + 0.5) / duration
            x += direction * speed
            xs.append(x)
            second += 1
            lat, lon = position(x + rng.normal(0, position_noise))
            lat += math.degrees(rng.normal(0, position_noise) / gps.EARTH_RADIUS)
            rows.append({"time": clock + pd.Timedelta(seconds=second), "lat": lat, "lon": lon,
                         "speed": speed + rng.normal(0, speed_noise),
                         "course": 90.0 if direction > 0 else 270.0,
                         "accuracy": 3.0 + abs(rng.normal(0, 1.0))})
        truth.append((begun, second, abs(x - x_begun)))
    track = pd.DataFrame(rows)
    for at, speed, accuracy in bad:
        track.loc[at, ["speed", "accuracy"]] = [speed, accuracy]
        lat, lon = position(xs[at + 1] + rng.normal(0, 25))
        track.loc[at, ["lat", "lon"]] = [lat, lon]
    return track, truth, (lambda s: np.interp(s, np.arange(len(xs)), xs))


PIECES = [(220, 4.55), (200, 4.80), (240, 4.20)]   # (seconds, m/s) for the three pieces


def standard_segments():
    """Warm-up paddling with two 20-second bursts, then three pieces with easy paddling after
    each. The bursts are quick but short: they must not count as pieces."""
    segments = [(240, 3.0, 3.0, 1), (20, 4.5, 4.5, 1), (200, 3.0, 3.0, 1), (20, 4.5, 4.5, 1),
                (200, 3.0, 3.0, 1)]
    for seconds, speed in PIECES:
        segments += [(seconds, speed, speed, 1), (240, 2.5, 2.5, 1)]
    return segments


def as_gpx(track):
    """The track written the way Gpx2go writes one: GPX 1.1, with speed, course and accuracy
    inside each point's <extensions>."""
    points = []
    for row in track.itertuples():
        points.append(
            f'<trkpt lat="{row.lat:.7f}" lon="{row.lon:.7f}"><ele>5.0</ele>'
            f'<time>{row.time.strftime("%Y-%m-%dT%H:%M:%SZ")}</time>'
            f'<extensions><gpx2go:speed>{row.speed:.2f}</gpx2go:speed>'
            f'<gpx2go:course>{row.course:.1f}</gpx2go:course>'
            f'<gpx2go:hacc>{row.accuracy:.1f}</gpx2go:hacc></extensions></trkpt>')
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<gpx version="1.1" creator="Gpx2go" xmlns="http://www.topografix.com/GPX/1/1" '
            'xmlns:gpx2go="http://example.invalid/gpx2go">'
            '<trk><name>Made up</name><trkseg>' + "".join(points) + '</trkseg></trk></gpx>')


def as_gpslogger_csv(track):
    """The track written the way GPSLogger for Android writes its CSV."""
    lines = ["time,lat,lon,elevation,accuracy,bearing,speed,satellites,provider,hdop,vdop,pdop,"
             "geoidheight,ageofdgpsdata,dgpsid,activity,battery,annotation"]
    for row in track.itertuples():
        lines.append(f'{row.time.strftime("%Y-%m-%dT%H:%M:%S.000Z")},{row.lat:.7f},{row.lon:.7f},'
                     f'5.0,{row.accuracy:.1f},{row.course:.1f},{row.speed:.2f},9,gps,,,,,,,,80,')
    return "\n".join(lines) + "\n"


def found_pieces(track, **settings):
    cleaned, dropped = gps.clean(track)
    return cleaned, dropped, gps.find_pieces(cleaned, **settings)


# ---- 1. Reading the two apps' files --------------------------------------------------------------
def test_gpx_and_csv_read_the_same():
    """The same outing written as a Gpx2go GPX and a GPSLogger CSV reads back as the same
    track: same number of points, same times, same speeds, positions and accuracies."""
    track, _, _ = outing(standard_segments())
    from_gpx = gps.read_track("outing.gpx", as_gpx(track).encode())
    from_csv = gps.read_track("outing.csv", as_gpslogger_csv(track).encode())
    assert len(from_gpx) == len(from_csv) == len(track)
    assert list(from_gpx.columns) == gps.TRACK_COLUMNS
    assert (from_gpx["time"] == from_csv["time"]).all()
    assert str(from_gpx["time"].dt.tz) == "UTC"
    for column in ["lat", "lon", "speed", "course", "accuracy"]:
        assert np.allclose(from_gpx[column], from_csv[column], atol=1e-6), column
    assert np.allclose(from_gpx["speed"], track["speed"], atol=0.006)
    say(f"{len(from_gpx)} points read alike from GPX and CSV")


def test_unknown_readings_and_fit_files():
    """An iPhone writes -1 for a speed it doesn't know: that must read as blank, not as a boat
    going backwards. A .fit file is recognised and refused with a sentence saying what to do."""
    gpx = ('<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
           '<trkpt lat="52.0" lon="0.0"><time>2026-01-10T08:00:00Z</time>'
           '<extensions><speed>-1</speed><course>-1</course></extensions></trkpt>'
           '<trkpt lat="52.0" lon="0.0001"><time>2026-01-10T08:00:01Z</time>'
           '<extensions><speed>3.1</speed></extensions></trkpt></trkseg></trk></gpx>')
    track = gps.read_gpx(gpx)
    assert np.isnan(track["speed"].iloc[0]) and track["speed"].iloc[1] == 3.1
    assert track["accuracy"].isna().all()
    try:
        gps.read_track("watch.fit", b"")
    except ValueError as problem:
        assert "GPX or CSV" in str(problem)
    else:
        raise AssertionError("a .fit file should be refused with a reason")
    say("-1 read as unknown; .fit refused with a reason")


# ---- 2. Finding the pieces -----------------------------------------------------------------------
def test_three_pieces_found_with_the_right_durations_and_splits():
    """Three pieces, and only three: the two 20-second bursts in the warm-up are quick enough
    but far too short. Each piece's duration must be within 3 s of the truth, its distance
    within 1.5%, and its split within 0.5 s per 500 m."""
    track, truth, _ = outing(standard_segments(), seed=1)
    _, dropped, pieces = found_pieces(gps.read_gpx(as_gpx(track)))
    assert dropped == 0
    assert len(pieces) == 3, f"found {len(pieces)} pieces:\n{pieces}"
    real = [truth[5], truth[7], truth[9]]                        # segments 5, 7, 9 are the pieces
    for piece, (start, end, metres), (seconds, speed) in zip(pieces.itertuples(), real, PIECES):
        assert abs(piece.duration - seconds) <= 3, f"piece {piece.piece}: {piece.duration:.0f} s"
        assert abs(piece.start - start) <= 3, f"piece {piece.piece} started at {piece.start:.0f}"
        expected = metres * piece.duration / seconds              # what it covered while detected
        assert abs(piece.distance - expected) / expected < 0.015, \
            f"piece {piece.piece}: {piece.distance:.0f} m against {expected:.0f} m"
        assert abs(piece.split - 500 / speed) <= 0.5, \
            f"piece {piece.piece}: split {piece.split:.1f} against {500 / speed:.1f}"
        assert 0 < piece.split_pm < 2.0
    say("found " + ", ".join(f"{p.duration:.0f} s at {gps.split_text(p.split)}"
                             for p in pieces.itertuples())
        + " (truth " + ", ".join(f"{s} s at {gps.split_text(500 / v)}" for s, v in PIECES) + ")")


def test_the_thresholds_can_be_changed():
    """A threshold above every piece's speed finds nothing; a minimum length shorter than the
    warm-up bursts finds them too. Both are settings on the page."""
    track, _, _ = outing(standard_segments(), seed=2)
    cleaned, _ = gps.clean(track)
    assert len(gps.find_pieces(cleaned, threshold=5.5)) == 0
    assert len(gps.find_pieces(cleaned, min_seconds=10)) == 5
    say("too high a threshold found none; a 10 s minimum also found the two bursts")


def test_a_brief_dip_does_not_split_a_piece():
    """Three seconds of a bad stroke in the middle of a piece is still one piece."""
    segments = [(200, 3.0, 3.0, 1), (100, 4.6, 4.6, 1), (3, 3.2, 3.2, 1), (100, 4.6, 4.6, 1),
                (200, 3.0, 3.0, 1)]
    track, _, _ = outing(segments, seed=3, speed_noise=0.05)
    _, _, pieces = found_pieces(track)
    assert len(pieces) == 1 and abs(pieces["duration"].iloc[0] - 203) <= 3, pieces
    say(f"one piece of {pieces['duration'].iloc[0]:.0f} s across the dip")


# ---- 3. Points the phone wasn't sure of ----------------------------------------------------------
def test_noisy_points_are_dropped():
    """Points with an accuracy worse than 10 m are dropped. Here the phone loses its fix for
    80 seconds during the rest after piece 1 and reports a wild 6 m/s throughout; a few more bad
    points land inside piece 2 with impossible speeds. Dropped, they change nothing. Kept, they
    invent a fourth piece and stretch piece 2."""
    track, truth, _ = outing(standard_segments(), seed=4)
    rest = truth[6][0]
    piece_two = truth[7][0]
    bad = [(rest + 40 + k, 6.0, 35.0) for k in range(80)]
    bad += [(piece_two + 50 + 13 * k, 11.0, 28.0) for k in range(5)]
    track, _, _ = outing(standard_segments(), seed=4, bad=bad)

    cleaned, dropped, pieces = found_pieces(track)
    assert dropped == len(bad), f"dropped {dropped} of {len(bad)}"
    assert (cleaned["accuracy"] <= gps.MAX_ACCURACY).all()
    assert len(pieces) == 3
    assert abs(pieces["split"].iloc[1] - 500 / PIECES[1][1]) <= 0.5

    kept, _ = gps.clean(track, max_accuracy=float("inf"))
    careless = gps.find_pieces(kept)
    assert len(careless) == 4, "the bad points should have invented a piece had they been kept"
    say(f"{dropped} unsure points dropped; kept, they made {len(careless)} pieces instead of 3")


# ---- 4. Gates ------------------------------------------------------------------------------------
def test_gates_time_the_same_water_whatever_the_start():
    """Two crews row the same 1000 m between two fixed gates at the same 4.6 m/s, but one winds
    up over 30 seconds and the other over 5. Detected by speed alone, their pieces start at
    different places; between the gates both take 1000 / 4.6 = 217.4 s, give or take."""
    gate_a, gate_b = position(1500.0), position(2500.0)
    times = []
    for wind_up in (30, 5):
        # paddle at 3.0 m/s, wind up to 4.6 m/s so that the ramp ends 1000 m from the start,
        # 500 m before gate A, then hold 4.6 m/s to 200 m past gate B
        ramp_metres = wind_up * (3.0 + 4.6) / 2
        segments = [(int(round((1000 - ramp_metres) / 3.0)), 3.0, 3.0, 1), (wind_up, 3.0, 4.6, 1),
                    (int(round(1700 / 4.6)), 4.6, 4.6, 1), (200, 2.5, 2.5, 1)]
        track, _, _ = outing(segments, seed=10 + wind_up)
        cleaned, _, pieces = found_pieces(track)
        assert len(pieces) == 1, pieces
        gated = gps.time_between_gates(cleaned, pieces, gate_a, gate_b)
        row = gated.iloc[0]
        assert row["gate_note"] == "A to B", row["gate_note"]
        assert abs(row["gate_time"] - 1000 / 4.6) <= 1.0, f"{row['gate_time']:.1f} s"
        assert abs(row["gate_distance"] - 1000) <= 15
        assert 0 < row["gate_time_pm"] < 3
        times.append((pieces["duration"].iloc[0], row["gate_time"]))
    (detected_slow, gated_slow), (detected_quick, gated_quick) = times
    assert abs(gated_slow - gated_quick) <= 1.0
    say(f"by speed alone {detected_slow:.0f} s and {detected_quick:.0f} s; between the gates "
        f"{gated_slow:.1f} s and {gated_quick:.1f} s (truth {1000 / 4.6:.1f})")


def test_gates_work_rowed_the_other_way_and_say_when_missed():
    """A piece rowed west passes gate B first: it is timed B to A over the same water. A gate
    nowhere near the course is reported as missed, not timed."""
    segments = [(300, 3.0, 3.0, -1), (300, 4.5, 4.5, -1), (200, 2.5, 2.5, -1)]
    track, _, _ = outing(segments, seed=20)
    cleaned, _, pieces = found_pieces(track)
    assert len(pieces) == 1
    # the piece runs from 900 m to 2250 m west of the start; B is passed first, A 800 m later
    gate_a, gate_b = position(-2100.0), position(-1300.0)
    row = gps.time_between_gates(cleaned, pieces, gate_a, gate_b).iloc[0]
    assert row["gate_note"] == "B to A" and abs(row["gate_time"] - 800 / 4.5) <= 1.0, row
    west = f"rowed west, timed {row['gate_note']}: {row['gate_time']:.1f} s (truth {800 / 4.5:.1f})"

    far = (LAT0 + math.degrees(300 / gps.EARTH_RADIUS), position(-2100.0)[1])   # 300 m north
    row = gps.time_between_gates(cleaned, pieces, far, gate_b).iloc[0]
    assert np.isnan(row["gate_time"]) and "gate A" in row["gate_note"], row["gate_note"]
    say(f"{west}; a gate 300 m off the course: {row['gate_note']}")


# ---- 5. Boats side by side -----------------------------------------------------------------------
def test_two_boats_matched_to_one_piece_are_compared():
    """Two boats' phones, one piece each: Boat 1 at 4.6 m/s, Boat 2 at 4.5 m/s. Matched to the
    same session and piece, Boat 2 should come out about 500/4.5 - 500/4.6 = 2.4 s per 500 m
    behind, with a range that contains that, whether timed over the whole piece or the gates."""
    found = []
    for boat, speed in ((1, 4.6), (2, 4.5)):
        segments = [(300, 3.0, 3.0, 1), (260, speed, speed, 1), (200, 2.5, 2.5, 1)]
        track, _, _ = outing(segments, seed=30 + boat)
        cleaned, _, pieces = found_pieces(track)
        pieces = pieces.merge(gps.time_between_gates(cleaned, pieces, position(1200.0),
                                                     position(1900.0)), on="piece")
        found.append(pieces.assign(file=f"boat {boat}", session="Made up", match_piece=1,
                                   match_boat=boat))
    matched = pd.concat(found, ignore_index=True)
    truth = 500 / 4.5 - 500 / 4.6
    for use_gates in (False, True):
        compared = gps.compare_boats(matched, use_gates)
        assert list(compared["boat"]) == [1, 2] and np.isnan(compared["gap"].iloc[0])
        gap, pm = compared["gap"].iloc[1], compared["gap_pm"].iloc[1]
        assert abs(gap - truth) <= 0.5, f"gap {gap:.2f} against {truth:.2f}"
        assert abs(gap - truth) <= pm, f"the range ±{pm:.2f} should contain the truth"
        say(f"{'gates' if use_gates else 'whole piece'}: Boat 2 behind by {gap:+.2f} ± {pm:.2f} "
            f"s/500 (truth {truth:+.2f})")


# ---- 6. Keeping tracks private -------------------------------------------------------------------
def test_tracks_never_touch_the_disk():
    """Reading, cleaning, finding pieces and gating a track writes no file anywhere near it."""
    track, _, _ = outing(standard_segments(), seed=5)
    data = as_gpx(track).encode()
    with tempfile.TemporaryDirectory() as folder:
        here = os.getcwd()
        os.chdir(folder)
        try:
            cleaned, _ = gps.clean(gps.read_track("outing.gpx", data))
            pieces = gps.find_pieces(cleaned)
            gps.time_between_gates(cleaned, pieces, position(1500.0), position(2500.0))
            assert os.listdir(folder) == []
        finally:
            os.chdir(here)
    say("no files written")


def test_the_commit_guard_refuses_gps_tracks():
    """A GPS track says where people were, so the guard treats one like the squad file: .gpx and
    .fit files anywhere, and CSVs named the way GPSLogger names them (by date) or with "gps" in
    the name. The repo's own made-up files and code must still be allowed through."""
    for path in ["outing.gpx", "tracks/Morning Row.GPX", "watch/2026-01-10.fit",
                 "20260110.csv", "logs/20260110083000.csv", "gps_export.csv", "my-GPS-log.csv",
                 "margins.csv"]:
        assert is_protected(path), f"{path} should be refused"
    for path in ["gps.py", "pages/9_GPS_pieces.py", "tests/test_gps.py", "sim_pieces.csv",
                 "sample_squad.csv", "sim_truth.csv", "tests/fixtures/single_swap_pieces.csv"]:
        assert not is_protected(path), f"{path} should be allowed"
    say("tracks refused; the repo's own files allowed")


# ---- Running them --------------------------------------------------------------------------
def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        SAID.clear()
        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as problem:
            failures += 1
            print(f"FAIL  {test.__name__}\n      {problem}")
        for line in SAID:
            print(f"      {line}")
    print(f"\n{len(tests) - failures} of {len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
