"""
Tests for turning GPS pieces into results (gps_results.py): every boat timed over the same water,
the times turned into margins, and the margins written as rows of the pieces table.

Run them either way:
    python tests/test_gps_results.py
    pytest tests

Every track is made up in code: boats on a straight made-up stretch of water, logged once a
second with GPS-sized noise. No real GPS file is read, and nothing is written to disk.

What is checked: two boats that start at different times and places (a staggered start, different
wind-ups) get the margin their true speeds give over the shared water, with gates and without;
a boat going the other way, or tracks that barely overlap, are refused rather than timed; each
boat's heading comes out right; the headwind sum is right; a timed piece becomes a pieces-table
row marked as from GPS with the wind and headings, that the model reads; and neither this file
nor the GPS page writes a file.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import gps                                                                 # noqa: E402
from gps_results import (gps_piece_record, heading, headwind, shared_stretch,  # noqa: E402
                         WIND_UNITS)
from model import fit_learning, piece_rows                                # noqa: E402
from storage import PIECE_COLUMNS                                         # noqa: E402

SAID = []
LAT0, LON0 = 52.0, 0.0          # a made-up spot; nothing here is anybody's real water
CLOCK = pd.Timestamp("2026-01-10 08:00:00", tz="UTC")
# How close a GPS margin must come to the truth, in seconds over about a kilometre. Each speed
# reading here wobbles by 0.1 m/s, which over ~250 readings leaves the average speed out by about
# 0.006 m/s, or ~0.3 s per boat: about half a second on a margin between two boats. Timing the
# ends from positions instead is out by about two seconds (see the test below).
TOLERANCE = 1.0


def say(text):
    SAID.append(text)


def position(x, side=0.0):
    """(lat, lon) of a point x metres east of the made-up start and `side` metres north of it."""
    lat = LAT0 + math.degrees(side / gps.EARTH_RADIUS)
    lon = LON0 + math.degrees(x / (gps.EARTH_RADIUS * math.cos(math.radians(LAT0))))
    return lat, lon


def boat(start_second, start_x, piece_speed, piece_seconds, lane=0.0, direction=1, seed=0,
         wind_up=20, position_noise=3.0, speed_noise=0.1):
    """One boat's track: paddling at 2.5 m/s, a wind-up over `wind_up` seconds to
    `piece_speed`, the piece, then paddling again. It starts `start_second` seconds after CLOCK
    at `start_x` metres along the course, in a lane `lane` metres to the side.

    Returns (track, true x at each logged second)."""
    rng = np.random.default_rng(seed)
    plan = [(60, 2.5, 2.5), (wind_up, 2.5, piece_speed), (piece_seconds, piece_speed, piece_speed),
            (90, piece_speed, 2.5)]
    rows, xs, x, second = [], [], start_x, 0
    for duration, v0, v1 in plan:
        for k in range(duration):
            speed = v0 + (v1 - v0) * (k + 0.5) / duration
            x += direction * speed
            second += 1
            lat, lon = position(x + rng.normal(0, position_noise), lane + rng.normal(0, position_noise))
            rows.append({"time": CLOCK + pd.Timedelta(seconds=start_second + second),
                         "lat": lat, "lon": lon, "speed": speed + rng.normal(0, speed_noise),
                         "course": (90.0 if direction > 0 else 270.0) + rng.normal(0, 3),
                         "accuracy": 3.0 + abs(rng.normal(0, 1.0))})
            xs.append(x)
    return pd.DataFrame(rows), np.array(xs)


def detected(track):
    """The one piece gps.py finds in a made-up boat track: (cleaned track, start, end)."""
    cleaned, _ = gps.clean(track)
    pieces = gps.find_pieces(cleaned, threshold=4.0)
    assert len(pieces) == 1, f"expected one piece, found {len(pieces)}"
    return cleaned, float(pieces["start"].iloc[0]), float(pieces["end"].iloc[0])


def staggered_pair(seed=0):
    """Boat 1 at 4.60 m/s; Boat 2 at 4.45 m/s, starting 25 s later and 40 m further back in the
    next lane, winding up more slowly. Returns the two detected pieces and each boat's true
    position (metres along the course) at every second of its track."""
    b1, x1 = boat(0, 0.0, 4.60, 230, seed=seed)
    b2, x2 = boat(25, -40.0, 4.45, 240, lane=12.0, seed=seed + 1, wind_up=30)
    return {1: detected(b1), 2: detected(b2)}, {1: x1, 2: x2}


def true_time(xs, low, high):
    """How long a boat really took from `low` to `high` metres along the course."""
    seconds = np.arange(len(xs))
    return float(np.interp(high, xs, seconds) - np.interp(low, xs, seconds))


def true_margin(timed, truth):
    """The real margin over the water the timing chose, which starts where Boat 1 truly was at
    the start of its window and runs for the shared distance. The boats speed up and slow down
    at either end, so this is worked out from where they really were, second by second."""
    low = float(np.interp(timed["boats"][1]["start"], np.arange(len(truth[1])), truth[1]))
    high = low + timed["distance"]
    return true_time(truth[2], low, high) - true_time(truth[1], low, high)


def test_overlap_times_staggered_boats_over_the_same_water():
    boats, truth = staggered_pair()
    timed = shared_stretch(boats)
    assert not timed["problems"], timed["problems"]
    margin = timed["boats"][2]["time"] - timed["boats"][1]["time"]
    expected = true_margin(timed, truth)
    assert 900 < timed["distance"] < 1300, timed["distance"]
    assert abs(margin - expected) < TOLERANCE, (margin, expected)
    say(f"shared water {timed['distance']:.0f} m: Boat 2 behind by {margin:.2f} s, "
        f"truth {expected:.2f} s")


def test_gates_time_the_water_between_them():
    boats, truth = staggered_pair(seed=4)
    gates = (position(300.0), position(1100.0))
    timed = shared_stretch(boats, gates=gates)
    assert not timed["problems"], timed["problems"]
    assert abs(timed["distance"] - 800) < 15, timed["distance"]
    margin = timed["boats"][2]["time"] - timed["boats"][1]["time"]
    expected = true_time(truth[2], 300, 1100) - true_time(truth[1], 300, 1100)
    assert abs(margin - expected) < TOLERANCE, (margin, expected)
    say(f"gates {timed['distance']:.0f} m apart: {margin:.2f} s, truth {expected:.2f} s")


def test_average_speed_beats_timing_the_ends_from_positions():
    """Over many made-up pairs, the margin from average GPS speed is closer to the truth than the
    margin from the moments each boat passed the ends, which carry a few metres of position error."""
    by_speed, by_ends = [], []
    for seed in range(8):
        boats, truth = staggered_pair(seed=10 * seed)
        timed = shared_stretch(boats)
        expected = true_margin(timed, truth)
        b1, b2 = timed["boats"][1], timed["boats"][2]
        by_speed.append(b2["time"] - b1["time"] - expected)
        by_ends.append((b2["end"] - b2["start"]) - (b1["end"] - b1["start"]) - expected)
    rms = lambda errors: float(np.sqrt(np.mean(np.square(errors))))
    assert rms(by_speed) < rms(by_ends), (rms(by_speed), rms(by_ends))
    say(f"typical error: {rms(by_speed):.2f} s from average speed, {rms(by_ends):.2f} s from the ends")


def test_wrong_way_and_too_little_shared_water_are_refused():
    b1, _ = boat(0, 0.0, 4.6, 230)
    b2, _ = boat(0, 1200.0, 4.6, 230, direction=-1, seed=3)
    timed = shared_stretch({1: detected(b1), 2: detected(b2)})
    assert any("other way" in p for p in timed["problems"]), timed["problems"]
    far, _ = boat(0, 1100.0, 4.6, 230, seed=5)               # its piece starts where Boat 1's ends
    timed = shared_stretch({1: detected(b1), 2: detected(far)})
    assert any("share only" in p for p in timed["problems"]), timed["problems"]


def test_heading_and_headwind():
    boats, _ = staggered_pair()
    track, start, end = boats[1]
    assert abs(heading(track, start, end) - 90) < 2
    no_course = track.assign(course=np.nan)
    assert abs(heading(no_course, start, end) - 90) < 2, "from positions when there is no course"
    assert abs(headwind(5.0, 90, 90) - 5.0) < 1e-9          # wind from dead ahead
    assert abs(headwind(5.0, 270, 90) + 5.0) < 1e-9         # from behind: a tailwind
    assert abs(headwind(5.0, 0, 90)) < 1e-9                 # straight across
    assert abs(heading(pd.DataFrame({"seconds": [0, 1], "course": [350.0, 10.0],
                                     "lat": [0, 0], "lon": [0, 0]}), 0, 1)) % 360 < 1e-6
    assert abs(WIND_UNITS["knots"] * 10 - 5.14) < 0.01


def test_a_timed_piece_becomes_a_row_the_model_reads():
    boats, truth = staggered_pair()
    timed = shared_stretch(boats)
    crews = [["Athlete 01", "Athlete 02", "Athlete 03", "Athlete 04"],
             ["Athlete 05", "Athlete 06", "Athlete 07", "Athlete 08"]]
    row = gps_piece_record("2026-01-10 GPS", 1, "4- / 4+", crews, timed, wind_speed=4.0,
                           wind_from=250)
    assert set(row) <= set(PIECE_COLUMNS), set(row) - set(PIECE_COLUMNS)
    assert row["source"] == "gps" and row["wind_speed"] == 4.0 and row["wind_from"] == 250
    assert row["heading1"] in (89, 90, 91) and row["heading2"] in (89, 90, 91)
    assert row["heading3"] is None and row["boat3"] is None
    assert row["piece_length"] == round(timed["distance"])
    assert abs(row["margin"] - true_margin(timed, truth)) < TOLERANCE
    blocks = piece_rows(pd.DataFrame([row]), {n for c in crews for n in c})
    assert len(blocks) == 1 and blocks[0][0]["margin"] == row["margin"]
    # and the model fits a table holding it
    squad = pd.read_csv("sample_squad.csv")
    fit_learning(pd.DataFrame([row], columns=PIECE_COLUMNS), squad)
    say(f"saved margin {row['margin']} s over {row['piece_length']} m, headings "
        f"{row['heading1']} and {row['heading2']}")


def test_a_row_needs_every_boat():
    boats, _ = staggered_pair()
    timed = shared_stretch(boats)
    timed["boats"].pop(1)
    try:
        gps_piece_record("2026-01-10 GPS", 1, "4- / 4+", [["A"], ["B"]], timed)
    except ValueError:
        return
    raise AssertionError("a piece missing Boat 1 was turned into a row")


def test_nothing_here_writes_a_file():
    """A track says where people were: uploads stay in memory. Neither the timing code nor the
    GPS page may open a file for writing or save a table to disk. (The page saves margins only
    through storage.save_pieces, which never sees a track.)"""
    for path in ("gps.py", "gps_results.py", "pages/9_GPS_pieces.py"):
        with open(path, encoding="utf-8") as f:
            source = f.read()
        source = source.replace("st.write(", "")            # writing to the page, not a file
        for call in ("open(", ".to_csv(", ".write(", "to_parquet", "to_excel", "tofile", "savetxt"):
            assert call not in source, f"{path} contains {call}"


def test_wind_study_runs_and_a_shared_headwind_only_stretches_a_margin():
    """The simulation behind leaving wind out of the model still runs, and in calm water all
    three ways of fitting agree exactly. A steady headwind felt by both boats cancels out of the
    margin between two equal boats entirely, and only stretches the margin between unequal ones
    (the slower boat is out in it for longer): a few percent per m/s, which is what a
    forecast-based term could correct."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import wind_study
    table = wind_study.study(seasons=1, winds=(0.0, 4.0), staggers=(0.0,))
    calm = table[table["wind (m/s)"] == 0].iloc[0]
    errors = [calm[f"{way} RMS error (s/500)"] for way in ("plain", "forecast", "perfect")]
    assert max(errors) - min(errors) < 1e-9, errors          # the same, to rounding
    time = lambda v, h: wind_study.LENGTH / float(wind_study.boat_speed(v, h))
    assert time(5.2, 4.0) - time(5.2, 4.0) == 0.0
    still, windy = time(5.1, 0) - time(5.2, 0), time(5.1, 4.0) - time(5.2, 4.0)
    assert 1.0 < windy / still < 1.3, windy / still
    say(f"a 4 m/s headwind stretches a {still:.1f} s margin to {windy:.1f} s")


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
