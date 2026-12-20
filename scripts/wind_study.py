"""
Would a headwind term make the scores more accurate? A simulation, before touching the model.

The GPS page can now store the wind (from a forecast) and each boat's heading with every piece.
The question is whether the model should use them. Boats racing side by side, or a few seconds
apart, feel nearly the same wind, and a margin is a DIFFERENCE between two boats, so most of the
wind should cancel. What's left:

  * Staggered starts. If Boat 2 sets off 20 or 60 seconds after Boat 1, it rows through different
    gusts. A forecast can't know about those: it gives one speed and direction for the session.
  * Slower boats are out in the wind for longer, so a headwind stretches a margin, by a few
    percent per m/s. That part a forecast CAN predict.

So this simulates seasons of four-boat rotation sessions where the wind really does slow the
boats, and fits each season three ways:

  plain        the model as it is: margins as timed.
  forecast     each margin corrected with the forecast wind and each boat's heading, using the
               simulation's own (true) physics for how much a headwind slows a boat. That is the
               best any forecast-based headwind term could do, since a fitted term would also
               have to learn its size from the data.
  perfect      each margin corrected with the wind each boat actually felt, second by second:
               what you'd get with an anemometer on every boat. Not available in practice; it
               shows how much accuracy the wind costs at all.

A fitted "headwind x coefficient" term on the forecast alone would do no better than `forecast`:
all boats in a piece share the forecast and the heading, so the difference between two boats'
forecast headwinds is exactly zero and there is nothing for such a term to fit.

Accuracy is the root-mean-square error of every athlete's fitted boat-moving score against the
true one, in seconds per 500 m for one rower, averaged over many simulated seasons. Also reported:
how much wobble the wind adds to a single margin, against the 0.5 s a timed margin already has.

THE PHYSICS. A boat's speed comes from a fixed power against water drag and air drag. Air is
about a tenth of the drag in still air (AIR_SHARE); the air drag goes with the square of the
boat's speed through the air, boat speed plus headwind. Solving (1 - f) v^3 + f (v + h)|v + h| v
= v0^3 for the speed v at headwind h gives about 1.5 s/500 slower per 1 m/s of headwind, which is
the right size for a racing four. Wind: the forecast speed and direction, plus a forecast error
(1 m/s, 15 degrees), plus gusts that wander with a 40-second memory (a quarter of the speed).

WHAT IT FOUND (30 seasons per case; RMS error of boat-moving scores in s/500, lower is better)

    wind  stagger  wind wobble   plain  forecast  perfect
    m/s   s        per margin s
    0     0        0.00          0.60   0.60      0.60
    4     0        0.48          0.66   0.66      0.65
    4     20       0.84          0.68   0.68      0.64
    4     60       1.51          0.73   0.73      0.64
    8     0        1.13          0.65   0.62      0.60
    8     20       2.25          0.76   0.76      0.64
    8     60       4.07          0.91   0.93      0.66

  * Wind does cost accuracy, and staggering makes it worse: at 8 m/s with boats 60 s apart the
    scores are about 0.3 s/500 worse than in calm water.
  * A forecast-based headwind term wins that back only when the boats start together in a strong
    wind (0.03 s/500), and not at all with staggered starts (+0.00 to +0.02 s/500, within the
    noise): the damage there comes from gusts that hit one boat and not the next, which a forecast
    cannot see.
  * Knowing the wind each boat really felt would recover nearly all of it ("perfect"), but that
    needs a wind meter on every boat, not a forecast.

  So: the wind is stored with each GPS piece, not used. To limit the damage, start boats together
  or close together, and on a gusty day expect wider ranges (the robust fit already gives a piece
  that misses badly less say).

Run:
    python scripts/wind_study.py           # 30 seasons per case, about two minutes
    python scripts/wind_study.py --quick   # 3 seasons per case, a few seconds: checks it runs
"""
import math
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from model import fit_learning, to_seconds                       # noqa: E402
from session_design import crew_order, rotation_schedule         # noqa: E402
from simulate_season import hidden_scores                        # noqa: E402

AIR_SHARE = 0.10           # share of a boat's drag from the air, in still air
LENGTH = 1000.0            # metres per piece
TIMING_NOISE = 0.5         # seconds of wobble on a timed margin (as simulate_season uses)
FORECAST_ERROR = (1.0, 15.0)   # m/s and degrees: how far the real mean wind is from the forecast
GUST_SHARE, GUST_MEMORY = 0.25, 40.0   # gusts: a quarter of the wind speed, a 40 s memory
DIRECTION_WANDER = 10.0    # degrees: how far the wind's direction wanders, same memory
PIECE_EVERY = 480.0        # seconds from one piece's start to the next
SESSIONS, BOATS, RUNS = 6, 4, 8
DT = 0.5                   # seconds per step when rowing a piece


def boat_speed(v0, h):
    """Speed (m/s) of a boat that goes v0 in still air, into a headwind h (m/s, negative =
    tailwind), at the same power. Newton's method on the power balance in the docstring above."""
    v = np.array(v0, dtype=float)
    for _ in range(8):
        air = v + h
        g = (1 - AIR_SHARE) * v ** 3 + AIR_SHARE * air * np.abs(air) * v - v0 ** 3
        dg = 3 * (1 - AIR_SHARE) * v ** 2 + AIR_SHARE * (air * np.abs(air) + 2 * np.abs(air) * v)
        v = v - g / dg
    return v


def time_in_wind(v0, headwind_at, start):
    """Seconds to row LENGTH metres for a boat of still-air speed v0 starting at `start`, where
    headwind_at(t) is the headwind (m/s) at time t. Stepped DT seconds at a time."""
    x, t = 0.0, start
    while True:
        v = float(boat_speed(v0, headwind_at(t)))
        if x + v * DT >= LENGTH:
            return t + (LENGTH - x) / v - start
        x += v * DT
        t += DT


def wandering(n, memory, rng):
    """A series that wanders with a typical size of 1 and forgets itself over `memory` steps
    (an Ornstein-Uhlenbeck process, one step a second)."""
    keep = math.exp(-1.0 / memory)
    out = np.empty(n)
    out[0] = rng.normal()
    for i in range(1, n):
        out[i] = keep * out[i - 1] + math.sqrt(1 - keep ** 2) * rng.normal()
    return out


def season(truth, rng, wind, stagger):
    """One season of rotation sessions. Returns three pieces tables (plain, forecast-corrected,
    perfectly corrected) and the wind's share of each margin.

    `wind` is the forecast speed in m/s; each session gets a random forecast direction. Boats set
    off `stagger` seconds apart, Boat 1 first. Pieces alternate direction along the course."""
    ability = dict(zip(truth["name"], -truth["split"] + truth["true_boat_moving"]))
    stroke_side = sorted(truth[truth["side"] == "S"]["name"])[:2 * BOATS]
    bow_side = sorted(truth[truth["side"] == "B"]["name"])[:2 * BOATS]
    tables = {"plain": [], "forecast": [], "perfect": []}
    wind_part = []
    for week in range(SESSIONS):
        label = f"{date(2026, 1, 5) + timedelta(weeks=week)} wk{week + 1}"
        forecast_from = rng.uniform(0, 360)
        mean_speed = max(0.0, wind + rng.normal(0, FORECAST_ERROR[0])) if wind else 0.0
        mean_from = forecast_from + rng.normal(0, FORECAST_ERROR[1])
        span = int(RUNS * PIECE_EVERY + BOATS * stagger + 400)
        speed = np.maximum(0.0, mean_speed * (1 + GUST_SHARE * wandering(span, GUST_MEMORY, rng)))
        direction = mean_from + DIRECTION_WANDER * wandering(span, GUST_MEMORY, rng)
        lane_bias = {j: rng.normal(0, 1.0) for j in range(2, BOATS + 1)}
        schedule = rotation_schedule(stroke_side, bow_side, BOATS, 4, RUNS, rng)
        for piece, run in enumerate(schedule, start=1):
            crews = [crew_order(boat) for boat in run]
            heading = 90.0 if piece % 2 else 270.0          # down the course, then back up it
            # a crew's still-air split (s/500) is minus the mean of its athletes' abilities
            v0 = [500.0 / -(sum(ability[n] for n in c) / 4) for c in crews]
            begin = [(piece - 1) * PIECE_EVERY + k * stagger for k in range(BOATS)]

            def headwind_at(t):
                i = min(int(t), span - 1)
                return speed[i] * math.cos(math.radians(direction[i] - heading))

            felt = [time_in_wind(v0[k], headwind_at, begin[k]) for k in range(BOATS)]
            still = [LENGTH / v for v in v0]
            # what a forecast-based term would predict for each boat: the same steady headwind
            h_forecast = wind * math.cos(math.radians(forecast_from - heading))
            predicted = [LENGTH / float(boat_speed(v, h_forecast)) - LENGTH / v for v in v0]
            noise = rng.normal(0, TIMING_NOISE / math.sqrt(2), BOATS)
            rows = {name: {"session": label, "piece": piece, "boat_class": "4- / 4+",
                           "piece_length": LENGTH} for name in tables}
            for j, c in enumerate(crews, start=1):
                for name in tables:
                    rows[name][f"boat{j}"] = "|".join(c)
                if j == 1:
                    continue
                k = j - 1
                timed = felt[k] - felt[0] + lane_bias[j] + noise[k] - noise[0]
                column = "margin" if j == 2 else f"margin{j}"
                rows["plain"][column] = timed
                rows["forecast"][column] = timed - (predicted[k] - predicted[0])
                rows["perfect"][column] = (still[k] - still[0]) + lane_bias[j] + noise[k] - noise[0]
                wind_part.append((felt[k] - felt[0]) - (still[k] - still[0]))
            for name in tables:
                tables[name].append(rows[name])
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}, np.array(wind_part)


def study(seasons=30, winds=(0.0, 4.0, 8.0), staggers=(0.0, 20.0, 60.0)):
    """Every case, `seasons` simulated seasons each. Returns a table, one row per case."""
    squad = pd.read_csv("sample_squad.csv")
    out = []
    for wind in winds:
        for stagger in staggers:
            if wind == 0 and stagger != staggers[0]:
                continue                                   # no wind: staggering changes nothing
            errors = {"plain": [], "forecast": [], "perfect": []}
            wobble = []
            for s in range(seasons):
                rng = np.random.default_rng(1000 * s + int(10 * wind) + int(stagger))
                truth = hidden_scores(squad, rng)
                truth["split"] = truth["best_2k"].apply(to_seconds) / 4
                tables, wind_part = season(truth, rng, wind, stagger)
                wobble.append(np.std(wind_part))
                for name, pieces in tables.items():
                    fit = fit_learning(pieces, squad, robust=False)
                    got = fit["scores"].set_index("athlete")["boat_moving"]
                    true = truth.set_index("name")["true_boat_moving"]
                    raced = got.index[got.index.isin(true.index)]
                    errors[name].append(float(np.sqrt(np.mean((got[raced] - true[raced]) ** 2))))
            out.append({"wind (m/s)": wind, "stagger (s)": stagger,
                        "wind wobble per margin (s)": float(np.mean(wobble)),
                        **{f"{name} RMS error (s/500)": float(np.mean(v)) for name, v in errors.items()},
                        "forecast vs plain (s/500)": float(np.mean(errors["forecast"]) - np.mean(errors["plain"])),
                        "+/- on that difference": float(1.96 * np.std(np.subtract(errors["forecast"], errors["plain"]))
                                                        / math.sqrt(seasons))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    table = study(seasons=3 if quick else 30)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
