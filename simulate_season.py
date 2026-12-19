"""
Makes a pretend season of seat racing to test the learning model.
Each athlete gets a secret boat-moving score. If the app can find those
scores from the pretend results, we know the learning works.

Run once in Terminal:  python simulate_season.py
Or, to add only the four-boat session to a sim_pieces.csv that already exists
(which is how the one in this repo was made, so the older sessions in it stay untouched):
                       python simulate_season.py --add-four-boat
"""
import os
import sys

import numpy as np
import pandas as pd
from model import to_seconds

PIECE_LENGTH, NOISE = 1000, 0.5

# the lane bias the four-boat session is given: seconds over the piece that each boat gains or
# loses whatever its crew, from its lane, its cox's weight and its rigging. The model has to work
# this out for itself from the pieces; it is deliberately not zero, so the test can't pass by
# assuming it away.
LANE_BIAS = {2: 0.6, 3: -0.9, 4: 1.4}


def hidden_scores(squad, rng):
    """The secret answers, in seconds per 500 m for one rower."""
    squad = squad.copy()
    squad["split"] = squad["best_2k"].apply(to_seconds) / 4
    # how much better (+) or worse (-) than their erg each athlete is
    squad["true_boat_moving"] = rng.normal(0, 1.5, len(squad)).round(2)
    # and how much each one lifts a crew when they stroke (only matters for stroke-side athletes)
    squad["true_stroke"] = np.where(squad["side"] == "S", rng.normal(0, 1.0, len(squad)), 0).round(2)
    return squad


def swap_sessions(squad, rng, sessions=6, pieces=6, seats=4):
    """Six sessions of two 4s, swapping one athlete at a time: the kind of seat racing the old
    model could read, where each pair of consecutive pieces is one head-to-head."""
    stroke_effect = dict(zip(squad["name"], squad["true_stroke"]))
    ability = dict(zip(squad["name"], -squad["split"] + squad["true_boat_moving"]))
    rows = []
    for session_no in range(1, sessions + 1):
        crews = {}
        for side in ["S", "B"]:
            people = list(rng.permutation(squad[squad["side"] == side]["name"]))[:4]
            crews[side] = [people[:2], people[2:]]     # 2 per side in each boat
        for piece in range(1, pieces + 1):
            if piece == 4:                             # the two strokes swap boats
                crews["S"][0][0], crews["S"][1][0] = crews["S"][1][0], crews["S"][0][0]
            elif piece > 1:                            # swap one same-side pair, not the strokes
                side = rng.choice(["S", "B"])
                i = 1 if side == "S" else rng.integers(0, 2)
                j = 1 if side == "S" else rng.integers(0, 2)
                crews[side][0][i], crews[side][1][j] = crews[side][1][j], crews[side][0][i]
            boat1 = [crews["S"][0][0], crews["B"][0][0], crews["S"][0][1], crews["B"][0][1]]
            boat2 = [crews["S"][1][0], crews["B"][1][0], crews["S"][1][1], crews["B"][1][1]]
            per_500 = (sum(ability[n] for n in boat1) + stroke_effect[boat1[0]]
                       - sum(ability[n] for n in boat2) - stroke_effect[boat2[0]]) / seats
            margin = per_500 * PIECE_LENGTH / 500 + rng.normal(0, NOISE)
            rows.append({"session": f"Sim {session_no}", "piece": piece, "boat_class": "4- / 4+",
                         "piece_length": PIECE_LENGTH, "boat1": "|".join(boat1),
                         "boat2": "|".join(boat2), "margin": round(margin, 1)})
    return pd.DataFrame(rows)


def four_boat_session(squad, rng, name="Sim 7", pieces=8, seats=4):
    """One session of four 4s, rotating half of each crew every piece: the kind of session the old
    model could read nothing from, because nothing like a single swap ever happens.

    Every piece gives three margins, all measured against Boat 1, and each boat carries its own
    lane bias all session. Stroke side rotates one way round the four boats and bow side the
    other, so nobody stays with the same crewmates: rotating both sides the same way would keep
    each pair together for the whole session, and the pieces would then only ever measure the
    pair, never the two athletes in it.

    Each boat is timed separately and the margins worked out from those times, which is what
    happens on the water. That means all three margins in a piece share Boat 1's own timing
    wobble, exactly the correlation the model has to whiten away.
    """
    ability = dict(zip(squad["name"], -squad["split"] + squad["true_boat_moving"]))
    stroke_effect = dict(zip(squad["name"], squad["true_stroke"]))
    stroke_side = list(rng.permutation(squad[squad["side"] == "S"]["name"]))
    bow_side = list(rng.permutation(squad[squad["side"] == "B"]["name"]))
    # seats in each 4: stroke (S), 3 (B), 2 (S), bow (B)
    boats = [[stroke_side[2 * i], bow_side[2 * i], stroke_side[2 * i + 1], bow_side[2 * i + 1]]
             for i in range(4)]

    rows = []
    for piece in range(1, pieces + 1):
        if piece > 1:
            # half of each crew moves on: the 2-seat goes up a boat and the bow down a boat, and
            # both take the front seats, so whoever was stroking drops back and stays put.
            was = [list(boat) for boat in boats]
            for i in range(4):
                boats[i] = [was[(i - 1) % 4][2], was[(i + 1) % 4][3], was[i][0], was[i][1]]
        per_500 = [(sum(ability[n] for n in boat) + stroke_effect[boat[0]]) / seats for boat in boats]
        # each boat's own timing wobble; two of them go into every margin, so one margin wobbles
        # by NOISE and any two margins in the piece are correlated by a half
        wobble = rng.normal(0, NOISE / np.sqrt(2), 4)
        times = [-per_500[i] * PIECE_LENGTH / 500 + wobble[i] for i in range(4)]
        margins = {j: times[j - 1] - times[0] + LANE_BIAS[j] for j in (2, 3, 4)}
        rows.append({"session": name, "piece": piece, "boat_class": "4- / 4+",
                     "piece_length": PIECE_LENGTH,
                     "boat1": "|".join(boats[0]), "boat2": "|".join(boats[1]),
                     "boat3": "|".join(boats[2]), "boat4": "|".join(boats[3]),
                     "margin": round(margins[2], 1), "margin3": round(margins[3], 1),
                     "margin4": round(margins[4], 1)})
    return pd.DataFrame(rows)


def drifting_season(squad, rng, sessions=12, improvers=(), gain_per_week=0.0, first_day="2026-01-05",
                    boats=4, runs=8):
    """A pretend season in which some athletes get quicker as the weeks go by.

    One session a week, each of `boats` fours rotating half their crews every run (the same
    rotation the session designer builds), so everybody races everybody over the season. Each
    athlete starts at their hidden boat-moving score; an athlete named in `improvers` gains
    `gain_per_week` s/500 more every week (so `gain_per_week=0.1` over 12 weeks is +1.2 s/500,
    about the size of the whole spread between athletes). Nobody else changes. Lane bias and
    timing wobble are put in just as four_boat_session does, so the pieces look like real ones.

    `squad` must already have true_boat_moving (see hidden_scores). Sessions are labelled with
    their date, which is how the app reads when they were raced."""
    from datetime import date, timedelta
    from session_design import crew_order, rotation_schedule
    stroke_side = sorted(squad[squad["side"] == "S"]["name"])[:2 * boats]
    bow_side = sorted(squad[squad["side"] == "B"]["name"])[:2 * boats]
    start = date.fromisoformat(first_day)
    rows = []
    for week in range(sessions):
        label = f"{start + timedelta(days=7 * week)} wk{week + 1}"
        ability = {row.name: -row.split + row.true_boat_moving
                   + (gain_per_week * week if row.name in improvers else 0.0)
                   for row in squad.itertuples()}
        bias = {j: rng.normal(0, 1.0) for j in range(2, boats + 1)}      # each boat's own lane/cox/rigging
        schedule = rotation_schedule(stroke_side, bow_side, boats, 4, runs, rng)
        for piece, run in enumerate(schedule, start=1):
            crews = [crew_order(boat) for boat in run]
            per_500 = [sum(ability[n] for n in crew) / 4 for crew in crews]
            wobble = rng.normal(0, NOISE / np.sqrt(2), boats)
            times = [-per_500[i] * PIECE_LENGTH / 500 + wobble[i] for i in range(boats)]
            row = {"session": label, "piece": piece, "boat_class": "4- / 4+", "piece_length": PIECE_LENGTH}
            for j, crew in enumerate(crews, start=1):
                row[f"boat{j}"] = "|".join(crew)
                if j > 1:
                    row["margin" if j == 2 else f"margin{j}"] = round(times[j - 1] - times[0] + bias[j], 2)
            rows.append(row)
    return pd.DataFrame(rows)


def whole_season():
    squad = hidden_scores(pd.read_csv("sample_squad.csv"), np.random.default_rng(42))
    swaps = swap_sessions(squad, np.random.default_rng(42))
    # its own stream of random numbers, so adding this session changes nothing above it
    four = four_boat_session(squad, np.random.default_rng(404))
    return squad, pd.concat([swaps, four], ignore_index=True)


def add_four_boat():
    """Adds the four-boat session to the sim_pieces.csv already in this folder, using the hidden
    scores already in sim_truth.csv, and leaves every session before it alone."""
    squad = pd.read_csv("sample_squad.csv")
    squad["split"] = squad["best_2k"].apply(to_seconds) / 4
    truth = pd.read_csv("sim_truth.csv").rename(columns={"name": "athlete"}).set_index("athlete")
    squad["true_boat_moving"] = squad["name"].map(truth["true_boat_moving"])
    squad["true_stroke"] = squad["name"].map(truth["true_stroke"]) if "true_stroke" in truth else 0.0
    already = pd.read_csv("sim_pieces.csv")
    if "boat3" in already:                               # run before: drop the old four-boat session
        already = already[already["boat3"].isna()]
    name = f"Sim {already['session'].nunique() + 1}"
    four = four_boat_session(squad, np.random.default_rng(404), name=name)
    pd.concat([already, four], ignore_index=True).to_csv("sim_pieces.csv", index=False)
    print(f"Added {len(four)} four-boat pieces as {name} in sim_pieces.csv")


if __name__ == "__main__":
    if "--add-four-boat" in sys.argv:
        if not (os.path.exists("sim_pieces.csv") and os.path.exists("sim_truth.csv")):
            sys.exit("No pretend season to add to. Run python simulate_season.py first.")
        add_four_boat()
    else:
        squad, pieces = whole_season()
        pieces.to_csv("sim_pieces.csv", index=False)
        squad[["name", "true_boat_moving", "true_stroke"]].to_csv("sim_truth.csv", index=False)
        print(f"Made {len(pieces)} pretend pieces in sim_pieces.csv")
