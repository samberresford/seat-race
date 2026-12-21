"""
Tests for recording a planned session on the launch, run by run (recording.py).

Run them either way:
    python tests/test_recording.py
    pytest tests

The three things asked for are tests 1, 3 and 4: a saved four-boat, eight-run plan from the
multi-boat designer records correctly and the fit reads it; a plan saved in the old two-boat
format still loads and records; and when somebody sat in the wrong boat, the crew the coach
corrected is the one that gets saved. The rest pin down void runs, re-recording and moving a
session to another date.

Nothing here touches real athlete data: the squad is the "Athlete NN" file in the repo, and the
times are made up from hidden scores, as simulate_season.py does.
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)                      # the repo's own CSVs are read by name

from model import fit_learning                                             # noqa: E402
from recency import session_date                                           # noqa: E402
from recording import (add_piece, crew_problems, default_rowed, is_double_tap, load_plan,
                       save_fingerprint,  # noqa: E402
                       margins_from_times, mark_void, multi_boat_plan, next_run,
                       piece_record, relabel, run_progress, session_label, unmark_void)
from session_design import design_session                                  # noqa: E402
from simulate_season import hidden_scores                                  # noqa: E402
from storage import PIECE_COLUMNS                                          # noqa: E402

SAID = []
FOURS = "4- / 4+"
LENGTH = 1000
ROWED = date(2026, 12, 20)
# each boat's own lane, cox and rigging bias, in seconds over the piece: the fit has to find it
BIAS = {1: 0.0, 2: 0.6, 3: -0.9, 4: 1.4}


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


def squad_and_truth():
    squad = pd.read_csv("sample_squad.csv")
    return squad, hidden_scores(squad, np.random.default_rng(42))


def designed_plan(squad, boats=4, runs=8):
    """A plan saved from the multi-boat designer, as the Plan page saves it, and read back the
    way Enter Piece reads it: through JSON, which is how it is stored in a file or a sheet."""
    stroke_side = sorted(squad[squad["side"] == "S"]["name"])[:2 * boats]
    bow_side = sorted(squad[squad["side"] == "B"]["name"])[:2 * boats]
    out = design_session(squad, stroke_side, bow_side, boats, FOURS, LENGTH, runs=runs, seed=3,
                         candidates=60, baselines=10)
    saved = json.loads(json.dumps(multi_boat_plan(out["schedule"], FOURS, LENGTH)))
    return load_plan(saved)


def times_for(crews, truth, rng, noise=0.5):
    """Each boat's time over the piece in seconds, as a stopwatch on the launch would give it:
    the crew's average speed, that boat's own bias, and a little timing wobble."""
    ability = dict(zip(truth["name"], -truth["split"] + truth["true_boat_moving"]))
    seconds = []
    for boat, crew in enumerate(crews, start=1):
        per_500 = sum(ability[n] for n in crew) / len(crew)
        seconds.append(420 - per_500 * LENGTH / 500 + BIAS[boat] + rng.normal(0, noise / np.sqrt(2)))
    return [round(t, 1) for t in seconds]                # typed to a tenth, like "3:21.4"


def empty_pieces():
    return pd.DataFrame(columns=PIECE_COLUMNS)


# ---- 1. A four-boat, eight-run plan from the designer ---------------------------------------
def test_a_saved_four_boat_plan_records_run_by_run_and_fits():
    """Record every run of a designed four-boat session the way Enter Piece does: take the next
    run, type the four times, save. Every row must carry the planned crews and the margins those
    times imply, the session must be named with the day it was rowed, and the fit must read all
    24 margins and come out close to the hidden scores."""
    squad, truth = squad_and_truth()
    plan = designed_plan(squad)
    session = plan["sessions"][0]
    assert session["boats"] == 4 and len(session["pieces"]) == 8
    assert all(len(p["crews"]) == 4 and all(len(c) == 4 for c in p["crews"]) for p in session["pieces"])

    label = session_label(ROWED, session["tag"])
    assert session_date(label) == ROWED, "the label must carry the day it was rowed"

    rng = np.random.default_rng(7)
    pieces, typed = empty_pieces(), {}
    for expected in range(1, 9):
        done = pieces.loc[pieces["session"] == label, "piece"].astype(int)
        number = next_run(session, done)
        assert number == expected, f"run {expected} should be next, not {number}"
        crews = session["pieces"][number - 1]["crews"]
        typed[number] = times_for(crews, truth, rng)
        row = piece_record(label, number, FOURS, LENGTH, crews, margins_from_times(typed[number]),
                           "Lane A", "")
        pieces = add_piece(pieces, row)
    assert next_run(session, pieces["piece"]) is None
    assert len(pieces) == 8

    for row in pieces.itertuples():
        planned = session["pieces"][row.piece - 1]["crews"]
        assert [row.boat1, row.boat2, row.boat3, row.boat4] == ["|".join(c) for c in planned]
        t = typed[row.piece]
        for boat, column in ((2, "margin"), (3, "margin3"), (4, "margin4")):
            assert abs(getattr(row, column) - (t[boat - 1] - t[0])) < 0.051, \
                f"run {row.piece}, boat {boat}: margin {getattr(row, column)} from times {t}"

    out = fit_learning(pieces, squad)
    assert out["results_used"] == 24 and out["pieces_used"] == 8
    both = out["scores"].merge(truth[["name", "true_boat_moving"]].rename(columns={"name": "athlete"}),
                               on="athlete")
    found = np.corrcoef(both["boat_moving"], both["true_boat_moving"])[0, 1]
    assert found > 0.7, f"correlation with the hidden scores was only {found:.2f}"
    say(f"8 runs recorded as '{label}', 24 margins fitted, correlation {found:.2f} with the truth")


# ---- 2. A void run ----------------------------------------------------------------------------
def test_a_void_run_is_skipped_and_left_out():
    """A run called off on the water moves Enter Piece on to the next one and puts nothing in
    the pieces table, so the fit reads three fewer margins. Recording it after all un-voids it."""
    squad, truth = squad_and_truth()
    plan = designed_plan(squad)
    label = session_label(ROWED, plan["sessions"][0]["tag"])
    rng = np.random.default_rng(8)
    pieces = empty_pieces()

    def record(number):
        crews = plan["sessions"][0]["pieces"][number - 1]["crews"]
        return add_piece(pieces, piece_record(label, number, FOURS, LENGTH, crews,
                                              margins_from_times(times_for(crews, truth, rng))))

    for number in (1, 2):
        pieces = record(number)
    plan = json.loads(json.dumps(mark_void(plan, 0, 3, "crab at the start")))   # saved and read back
    plan = load_plan(plan)
    assert next_run(plan["sessions"][0], pieces["piece"]) == 4
    for number in range(4, 9):
        pieces = record(number)
    states = run_progress(plan["sessions"][0], pieces["piece"])
    assert states.count("void") == 1 and states[2] == "void" and states.count("recorded") == 7
    assert next_run(plan["sessions"][0], pieces["piece"]) is None
    assert fit_learning(pieces, squad)["results_used"] == 21

    pieces = record(3)
    plan = unmark_void(plan, 0, 3)
    assert run_progress(plan["sessions"][0], pieces["piece"]) == ["recorded"] * 8
    say("run 3 voided: run 4 came up next, 21 margins fitted; recorded later, it un-voided")


# ---- 3. Old two-boat plans --------------------------------------------------------------------
OLD_PLAN = {
    "boat_class": FOURS, "piece_length": 1000,
    "sessions": [{"name": "2026-12-10 S1", "pieces": [
        {"boat1": ["Athlete 01", "Athlete 02", "Athlete 03", "Athlete 04"],
         "boat2": ["Athlete 05", "Athlete 06", "Athlete 07", "Athlete 08"], "swap": "Start crews"},
        {"boat1": ["Athlete 01", "Athlete 06", "Athlete 03", "Athlete 04"],
         "boat2": ["Athlete 05", "Athlete 02", "Athlete 07", "Athlete 08"],
         "swap": "Athlete 02 ↔ Athlete 06"},
    ]}],
}


def test_an_old_two_boat_plan_still_loads_and_records():
    """A plan saved before multi-boat sessions existed has boat1/boat2 and a dated name. It must
    load as two crews per run, and a session half-recorded under its old name must carry on under
    that same name, so its runs aren't split across two sessions. Started fresh, it takes the
    date it is rowed instead."""
    plan = load_plan(json.loads(json.dumps(OLD_PLAN)))
    session = plan["sessions"][0]
    assert session["boats"] == 2 and session["tag"] == "S1"
    assert session["pieces"][1]["crews"][0] == OLD_PLAN["sessions"][0]["pieces"][1]["boat1"]
    assert session["pieces"][1]["swap"] == "Athlete 02 ↔ Athlete 06"

    # piece 1 was recorded under the old name before the app changed
    first = piece_record("2026-12-10 S1", 1, FOURS, 1000, session["pieces"][0]["crews"], {2: 1.5})
    pieces = add_piece(empty_pieces(), first)
    rowed = default_rowed(session, pieces["session"], today=ROWED)
    assert rowed == date(2026, 12, 10)
    label = session_label(rowed, session["tag"])
    assert label == "2026-12-10 S1"
    assert next_run(session, pieces.loc[pieces["session"] == label, "piece"]) == 2

    pieces = add_piece(pieces, piece_record(label, 2, FOURS, 1000, session["pieces"][1]["crews"],
                                            margins_from_times([200.0, 199.2])))
    assert list(pieces["session"]) == ["2026-12-10 S1"] * 2
    assert pieces["margin"].tolist() == [1.5, -0.8] and pieces["boat3"].isna().all()
    squad, _ = squad_and_truth()
    assert fit_learning(pieces, squad)["results_used"] == 2

    # nothing recorded yet: it takes the day it is rowed, not the day it was planned
    assert default_rowed(session, [], today=ROWED) == ROWED
    say("old plan loaded as 2 crews a run; carried on as '2026-12-10 S1'; fresh, it takes today")


# ---- 4. A crew corrected on the water ---------------------------------------------------------
def test_a_corrected_crew_is_what_gets_saved():
    """Two athletes got into each other's boats. The coach corrects the crews on Enter Piece and
    the run must be saved - and fitted - as it was rowed, not as it was planned."""
    squad, _ = squad_and_truth()
    plan = designed_plan(squad)
    planned = plan["sessions"][0]["pieces"][0]["crews"]
    rowed = [list(crew) for crew in planned]
    rowed[0][1], rowed[2][1] = planned[2][1], planned[0][1]      # 3-seats of Boats 1 and 3 swapped

    assert crew_problems(rowed) == []
    row = piece_record("2026-12-20 Multi-boat", 1, FOURS, LENGTH, rowed, {2: 1.0, 3: -0.5, 4: 2.0})
    pieces = add_piece(empty_pieces(), row)
    saved = pieces.iloc[0]
    assert saved["boat1"] == "|".join(rowed[0]) and saved["boat3"] == "|".join(rowed[2])
    assert saved["boat1"] != "|".join(planned[0])
    assert planned[2][1] in saved["boat1"].split("|") and planned[0][1] not in saved["boat1"].split("|")

    checked = fit_learning(pieces, squad)["checked"]
    assert set(checked["crew1"]) == {"|".join(rowed[0])}, "the fit must read the corrected Boat 1"

    # a correction that puts one athlete in two boats is caught before it can be saved
    twice = [list(crew) for crew in planned]
    twice[1][0] = planned[0][0]
    assert crew_problems(twice) and planned[0][0] in crew_problems(twice)[0]
    say(f"saved Boat 1 as {saved['boat1'].replace('|', ', ')}; a double-booked seat is refused")


# ---- 5. Re-recording and moving a session -----------------------------------------------------
def test_recording_a_run_twice_keeps_one_copy():
    """Saving the same run again (from a second phone, or after a mistake) replaces it."""
    crews = OLD_PLAN["sessions"][0]["pieces"][0]
    crews = [crews["boat1"], crews["boat2"]]
    pieces = add_piece(empty_pieces(), piece_record("2026-12-20 S1", 1, FOURS, 1000, crews, {2: 1.0}))
    pieces = add_piece(pieces, piece_record("2026-12-20 S1", 1, FOURS, 1000, crews, {2: 2.0}))
    assert len(pieces) == 1 and pieces["margin"].iloc[0] == 2.0
    say("the second save replaced the first")


def test_moving_a_session_to_the_day_it_was_rowed():
    """Changing the date after some runs are saved moves those runs too, and nothing else."""
    crews = OLD_PLAN["sessions"][0]["pieces"][0]
    crews = [crews["boat1"], crews["boat2"]]
    pieces = empty_pieces()
    for label, number in (("2026-12-19 S1", 1), ("2026-12-19 S1", 2), ("2026-12-12 S1", 1)):
        pieces = add_piece(pieces, piece_record(label, number, FOURS, 1000, crews, {2: 1.0}))
    moved = relabel(pieces, "2026-12-19 S1", "2026-12-20 S1")
    assert sorted(moved["session"]) == ["2026-12-12 S1", "2026-12-20 S1", "2026-12-20 S1"]
    say("two runs moved to 2026-12-20; the other session left alone")


def test_a_double_tap_on_save_is_caught_but_a_new_result_is_not():
    """On a phone in a launch a tap can land twice. The same session, crews and margins again
    within half a minute is a double tap; a different margin, a different crew, or the same
    result after the window is a real save."""
    crews = [["Athlete 01", "Athlete 02"], ["Athlete 03", "Athlete 04"]]
    first = save_fingerprint("2026-01-10 S1", crews, {2: 1.24})
    last = (first, 100.0)
    assert is_double_tap(last, save_fingerprint("2026-01-10 S1", crews, {2: 1.2}), 105.0), \
        "the same result rounded to a tenth, 5 s later, is a double tap"
    assert not is_double_tap(last, save_fingerprint("2026-01-10 S1", crews, {2: 1.5}), 105.0)
    assert not is_double_tap(last, save_fingerprint("2026-01-10 S1", crews[::-1], {2: 1.24}), 105.0)
    assert not is_double_tap(last, first, 200.0), "after the window it is a new save"
    assert not is_double_tap(None, first, 105.0), "nothing saved yet"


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
