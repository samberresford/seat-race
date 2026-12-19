"""
Tests for tools/import_history.py, the thing that turns a squad's old run and margin files
into the tables the app reads.

Run them either way:
    python tests/test_import_history.py
    pytest tests

It is worth testing even though it is a one-off tool, because it is the one-off tool that gets
run again every time more of a season turns up, and a mistake in it is silent: a run quietly
counted that should not have been, or a coach's typed-in 2k quietly wiped.

Nothing here touches real athlete data. Every fixture is written into a temporary folder and
the athletes are called "Athlete NN".
"""
import os
import shutil
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.chdir(ROOT)

from import_history import PLACEHOLDER_2K, SQUADS, one_squad              # noqa: E402

SAID = []


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


SETTINGS = SQUADS["women"]            # coxed fours over 1250 m, "Side 1" / "Side 2"


def athlete(n):
    return f"Athlete {n:02d}"


def write_history(folder, runs_rows, margins_rows=(), ergs=None):
    """A whole little history: eight athletes, the runs given, and the margins given."""
    pd.DataFrame([{"name": athlete(n),
                   "side": "Side 1" if n % 2 else "Side 2",
                   **({"best_2k": ergs[athlete(n)]} if ergs and athlete(n) in ergs else
                      {"best_2k": ""} if ergs else {})}
                  for n in range(1, 9)]).to_csv(
        os.path.join(folder, SETTINGS["athletes"]), index=False)

    pd.DataFrame(runs_rows).to_csv(os.path.join(folder, SETTINGS["runs"]), index=False)
    pd.DataFrame(list(margins_rows) or
                 pd.DataFrame(columns=["date", "session", "winner", "loser",
                                       "margin_s", "status", "note"])
                 ).to_csv(os.path.join(folder, SETTINGS["margins"]), index=False)


def run(boat, crew, time, status="ok", note="", session="Sat AM", number=1):
    return {"date": "2026-11-14", "session": session, "run": number, "boat": boat,
            "crew": ";".join(athlete(n) for n in crew), "time": time,
            "status": status, "note": note}


# Two boats, three runs. Run 2's timer failed. Run 3 has one boat the coach doesn't believe.
THREE_RUNS = [
    run("BOAT A", [1, 2, 3, 4], "5:00.00", number=1),
    run("BOAT B", [5, 6, 7, 8], "5:05.00", number=1),
    run("BOAT A", [1, 2, 7, 4], "4:10.00", "void", "timer fault", number=2),
    run("BOAT B", [5, 6, 3, 8], "5:06.00", "void", "timer fault", number=2),
    run("BOAT A", [1, 2, 7, 4], "5:03.00", number=3),
    run("BOAT B", [5, 6, 3, 8], "5:02.00", "check", "odd time", number=3),
]

TWO_MARGINS = [
    {"date": "2026-11-15", "session": "Sun AM", "winner": athlete(1), "loser": athlete(5),
     "margin_s": 4.0, "status": "ok", "note": ""},
    {"date": "2026-11-15", "session": "Sun AM", "winner": athlete(2), "loser": athlete(6),
     "margin_s": 2.0, "status": "check", "note": "estimate"},
]


def importing(runs_rows, margins_rows=(), ergs=None, already=None):
    """Import into a fresh temporary folder, optionally with a squad.csv already sitting there,
    and give back what would be written."""
    folder = tempfile.mkdtemp()
    try:
        write_history(folder, runs_rows, margins_rows, ergs)
        if already is not None:
            app = os.path.join(folder, "app", "women")
            os.makedirs(app)
            pd.DataFrame(already).to_csv(os.path.join(app, "squad.csv"), index=False)
        return one_squad(folder, folder, "women", SETTINGS)
    finally:
        shutil.rmtree(folder)


# ---- 1. Void runs out, doubtful runs halved ------------------------------------------------
def test_a_void_run_is_dropped_and_a_doubtful_one_is_halved():
    """The two rules a coach writes in the status column have to survive the import, because
    nothing downstream can tell afterwards: a void run looks like any other row once it is in
    the pieces table. The status is written against each boat, and a margin is made of both
    their times, so one doubtful boat makes the whole run doubtful."""
    _, pieces, margins = importing(THREE_RUNS, TWO_MARGINS)

    assert list(pieces["piece"]) == [1, 3], "the void run should not be a piece at all"
    weights = dict(zip(pieces["piece"], pieces["weight"]))
    assert weights[1] == 1.0, "a clean run should count in full"
    assert weights[3] == 0.5, "one boat marked 'check' should halve the whole run"

    # Boat 1 ahead is positive: 5:05.00 against 5:00.00 is five seconds
    assert abs(pieces.loc[pieces["piece"] == 1, "margin"].iloc[0] - 5.0) < 1e-9
    assert abs(pieces.loc[pieces["piece"] == 3, "margin"].iloc[0] + 1.0) < 1e-9

    assert list(margins["weight"]) == [1.0, 0.5]
    # the margin is left exactly as it was written down; halving it is the fit's job alone
    assert list(margins["margin"]) == [4.0, 2.0]
    say("void run dropped, the run with one odd time halved, margins left as written")


# ---- 2. Boat 1 has to stay the same hull ----------------------------------------------------
def test_the_boats_must_be_listed_the_same_way_round_all_session():
    """Boat 1 is the hull every margin in the session is measured against, and the session's
    offset - its lane, its cox, its rigging - belongs to it. List the boats the other way round
    for one run and that offset silently becomes about a different hull, which would quietly
    bend every score in the session. Better to refuse the import."""
    swapped = [row.copy() for row in THREE_RUNS]
    swapped[4], swapped[5] = swapped[5], swapped[4]          # run 3 listed the other way round

    try:
        importing(swapped)
    except SystemExit as stopped:
        assert "same hull" in str(stopped), f"refused, but unhelpfully: {stopped}"
        say("refused a session whose boats were listed the other way round for one run")
        return
    raise AssertionError("imported a session where Boat 1 changed hull halfway through")


# ---- 3. Where a 2k comes from ----------------------------------------------------------------
def test_the_athlete_file_is_where_2ks_come_from():
    """A best_2k column in the athlete file is the obvious place to type them, so it wins."""
    ergs = {athlete(n): f"6:{10 + n:02d}.0" for n in range(1, 9)}
    squad, _, _ = importing(THREE_RUNS, TWO_MARGINS, ergs=ergs)
    found = dict(zip(squad["name"], squad["best_2k"]))
    assert found == {name: ergs[name] for name in found}
    say(f"read {len(found)} 2ks straight out of the athlete file")


def test_with_no_2ks_anywhere_everyone_gets_the_same_placeholder():
    """One split for the whole squad makes the erg column of the fit exactly zero, so the ergs
    say nothing and the scores are the racing alone. That is the point of the placeholder: a
    made-up number that DIFFERED between athletes would be a claim about them."""
    squad, _, _ = importing(THREE_RUNS, TWO_MARGINS)
    assert set(squad["best_2k"]) == {PLACEHOLDER_2K}
    say(f"everyone on {PLACEHOLDER_2K}, so the ergs explain nothing")


def test_a_2k_typed_into_the_squad_file_survives_a_reimport():
    """The natural thing to do is type 2ks into the squad.csv the tool wrote, and the natural
    thing after that is to re-import when more of the season turns up. That must not wipe
    them - nor the coach's own ranking."""
    already = [{"name": athlete(1), "side": "S", "best_2k": "6:30.0", "coach_rank": 2},
               {"name": athlete(2), "side": "S", "best_2k": "6:40.0", "coach_rank": ""}]
    squad, _, _ = importing(THREE_RUNS, TWO_MARGINS, already=already)
    found = dict(zip(squad["name"], squad["best_2k"]))
    ranks = dict(zip(squad["name"], squad["coach_rank"]))
    assert found[athlete(1)] == "6:30.0" and found[athlete(2)] == "6:40.0"
    assert str(ranks[athlete(1)]) == "2"
    say("hand-typed 2ks and coach rankings came through a re-import untouched")


def test_an_athlete_with_no_2k_gets_the_squad_average_not_the_placeholder():
    """This is the one that matters. Among real 2ks, the placeholder is not a blank - it is a
    claim that this athlete pulled 7:00, which would drag their estimate down for no reason.
    The average of the squad's real times is the one value that says nothing about them."""
    already = [{"name": athlete(1), "side": "S", "best_2k": "6:30.0", "coach_rank": ""},
               {"name": athlete(2), "side": "S", "best_2k": "6:34.0", "coach_rank": ""}]
    squad, _, _ = importing(THREE_RUNS, TWO_MARGINS, already=already)
    found = dict(zip(squad["name"], squad["best_2k"]))
    assert found[athlete(1)] == "6:30.0", "a real 2k should not be touched"
    rest = {name for name in found if name not in (athlete(1), athlete(2))}
    assert {found[name] for name in rest} == {"6:32.0"}, "the average of 6:30.0 and 6:34.0"
    assert PLACEHOLDER_2K not in set(found.values()), "nobody should be left on the placeholder"
    say("the six without a 2k were given 6:32.0, the average of the two real ones")


def test_a_2k_that_is_not_a_time_stops_the_import():
    """Better to stop than to drop somebody out of the fit for a typo."""
    ergs = {athlete(n): "6:20.0" for n in range(1, 9)}
    ergs[athlete(3)] = "about six twenty"
    try:
        importing(THREE_RUNS, TWO_MARGINS, ergs=ergs)
    except SystemExit as stopped:
        assert "isn't a time" in str(stopped)
        say("refused a 2k written as words rather than minutes:seconds")
        return
    raise AssertionError("accepted a 2k that is not a time")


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
