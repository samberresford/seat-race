"""
Tests for the multi-boat session designer in session_design.py.

Run them either way:
    python tests/test_session_design.py
    pytest tests

The three things Sam asked to be sure of are tests 1, 3 and 4: the sessions it produces are
ones a coach could actually run, it beats swapping one athlete at a time, and the same seed
gives the same session. The rest pin down the pieces those three rest on.

Nothing here touches real athlete data: the squads are made up, or the "Athlete NN" file in
the repo.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)                      # the repo's own CSVs are read by name

from model import fit_learning, schedule_covariance                       # noqa: E402
from session_design import (check_entry, comparison_spread, crew_order,    # noqa: E402
                            design_session, is_valid, one_swap_schedule,
                            rotation_schedule, same_side_pairs, unraced_pairs)

SAID = []


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


FOURS = "4- / 4+"


def sides(squad):
    """The stroke-siders and the bow-siders, in a fixed order so nothing depends on luck."""
    return (sorted(squad[squad["side"] == "S"]["name"]),
            sorted(squad[squad["side"] == "B"]["name"]))


def sample():
    return pd.read_csv("sample_squad.csv")


# ---- 1. The sessions it produces are ones a coach could run -------------------------------
def test_every_schedule_it_builds_is_valid():
    """The rules, checked on the line-ups themselves rather than on the code that wrote them:
    everybody races every run, nobody races twice in a run, nobody changes side, and every boat
    has its normal side split. Checked across every boat count and both boat classes, and over
    enough random sessions that a rotation which only sometimes goes wrong would be caught.

    The rotation is also checked for actually rotating. A reshuffle that handed a boat back its
    own athlete would pass every rule above while telling the coach nothing new, so the test
    insists each boat's crew really changes between runs."""
    squad = sample()
    stroke_side, bow_side = sides(squad)
    checked = 0
    for boats, boat_class, seats in [(2, FOURS, 4), (3, FOURS, 4), (4, FOURS, 4), (2, "8+", 8)]:
        per_side = seats // 2
        here_s, here_b = stroke_side[:boats * per_side], bow_side[:boats * per_side]
        for seed in range(12):
            rng = np.random.default_rng(seed)
            schedule = rotation_schedule(here_s, here_b, boats, seats, 8, rng)
            assert len(schedule) == 8
            wrong = is_valid(schedule, here_s, here_b, seats)
            assert wrong is None, f"{boats} x {boat_class}, seed {seed}: {wrong}"

            # one stroke-sider and one bow-sider leave every boat, every run
            for number in range(1, len(schedule)):
                for j in range(boats):
                    for side in ("S", "B"):
                        stayed = set(schedule[number][j][side]) & set(schedule[number - 1][j][side])
                        assert len(stayed) == per_side - 1, \
                            f"{boats} boats, run {number + 1}, boat {j + 1}, {side}: " \
                            f"{per_side - len(stayed)} moved, should be exactly 1"
            checked += 1
    say(f"{checked} sessions over 4 boat set-ups: all valid, exactly one mover a side a boat a run")


def test_it_says_so_when_the_athletes_cannot_fill_the_boats():
    """Nine stroke-siders will not fill two fours however they are arranged. The designer has to
    say that in words rather than quietly dropping somebody, and must not return a session."""
    squad = sample()
    nine = [f"Athlete {i:02d}" for i in range(1, 10)]           # nine stroke-siders
    four = [f"Athlete {i:02d}" for i in range(10, 14)]          # four bow-siders

    trouble = check_entry(nine, four, 2, 4)
    assert trouble, "nine stroke-siders in two fours was accepted"
    assert "9 on stroke side" in trouble, trouble
    assert "need exactly 4" in trouble, trouble
    assert check_entry(nine[:4], four, 2, 4) is None, "a session that does add up was refused"

    out = design_session(squad, nine, four, 2, FOURS, 1000)
    assert out["problem"], "it designed a session it cannot possibly row"
    assert "schedule" not in out, "it returned line-ups alongside the complaint"

    both_sides = check_entry(nine[:3] + four[:1], four, 2, 4)
    assert both_sides and "both sides" in both_sides, both_sides
    twice = check_entry([nine[0]] * 4, four, 2, 4)
    assert twice and "twice" in twice, twice
    say(f"refused nine stroke-siders for two fours: \"{trouble}\"")


# ---- 2. The uncertainty it scores is the uncertainty the fit reports -----------------------
def test_the_predicted_error_bars_are_the_ones_the_fit_produces():
    """The whole feature rests on being able to work out a session's error bars before it is
    rowed. This is the test of that claim: design a session, then hand the very same line-ups to
    fit_learning with margins invented out of nothing, and the +- on a comparison should match.

    The margins used are deliberate nonsense, because that is the point - the uncertainty cannot
    depend on them. The one thing that does have to match is the noise: the fit re-measures how
    much a margin wobbles from its own leftovers, and any noise at all changes every error bar.
    So the fit is run first and the designer is then asked what it would predict at the noise the
    fit settled on. If the two had drifted apart no choice of noise would bring them together,
    so the tolerance can be tiny.

    Why it is 1e-5 rather than exactly 0: fit_learning's noise loop stops as soon as two rounds
    agree to 1e-4, and it keeps the newer noise without re-solving, so the error bars it reports
    belong to the round before. That leaves the two a few parts in a million apart here. It is
    far too small to matter to anybody - the error bars are around a second - and it predates
    this change, so it is recorded here rather than fixed in passing.
    """
    squad = sample()
    stroke_side, bow_side = sides(squad)
    rng = np.random.default_rng(3)
    schedule = rotation_schedule(stroke_side, bow_side, 4, 4, 6, rng)
    crews = [[crew_order(boat) for boat in run] for run in schedule]

    rows = []
    for number, run in enumerate(crews, start=1):
        row = {"session": "Planned", "piece": number, "boat_class": FOURS, "piece_length": 1000,
               "boat1": "|".join(run[0])}
        for j, crew in enumerate(run[1:], start=2):
            row["boat2" if j == 2 else f"boat{j}"] = "|".join(crew)
            row["margin" if j == 2 else f"margin{j}"] = float(rng.normal(0, 3))   # pure invention
        rows.append(row)
    # robust=False: the planner prices the plain fit, since it can't know in advance which future
    # piece the robust fit will doubt. On clean racing the two differ by a few percent at most.
    # range_noise is the noise the fit's error bars are worked out at (the measured noise, a little
    # widened because it is only measured): the same equations at the same noise must agree
    out = fit_learning(pd.DataFrame(rows), squad, robust=False)
    cov, at = schedule_covariance(crews, squad, FOURS, 1000, noise=out["range_noise"])

    scores = out["scores"].set_index("athlete")
    worst = 0.0
    for one, other in same_side_pairs(stroke_side, bow_side)[:20]:
        # the fit reports each score's own 95% range; the designer reports the range on the
        # difference, so compare the one thing both of them know: the single score's range
        predicted = 1.96 * float(np.sqrt(cov[at[one], at[one]]))
        reported = float(scores.loc[one, "plus_minus"])
        worst = max(worst, abs(predicted - reported))
    assert worst < 1e-5, f"predicted and fitted error bars differ by {worst:.2e} s/500"
    say(f"error bars predicted before the session match the fit's to {worst:.1e} s/500, "
        f"on margins that were made up")


# ---- 3. It beats swapping one athlete at a time --------------------------------------------
def test_the_designer_beats_one_swap_per_run():
    """The point of the whole thing. Against the session the club runs now - one same-side swap
    between runs, same athletes, same boats, same number of runs - the designed session has to
    give tighter comparisons.

    The baseline is the median of many random one-swap sessions rather than the worst of them,
    so the designer is not being flattered by a cherry-picked opponent, and the test also checks
    it beats the luckiest one-swap session it saw. Fours with 2, 3 and 4 boats are all checked;
    two eights is left out on purpose and has its own test below, because there the gain is
    small and saying so is more useful than hiding it in an average."""
    squad = sample()
    stroke_side, bow_side = sides(squad)
    found = []
    for boats in (2, 3, 4):
        here_s, here_b = stroke_side[:boats * 2], bow_side[:boats * 2]
        out = design_session(squad, here_s, here_b, boats, FOURS, 1000, runs=8, seed=1,
                             candidates=500, baselines=100)
        assert out["problem"] is None
        assert is_valid(out["schedule"], here_s, here_b, 4) is None, "it chose an unrowable session"
        assert out["mean_pm"] < out["one_swap_median"], \
            f"{boats} boats: designed {out['mean_pm']:.2f} vs one-swap {out['one_swap_median']:.2f}"
        assert out["mean_pm"] < out["one_swap_best"], \
            f"{boats} boats: the luckiest one-swap session beat the designed one"
        assert not out["unraced"], f"{boats} boats: left {len(out['unraced'])} pairs uncompared"
        found.append((boats, out["mean_pm"], out["one_swap_median"]))
    say("; ".join(f"{b} fours {mine:.2f} v {theirs:.2f} s/500 ({100 * (1 - mine / theirs):.0f}% tighter)"
                  for b, mine, theirs in found))


def test_two_eights_gain_much_less_than_fours():
    """Worth pinning down rather than discovering later on the water. In two eights a swap moves
    an eighth of each crew instead of a quarter, and with only two boats there is nowhere else
    for anyone to go, so rotating gains far less than it does in fours. The designer still has to
    win - just not by much - and this test says so out loud so nobody reads the headline number
    from the fours and expects it in an eight."""
    squad = sample()
    stroke_side, bow_side = sides(squad)
    eights = design_session(squad, stroke_side, bow_side, 2, "8+", 1000, runs=8, seed=1,
                            candidates=500, baselines=100)
    fours = design_session(squad, stroke_side, bow_side, 4, FOURS, 1000, runs=8, seed=1,
                           candidates=500, baselines=100)
    eights_gain = 1 - eights["mean_pm"] / eights["one_swap_median"]
    fours_gain = 1 - fours["mean_pm"] / fours["one_swap_median"]
    assert 0 < eights_gain < fours_gain, \
        f"eights gained {eights_gain:.0%}, fours {fours_gain:.0%}"
    say(f"two eights only {eights_gain:.0%} tighter than one swap, against {fours_gain:.0%} "
        f"for four fours - rotating is worth much more in small boats")


# ---- 4. The same seed gives the same session -------------------------------------------------
def test_the_same_seed_gives_the_same_session():
    """A coach who writes down 'seed 7' has to get seed 7's session back next week, and two
    coaches comparing notes have to be looking at the same thing. Python's sets and dicts are
    the usual way this quietly breaks, so the test runs the whole search twice and insists on
    the line-ups and the numbers being identical, not merely similar."""
    squad = sample()
    stroke_side, bow_side = sides(squad)
    kwargs = dict(runs=8, candidates=300, baselines=50)
    first = design_session(squad, stroke_side, bow_side, 4, FOURS, 1000, seed=7, **kwargs)
    again = design_session(squad, stroke_side, bow_side, 4, FOURS, 1000, seed=7, **kwargs)
    other = design_session(squad, stroke_side, bow_side, 4, FOURS, 1000, seed=8, **kwargs)

    assert first["schedule"] == again["schedule"], "the same seed gave a different session"
    assert first["mean_pm"] == again["mean_pm"]
    assert first["one_swap_median"] == again["one_swap_median"]
    assert first["schedule"] != other["schedule"], "every seed gives the same session"
    say(f"seed 7 reproduced exactly ({first['mean_pm']:.3f} s/500 twice); seed 8 differs")


# ---- 5. The pieces the three above rest on ----------------------------------------------------
def test_a_pair_who_never_meet_are_reported_rather_than_hidden():
    """Two athletes who spend a whole session in the same boat are never compared: every margin
    moves them together. The designer prefers sessions where that happens to nobody, but when it
    cannot be avoided a coach has to be told, so the counting itself is worth a test.

    Built here on purpose: two boats, one run, so everyone in Boat 1 is uncompared with their own
    boatmates and compared with everyone in Boat 2."""
    stroke_side = [f"Athlete {i:02d}" for i in (1, 3, 5, 7)]
    bow_side = [f"Athlete {i:02d}" for i in (2, 4, 6, 8)]
    one_run = [[{"S": stroke_side[:2], "B": bow_side[:2]},
                {"S": stroke_side[2:], "B": bow_side[2:]}]]
    pairs = same_side_pairs(stroke_side, bow_side)
    missing = unraced_pairs(one_run, pairs)
    # within each boat, each side's two athletes never meet: 2 sides x 2 boats = 4 pairs
    assert len(missing) == 4, f"expected 4 pairs never to meet, counted {len(missing)}"
    assert ("Athlete 01", "Athlete 03") in missing, "boatmates were counted as having raced"
    assert ("Athlete 01", "Athlete 05") not in missing, "opposite boats were counted as not racing"
    say(f"one run of two fours leaves {len(missing)} of {len(pairs)} same-side pairs uncompared")


def test_a_comparison_is_known_better_than_either_score():
    """Why a comparison is its own number and not just two error bars side by side.

    What a session can never show is how quick the squad is on average - a margin only says how
    two crews compare - so every score carries that unknown, and it cancels when two scores are
    subtracted. The measurable consequence is that a comparison comes out tighter than the two
    scores added in quadrature, which is what it would be if the two were independent.

    The test deliberately does not claim more than that. It is NOT true that a comparison always
    beats a single score's range: here the mean comparison is about 1.75 s/500 against a mean
    score of 1.57. Nor is every pair tighter than quadrature - a pair who spend the session in
    opposite boats end up negatively correlated, and subtracting then adds their uncertainties
    rather than cancelling them, which is why the ceiling below is a little above 1.0."""
    squad = sample()
    stroke_side, bow_side = sides(squad)
    rng = np.random.default_rng(5)
    schedule = rotation_schedule(stroke_side, bow_side, 4, 4, 8, rng)
    crews = [[crew_order(boat) for boat in run] for run in schedule]
    cov, at = schedule_covariance(crews, squad, FOURS, 1000)
    pairs = same_side_pairs(stroke_side, bow_side)
    spread = comparison_spread(cov, at, pairs)

    ratios = []
    for one, other in pairs:
        alone = [1.96 * np.sqrt(cov[at[n], at[n]]) for n in (one, other)]
        ratios.append(spread[(one, other)] / float(np.hypot(*alone)))
    assert np.mean(ratios) < 0.9, \
        f"comparisons were no tighter than quadrature on average: {np.mean(ratios):.2f}"
    assert max(ratios) < 1.1, f"a comparison came out far wider than quadrature: {max(ratios):.2f}"
    assert all(pm > 0 for pm in spread.values()), "a comparison came out with no uncertainty at all"
    say(f"comparisons are {np.mean(ratios):.2f} x the two scores in quadrature on average "
        f"(worst pair {max(ratios):.2f}) - the shared unknown cancels, mostly")


def test_the_baseline_moves_one_pair_a_run_and_nobody_else():
    """The thing the designer is measured against has to be what the club actually does, or the
    comparison means nothing. One same-side pair change boats between runs; everybody else stays
    exactly where they were."""
    stroke_side = [f"Athlete {i:02d}" for i in (1, 3, 5, 7)]
    bow_side = [f"Athlete {i:02d}" for i in (2, 4, 6, 8)]
    rng = np.random.default_rng(2)
    schedule = one_swap_schedule(stroke_side, bow_side, 2, 4, 10, rng)
    assert is_valid(schedule, stroke_side, bow_side, 4) is None

    for number in range(1, len(schedule)):
        moved = sum(1 for j in range(2) for side in ("S", "B")
                    for name in schedule[number][j][side]
                    if name not in schedule[number - 1][j][side])
        assert moved == 2, f"run {number + 1}: {moved} athletes changed boat, should be exactly 2"
    say("the one-swap baseline moves exactly two athletes - one same-side pair - between runs")


def test_crews_are_written_stroke_to_bow_with_the_sides_alternating():
    """The model reads a crew as a list from stroke to bow and takes the first name as the
    stroke, so a planned crew has to be written the way a raced one is: sides alternating, a
    stroke-sider stroking. Getting this wrong would put the stroke effect on the wrong athlete
    without anything failing loudly."""
    four = {"S": ["Athlete 01", "Athlete 03"], "B": ["Athlete 02", "Athlete 04"]}
    assert crew_order(four) == ["Athlete 01", "Athlete 02", "Athlete 03", "Athlete 04"]
    eight = {"S": [f"Athlete {i:02d}" for i in (1, 3, 5, 7)],
             "B": [f"Athlete {i:02d}" for i in (2, 4, 6, 8)]}
    order = crew_order(eight)
    assert len(order) == 8 and order[0] == "Athlete 01" and order[-1] == "Athlete 08"
    assert all(name in eight["S"] for name in order[::2]), "stroke side should be the even seats"
    say("crews read stroke to bow with the sides alternating, in fours and eights")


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
