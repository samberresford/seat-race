"""
Tests for the robust fit: one bad piece (a crab, a steering mistake) is down-weighted on its own,
without a coach having to spot it, and without changing anything when nothing is wrong.

Run them either way:
    python tests/test_robust.py
    pytest tests

Nothing here touches real athlete data: the squad is the made-up "Athlete NN" file and the
racing is simulated (simulate_season.drifting_season with nobody improving), so the right
answers are known. The bad piece is made by adding 15 s to one margin - about thirty times the
stopwatch's usual wobble of 0.5 s, which is what a crab or a boat steering into the bank does.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

import make_paper_figures as paper  # noqa: E402
from model import (_robust_inflation, _t_scale, _t_widening, fit_learning,  # noqa: E402
                   gap_on_water, robust_weight)
from session_design import crew_order, same_side_pairs  # noqa: E402
from simulate_season import drifting_season, hidden_scores  # noqa: E402

SAID = []


def say(text):
    SAID.append(text)


BAD_ROW, BAD_BY = 10, 15.0          # piece 3 of the second session, Boat 2's margin, 15 s out
SEEDS = (0, 1, 2)


def season(seed):
    """Three weekly sessions of four 4s for a pretend squad: 24 pieces, 72 margins. Returned as
    (squad, the clean pieces, the same with one margin 15 s out, the same with that piece gone)."""
    rng = np.random.default_rng(seed)
    squad = hidden_scores(pd.read_csv("sample_squad.csv"), rng)
    clean = drifting_season(squad, rng, sessions=3)
    dirty = clean.copy()
    dirty.loc[BAD_ROW, "margin"] += BAD_BY
    return squad, clean, dirty, clean.drop(index=BAD_ROW)


def scores(learned):
    return learned["scores"].set_index("athlete")["boat_moving"]


def biggest_move(one, other):
    """The most any athlete's boat-moving score differs between two fits, in s/500."""
    return float((scores(one) - scores(other)).abs().max())


def test_one_bad_piece_barely_moves_the_robust_scores():
    """With the bad piece in, the robust scores stay where they are without it, while the plain
    fit is dragged a long way. "Without it" is the same fit with that piece removed, which is
    what a coach who spotted the crab and voided the run would get."""
    for seed in SEEDS:
        squad, _, dirty, without = season(seed)
        plain_move = biggest_move(fit_learning(dirty, squad, robust=False),
                                  fit_learning(without, squad, robust=False))
        robust_move = biggest_move(fit_learning(dirty, squad), fit_learning(without, squad))
        assert plain_move > 0.5, f"seed {seed}: the bad piece only moved the plain fit {plain_move:.2f}"
        assert robust_move < 0.1, f"seed {seed}: the robust fit moved {robust_move:.3f} s/500"
        assert robust_move < 0.1 * plain_move
        say(f"seed {seed}: the bad piece moves someone's score {plain_move:.2f} s/500 in the plain "
            f"fit, {robust_move:.3f} in the robust one")


def test_the_bad_piece_gets_almost_no_say_and_is_shown_to_the_coach():
    """The weight is what the Selection page shows, so it has to single out the bad piece: near 0
    for it, near 1 for the ordinary ones. And the piece must still be listed as a result that
    doesn't fit - down-weighting it is no reason to hide it from the coach."""
    squad, _, dirty, _ = season(0)
    checked = fit_learning(dirty, squad)["checked"]
    bad = (checked["session"] == dirty.loc[BAD_ROW, "session"]) & (checked["piece"] == dirty.loc[BAD_ROW, "piece"])
    assert bad.sum() == 3, "the bad piece has three margins, all measured against Boat 1"
    assert checked.loc[bad, "auto_weight"].max() < 0.02
    others = checked.loc[~bad, "auto_weight"]
    assert 0.9 < others.median() < 1.2 and others.min() > 0.3, others.describe()
    assert checked.loc[bad & (checked["boat"] == 2), "surprise"].iloc[0] > 2.5
    say(f"bad piece weight {checked.loc[bad, 'auto_weight'].max():.3f}; the other 23 pieces "
        f"{others.min():.2f} to {others.max():.2f}, median {others.median():.2f}")


def test_with_no_bad_piece_robust_and_plain_barely_differ():
    """On clean racing the robust fit should be nearly the plain one: scores a small fraction
    of their own error bars apart, the same error bars, and the same noise."""
    for seed in SEEDS:
        squad, clean, _, _ = season(seed)
        plain, robust = fit_learning(clean, squad, robust=False), fit_learning(clean, squad)
        typical_range = float(plain["scores"]["plus_minus"].median())
        move = biggest_move(robust, plain)
        ranges = (robust["scores"].set_index("athlete")["plus_minus"]
                  / plain["scores"].set_index("athlete")["plus_minus"])
        assert move < 0.2 * typical_range, f"seed {seed}: scores moved {move:.3f} of ±{typical_range:.2f}"
        assert abs(ranges.mean() - 1) < 0.03, f"seed {seed}: error bars x{ranges.mean():.3f}"
        assert abs(robust["noise"] / plain["noise"] - 1) < 0.1
        say(f"seed {seed}: scores within {move:.3f} s/500 (ranges are ±{typical_range:.2f}), error "
            f"bars x{ranges.mean():.3f}, noise {plain['noise']:.3f} plain v {robust['noise']:.3f} robust")


def test_the_noise_estimate_is_not_blown_up_by_the_bad_piece():
    """A margin 15 s out makes the plain fit think the stopwatch wobbles several times more than
    it does, which widens every error bar in the app. The robust noise stays close to what it is
    without the bad piece. Not exactly: a Student-t still lets an outlier add a bounded amount to
    the noise (a little over 10% here, one wild piece in 24), which is recorded rather than hidden."""
    for seed in SEEDS:
        squad, _, dirty, without = season(seed)
        truth = fit_learning(without, squad, robust=False)["noise"]
        plain = fit_learning(dirty, squad, robust=False)["noise"]
        robust = fit_learning(dirty, squad)["noise"]
        assert plain > 2 * truth, f"seed {seed}: the plain noise only went {truth:.2f} -> {plain:.2f}"
        assert robust < 1.25 * truth, f"seed {seed}: the robust noise went {truth:.2f} -> {robust:.2f}"
        say(f"seed {seed}: noise without the bad piece {truth:.2f} s; with it, plain {plain:.2f}, "
            f"robust {robust:.2f}")


def test_the_coach_marks_still_work_alongside():
    """Voiding the bad run removes it exactly as before, robust or not; and switching robust off
    gives every piece an automatic weight of exactly 1, so the fit is the plain one."""
    squad, _, dirty, without = season(1)
    voided = dirty.copy()
    voided["weight"] = 1.0
    voided.loc[BAD_ROW, "weight"] = 0.0
    assert biggest_move(fit_learning(voided, squad), fit_learning(without, squad)) < 1e-12
    off = fit_learning(dirty, squad, robust=False)
    assert (off["checked"]["auto_weight"] == 1.0).all() and off["robust"] is False
    say("a voided run is gone entirely; robust=False leaves every weight at 1")


def test_the_robust_error_bars_still_mean_95_percent():
    """The error bars are what a coach acts on, so the robust fit must not quietly narrow them:
    over many pretend squads, the true boat-moving score should sit inside the fit's 95% range
    about 95% of the time - and as often as it does for the plain fit on the same racing."""
    inside, count = {True: 0, False: 0}, 0
    for seed in range(60):
        rng = np.random.default_rng(1000 + seed)
        squad = hidden_scores(pd.read_csv("sample_squad.csv"), rng)
        pieces = drifting_season(squad, rng, sessions=2)
        truth = squad.set_index("name")["true_boat_moving"]
        for robust in (True, False):
            found = fit_learning(pieces, squad, robust=robust)["scores"].set_index("athlete")
            inside[robust] += int(((found["boat_moving"] - truth[found.index]).abs()
                                   <= found["plus_minus"]).sum())
        count += len(found)
    robust, plain = inside[True] / count, inside[False] / count
    assert 0.92 < robust < 0.99, f"{robust:.1%} of true scores inside the robust 95% range"
    assert abs(robust - plain) < 0.02, f"robust {robust:.1%} v plain {plain:.1%}"
    say(f"true score inside the 95% range: {robust:.1%} robust, {plain:.1%} plain, {count} athletes")


def test_comparisons_mean_95_percent_without_widening_single_scores():
    """"A is quicker than B by x, give or take y" is what picks a crew, so its 95% range must hold
    the true gap 95% of the time. Figure 4's own racing (two sessions of four 4s, stroke effects
    and lane biases included), on squads figure 4 never sees: every same-side gap should be
    inside its 95% range about 95% of the time. It used to be 93%: the robust weights' own
    wobble and the noise being measured rather than known were both left out of the ranges.
    Single scores must stay honest too, not made safe by being made too wide."""
    pairs_in, pairs, scores_in, scores = 0, 0, 0, 0
    for seed in range(300):
        rng = paper.rng_for(99, seed)
        squad = paper.pretend_squad(rng)
        sessions = [paper.race([[crew_order(boat) for boat in run]
                                for run in paper.build_schedule("four 4s", squad, 8, rng)],
                               squad, rng, f"Sim {number}") for number in (1, 2)]
        learned = fit_learning(pd.concat(sessions, ignore_index=True), squad)
        truth = squad.set_index("name")["true_boat_moving"]
        split = learned["split"]
        for a, b in same_side_pairs(*paper.sides(squad)):
            gap, sd = gap_on_water(learned, split, a, b)
            true_gap = -(split[a] - split[b]) + truth[a] - truth[b]
            pairs_in += abs(gap - true_gap) <= 1.96 * sd
            pairs += 1
        found = learned["scores"].set_index("athlete")
        scores_in += int(((found["boat_moving"] - truth[found.index]).abs() <= found["plus_minus"]).sum())
        scores += len(found)
    pair_rate, score_rate = pairs_in / pairs, scores_in / scores
    assert 0.94 <= pair_rate <= 0.96, f"{pair_rate:.1%} of true gaps inside the 95% range"
    assert 0.94 <= score_rate <= 0.96, f"{score_rate:.1%} of true scores inside the 95% range"
    say(f"inside the 95% range: {pair_rate:.1%} of {pairs} same-side gaps, "
        f"{score_rate:.1%} of {scores} scores")


def test_the_error_bar_corrections_are_the_right_size():
    """The two corrections on their own: the widening for a measured noise matches Student's t
    (2.228 at 10 spare rows, 2.064 at 24, against 1.96 for a known noise), and the robust fit's
    real wobble is a few percent above what the plain formula says, never below."""
    assert abs(_t_widening(10) * 1.959964 - 2.228) < 0.003
    assert abs(_t_widening(24) * 1.959964 - 2.064) < 0.002
    assert _t_widening(1e6) < 1.0001
    for size in (1, 3, 7):
        assert 1.04 < _robust_inflation(size) < 1.12, (size, _robust_inflation(size))
    say(f"t widening at 24 spare rows {_t_widening(24):.3f}; robust inflation for 3 margins "
        f"{_robust_inflation(3):.3f}")


def test_the_weight_formula_behaves():
    """robust_weight on its own: about 1 for an ordinary miss, falling smoothly, never negative,
    and the Student-t's width comes out a bit narrower than the noise, as it should."""
    ordinary = float(robust_weight(1.0, 1))
    assert 0.9 < ordinary < 1.2
    misses = np.array([0.0, 1.0, 4.0, 25.0, 900.0])
    weights = robust_weight(misses, np.ones(5))
    assert np.all(np.diff(weights) < 0) and np.all(weights > 0)
    assert weights[-1] < 0.01, "thirty noise-widths out should keep under 1% of its say"
    assert 0.7 < _t_scale(1) < 0.85 and 0.7 < _t_scale(3) < 0.9
    say(f"weights for misses of 0, 1, 2, 5, 30 noise-widths: {np.round(weights, 3).tolist()}")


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
