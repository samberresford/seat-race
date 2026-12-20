"""
Tests for "how sure are we?": the chance one athlete is quicker than another, how much more
racing it would take to be sure, and the session designer favouring the calls that need it.

Run them either way:
    python tests/test_uncertainty.py
    pytest tests

Nothing here touches real athlete data: the squad is the made-up "Athlete NN" file in the repo
and the racing is its pretend season (sim_pieces.csv).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from model import (chance_faster, describe_confidence, design, difference_sd, fit_learning,  # noqa: E402
                   gap_on_water, read_blocks, schedule_covariance, show_chance, to_seconds)
from session_design import (crew_order, design_session, need_priorities, pieces_needed,  # noqa: E402
                            rotation_roster, rotation_schedule, same_side_pairs)

SAID = []


def say(text):
    SAID.append(text)


FOURS = "4- / 4+"
NO_MARGINS = pd.DataFrame(columns=["session"])


def season():
    squad = pd.read_csv("sample_squad.csv")
    pieces = pd.read_csv("sim_pieces.csv")
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    return squad, pieces, split, fit_learning(pieces, squad)


def close_pair(learned, split, side_names):
    """The same-side pair the model is least sure about, so the probability is well away from 0 and 1."""
    pairs = [(a, b) for i, a in enumerate(side_names) for b in side_names[i + 1:]]
    return min(pairs, key=lambda pair: abs(chance_faster(learned, split, *pair) - 0.5))


def test_chance_faster_agrees_with_drawing_from_the_fit():
    """The probability must be what you get by drawing many possible worlds from the fit's own
    covariance and counting how often A really is quicker. If the erg weight or the correlation
    between two athletes' scores were left out, this would drift away from the count."""
    squad, pieces, split, learned = season()
    names = sorted(squad[squad["side"] == "S"]["name"])
    a, b = close_pair(learned, split, names)
    at, rng = learned["at"], np.random.default_rng(7)
    draws = rng.multivariate_normal(learned["coef"], learned["cov"], size=200_000)
    quicker = -draws[:, 0] * (split[a] - split[b]) + draws[:, at[a]] - draws[:, at[b]]
    counted = float((quicker > 0).mean())
    worked = chance_faster(learned, split, a, b)
    assert 0.1 < worked < 0.9, "pick a pair that isn't already settled or the check proves nothing"
    assert abs(worked - counted) < 0.01, f"formula {worked:.3f} vs simulated {counted:.3f}"
    say(f"{a} v {b}: {worked:.1%} by formula, {counted:.1%} counted from 200,000 draws")


def test_the_two_directions_add_to_one_and_a_pair_with_itself_is_a_toss_up():
    squad, pieces, split, learned = season()
    a, b = sorted(squad["name"])[:2]
    assert abs(chance_faster(learned, split, a, b) + chance_faster(learned, split, b, a) - 1) < 1e-12
    assert abs(chance_faster(learned, split, a, a) - 0.5) < 1e-12
    say("P(A quicker) + P(B quicker) = 1, and an athlete against themselves is 50%")


def test_correlation_changes_the_answer():
    """Two athletes' scores are not independent, so the right standard deviation is NOT the
    two error bars added in quadrature. The old Selection page did add them; this pins down that
    the full covariance gives something different and that it is the one the Monte Carlo agrees with."""
    squad, pieces, split, learned = season()
    cov, at = learned["cov"], learned["at"]
    differs = 0
    names = sorted(squad["name"])
    for a in names:
        for b in names:
            if a < b:
                naive = np.sqrt(cov[at[a], at[a]] + cov[at[b], at[b]])
                if abs(difference_sd(cov, at, split, a, b) - naive) > 0.02:
                    differs += 1
    assert differs > 10, "the correlations should matter for a lot of pairs"
    say(f"{differs} of 120 pairs have a standard deviation that differs from the independent sum by over 0.02 s/500")


def test_before_any_racing_it_is_the_erg_order_with_a_lot_of_doubt():
    squad, pieces, split, _ = season()
    ranked = sorted(split, key=split.get)                    # lowest split = fastest erg
    quick, slow = ranked[0], ranked[-1]
    p = chance_faster(None, split, quick, slow)
    assert 0.5 < p < 0.99, f"erg order should lean the right way without being certain: {p:.3f}"
    mean, sd = gap_on_water(None, split, quick, slow)
    assert mean > 0 and sd > 1.5
    say(f"fastest erg v slowest, no racing: {p:.0%}")


def test_someone_with_no_usable_pieces_gets_the_prior_not_a_crash():
    squad, pieces, split, learned = season()
    only_first = pieces[pieces["session"] == "Sim 1"]
    thin = fit_learning(only_first, squad)
    unseen = [n for n in squad["name"] if n not in thin["at"]]
    assert unseen, "the first session should leave somebody out"
    seen = next(iter(thin["at"]))
    mean, sd = gap_on_water(thin, split, seen, unseen[0])
    assert sd >= 1.5 and 0 < chance_faster(thin, split, seen, unseen[0]) < 1
    say(f"{len(unseen)} athletes with no piece in the fit are treated at the prior's spread")


def test_percentages_are_worded_for_a_coach():
    assert show_chance(0.9999) == ">99%" and show_chance(0.0001) == "<1%" and show_chance(0.6) == "60%"
    assert "toss-up" in describe_confidence(0.52) and "toss-up" in describe_confidence(0.48)
    assert "1 time in 3" in describe_confidence(0.67) or "1 time in 2" in describe_confidence(0.67)
    assert "1 time in 20" in describe_confidence(0.95)
    assert "less than 1 time in 100" in describe_confidence(0.999)
    say("60% reads as a lean; 95% as 'wrong about 1 time in 20'")


# ---- Pieces still needed ----------------------------------------------------------------------
def near_cut(squad, learned, split):
    """Adjacent same-side pairs around the cut, the way the Selection page picks them."""
    side = sorted(squad[squad["side"] == "S"]["name"], key=lambda n: -(-learned["erg_weight"] * split[n]
                  + learned["scores"].set_index("athlete")["boat_moving"].get(n, 0.0)))
    pairs = [(side[i], side[i + 1]) for i in range(1, 6)]
    closeness = {n: abs(i + 1 - 4.5) for i, n in enumerate(side)}
    return pairs, closeness


def test_more_racing_only_ever_narrows_the_doubt():
    """Adding pieces on top of what's rowed can only add information, so the standard deviation of
    any comparison can only fall. If it ever rose, the planned pieces were being built wrongly."""
    squad, pieces, split, learned = season()
    pairs, closeness = near_cut(squad, learned, split)
    roster = rotation_roster(squad, pairs, closeness)
    schedule = rotation_schedule(roster[0], roster[1], 4, 4, 16, np.random.default_rng(3))
    crews = [[crew_order(b) for b in run] for run in schedule]
    old = learned["blocks"]          # the rowed pieces as the fit weighed them, robust weights included
    last = None
    for k in (0, 4, 8, 16):
        if k == 0:
            cov, at = learned["cov"], learned["at"]
        else:
            cov, at = schedule_covariance(crews[:k], squad, FOURS, 1000, noise=learned["noise"],
                                          already=old, session_length=8)
        spread = [difference_sd(cov, at, split, *pair) for pair in pairs]
        if last is not None:
            assert all(now <= before + 1e-9 for now, before in zip(spread, last)), (k, spread, last)
        last = spread
    say("the doubt on every close call falls (or holds) as 4, 8 and 16 pieces are added")


def test_already_rowed_pieces_enter_the_same_equations_as_the_fit():
    """schedule_covariance(planned, already=earlier) must be the covariance the fit would have
    if the planned pieces were the last session rowed - otherwise the planner is quietly pricing
    a different model from the one that ranks athletes."""
    squad, pieces, split, learned = season()
    last = pieces[pieces["session"] == "Sim 7"]
    earlier = pieces[pieces["session"] != "Sim 7"]
    schedule = [[b.split("|") for b in (r.boat1, r.boat2, r.boat3, r.boat4)] for r in last.itertuples()]
    cov, at = schedule_covariance(schedule, squad, FOURS, 1000, noise=0.5, already=(earlier, NO_MARGINS, None))
    built = design(read_blocks(pieces, NO_MARGINS, split)[0], split)
    direct = np.linalg.inv(built["X"].T @ built["X"] / 0.25 + np.diag(built["precision"]))
    for a, b in (("Athlete 01", "Athlete 02"), ("Athlete 03", "Athlete 03"), ("Athlete 05", "Athlete 09")):
        assert abs(cov[at[a], at[b]] - direct[built["at"][a], built["at"][b]]) < 1e-9
    say("covariance from 'already' + planned equals the covariance of the combined data")


def test_a_settled_pair_needs_nothing_and_a_tie_is_called_too_close():
    squad, pieces, split, learned = season()
    ordered = sorted(squad[squad["side"] == "S"]["name"], key=lambda n: -(-learned["erg_weight"] * split[n]
                     + learned["scores"].set_index("athlete")["boat_moving"].get(n, 0.0)))
    settled = (ordered[0], ordered[-1])                            # best v worst: miles apart
    tie = close_pair(learned, split, ordered)
    pairs = [settled, tie]
    roster = rotation_roster(squad, pairs, {n: i for i, n in enumerate(ordered)})
    out = pieces_needed(learned, pieces, NO_MARGINS, squad, pairs, roster)
    assert out[settled]["pieces"] == 0 and out[settled]["sure_now"] > 0.9
    assert out[tie]["pieces"] is None or out[tie]["pieces"] > 0
    assert out[tie]["sure_now"] < 0.9
    say(f"{settled[0]} v {settled[1]}: {out[settled]['sure_now']:.1%} sure, 0 pieces; "
        f"{tie[0]} v {tie[1]}: {out[tie]['sure_now']:.0%} sure, "
        f"{'too close to call' if out[tie]['pieces'] is None else str(out[tie]['pieces']) + ' pieces'}")


def test_the_pieces_it_asks_for_really_do_get_the_pair_to_90_percent():
    """Take a pair the model is moderately unsure about, ask how many pieces it needs, then add
    exactly that many (to the same seeded rotations) and check the comparison really is 90% sure
    for most of them. This is what the number is a promise of. It uses only the first three
    pretend sessions: with the whole season every pair is either settled or a true tie."""
    squad, pieces, split, _ = season()
    early = pieces[pieces["session"].isin(["Sim 1", "Sim 2", "Sim 3"])]
    learned = fit_learning(early, squad)
    found = None
    for side in "SB":
        names = sorted(squad[squad["side"] == side]["name"])
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if 0.6 < chance_faster(learned, split, a, b) < 0.9 and found is None:
                    out = pieces_needed(learned, early, NO_MARGINS, squad, [(a, b)],
                                        rotation_roster(squad, [(a, b)], {}), seeds=(1, 2, 3))
                    if out[(a, b)]["pieces"]:
                        found = (a, b, out[(a, b)])
    assert found, "three sessions of the made-up season should leave a pair that more racing settles"
    a, b, info = found
    roster = rotation_roster(squad, [(a, b)], {})
    old = read_blocks(early, NO_MARGINS, split)[0]
    sure = 0
    for seed in (1, 2, 3):
        schedule = rotation_schedule(roster[0], roster[1], len(roster[0]) // 2, 4, 32, np.random.default_rng(seed))
        crews = [[crew_order(boat) for boat in run] for run in schedule]
        cov, at = schedule_covariance(crews[:info["pieces"]], squad, FOURS, 1000, noise=learned["noise"],
                                      already=old, session_length=8)
        sure += abs(info["gap"]) / difference_sd(cov, at, split, a, b) >= 1.2815
    assert sure >= 2, f"only {sure} of 3 rotations got there with the promised {info['pieces']} pieces"
    say(f"{a} v {b}: {info['sure_now']:.0%} now; {info['pieces']} more pieces promised, "
        f"and {sure} of 3 seeded rotations reach 90% with exactly that many")


# ---- Feeding the session designer ----------------------------------------------------------------
def sides_of(squad):
    return (sorted(squad[squad["side"] == "S"]["name"]), sorted(squad[squad["side"] == "B"]["name"]))


def test_no_priorities_changes_nothing():
    squad = pd.read_csv("sample_squad.csv")
    s, b = sides_of(squad)
    plain = design_session(squad, s, b, 4, FOURS, 1000, candidates=60, baselines=5, seed=11)
    empty = design_session(squad, s, b, 4, FOURS, 1000, candidates=60, baselines=5, seed=11, priorities={})
    assert plain["schedule"] == empty["schedule"] and plain["mean_pm"] == empty["mean_pm"]
    say("an empty priorities list gives the identical session")


def test_priorities_pull_the_session_towards_the_pair_that_needs_racing():
    squad = pd.read_csv("sample_squad.csv")
    s, b = sides_of(squad)
    pair = (s[2], s[5])
    kw = dict(candidates=300, baselines=5, seed=11)
    plain = design_session(squad, s, b, 4, FOURS, 1000, **kw)
    favoured = design_session(squad, s, b, 4, FOURS, 1000, priorities={pair: 50.0}, **kw)
    key = tuple(sorted(pair))
    got = lambda out: out["spread"].get(pair, out["spread"].get(key[::-1]))
    assert got(favoured) <= got(plain) + 1e-12
    assert favoured["mean_pm"] >= plain["mean_pm"] - 1e-12, "the plain average can't beat the plain optimum"
    say(f"{pair[0]} v {pair[1]}: ±{got(plain):.2f} unfavoured, ±{got(favoured):.2f} favoured "
        f"(average over all pairs {plain['mean_pm']:.2f} -> {favoured['mean_pm']:.2f})")


def test_need_priorities_weights_the_unsettled_pairs_most():
    needed = {("A", "B"): {"pieces": 0}, ("C", "D"): {"pieces": 8}, ("E", "F"): {"pieces": None}}
    extra = need_priorities(needed)
    assert ("A", "B") not in extra
    assert 0 < extra[("C", "D")] < extra[("E", "F")] == 4.0
    say("settled pairs get no extra weight; too-close pairs get the most")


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
