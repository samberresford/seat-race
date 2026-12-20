"""
Tests for the learning model in model.py.

Run them either way:
    python tests/test_model.py
    pytest tests

Nothing here touches real athlete data: every test either makes up a squad of its own or uses
the made-up "Athlete NN" files in the repo.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)                      # the repo's own CSVs are read by name

from model import fit_learning                                            # noqa: E402
from simulate_season import (LANE_BIAS, PIECE_LENGTH, four_boat_session,  # noqa: E402
                             hidden_scores)

FIXTURES = os.path.join(HERE, "fixtures")

SAID = []


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


# ---- Making up pieces to order ---------------------------------------------------------
def fake_squad(how_many):
    """A squad where everyone has the same 2k, so the erg explains nothing and whatever the
    model finds has to come from the pieces themselves."""
    return pd.DataFrame({
        "name": [f"Athlete {i + 1:02d}" for i in range(how_many)],
        "side": ["S" if i % 2 == 0 else "B" for i in range(how_many)],
        "best_2k": ["6:30.0"] * how_many,
    })


def shuffled_pieces(squad, scores, crew_size, boats=2, pieces=24, noise=0.0, offsets=None,
                    always_boat1=None, session="Test", seed=0, length=PIECE_LENGTH):
    """A session of pieces with the crews drawn afresh each time.

    scores maps a name to the seconds per 500 m they are worth beyond their erg. Boats are timed
    separately and the margins taken from those times, so margins in the same piece share Boat 1's
    wobble, exactly as on the water. `offsets` maps a boat number to a bias in seconds that boat
    carries all session, and `always_boat1` keeps one athlete in Boat 1 for the whole session.
    """
    offsets = offsets or {}
    rng = np.random.default_rng(seed)
    names = list(squad["name"])
    rows = []
    for piece in range(1, pieces + 1):
        order = [always_boat1] if always_boat1 else []
        order += list(rng.permutation([n for n in names if n != always_boat1]))
        crews = [order[i * crew_size:(i + 1) * crew_size] for i in range(boats)]
        speed = [sum(scores.get(n, 0.0) for n in crew) / crew_size for crew in crews]
        wobble = rng.normal(0, noise / np.sqrt(2), boats) if noise else np.zeros(boats)
        times = [-speed[i] * length / 500 + wobble[i] for i in range(boats)]
        row = {"session": session, "piece": piece, "boat_class": {2: "2-", 4: "4- / 4+", 8: "8+"}[crew_size],
               "piece_length": length, "boat1": "|".join(crews[0])}
        for boat in range(2, boats + 1):
            row[f"boat{boat}" if boat > 2 else "boat2"] = "|".join(crews[boat - 1])
            row["margin" if boat == 2 else f"margin{boat}"] = (times[boat - 1] - times[0]
                                                               + offsets.get(boat, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def recovered(out, name):
    row = out["scores"].set_index("athlete").loc[name]
    return float(row["boat_moving"]), float(row["plus_minus"])


# ---- 1. The four-boat session on its own ------------------------------------------------
def test_four_boat_session_recovers_scores_and_offsets():
    """A single session of four 4s, where half of each crew rotates on every piece, never
    produces a head-to-head: the old model learned nothing at all from it. The new one fits
    all 24 margins at once and should come out close to the hidden scores, and should work out
    the lane bias each boat carried rather than assuming it away."""
    squad = pd.read_csv("sample_squad.csv")
    hidden = hidden_scores(squad, np.random.default_rng(42))
    pieces = four_boat_session(hidden, np.random.default_rng(404))

    out = fit_learning(pieces, squad)
    assert out["results_used"] == 24 and out["pieces_used"] == 8

    both = out["scores"].merge(hidden[["name", "true_boat_moving"]].rename(columns={"name": "athlete"}),
                               on="athlete")
    assert len(both) == 16
    found = np.corrcoef(both["boat_moving"], both["true_boat_moving"])[0, 1]
    assert found > 0.75, f"correlation with the hidden scores was only {found:.2f}"

    # the offsets are in seconds per 500 m; the bias was injected in seconds over the piece
    offsets = out["offsets"].set_index("boat")
    for boat, bias in LANE_BIAS.items():
        truth = bias * 500 / PIECE_LENGTH
        guess, pm = offsets.loc[boat, "offset"], offsets.loc[boat, "plus_minus"]
        assert abs(guess - truth) <= pm, f"boat {boat}: {guess:.2f} vs {truth:.2f} (+-{pm:.2f})"
    say(f"correlation {found:.2f}, every lane bias inside its 95% range")


# ---- 2. Agreement with the model this replaced ------------------------------------------
def test_agrees_with_the_old_model_on_single_swaps():
    """On the sessions the OLD model could read - two boats, one athlete swapped between
    consecutive pieces - the new fit should say much the same thing, but not the same thing
    exactly, and the test asserts agreement rather than equality on purpose.

    Why they agree: the difference between two consecutive pieces spans the same contrasts as
    fitting both pieces directly with one free offset for the session, so the two models are
    looking at the same information.

    Why they differ: consecutive differences overlap - piece 2 appears in both the 1-2 and the
    2-3 difference - so the old model counted correlated measurements as independent ones and
    weighted them wrongly. The new fit uses each piece once and weights it properly. It also
    scores athletes the old model dropped (anyone who never happened to be the single swapper),
    and those extra athletes shift everyone else a little.

    The tolerance below (0.5 s/500 on any one athlete, 0.25 s/500 root-mean-square) is a third
    of the 1.5 s/500 prior spread, and far inside the +-1.4 s/500 error bars both models report:
    it says the two never disagree by anything a coach could act on. The fixtures are frozen:
    legacy_scores.csv is the old model's output, taken from model.py at commit 11fb456 before
    this change, on single_swap_pieces.csv, which is the pretend season as it stood then.
    """
    squad = pd.read_csv("sample_squad.csv")
    pieces = pd.read_csv(os.path.join(FIXTURES, "single_swap_pieces.csv"))
    legacy = pd.read_csv(os.path.join(FIXTURES, "legacy_scores.csv"))

    new = fit_learning(pieces, squad)["scores"]
    both = new.merge(legacy, on="athlete", suffixes=("_new", "_old"))
    assert len(both) == len(legacy), "the new fit should score everyone the old one did"

    gap = both["boat_moving_new"] - both["boat_moving_old"]
    assert gap.abs().max() < 0.5, f"worst disagreement {gap.abs().max():.2f} s/500"
    assert np.sqrt((gap ** 2).mean()) < 0.25

    ranks_new, ranks_old = both["boat_moving_new"].rank(), both["boat_moving_old"].rank()
    order = np.corrcoef(ranks_new, ranks_old)[0, 1]
    assert order > 0.95, f"the two orders only agree to {order:.2f}"
    assert (ranks_new - ranks_old).abs().max() <= 3, "somebody moved a long way up or down"
    top_new = set(new.head(3)["athlete"])
    assert top_new == set(legacy.head(3)["athlete"]), "the top three should be the same three"
    say(f"worst gap {gap.abs().max():.2f} s/500, rms {np.sqrt((gap ** 2).mean()):.2f}, "
        f"rank agreement {order:.3f}")


# ---- 3. Boat classes land on one scale ---------------------------------------------------
def test_an_athlete_is_worth_the_same_in_fours_and_eights():
    """Someone worth 1.2 s/500 should score 1.2 whether they were measured in 4s or in 8s.
    In a four they are a quarter of the boat and in an eight an eighth, so the raw margins are
    half the size in the eight; dividing by the crew size is what puts both on one scale.

    The made-up scores add up to zero on purpose. A piece only ever shows the difference between
    two crews, so nothing in the pieces says where zero is, and the model settles it by pulling
    the scores towards the average of the squad it is given - the same as the old model did."""
    worth = 1.2
    found = {}
    for crew_size in (4, 8):
        squad = fake_squad(crew_size * 2)
        # one athlete as much above the squad as another is below it: pieces only ever show
        # differences between athletes, so the scores are pinned to the average of the group
        scores = {"Athlete 01": worth, "Athlete 02": -worth}
        # 48 pieces either way: an eight has twice as many athletes to tell apart as a four,
        # so it needs more pieces before anybody is pinned down, and a short session in 8s would
        # fail this test for want of data rather than for anything to do with crew size
        pieces = shuffled_pieces(squad, scores, crew_size, pieces=48, seed=7)
        found[crew_size] = recovered(fit_learning(pieces, squad), "Athlete 01")[0]
    for crew_size, guess in found.items():
        assert abs(guess - worth) < 0.05, f"in {crew_size}s: {guess:.3f}, should be {worth}"
    assert abs(found[4] - found[8]) < 0.05
    say(f"fours {found[4]:.3f}, eights {found[8]:.3f}, truth {worth}")


# ---- 4. The offsets soak up lane bias ----------------------------------------------------
def test_a_lane_bias_moves_nobody():
    """Adding the same number of seconds to every margin in a session is exactly what a bad lane,
    a heavy cox or a strong stream does. The session's offset should take all of it, leaving every
    athlete's score untouched. This is the job the old model did by subtracting one piece from
    the next, and the reason it had to throw away pieces where the lanes changed."""
    squad = pd.read_csv("sample_squad.csv")
    pieces = pd.read_csv(os.path.join(FIXTURES, "single_swap_pieces.csv"))
    before = fit_learning(pieces, squad)["scores"].set_index("athlete")["boat_moving"]

    biased = pieces.copy()
    biased.loc[biased["session"] == "Sim 3", "margin"] += 8.0      # a huge bias, all one session
    after = fit_learning(biased, squad)["scores"].set_index("athlete")["boat_moving"]

    moved = (after - before).abs().max()
    assert moved < 1e-6, f"a pure lane bias moved somebody by {moved:.4f} s/500"
    say(f"8 s of lane bias moved the biggest score by {moved:.2e} s/500")


# ---- 5. No free lunch ---------------------------------------------------------------------
def test_an_athlete_who_never_moves_boat_gets_no_score():
    """Somebody who sits in Boat 1 all session, however good they are, cannot be measured: their
    contribution is the same in every piece, so it is indistinguishable from that boat's offset.
    The model should say 0 with a wide range, not a confident number, while the athletes who did
    move around still come out right."""
    squad = fake_squad(8)
    scores = {"Athlete 01": 2.0, "Athlete 03": 1.0, "Athlete 05": -1.0}
    pieces = shuffled_pieces(squad, scores, crew_size=4, pieces=24, noise=0.4,
                             always_boat1="Athlete 01", seed=11)
    out = fit_learning(pieces, squad)

    stuck, stuck_pm = recovered(out, "Athlete 01")
    assert abs(stuck) < 0.3, f"gave an unmeasurable athlete a score of {stuck:.2f}"
    assert stuck_pm > 2.5, f"claimed to know it to +-{stuck_pm:.2f}"
    # and the people who did move between boats are still found, and found more tightly
    for name, truth in [("Athlete 03", 1.0), ("Athlete 05", -1.0)]:
        guess, pm = recovered(out, name)
        assert abs(guess - truth) < 0.5, f"{name}: {guess:.2f}, should be about {truth}"
        assert pm < stuck_pm, f"{name} should be pinned down better than the athlete who never moved"
    say(f"stuck athlete {stuck:+.2f} +-{stuck_pm:.2f} against a true 2.0; movers found to +-0.5")


# ---- 6. The noise it measures is the noise that is there -----------------------------------
def test_the_noise_estimate_is_about_right():
    """The model works out for itself how much a single timed margin wobbles, and every error bar
    rests on that number. Given margins built with a known wobble it should find it to within
    about a fifth."""
    squad = fake_squad(8)
    scores = dict(zip(squad["name"], [2.0, -1.5, 1.0, 0.5, -0.5, -1.0, 1.5, -2.0]))
    for truth in (0.3, 0.8):
        pieces = shuffled_pieces(squad, scores, crew_size=4, pieces=80, noise=truth, seed=3)
        found = fit_learning(pieces, squad)["noise"]
        assert abs(found - truth) < 0.2 * truth + 0.05, f"wobble {truth}: measured {found:.3f}"
    say("measured the injected wobble to within a fifth at both 0.3 s and 0.8 s")


# ---- 7. Three boats ----------------------------------------------------------------------
def test_three_boats_in_a_piece():
    """Three boats give two margins per piece, both measured against Boat 1, so they share Boat 1's
    timing wobble and are correlated by a half - the 2x2 version of the block the model whitens.
    Each boat also carries its own lane bias, which the model has to find for itself."""
    squad = fake_squad(12)                                   # three 4s
    worth = [2.0, -1.0, 1.5, 0.5, -2.0, 1.0, -0.5, -1.5, 0.0, 1.25, -1.25, 0.0]
    assert abs(sum(worth)) < 1e-9, "the made-up scores must average zero (see the crew-size test)"
    scores = dict(zip(squad["name"], worth))
    bias = {2: 0.8, 3: -1.2}
    pieces = shuffled_pieces(squad, scores, crew_size=4, boats=3, pieces=30, noise=0.4,
                             offsets=bias, seed=5)
    out = fit_learning(pieces, squad)
    assert out["results_used"] == 60 and out["pieces_used"] == 30, "two margins from every piece"

    both = out["scores"].merge(pd.DataFrame({"athlete": squad["name"], "true": worth}), on="athlete")
    found = np.corrcoef(both["boat_moving"], both["true"])[0, 1]
    assert found > 0.9, f"correlation with the made-up scores was only {found:.2f}"

    offsets = out["offsets"].set_index("boat")
    for boat, seconds in bias.items():
        truth = seconds * 500 / PIECE_LENGTH
        guess, pm = offsets.loc[boat, "offset"], offsets.loc[boat, "plus_minus"]
        assert abs(guess - truth) <= pm, f"boat {boat}: {guess:.2f} vs {truth:.2f} (+-{pm:.2f})"
    say(f"correlation {found:.2f} from 60 margins, both lane biases inside their 95% ranges")


# ---- 8. Eights ------------------------------------------------------------------------------
def test_an_eight_is_scored_on_the_same_scale():
    """A piece recorded as an 8+ has eight seats, so one athlete is an eighth of the boat and the
    margins are correspondingly small. Someone worth 2 s/500 should still come out at about 2.

    The sharp check is at the end: feeding the very same margins back in labelled as a four, which
    is the mistake a coach could make on the Enter Piece page, should roughly halve every score,
    because the only thing that changed is the crew size the margins are divided by.

    Note for anyone extending this: the error bars do NOT come out wider in an eight than in a four
    over the same pieces, which is the opposite of what you might expect. Most of the +- on a single
    score is the one thing the pieces can never show - how quick the squad is on average - and that
    part shrinks as the squad grows. It cancels when two athletes are compared with each other."""
    squad = fake_squad(16)                                   # two 8s
    worth = [2.0, -2.0, 1.0, -1.0, 1.5, -1.5, 0.5, -0.5,
             0.75, -0.75, 1.25, -1.25, 0.25, -0.25, 0.0, 0.0]
    scores = dict(zip(squad["name"], worth))
    pieces = shuffled_pieces(squad, scores, crew_size=8, pieces=60, noise=0.4, seed=9)
    assert (pieces["boat_class"] == "8+").all()
    out = fit_learning(pieces, squad)

    both = out["scores"].merge(pd.DataFrame({"athlete": squad["name"], "true": worth}), on="athlete")
    found = np.corrcoef(both["boat_moving"], both["true"])[0, 1]
    assert found > 0.8, f"correlation with the made-up scores was only {found:.2f}"
    best, best_pm = recovered(out, "Athlete 01")
    assert abs(best - 2.0) < 0.6, f"the best athlete came out at {best:.2f}, not about 2.0"

    mislabelled = pieces.copy()
    mislabelled["boat_class"] = "4- / 4+"
    as_a_four = recovered(fit_learning(mislabelled, squad), "Athlete 01")[0]
    assert abs(as_a_four - best / 2) < 0.15 * best, \
        f"calling the same margins a four gave {as_a_four:.2f}, not about half of {best:.2f}"
    say(f"best athlete {best:+.2f} +-{best_pm:.2f} against a true 2.0, correlation {found:.2f}; "
        f"the same margins called a four give {as_a_four:+.2f}, half as much")


# ---- 9. A remembered margin says the same as the pieces it came from --------------------
SWAP_LENGTH = 1250
SWAP_CLASS = "4- / 4+"


def eight_rowers():
    """Eight athletes with eight different 2ks, so the erg column is doing real work and the
    checks below are not passing by accident on a column of zeros."""
    return pd.DataFrame({
        "name": [f"Athlete {i:02d}" for i in range(1, 9)],
        "side": ["S", "B"] * 4,
        "best_2k": ["6:22.8", "6:08.5", "6:31.0", "6:10.5",
                    "6:45.2", "6:18.9", "6:05.4", "6:38.1"],
    })


def one_swap_raced(m1, m2):
    """The two pieces of a seat race: Athlete 03 and Athlete 07 trade boats between them.

    Neither of them strokes, and the strokes never move, so no stroke effect can be told apart
    here - which keeps this about the swap and nothing else.
    """
    return pd.DataFrame([
        {"session": "Sat", "piece": 1, "boat_class": SWAP_CLASS, "piece_length": SWAP_LENGTH,
         "boat1": "Athlete 01|Athlete 02|Athlete 03|Athlete 04",
         "boat2": "Athlete 05|Athlete 06|Athlete 07|Athlete 08", "margin": m1, "lane1": "stroke"},
        {"session": "Sat", "piece": 2, "boat_class": SWAP_CLASS, "piece_length": SWAP_LENGTH,
         "boat1": "Athlete 01|Athlete 02|Athlete 07|Athlete 04",
         "boat2": "Athlete 05|Athlete 06|Athlete 03|Athlete 08", "margin": m2, "lane1": "stroke"},
    ])


def remembered(winner, loser, margin, weight=None, how_many=1):
    """The same race as all that is left of it years later: who won, who lost, and by how much."""
    return pd.DataFrame([{"session": "Sat", "boat_class": SWAP_CLASS,
                          "piece_length": SWAP_LENGTH, "winner": winner, "loser": loser,
                          "margin": margin, "weight": weight}] * how_many)


def test_a_margin_only_result_matches_the_pieces_it_came_from():
    """The point of the whole margin-only path: entering a seat race as "A beat B by 6.5 s"
    must give exactly what entering both timed pieces gives.

    Why it can: two pieces in the same boats and the same lanes share one offset, and that
    offset is free - no prior pulls on it. Fitting it and then throwing it away leaves exactly
    one thing the two pieces had to say, the change in the margin, which is what the remembered
    result is. So the information is the same information, not merely a similar amount of it,
    and the test asserts equality to twelve decimal places rather than a tolerance.

    Two things the halving has to get right, and this test would catch either going wrong.
    A swap moves the faster athlete INTO one boat and OUT of the other, so the gap between the
    boats changes by twice what the two athletes differ by: forget the /2 and every score here
    doubles. And the remembered margin is a DIFFERENCE of two timed margins, so it carries two
    margins' worth of wobble: forget that and the error bars come out too narrow by sqrt(2).
    """
    squad = eight_rowers()
    m1, m2 = 4.0, -2.5                      # Boat 1 ahead by 4.0 s, then 2.5 s behind
    gap_change = m1 - m2                    # 6.5 s: Athlete 03 is the quicker of the two

    # robust=False: the identity is about the plain fit. The robust one weighs each piece by how
    # far it misses, and two timed pieces can't be weighed exactly as the single result they make.
    from_pieces = fit_learning(one_swap_raced(m1, m2), squad, robust=False)
    from_margin = fit_learning(pd.DataFrame(), squad, robust=False,
                               margins=remembered("Athlete 03", "Athlete 07", gap_change))

    assert from_pieces["pieces_used"] == 2 and from_pieces["margins_used"] == 0
    assert from_margin["pieces_used"] == 0 and from_margin["margins_used"] == 1

    for name in ("Athlete 03", "Athlete 07"):
        piece_score, piece_pm = recovered(from_pieces, name)
        margin_score, margin_pm = recovered(from_margin, name)
        assert abs(piece_score - margin_score) < 1e-12, \
            f"{name}: {piece_score:.6f} from the pieces, {margin_score:.6f} from the margin"
        assert abs(piece_pm - margin_pm) < 1e-12, \
            f"{name}: +-{piece_pm:.6f} from the pieces, +-{margin_pm:.6f} from the margin"
    assert abs(from_pieces["erg_weight"] - from_margin["erg_weight"]) < 1e-9

    # the race was won, and by the athlete the margin named
    quicker = recovered(from_margin, "Athlete 03")[0]
    assert quicker > 0 and recovered(from_margin, "Athlete 07")[0] < 0

    # and the six who sat still in both boats learn nothing: whatever they contributed was the
    # same in both pieces, so the boat's own offset could have been it instead
    sat_still = [f"Athlete {i:02d}" for i in (1, 2, 4, 5, 6, 8)]
    for name in sat_still:
        score, pm = recovered(from_pieces, name)
        assert abs(score) < 1e-9, f"{name} never moved boat but scored {score:.3f}"
        assert abs(pm - 1.96 * 1.5) < 1e-9, f"{name} should be left at the prior, got +-{pm:.3f}"
    say(f"both ways give {quicker:+.9f} s/500 for the quicker athlete, same to 1e-12")


# ---- 10. A result the coach only half believes counts half -------------------------------
def test_a_half_weight_result_counts_half():
    """A run with an odd time is still evidence, just not a whole piece of it. Weight 0.5 says
    so, and "half" has to mean something exact: one full-weight result must come out identical
    to the same result entered twice at half weight, because halving the weight halves what the
    row adds to the fit. On its own a half-weight result moves a score less and leaves a wider
    range than a full one - it is believed less, not believed differently."""
    squad = eight_rowers()
    # robust=False: this pins down what the coach's own weight means, with no automatic weight on top
    full = fit_learning(pd.DataFrame(), squad, robust=False,
                        margins=remembered("Athlete 03", "Athlete 07", 6.5))
    twice_at_half = fit_learning(pd.DataFrame(), squad, robust=False,
                                 margins=remembered("Athlete 03", "Athlete 07", 6.5,
                                                    weight=0.5, how_many=2))
    once_at_half = fit_learning(pd.DataFrame(), squad, robust=False,
                                margins=remembered("Athlete 03", "Athlete 07", 6.5, weight=0.5))

    whole, whole_pm = recovered(full, "Athlete 03")
    doubled, doubled_pm = recovered(twice_at_half, "Athlete 03")
    assert abs(whole - doubled) < 1e-12 and abs(whole_pm - doubled_pm) < 1e-12, \
        "two half-weight results should add up to exactly one full-weight one"

    part, part_pm = recovered(once_at_half, "Athlete 03")
    assert 0 < part < whole, f"half weight gave {part:.3f}, which is not inside 0 and {whole:.3f}"
    assert part_pm > whole_pm, "half the evidence should leave a wider range, not a narrower one"
    say(f"full {whole:+.3f} +-{whole_pm:.3f}, half {part:+.3f} +-{part_pm:.3f}, "
        f"two halves {doubled:+.3f}")


# ---- 11. A void run is not a run ----------------------------------------------------------
def test_a_void_piece_is_ignored_completely():
    """A piece marked void - a timer that failed, a boat that stopped - carries a number that is
    not a margin. Weight 0 throws it away, and throwing it away has to be total: a wild margin
    on a void piece must not move anybody by so much as a thousandth."""
    squad = eight_rowers()
    raced = one_swap_raced(4.0, -2.5)
    before = fit_learning(raced, squad)

    nonsense = pd.DataFrame([{
        "session": "Sat", "piece": 3, "boat_class": SWAP_CLASS, "piece_length": SWAP_LENGTH,
        "boat1": "Athlete 01|Athlete 03|Athlete 02|Athlete 04",
        "boat2": "Athlete 05|Athlete 07|Athlete 06|Athlete 08",
        "margin": 99.0, "lane1": "stroke", "weight": 0}])
    after = fit_learning(pd.concat([raced, nonsense], ignore_index=True), squad)

    assert after["pieces_used"] == before["pieces_used"] == 2, "the void piece was counted"
    moved = (after["scores"].set_index("athlete")["boat_moving"]
             - before["scores"].set_index("athlete")["boat_moving"]).abs().max()
    assert moved < 1e-12, f"a void piece moved somebody by {moved:.4f} s/500"
    say(f"a void piece with a 99 s margin moved the biggest score by {moved:.1e} s/500")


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
