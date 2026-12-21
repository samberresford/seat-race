"""
Tests for turning several erg tests into one estimated 2k (ergs.py), and for how that estimate's
doubt widens an athlete's starting range in the model.

Run them either way:
    python tests/test_ergs.py
    pytest tests

Everything here is made up: the "Athlete NN" squad file in the repo and its pretend season.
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

from ergs import (CONVERSIONS, athlete_erg, erg_doubts, erg_splits, split_from_30r20,  # noqa: E402
                  split_from_5k, time_seconds)
from model import TECH_SPREAD, design, difference_sd, fit_learning, read_blocks  # noqa: E402

SAID = []


def say(text):
    SAID.append(text)


def test_conversions_match_hand_worked_examples():
    """5k of 17:12.0: split 103.2 s/500; 2.5x the distance is log2(2.5) = 1.3219 doublings, at
    5 s/500 each 6.61 s/500, so the 2k split is 96.59 s/500, a 6:26.4 2k.
    30r20 of 8000 m: split 1800 x 500 / 8000 = 112.5 s/500, minus 15 = 97.5 s/500, a 6:30.0 2k."""
    assert abs(split_from_5k(time_seconds("17:12.0")) - 96.590) < 0.001
    assert abs(split_from_30r20(8000) - 97.5) < 1e-9
    assert time_seconds("6:22.8") == 382.8 and time_seconds("1:05:12") == 3912
    assert time_seconds("") is None and time_seconds(float("nan")) is None
    split, source, extra = athlete_erg({"best_5k": "17:12.0"})
    assert source == "5k" and extra == CONVERSIONS["5k"] and abs(split * 4 - 386.36) < 0.01
    say(f"17:12.0 5k -> {split * 4:.1f} s 2k; 8000 m 30r20 -> {split_from_30r20(8000) * 4:.1f} s 2k")


def test_the_most_reliable_test_is_used():
    both = {"best_2k": "6:30.0", "best_5k": "17:00.0", "best_30r20": 8200}
    assert athlete_erg(both)[1] == "2k", "with no dates a real 2k wins"
    recent_2k = dict(both, date_2k="2026-08-01", date_5k="2026-10-01")
    assert athlete_erg(recent_2k)[1] == "2k", "a 2k two months older still beats a converted 5k"
    stale_2k = dict(both, date_2k="2026-01-01", date_5k="2026-10-01")
    split, source, extra = athlete_erg(stale_2k)
    assert source == "5k" and extra == CONVERSIONS["5k"], (source, extra)
    _, _, doubt_2k = athlete_erg(dict(recent_2k))
    assert 0 < doubt_2k < CONVERSIONS["5k"], "an older 2k picks up some doubt for its age"
    assert athlete_erg({"best_30r20": 8100})[1] == "30r20"
    assert athlete_erg({"peak_power": 900}) == (None, None, None), "peak power is not used"


def test_a_converted_erg_gets_a_wider_starting_range():
    """Two otherwise identical athletes, one with a 2k and one with only a 5k that converts to
    the same split: the 5k athlete's prior is wider, in the design and in the fit's 95% range,
    and so is a comparison involving them before they have raced."""
    squad = pd.read_csv("sample_squad.csv")
    pieces = pd.read_csv("sim_pieces.csv")
    a, b = "Athlete 01", "Athlete 03"
    real = squad.copy()
    swapped = squad.copy()
    split_b = time_seconds(squad.loc[squad["name"] == b, "best_2k"].iloc[0]) / 4
    five_k = (split_b + 5 * math.log2(2.5)) * 10                 # a 5k that converts back exactly
    swapped.loc[swapped["name"] == b, "best_2k"] = None
    swapped.loc[swapped["name"] == b, "best_5k"] = f"{int(five_k // 60)}:{five_k % 60:06.3f}"
    assert abs(erg_splits(swapped)[b] - split_b) < 1e-3          # the 5k is typed to a thousandth
    assert erg_doubts(swapped) == {b: CONVERSIONS["5k"]}

    blocks = read_blocks(pieces, None, erg_splits(swapped))[0]
    built = design(blocks, erg_splits(swapped), extra=erg_doubts(swapped))
    precision = dict(zip(built["names"], built["precision"][1:1 + len(built["names"])]))
    assert abs(1 / precision[a] - TECH_SPREAD ** 2) < 1e-12
    assert abs(1 / precision[b] - (TECH_SPREAD ** 2 + CONVERSIONS["5k"] ** 2)) < 1e-12

    pm = lambda fit, n: float(fit["scores"].set_index("athlete").loc[n, "plus_minus"])
    with_2k, with_5k = fit_learning(pieces, real), fit_learning(pieces, swapped)
    assert pm(with_5k, b) > pm(with_2k, b), (pm(with_5k, b), pm(with_2k, b))
    # someone who hasn't raced yet: a comparison with them is wider too when their erg is converted
    split = dict(erg_splits(real), **{"Athlete 99": 97.0})
    narrow = difference_sd(with_2k["cov"], with_2k["at"], split, a, "Athlete 99")
    wide = difference_sd(with_2k["cov"], with_2k["at"], split, a, "Athlete 99",
                         extra={"Athlete 99": CONVERSIONS["30r20"]})
    assert wide > narrow, (wide, narrow)
    say(f"{b}'s 95% range: +/-{pm(with_2k, b):.2f} with a 2k, +/-{pm(with_5k, b):.2f} with only a 5k; "
        f"an unraced comparison +/-{1.96 * narrow:.2f} -> +/-{1.96 * wide:.2f} with a 30r20")


def test_an_old_squad_file_with_only_best_2k_behaves_as_before():
    """A squad file from before: only name, side, best_2k and coach_rank. Every split is exactly
    the 2k / 4 it always was, nobody gets any extra doubt, every prior is the old TECH_SPREAD,
    and the fit is the same as for the full sample file (whose 5ks lose to the real 2ks)."""
    full = pd.read_csv("sample_squad.csv")
    old = full[["name", "side", "best_2k", "coach_rank"]]
    pieces = pd.read_csv("sim_pieces.csv")
    splits = erg_splits(old)
    for name, text in zip(old["name"], old["best_2k"]):
        minutes, seconds = text.split(":")
        assert splits[name] == (int(minutes) * 60 + float(seconds)) / 4
    assert erg_doubts(old) == {} and erg_doubts(full) == {}
    built = design(read_blocks(pieces, None, splits)[0], splits, extra=erg_doubts(old))
    names = len(built["names"])
    assert np.all(built["precision"][1:1 + names] == 1 / TECH_SPREAD ** 2)
    a, b = fit_learning(pieces, old), fit_learning(pieces, full)
    assert np.array_equal(a["coef"], b["coef"]) and np.array_equal(a["cov"], b["cov"])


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
