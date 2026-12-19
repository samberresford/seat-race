"""
Tests for letting recent racing count more, and for choosing the half-life from the data.

Run them either way:
    python tests/test_recency.py
    pytest tests

Everything here is made up: the "Athlete NN" squad in the repo, its pretend season, and
simulate_season.drifting_season, a pretend season in which some athletes get quicker.
"""
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import recency                                                            # noqa: E402
from backtest import backtest_half_life, compare_half_lives                                   # noqa: E402
from model import fit_learning, margin_results                            # noqa: E402
from recency import MIN_RECENCY_WEIGHT, recency_weights, session_date     # noqa: E402
from simulate_season import NOISE, drifting_season, hidden_scores         # noqa: E402

SAID = []


def say(text):
    SAID.append(text)


def base_squad():
    return pd.read_csv("sample_squad.csv")


# ---- Dates and weights -----------------------------------------------------------------------
def test_dates_are_read_from_session_names():
    assert session_date("2026-11-14 Sat") == date(2026, 11, 14)
    assert session_date("2026-11-14") == date(2026, 11, 14)
    assert session_date("Sim 1") is None
    assert session_date("2026-13-45 oops") is None
    assert session_date("2025/26 Tue 3") == date(2026, 3, 1)
    say("'2026-11-14 Sat' is a date, 'Sim 1' is not, '2025/26 Tue 3' takes its season's date")


def test_a_season_gets_its_date_from_one_place_only():
    """Change SEASON_DATES and every page follows: nothing else in the app holds a season date."""
    original = dict(recency.SEASON_DATES)
    try:
        recency.SEASON_DATES["2025/26"] = date(2026, 4, 15)
        assert session_date("2025/26 Tue") == date(2026, 4, 15)
        recency.SEASON_DATES["2024/25"] = date(2025, 3, 1)
        assert session_date("2024/25 Mon") == date(2025, 3, 1)
    finally:
        recency.SEASON_DATES.clear()
        recency.SEASON_DATES.update(original)
    assert recency.SEASON_DATES["2025/26"] == date(2026, 3, 1), "the placeholder for last season"
    say("2025/26 = 1 March 2026 until the real dates are found")


def test_the_weight_halves_every_half_life_back_from_the_latest_session():
    labels = ["2026-11-14 a", "2026-10-17 b", "2026-09-19 c"]          # 0, 28 and 56 days back
    weights = recency_weights(labels, 28)
    assert abs(weights[labels[0]] - 1.0) < 1e-12
    assert abs(weights[labels[1]] - 0.5) < 1e-12
    assert abs(weights[labels[2]] - 0.25) < 1e-12
    say("0, 28 and 56 days old at a 28-day half-life count 1, 1/2 and 1/4")


def test_old_results_fade_to_a_floor_not_to_nothing():
    labels = ["2026-11-14 now", "2025/26 last season"]                 # about 258 days back
    weights = recency_weights(labels, 28)
    assert weights["2025/26 last season"] == MIN_RECENCY_WEIGHT
    assert 0.5 ** (258 / 28) < MIN_RECENCY_WEIGHT, "without a floor it would be 0.2%"
    say(f"last season is worth {weights['2025/26 last season']:.2f} rather than {0.5 ** (258 / 28):.4f}")


def test_undated_sessions_count_in_full_and_off_means_off():
    assert recency_weights(["Sim 1", "Sim 2"], 28) == {"Sim 1": 1.0, "Sim 2": 1.0}
    mixed = recency_weights(["2026-11-14 a", "2026-01-01 b", "Sim 9"], 28)
    assert mixed["Sim 9"] == 1.0 and mixed["2026-01-01 b"] < 1.0
    assert set(recency_weights(["2026-11-14 a", "2026-01-01 b"], None).values()) == {1.0}
    say("undated sessions are not faded; a half-life of None changes nothing")


# ---- The fit ---------------------------------------------------------------------------------
def dated_sim_pieces():
    pieces = pd.read_csv("sim_pieces.csv")
    pieces["session"] = pieces["session"].map(
        lambda s: f"{date.fromordinal(date(2026, 1, 5).toordinal() + 7 * int(s.split()[1]))} {s}")
    return pieces


def test_switching_the_half_life_off_changes_nothing():
    pieces = pd.read_csv("sim_pieces.csv")
    squad = base_squad()
    plain, off = fit_learning(pieces, squad), fit_learning(pieces, squad, half_life=None)
    assert np.array_equal(plain["scores"]["boat_moving"].values, off["scores"]["boat_moving"].values)
    undated = fit_learning(pieces, squad, half_life=28)                 # "Sim n" labels have no date
    assert np.allclose(plain["scores"]["boat_moving"].values, undated["scores"]["boat_moving"].values)
    say("no half-life, or a half-life on undated sessions, gives exactly the old scores")


def test_a_short_half_life_listens_to_the_newest_racing():
    """An athlete who was slow early and fast late should score higher with fading than without,
    because fading discounts the early evidence."""
    rng = np.random.default_rng(5)
    squad = hidden_scores(base_squad(), rng)
    improver = sorted(squad["name"])[0]
    pieces = drifting_season(squad, rng, improvers={improver}, gain_per_week=0.25)
    long_run = fit_learning(pieces, base_squad())
    fading = fit_learning(pieces, base_squad(), half_life=14)
    score = lambda out: out["scores"].set_index("athlete").loc[improver, "boat_moving"]
    assert score(fading) > score(long_run) + 0.2, (score(fading), score(long_run))
    say(f"an athlete gaining 0.25 s/500 a week: {score(long_run):+.2f} with no fading, "
        f"{score(fading):+.2f} with a 14-day half-life (true latest: "
        f"{squad.set_index('name').loc[improver, 'true_boat_moving'] + 0.25 * 11:+.2f})")


def test_fading_does_not_make_the_noise_estimate_think_the_stopwatch_got_better():
    """Faded rows are the same stopwatch, merely less relevant. An earlier version charged an old
    session's boat offsets a whole parameter each but credited its faint rows only a sliver of a
    row each, and read the noise about 50% too high (0.78 against a true 0.50)."""
    noises = {"none": [], "fading": []}
    for seed in range(6):
        rng = np.random.default_rng(seed)
        squad = hidden_scores(base_squad(), rng)
        pieces = drifting_season(squad, rng)                               # nobody improves
        noises["none"].append(fit_learning(pieces, base_squad())["noise"])
        noises["fading"].append(fit_learning(pieces, base_squad(), half_life=14)["noise"])
    none, fading = np.mean(noises["none"]), np.mean(noises["fading"])
    assert abs(fading - none) < 0.04 and abs(fading - NOISE) < 0.08, (none, fading)
    say(f"true noise {NOISE}: measured {none:.3f} with no fading, {fading:.3f} with a 14-day half-life")


def test_margin_only_results_fade_like_pieces():
    squad = base_squad()
    names = sorted(squad["name"])
    squad["best_2k"] = "6:30.0"           # same erg for everyone, so only the racing can separate them
    old = pd.DataFrame([{"session": "2025/26 Tue", "boat_class": "4- / 4+", "piece_length": 1000,
                         "winner": names[0], "loser": names[2], "margin": 4.0, "weight": None, "note": ""}] * 3)
    new = old.copy()
    new["session"] = "2026-11-14 Sat"
    new["winner"], new["loser"] = names[2], names[0]
    results = pd.concat([old, new], ignore_index=True)
    empty = pd.DataFrame(columns=["session", "piece", "boat_class", "piece_length", "boat1", "boat2", "margin"])
    plain = fit_learning(empty, squad, margins=results)["scores"].set_index("athlete")["boat_moving"]
    fading = fit_learning(empty, squad, margins=results, half_life=28)["scores"].set_index("athlete")["boat_moving"]
    assert abs(plain[names[0]] - plain[names[2]]) < 0.2, "equal and opposite results cancel without fading"
    assert fading[names[2]] > fading[names[0]] + 0.3, "with fading the newer result wins"
    say(f"old: {names[0]} beat {names[2]} three times; new: the reverse three times -> "
        f"with a 28-day half-life {names[2]} is ahead by {fading[names[2]] - fading[names[0]]:.2f} s/500")


# ---- Testing the half-life ----------------------------------------------------------------------
def seasons(gain, improvers, seeds):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        squad = hidden_scores(base_squad(), rng)
        chosen = set(sorted(squad["name"])[:improvers])
        out.append(drifting_season(squad, rng, improvers=chosen, gain_per_week=gain))
    return out


def average_miss(season_list, half_life):
    return float(np.mean([backtest_half_life(p, base_squad(), half_life=half_life)["rmse"] for p in season_list]))


def test_a_session_is_predicted_only_from_sessions_before_it():
    """Rewrite the future and the prediction of the past must not move."""
    rng = np.random.default_rng(1)
    squad = hidden_scores(base_squad(), rng)
    pieces = drifting_season(squad, rng, sessions=8)
    before = backtest_half_life(pieces, base_squad(), half_life=28)["sessions"].set_index("session")
    changed = pieces.copy()
    last = changed["session"].iloc[-1]
    changed.loc[changed["session"] == last, "margin"] *= -1        # (a constant shift would just be absorbed as a boat offset)
    after = backtest_half_life(changed, base_squad(), half_life=28)["sessions"].set_index("session")
    assert np.allclose(before.drop(index=last)["rmse"], after.drop(index=last)["rmse"])
    assert after.loc[last, "rmse"] > before.loc[last, "rmse"] + 1, "but the changed session itself should miss"
    assert len(before) == 6, "8 sessions, the first 2 are only history"
    say("changing the last session leaves the six earlier predictions identical")


def test_undated_sessions_cannot_be_tested():
    try:
        backtest_half_life(pd.read_csv("sim_pieces.csv"), base_squad())
    except ValueError as problem:
        assert "no date" in str(problem)
        return
    raise AssertionError("expected a ValueError")


def test_a_short_half_life_tracks_improvers_better():
    """Four of sixteen athletes improve by 0.1 s/500 every week for twelve weeks (1.2 s/500 in all,
    about the spread between athletes). A 14-day half-life should predict the later sessions better
    than a 112-day one, which is as good as no fading across a twelve-week season."""
    season_list = seasons(gain=0.1, improvers=4, seeds=range(6))
    short, long_ = average_miss(season_list, 14), average_miss(season_list, 112)
    assert short < long_, (short, long_)
    say(f"improvers: typical miss {short:.3f} s with a 14-day half-life v {long_:.3f} s with 112 days "
        f"(a perfect model would still miss by the noise, about {NOISE:.2f}-0.57 s)")


def test_a_long_half_life_is_steadier_when_nobody_changes():
    season_list = seasons(gain=0.0, improvers=0, seeds=range(6))
    short, long_ = average_miss(season_list, 7), average_miss(season_list, 112)
    assert long_ < short, (short, long_)
    say(f"nobody changes: typical miss {short:.3f} s with a 7-day half-life v {long_:.3f} s with 112 days")


def test_the_comparison_table_names_a_best_and_says_who_can_be_told_apart():
    season_list = seasons(gain=0.1, improvers=4, seeds=[2])
    table = compare_half_lives(season_list[0], base_squad(), half_lives=(14, 56, None))
    assert len(table) == 3 and table["best"].sum() == 1
    best = table[table["best"]].iloc[0]
    assert best["behind_best"] == 0 and not best["distinguishable"]
    assert (table["sessions"] == table["sessions"].iloc[0]).all(), "same sessions for every half-life"
    assert table["rmse"].min() == best["rmse"]
    say("half-lives: " + ", ".join(f"{'none' if pd.isna(h) else h}: {r:.3f}"
                                   for h, r in zip(table["half_life"], table["rmse"])))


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
