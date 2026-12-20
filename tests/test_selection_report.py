"""
Tests for the coach's printable selection report: that it builds, and that every number on it
is the number the model gives.

Run them either way:
    python tests/test_selection_report.py
    pytest tests

Nothing here touches real athlete data: the squad is the made-up "Athlete NN" file in the repo
and the racing is its pretend season (sim_pieces.csv).
"""
import os
import sys
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from model import chance_faster, fit_learning, gap_on_water, show_chance, to_seconds  # noqa: E402
from selection_report import (HOW_TO_READ, Z95, near_cut_pairs, report_data,  # noqa: E402
                              report_html)

SAID = []


def say(text):
    SAID.append(text)


FOURS = "4- / 4+"
ON = date(2026, 3, 1)


def season():
    squad = pd.read_csv("sample_squad.csv")
    pieces = pd.read_csv("sim_pieces.csv")
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    return squad, split, fit_learning(pieces, squad, half_life=28.0)


def made_up_needs(data):
    """A stand-in for pieces_needed's answer (which takes a while to work out), covering the
    three kinds of answer: settled, a count of pieces, and too close to call."""
    needs = {}
    for side in data["sides"].values():
        for k, c in enumerate(side["close"]):
            kind = k % 3
            needs[(c["a"], c["b"])] = (
                {"pieces": 0, "sessions": 0, "callable_gap": None} if kind == 0 else
                {"pieces": 12, "sessions": 2, "callable_gap": None} if kind == 1 else
                {"pieces": None, "sessions": None, "callable_gap": 0.37})
    return needs


def test_report_builds_with_a_page_per_side():
    squad, split, learned = season()
    data = report_data(learned, squad, FOURS, 28.0, squad_name="Demo squad", on=ON)
    page = report_html(data)
    assert set(data["sides"]) == {"S", "B"}, data["sides"].keys()
    assert page.count('<section class="page">') == 2, "one printed page per side"
    assert "Stroke side" in page and "Bow side" in page
    assert "2026-03-01" in page and "Demo squad" in page and "every 28 days" in page
    assert HOW_TO_READ in page
    for side in ("S", "B"):
        everyone = set(squad[squad["side"] == side]["name"])
        assert {r["athlete"] for r in data["sides"][side]["ranked"]} == everyone
    say(f"{len(page)} characters of HTML, both sides")


def test_ranking_matches_the_selection_page():
    """Same order as the Selection page (speed on the water, -erg_weight x split + boat-moving),
    and exactly two seats per side in a four marked In."""
    squad, split, learned = season()
    data = report_data(learned, squad, FOURS, 28.0, on=ON)
    moving = dict(zip(learned["scores"]["athlete"], learned["scores"]["boat_moving"]))
    for side in data["sides"].values():
        names = [r["athlete"] for r in side["ranked"]]
        speed = [-learned["erg_weight"] * split[n] + moving.get(n, 0.0) for n in names]
        assert speed == sorted(speed, reverse=True), names
        assert [r["in"] for r in side["ranked"]] == [True] * 2 + [False] * (len(names) - 2)
        assert side["cut"] == names[1], "the reference is the last seat in"


def test_ranges_and_chances_are_the_models_numbers():
    squad, split, learned = season()
    data = report_data(learned, squad, FOURS, 28.0, on=ON)
    page = report_html(data)
    for side in data["sides"].values():
        rows, cut = side["ranked"], side["cut"]
        for i, r in enumerate(rows):
            if r["athlete"] != cut:
                gap, sd = gap_on_water(learned, split, r["athlete"], cut)
                assert abs(r["gap"] - gap) < 1e-12
                assert abs(r["low"] - (gap - Z95 * sd)) < 1e-12
                assert abs(r["high"] - (gap + Z95 * sd)) < 1e-12
                # above the line the gap is positive, below it negative
                assert (r["gap"] > 0) == r["in"], r
                assert f"{gap:+.2f} ({gap - Z95 * sd:+.2f} to {gap + Z95 * sd:+.2f})" in page
            if i + 1 < len(rows):
                p = chance_faster(learned, split, r["athlete"], rows[i + 1]["athlete"])
                assert abs(r["chance_next"] - p) < 1e-12
                assert p >= 0.5, "ranked quickest first, so each is at least a coin toss ahead"
            else:
                assert r["chance_next"] is None
        top = rows[0]
        say(f"{side['name']}: {top['athlete']} {top['gap']:+.2f} s/500 over the cut "
            f"({top['low']:+.2f} to {top['high']:+.2f}), "
            f"{show_chance(top['chance_next'])} quicker than {rows[1]['athlete']}")


def test_close_calls_carry_the_pieces_still_needed():
    squad, split, learned = season()
    first = report_data(learned, squad, FOURS, 28.0, on=ON)
    needs = made_up_needs(first)
    data = report_data(learned, squad, FOURS, 28.0, needs=needs, on=ON)
    page = report_html(data)
    for side in data["sides"].values():
        names = [r["athlete"] for r in side["ranked"]]
        assert [(c["a"], c["b"]) for c in side["close"]] == near_cut_pairs(names, 2)
        for c in side["close"]:
            assert abs(c["chance"] - chance_faster(learned, split, c["a"], c["b"])) < 1e-12
            assert f"{c['a']} over {c['b']}" in page
    assert "about 12 more pieces (2 sessions)" in page
    assert "too close to call" in page and "0.37 s/500" in page
    assert "already settled" in page
    # the suggestion sizes the next session by the slowest pair that can be settled
    assert any("About 12 pieces (2 sessions of 8)" in s
               for side in data["sides"].values() for s in side["suggestions"])


def test_before_any_racing_it_is_the_erg_order_and_says_so():
    squad = pd.read_csv("sample_squad.csv")
    data = report_data(None, squad, FOURS, None, on=ON)
    page = report_html(data)
    assert "erg order only" in page and "no fading" in page
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    for side in data["sides"].values():
        names = [r["athlete"] for r in side["ranked"]]
        assert names == sorted(names, key=lambda n: split[n]), "quickest 2k first"


def test_names_are_escaped():
    """A squad name typed with an angle bracket must show as text, not break the page."""
    squad, split, learned = season()
    page = report_html(report_data(learned, squad, FOURS, 28.0, squad_name="Novices <B>", on=ON))
    assert "Novices &lt;B&gt;" in page and "Novices <B>" not in page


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
