"""
Smoke tests for scripts/make_paper_figures.py: the figures for the write-up still build, the
same seeds still give the same numbers, and the headline results still hold.

Run them either way:
    python tests/test_paper_figures.py
    pytest tests

They use the script's --quick mode (a handful of simulations per figure, a few seconds in all)
and write into temporary folders, never into paper/figures. Nothing here touches real athlete
data: the squad is the made-up "Athlete NN" file and every result is simulated.
"""
import atexit
import functools
import os
import shutil
import sys
import tempfile

import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

import make_paper_figures as paper  # noqa: E402

SAID = []


def say(text):
    SAID.append(text)


@functools.lru_cache(maxsize=None)
def quick_run():
    """The whole --quick run, built once and shared by every test here (it is the slow part).
    Kept in a temporary folder that is removed when the tests finish."""
    out = tempfile.mkdtemp(prefix="paper-figures-test-")
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    paper.main(["--quick", "--out", out])
    return out


def quick_table(name):
    return pd.read_csv(os.path.join(quick_run(), f"{name}.csv"))


NAMES = ["fig1_accuracy_vs_pieces", "fig2_uncertainty_by_design", "fig3_half_life",
         "fig4_calibration", "fig5_pieces_to_90"]


def test_quick_run_builds_every_figure_and_its_numbers():
    """Every figure comes out as a picture that opens, with a non-empty table of numbers beside it."""
    out = quick_run()
    for name in NAMES:
        picture = os.path.join(out, f"{name}.png")
        numbers = os.path.join(out, f"{name}.csv")
        assert os.path.exists(picture) and os.path.exists(numbers), f"{name} is missing"
        with Image.open(picture) as image:
            assert image.size[0] > 500 and image.size[1] > 500, f"{name}.png is too small"
        table = pd.read_csv(numbers)
        assert len(table) > 0, f"{name}.csv is empty"
    say(f"all {len(NAMES)} figures built, each with its CSV")


def test_the_same_seeds_give_the_same_numbers():
    """Reproducible means byte-for-byte: running a figure twice gives an identical CSV. The
    first run is the shared quick run; the second is made fresh here with the same seeds."""
    first = quick_run()
    with tempfile.TemporaryDirectory() as second:
        paper.figure_1(paper.QUICK["fig1"], second)
        paper.figure_4(paper.QUICK["fig4"], second)
        for name in ("fig1_accuracy_vs_pieces.csv", "fig4_calibration.csv"):
            with open(os.path.join(first, name)) as a, open(os.path.join(second, name)) as b:
                assert a.read() == b.read(), f"{name} changed between two runs with the same seeds"
    say("figures 1 and 4 came out identical on two runs")


def test_rotating_four_fours_leaves_tighter_comparisons_than_one_swap():
    """The write-up's headline: with the same athletes, boats and runs, rotating half of each
    crew leaves a narrower 95% range on a comparison than swapping one pair at a time. This needs
    no margins (the range comes from the line-ups alone), so even a few sessions show it."""
    table = quick_table("fig2_uncertainty_by_design").set_index(["runs", "design"])
    for runs in (8, 16):
        rotate = table.loc[(runs, "four 4s"), "median_range"]
        swap = table.loc[(runs, "one-swap"), "median_range"]
        assert rotate < 0.8 * swap, f"{runs} runs: four 4s ±{rotate:.2f} v one-swap ±{swap:.2f} s/500"
        say(f"{runs} runs: four 4s ±{rotate:.2f} s/500 against one-swap ±{swap:.2f}")


def test_the_designers_sessions_are_tighter_than_random_rotations():
    """Figure 2's optimised bar: the session the Plan page's designer picks must leave every pair
    raced and a narrower range than a typical random rotation of the same four 4s - otherwise the
    search is not earning its keep. Even the quick run's small search (50 candidates) shows it."""
    table = quick_table("fig2_uncertainty_by_design").set_index(["runs", "design"])
    for runs in (8, 16):
        designed = table.loc[(runs, paper.DESIGNED), "median_range"]
        random = table.loc[(runs, "four 4s"), "median_range"]
        assert designed < random, f"{runs} runs: designed ±{designed:.2f} v random ±{random:.2f} s/500"
        assert table.loc[(runs, paper.DESIGNED), "pairs_never_opposite"] == 0
        say(f"{runs} runs: designed four 4s ±{designed:.2f} s/500 against random ±{random:.2f}")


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
