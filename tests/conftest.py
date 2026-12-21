"""
Shared pytest settings: a way to leave out the slow statistical checks while you work.

    pytest tests -q               everything (what GitHub Actions always runs)
    pytest tests -q --skip-slow   everything except the checks listed in SLOW, for a quick look

The checks in SLOW simulate many pretend squads or seasons and count how often the truth lands
inside the fit's 95% ranges, or rebuild the write-up's figures. They are the ones that catch a
model that has quietly become over-confident, so they are never skipped in CI: GitHub Actions
sets the environment variable CI, and with it set --skip-slow is ignored. Run the whole suite
before every commit (CLAUDE.md); --skip-slow is only for the minutes in between.

They are listed here by name rather than marked inside each test file, so every test file
still runs on its own as a plain script, without pytest.
"""
import os

import pytest

SLOW = {
    "test_paper_figures.py": {"*"},
    "test_robust.py": {"test_the_robust_error_bars_still_mean_95_percent",
                       "test_comparisons_mean_95_percent_without_widening_single_scores"},
    "test_recency.py": {"test_a_long_half_life_is_steadier_when_nobody_changes",
                        "test_a_short_half_life_tracks_improvers_better"},
    "test_session_design.py": {"test_the_designer_beats_one_swap_per_run",
                               "test_two_eights_gain_much_less_than_fours",
                               "test_the_same_seed_gives_the_same_session"},
    "test_gps_results.py": {"test_wind_study_runs_and_a_shared_headwind_only_stretches_a_margin"},
    "test_uncertainty.py": {"test_priorities_pull_the_session_towards_the_pair_that_needs_racing"},
}


def pytest_addoption(parser):
    parser.addoption("--skip-slow", action="store_true",
                     help="leave out the slow statistical checks (ignored when CI is set)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a slow statistical check; see tests/conftest.py")


def in_ci():
    return bool(os.environ.get("CI"))


def pytest_collection_modifyitems(config, items):
    skipping = config.getoption("--skip-slow") and not in_ci()
    skip = pytest.mark.skip(reason="slow statistical check left out by --skip-slow")
    for item in items:
        names = SLOW.get(os.path.basename(str(item.fspath)), set())
        if "*" in names or item.name in names:
            item.add_marker(pytest.mark.slow)
            if skipping:
                item.add_marker(skip)


def pytest_report_header(config):
    if config.getoption("--skip-slow"):
        return ("--skip-slow ignored: CI is set, so every check runs" if in_ci() else
                "--skip-slow: the slow statistical checks are left out; run them all before committing")

