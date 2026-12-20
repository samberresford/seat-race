"""
Rebuilds every figure for the write-up from simulations, so anyone can check the numbers.

    python scripts/make_paper_figures.py              # the full run: about three minutes
    python scripts/make_paper_figures.py --quick      # a few seeds each: a smoke test, seconds
    python scripts/make_paper_figures.py --only 2,4   # just some of the figures

The full run writes into paper/figures/: a PNG for each figure and, beside it, a CSV of the very
numbers drawn, so a reader can check a figure without trusting the picture. --quick writes to a
fresh temporary folder instead (it says where), so a smoke test never overwrites the real ones.

Nothing here touches real athlete data. The squad is the made-up "Athlete 01".."Athlete 16" file
in the repo, and every result is simulated: each athlete gets a hidden boat-moving score, crews
are put in boats, and the margins are what those hidden scores, each boat's lane bias and the
stopwatch's wobble would produce. Because the right answers are known, each figure can say how
close the model gets to them.

Reproducible: every simulation draws its random numbers from a generator seeded by
(figure number, seed number, ...), so the same command gives the same numbers every time, and
changing how many seeds one figure uses changes nothing in any other figure.

Units, as everywhere in the app: scores and gaps are seconds per 500 m for one rower
(positive = faster); "noise" is the wobble of one timed margin, in seconds, over a 1000 m piece.
"""
import argparse
import os
import sys
import tempfile
import time
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from backtest import compare_half_lives  # noqa: E402
from model import (BOATS, difference_sd, fit_learning, gap_on_water,  # noqa: E402
                   schedule_covariance)
from paper_plot import AQUA, BLUE, BLUES, ORANGE, Figure  # noqa: E402
from session_design import (comparison_spread, crew_order, design_session,  # noqa: E402
                            one_swap_schedule, rotation_schedule, same_side_pairs, unraced_pairs)
from simulate_season import drifting_season, hidden_scores  # noqa: E402

FOURS, EIGHTS = "4- / 4+", "8+"
PIECE_LENGTH = 1000
NOISE = 0.5                      # seconds of wobble in one timed margin, as in simulate_season.py
RUNS_PER_SESSION = 8
LANE_SPREAD = 1.0                # each boat's own lane/cox/rigging bias, seconds over the piece

# How many simulations each figure averages over. The full run is what goes in the write-up;
# the quick run only checks that every figure still builds.
FULL = {"fig1": 200, "fig2": 200, "fig3": 30, "fig4": 500, "fig5": 10}
QUICK = {"fig1": 3, "fig2": 6, "fig3": 2, "fig4": 6, "fig5": 2}
# Figure 2's optimised sessions: (how many times the designer is run, how many candidate sessions
# it searches each time). 2,000 is what the Plan page searches, so the full run shows the
# sessions a coach would actually be given.
DESIGNER = {"full": (20, 2000), "quick": (2, 50)}

# The three designs compared. All use the same 16 athletes, every athlete racing every run, so
# any difference is down to how the crews change between runs, not to who took part.
DESIGNS = {
    "one-swap": "four 4s, one pair swaps between runs",
    "four 4s": "four 4s, half of each crew rotates",
    "two 8s": "two 8s, two of each crew rotate",
}


def rng_for(*numbers):
    """A random-number generator that depends only on these numbers, so a figure's simulations
    are the same every run and don't shift when another figure changes how many it draws."""
    return np.random.default_rng(list(numbers))


def pretend_squad(rng):
    """The made-up squad with a fresh set of hidden scores drawn for it (see simulate_season)."""
    return hidden_scores(pd.read_csv(os.path.join(ROOT, "sample_squad.csv")), rng)


def sides(squad):
    return (sorted(squad[squad["side"] == "S"]["name"]), sorted(squad[squad["side"] == "B"]["name"]))


def build_schedule(design, squad, runs, rng):
    """The line-ups for one session of `design`: a list of runs, each a list of crews written
    stroke to bow, Boat 1 first."""
    stroke_side, bow_side = sides(squad)
    if design == "one-swap":
        schedule = one_swap_schedule(stroke_side, bow_side, 4, 4, runs, rng)
    elif design == "four 4s":
        schedule = rotation_schedule(stroke_side, bow_side, 4, 4, runs, rng)
    else:
        schedule = rotation_schedule(stroke_side, bow_side, 2, 8, runs, rng)
    return schedule


def boat_class_of(design):
    return EIGHTS if design == "two 8s" else FOURS


def race(crews, squad, rng, session, boat_class=FOURS, noise=NOISE, outcomes=None):
    """Row a session on the pretend water and return it as the pieces table the app keeps.

    Each boat goes at the average of its crew's true speed (erg speed plus hidden boat-moving
    score, plus the stroke's hidden stroke effect), each boat keeps one lane bias all session,
    and each boat's time wobbles by noise / sqrt(2), so one margin - the difference of two
    times - wobbles by `noise` and every margin in a piece shares Boat 1's wobble, just as on the
    water. The margin is positive when Boat 1 is ahead, as the app records it."""
    ability = dict(zip(squad["name"], -squad["split"] + squad["true_boat_moving"]))
    lift = dict(zip(squad["name"], squad["true_stroke"]))
    seats = BOATS[boat_class]
    bias = {j: rng.normal(0, LANE_SPREAD) for j in range(2, len(crews[0]) + 1)}
    rows = []
    for piece, run in enumerate(crews, start=1):
        per_500 = [(sum(ability[n] for n in crew) + lift[crew[0]]) / seats for crew in run]
        times = [-speed * PIECE_LENGTH / 500 + rng.normal(0, noise / np.sqrt(2)) for speed in per_500]
        row = {"session": session, "piece": piece, "boat_class": boat_class, "piece_length": PIECE_LENGTH}
        for j, crew in enumerate(run, start=1):
            row[f"boat{j}"] = "|".join(crew)
            if j > 1:
                row["margin" if j == 2 else f"margin{j}"] = times[j - 1] - times[0] + bias[j]
        rows.append(row)
    return pd.DataFrame(rows)


def on_water_error(learned, squad, truth=None):
    """How far the fitted speeds on the water are from the true ones, in s/500: the root mean
    square over the squad, after taking out the squad's average (margins only ever compare
    crews, so the squad's overall level is not something racing can show).

    Before any racing the app has only the ergs, which is what `learned=None` means here."""
    true = -squad["split"] + (squad["true_boat_moving"] if truth is None else truth)
    if learned is None:
        fitted = -squad["split"]
    else:
        moving = learned["scores"].set_index("athlete")["boat_moving"]
        fitted = -learned["erg_weight"] * squad["split"] + squad["name"].map(moving).fillna(0.0)
    miss = (fitted - fitted.mean()) - (true - true.mean())
    return float(np.sqrt(np.mean(miss ** 2)))


def spread(values, low=10, high=90):
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.percentile(values, low)), float(np.percentile(values, high))


# ---- Figure 1: how quickly the true scores are found ----------------------------------------
def figure_1(seeds, out):
    """Accuracy of the fitted speeds as pieces are added: one-swap against four 4s.

    For each seed: one pretend squad, then up to four sessions of each design raced with it, and
    the fit's error after every 4 pieces. The line is the average over seeds and the shading the
    middle 80% of seeds (10th to 90th percentile)."""
    checkpoints = list(range(0, 4 * RUNS_PER_SESSION + 1, 4))
    errors = {design: {k: [] for k in checkpoints} for design in ("one-swap", "four 4s")}
    for seed in range(seeds):
        squad = pretend_squad(rng_for(1, seed))
        for d, design in enumerate(errors):
            rng = rng_for(1, seed, d + 1)
            sessions = []
            for number in range(4):
                crews = [[crew_order(boat) for boat in run]
                         for run in build_schedule(design, squad, RUNS_PER_SESSION, rng)]
                sessions.append(race(crews, squad, rng, f"Sim {number + 1}"))
            pieces = pd.concat(sessions, ignore_index=True)
            for k in checkpoints:
                learned = fit_learning(pieces.iloc[:k], squad) if k else None
                errors[design][k].append(on_water_error(learned, squad))

    rows = [{"design": design, "pieces": k, "mean_error": m, "p10": lo, "p90": hi, "seeds": seeds}
            for design, by_k in errors.items() for k, (m, lo, hi) in
            ((k, spread(v)) for k, v in by_k.items())]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "fig1_accuracy_vs_pieces.csv"), index=False)

    figure = Figure(title="How quickly the model finds each athlete's true speed")
    panel = figure.panels[0]
    for design, colour in (("one-swap", ORANGE), ("four 4s", BLUE)):
        part = table[table["design"] == design]
        panel.band(part["pieces"], part["p10"], part["p90"], colour)
        panel.line(part["pieces"], part["mean_error"], colour, label=DESIGNS[design])
    panel.xticks = (checkpoints[::2], [str(k) for k in checkpoints[::2]])
    panel.xlim = (-0.8, checkpoints[-1] + 0.8)
    panel.xlabel = "pieces raced (8 to a session, each session a new day)"
    panel.ylabel = "error in speed on the water (s/500)"
    panel.title = f"average over {seeds} simulated squads; shading = middle 80%"
    panel.ylim = (0, max(table["p90"]) * 1.05)
    figure.save(os.path.join(out, "fig1_accuracy_vs_pieces.png"))
    return table


# ---- Figure 2: the uncertainty each design leaves on a comparison ----------------------------
DESIGNED = "four 4s, designed"


def figure_2(seeds, out, designer=DESIGNER["quick"]):
    """The 95% range on "is A quicker than B?" that each design leaves, before a stroke is rowed.

    This needs no margins at all: the error bars come from who raced whom (model.design and
    schedule_covariance explain why), so each design is scored on `seeds` random sessions of it,
    over every same-side pair of the 16 athletes, at the app's noise of 0.5 s.

    Beside the random sessions it shows what the Plan page's session designer would hand a coach:
    `designer` is (runs of the designer, candidates each run searches). Each run builds that many
    random four-4 rotations, keeps the one that leaves every pair raced at least once and the
    tightest average range, and that kept session is scored here exactly like the random ones.
    So the gap between the two four-4 bars is what the search adds on top of rotating at all."""
    squad = pretend_squad(rng_for(2, 0))
    stroke_side, bow_side = sides(squad)
    pairs = same_side_pairs(stroke_side, bow_side)
    rows = []
    for runs in (8, 16):
        for d, design in enumerate(DESIGNS):
            for seed in range(seeds):
                schedule = build_schedule(design, squad, runs, rng_for(2, runs, d, seed))
                crews = [[crew_order(boat) for boat in run] for run in schedule]
                cov, at = schedule_covariance(crews, squad, boat_class_of(design), PIECE_LENGTH, noise=NOISE)
                ranges = list(comparison_spread(cov, at, pairs).values())
                rows.append({"runs": runs, "design": design, "seed": seed,
                             "mean_range": float(np.mean(ranges)),
                             "pairs_never_opposite": len(unraced_pairs(schedule, pairs))})
        runs_of_designer, candidates = designer
        for seed in range(runs_of_designer):
            chosen = design_session(squad, stroke_side, bow_side, 4, FOURS, PIECE_LENGTH, runs=runs,
                                    seed=int(rng_for(2, runs, 99, seed).integers(2 ** 31)),
                                    candidates=candidates, baselines=1, noise=NOISE)
            # the designer's own score is this figure's yardstick: the plain average of
            # comparison_spread over every same-side pair, from schedule_covariance at NOISE
            rows.append({"runs": runs, "design": DESIGNED, "seed": seed,
                         "mean_range": chosen["mean_pm"],
                         "pairs_never_opposite": len(chosen["unraced"])})
    raw = pd.DataFrame(rows)
    table = (raw.groupby(["runs", "design"], sort=False)
             .agg(median_range=("mean_range", "median"),
                  p10=("mean_range", lambda v: np.percentile(v, 10)),
                  p90=("mean_range", lambda v: np.percentile(v, 90)),
                  pairs_never_opposite=("pairs_never_opposite", "median"),
                  sessions=("seed", "count"))
             .reset_index())
    table.to_csv(os.path.join(out, "fig2_uncertainty_by_design.csv"), index=False)

    figure = Figure(title="How much each session design leaves undecided")
    panel = figure.panels[0]
    width = 0.2
    # the designed four 4s sit next to the random ones, in a darker shade of the same blue
    shown = [("one-swap", ORANGE, DESIGNS["one-swap"]),
             ("four 4s", BLUE, DESIGNS["four 4s"] + " (random)"),
             (DESIGNED, BLUES[3], f"four 4s, the designer's best of {designer[1]:,}"),
             ("two 8s", AQUA, DESIGNS["two 8s"])]
    for d, (design, colour, label) in enumerate(shown):
        part = table[table["design"] == design]
        xs = [i + (d - 1.5) * width for i in range(len(part))]
        panel.bars(xs, part["median_range"], colour, width, label=label)
        panel.error_bars(xs, part["p10"], part["p90"], "#191919")
    panel.xticks = ([0, 1], ["one session of 8 runs", "one session of 16 runs"])
    panel.ylim = (0, max(table["p90"]) * 1.45)
    panel.ylabel = "95% range on a comparison (± s/500)"
    panel.title = (f"median over {seeds} random sessions of each design and {designer[0]} designed "
                   f"ones; all same-side pairs; whiskers = middle 80%")
    figure.save(os.path.join(out, "fig2_uncertainty_by_design.png"))
    return table


# ---- Figure 3: the half-life test on a season where some athletes improve -------------------
HALF_LIVES = (7, 14, 28, 56, 112, None)


def figure_3(seeds, out):
    """The half-life backtest (backtest.compare_half_lives) on simulated twelve-week seasons.

    Two kinds of season: in one, four athletes (two each side) gain 0.1 s/500 a week, 1.1 s/500
    by the last week; in the other nobody changes. Left: how well each half-life predicts each
    session from the ones before, the number the Half life page shows, averaged over seasons.
    Right: how far the scores at the end of the season are from where the athletes really are by
    then, compared with no fading in the same season (below zero = fading helped)."""
    rows = []
    for scenario, gain in (("four athletes improve", 0.1), ("nobody changes", 0.0)):
        for seed in range(seeds):
            rng = rng_for(3, seed)
            squad = pretend_squad(rng)
            stroke_side, bow_side = sides(squad)
            improvers = list(rng.choice(stroke_side, 2, replace=False)) + list(rng.choice(bow_side, 2, replace=False))
            weeks = 12
            pieces = drifting_season(squad, rng, sessions=weeks, improvers=improvers, gain_per_week=gain)
            backtest = compare_half_lives(pieces, squad, half_lives=HALF_LIVES).set_index("half_life", drop=False)
            now = squad["true_boat_moving"] + np.where(squad["name"].isin(improvers), gain * (weeks - 1), 0.0)
            for h in HALF_LIVES:
                learned = fit_learning(pieces, squad, half_life=h)
                found = backtest[backtest["half_life"].isna()] if h is None else backtest[backtest["half_life"] == h]
                rows.append({"scenario": scenario, "seed": seed, "half_life": "none" if h is None else h,
                             "backtest_rmse": float(found["rmse"].iloc[0]),
                             "end_of_season_error": on_water_error(learned, squad, truth=now)})
    raw = pd.DataFrame(rows)
    # Some simulated seasons are simply harder than others, and that season-to-season spread is
    # far bigger than the differences between half-lives. Comparing each half-life with no fading
    # IN THE SAME SEASON cancels it, so that is what the right-hand panel shows.
    baseline = raw[raw["half_life"] == "none"].set_index(["scenario", "seed"])["end_of_season_error"]
    raw["end_vs_no_fading"] = raw["end_of_season_error"] - [baseline[(r.scenario, r.seed)] for r in raw.itertuples()]

    def sem(v):
        return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0

    table = (raw.groupby(["scenario", "half_life"], sort=False)
             .agg(backtest_rmse=("backtest_rmse", "mean"),
                  backtest_sem=("backtest_rmse", sem),
                  end_error=("end_of_season_error", "mean"),
                  end_vs_no_fading=("end_vs_no_fading", "mean"),
                  end_vs_p10=("end_vs_no_fading", lambda v: np.percentile(v, 10)),
                  end_vs_p90=("end_vs_no_fading", lambda v: np.percentile(v, 90)),
                  seasons=("seed", "count"))
             .reset_index())
    table.to_csv(os.path.join(out, "fig3_half_life.csv"), index=False)

    figure = Figure(width=1500, height=680, panels=2,
                    title="Choosing the half-life on a twelve-week season")
    labels = [f"{h}" if h is not None else "never" for h in HALF_LIVES]
    xs = list(range(len(HALF_LIVES)))
    left, right = figure.panels
    for scenario, colour in (("four athletes improve", ORANGE), ("nobody changes", BLUE)):
        part = table[table["scenario"] == scenario]
        left.error_bars(xs, part["backtest_rmse"] - part["backtest_sem"],
                        part["backtest_rmse"] + part["backtest_sem"], colour)
        left.line(xs, part["backtest_rmse"], colour, label=scenario)
        right.band(xs, part["end_vs_p10"], part["end_vs_p90"], colour)
        right.line(xs, part["end_vs_no_fading"], colour, label=scenario)
    left.reference(xs, [NOISE] * len(xs), label="the stopwatch's own noise")
    for panel in (left, right):
        panel.xticks = (xs, labels)
        panel.xlabel = "half-life (days; never = no fading)"
    right.reference(xs, [0.0] * len(xs))
    left.title = "predicting each session from the ones before (whiskers: ±1 s.e.)"
    left.ylabel = "typical miss per margin (s)"
    left.ylim = (0.45, max(table["backtest_rmse"] + table["backtest_sem"]) * 1.03)
    left.legend_at = "lower left"
    right.title = "season-end error, minus no fading's (shading: middle 80%)"
    right.ylabel = "change in error on the water (s/500)"
    right.legend_at = "upper right"
    figure.save(os.path.join(out, "fig3_half_life.png"))
    return table


# ---- Figure 4: are the 95% ranges really 95%? -----------------------------------------------
LEVELS = (0.50, 0.68, 0.80, 0.90, 0.95, 0.99)


def figure_4(seeds, out):
    """Calibration: how often the truth lands inside the model's own range.

    Each seed: a pretend squad races two sessions of four 4s (16 pieces), the model is fitted,
    and for every athlete we ask whether their true boat-moving score is inside the fit's range,
    and for every same-side pair whether the true gap on the water is inside the range on that
    gap. A well-calibrated model's 95% range holds the truth 95% of the time. The whiskers are a
    95% bootstrap interval over seeds (athletes in one squad share one fit, so seeds, not
    athletes, are the independent repeats)."""
    score_z, pair_z = [], []
    for seed in range(seeds):
        rng = rng_for(4, seed)
        squad = pretend_squad(rng)
        sessions = []
        for number in range(2):
            crews = [[crew_order(boat) for boat in run]
                     for run in build_schedule("four 4s", squad, RUNS_PER_SESSION, rng)]
            sessions.append(race(crews, squad, rng, f"Sim {number + 1}"))
        learned = fit_learning(pd.concat(sessions, ignore_index=True), squad)
        scores = learned["scores"].set_index("athlete")
        truth = dict(zip(squad["name"], squad["true_boat_moving"]))
        split = learned["split"]
        score_z.append([(row.boat_moving - truth[name]) / (row.plus_minus / 1.96)
                        for name, row in scores.iterrows()])
        zs = []
        for a, b in same_side_pairs(*sides(squad)):
            gap, sd = gap_on_water(learned, split, a, b)
            true_gap = -(split[a] - split[b]) + truth[a] - truth[b]
            zs.append((gap - true_gap) / sd)
        pair_z.append(zs)

    boot = rng_for(4, 10_000)
    rows = []
    for what, by_seed in (("athlete scores", score_z), ("same-side comparisons", pair_z)):
        for level in LEVELS:
            cut = NormalDist().inv_cdf(0.5 + level / 2)
            inside = np.array([np.mean(np.abs(z) <= cut) for z in by_seed])
            draws = [inside[boot.integers(0, len(inside), len(inside))].mean() for _ in range(1000)]
            rows.append({"quantity": what, "nominal": level, "observed": float(inside.mean()),
                         "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)),
                         "squads": seeds})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "fig4_calibration.csv"), index=False)

    figure = Figure(width=900, height=820, title="Does a 95% range hold the truth 95% of the time?")
    panel = figure.panels[0]
    panel.reference([0.4, 1.0], [0.4, 1.0], label="perfectly calibrated")
    for (what, colour), nudge in ((("athlete scores", BLUE), -0.004), (("same-side comparisons", ORANGE), 0.004)):
        part = table[table["quantity"] == what]
        xs = [x + nudge for x in part["nominal"]]
        panel.error_bars(xs, part["low"], part["high"], colour)
        panel.line(xs, part["observed"], colour, label=what)
    panel.xticks = (list(LEVELS), [f"{level:.0%}" for level in LEVELS])
    panel.xlim, panel.ylim = (0.4, 1.02), (0.4, 1.02)
    panel.xlabel = "the model's stated range"
    panel.ylabel = "how often the truth was inside it"
    panel.legend_at = "upper left"
    panel.title = f"{seeds} simulated squads, 16 pieces of four 4s each"
    figure.save(os.path.join(out, "fig4_calibration.png"))
    return table


# ---- Figure 5: how much racing it takes to be 90% sure ---------------------------------------
NOISES = (0.25, 0.5, 0.75, 1.0)
GAPS = (0.25, 0.5, 0.75, 1.0, 1.5)
CAP_SESSIONS = 8


def figure_5(seeds, out):
    """Pieces of four 4s it takes before the model is 90% sure which of two athletes is quicker,
    for a true gap between them of `GAPS` s/500, at several noise levels.

    Like Figure 2 this needs no margins: the doubt about a gap after k pieces comes from the
    line-ups alone, and the model is 90% sure once the gap is 1.28 of those standard deviations
    clear of zero (the same rule session_design.pieces_needed uses). Each session is a new day
    of 8 pieces, with new lane biases. The line is the median over every same-side pair and
    `seeds` random rotations; past CAP_SESSIONS sessions a pair counts as "not within reach"."""
    z = NormalDist().inv_cdf(0.90)
    cap = CAP_SESSIONS * RUNS_PER_SESSION
    squad = pretend_squad(rng_for(5, 0))
    stroke_side, bow_side = sides(squad)
    pairs = same_side_pairs(stroke_side, bow_side)
    split = dict(zip(squad["name"], squad["split"]))
    needed = {(noise, gap): [] for noise in NOISES for gap in GAPS}
    for seed in range(seeds):
        schedule = rotation_schedule(stroke_side, bow_side, 4, 4, cap, rng_for(5, seed))
        crews = [[crew_order(boat) for boat in run] for run in schedule]
        for noise in NOISES:
            first = {(pair, gap): np.inf for pair in pairs for gap in GAPS}
            for k in range(1, cap + 1):
                cov, at = schedule_covariance(crews[:k], squad, FOURS, PIECE_LENGTH, noise=noise,
                                              session_length=RUNS_PER_SESSION)
                for pair in pairs:
                    sd = difference_sd(cov, at, split, *pair)
                    for gap in GAPS:
                        if first[(pair, gap)] == np.inf and gap / sd >= z:
                            first[(pair, gap)] = k
                if all(v < np.inf for v in first.values()):
                    break
            for (pair, gap), k in first.items():
                needed[(noise, gap)].append(k)

    rows = []
    for (noise, gap), ks in needed.items():
        # "never within the cap" is counted as cap + 1 so the percentiles can be taken, then
        # written back as infinity: a median of "more than 64" is reported as such, not as 65
        ks = np.array([k if np.isfinite(k) else cap + 1 for k in ks], dtype=float)

        def beyond(value):
            return float(value) if value <= cap else float("inf")

        rows.append({"noise": noise, "gap": gap,
                     "median_pieces": beyond(np.percentile(ks, 50, method="lower")),
                     "p25": beyond(np.percentile(ks, 25, method="lower")),
                     "p75": beyond(np.percentile(ks, 75, method="lower")),
                     "share_within_cap": float(np.mean(np.isfinite(ks))), "cap_pieces": cap,
                     "cases": len(ks)})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "fig5_pieces_to_90.csv"), index=False)

    figure = Figure(title="Pieces of four 4s needed to be 90% sure who is quicker")
    panel = figure.panels[0]
    for noise, colour in zip(NOISES, BLUES):
        part = table[table["noise"] == noise]
        shown = part["median_pieces"].clip(upper=cap)
        panel.line(part["gap"], shown, colour, label=f"noise {noise:g} s per margin")
    panel.reference(list(GAPS), [cap] * len(GAPS), label=f"not reached in {CAP_SESSIONS} sessions")
    panel.xlabel = "true gap between the two athletes (s/500)"
    panel.ylabel = "pieces raced"
    panel.ylim = (0, cap * 1.45)          # headroom so the legend sits clear of the lines
    panel.title = f"median over all same-side pairs and {seeds} rotations; 8 pieces to a session"
    figure.save(os.path.join(out, "fig5_pieces_to_90.png"))
    return table


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true",
                        help="a few seeds per figure: checks everything builds, in seconds")
    parser.add_argument("--out", help="folder to write into (default paper/figures, or a temporary "
                                      "folder with --quick)")
    parser.add_argument("--only", help="comma-separated figure numbers, e.g. 2,4")
    args = parser.parse_args(argv)

    out = args.out or (tempfile.mkdtemp(prefix="paper-figures-") if args.quick
                       else os.path.join(ROOT, "paper", "figures"))
    os.makedirs(out, exist_ok=True)
    seeds = QUICK if args.quick else FULL
    wanted = [int(n) for n in args.only.split(",")] if args.only else list(FIGURES)
    started = time.perf_counter()
    for number in wanted:
        began = time.perf_counter()
        extra = {"designer": DESIGNER["quick" if args.quick else "full"]} if number == 2 else {}
        FIGURES[number](seeds[f"fig{number}"], out, **extra)
        print(f"figure {number}: {time.perf_counter() - began:5.1f} s")
    print(f"all done in {time.perf_counter() - started:.1f} s; written to {out}")
    return out


if __name__ == "__main__":
    main()
