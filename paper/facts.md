# Fact sheet: numbers for the write-up

Every number below comes from simulated data on the made-up 16-athlete squad
(`sample_squad.csv`, 8 stroke side and 8 bow side). None of it comes from real athletes.

Units, as in the app:
- Scores and gaps are **seconds per 500 m for one rower**, positive = faster.
- "Noise" is the wobble of one timed margin, in seconds, over a 1000 m piece.
- A "95% range" is ± 1.96 standard deviations.

Rebuild the figures (and their CSVs, which hold the exact numbers drawn) with
`python scripts/make_paper_figures.py`. That takes about 3 minutes and writes to `paper/figures/`.
Test numbers come from running a test file as a script, for example `python tests/test_robust.py`,
which prints each check's numbers.

## Shared simulation settings

These hold for every figure unless a section says otherwise. Source: `scripts/make_paper_figures.py`
and `simulate_season.py`.

| Setting | Value |
|---|---|
| Hidden boat-moving score per athlete | drawn from Normal(0, 1.5) s/500 |
| Hidden stroke effect | Normal(0, 1.0) s/500, stroke side only |
| Margin noise | 0.5 s per margin |
| Piece length | 1000 m |
| Lane / cox / rigging bias per boat | spread 1.0 s over the piece, fixed for a session |
| Session | 8 runs |
| Model prior | erg weight 1 ± 0.5; boat-moving 0 ± 1.5 (TECH_SPREAD); stroke 0 ± 1.0 |
| Robust fit | Student-t, 6 degrees of freedom |
| Recency default | half-life 28 days, weight floor 0.05 |

## Accuracy as pieces are added (Figure 1)

Source: `paper/figures/fig1_accuracy_vs_pieces.csv`, built from 200 squads per point.
- Error is the RMS distance between fitted and true on-water speed (erg + boat-moving), after
  removing the squad average.
- Values below are means, with the 10th–90th percentile range across squads in brackets.

| Pieces raced | One pair swapped per run | Four 4s, half of each crew rotating |
|---|---|---|
| 0 (ergs only) | 1.45 (1.09–1.84) | 1.45 (1.09–1.84) |
| 8 | 1.24 (0.87–1.71) | 0.68 (0.46–0.90) |
| 16 | 0.92 (0.61–1.25) | 0.48 (0.28–0.71) |
| 32 | 0.57 (0.32–0.87) | 0.39 (0.20–0.66) |

- Rotating four 4s reaches in **8 pieces** (0.68) the accuracy one-swap reaches only at about **24** (0.69).
- Conditions: 4 sessions of 8 runs at most. Noise and lane biases are as in the shared settings.

## Uncertainty by session design (Figure 2)

Source: `paper/figures/fig2_uncertainty_by_design.csv`.
- The figure gives the median 95% range (±) on "is A quicker than B?" over every same-side pair,
  before any margin is timed.
- These ranges depend only on the line-ups and the 0.5 s noise, so they need no simulated margins.
- Random designs use 200 sessions. "Designed" means 20 runs of the Plan page's designer, each
  searching 2,000 candidates.

| Runs | One-swap | Four 4s (random rotation) | Four 4s (designed) | Two 8s |
|---|---|---|---|---|
| 8 (one session) | ±3.19 | ±1.83 | ±1.61 | ±3.37 |
| 16 (two sessions) | ±2.20 | ±1.30 | ±1.24 | ±2.51 |

- In one session of 8 runs, one-swap leaves on average 1 same-side pair never racing opposite
  each other. The other designs leave 0.
- From `tests/test_session_design.py`, for one 8-run session found by the designer (500 candidates,
  seed 1), compared with one-swap of the same boats, athletes and runs (100 baselines):
  - two 4s are 24% tighter (±1.89 v ±2.49);
  - three 4s are 42% tighter (±1.71 v ±2.94);
  - four 4s are 49% tighter (±1.64 v ±3.19);
  - two 8s are only 7% tighter.
- From the same test file: the error bars the planner predicts before a session equal the ones the
  fit reports afterwards, to 0.0 s/500.

## Half-life (Figure 3)

Source: `paper/figures/fig3_half_life.csv`, 30 twelve-week seasons per scenario.
- The backtest RMSE predicts each session from the sessions before it, in seconds per margin.
  Its standard error is about ±0.006.

| Half-life (days) | 4 improvers (0.1 s/500 a week): backtest | Nobody changes: backtest |
|---|---|---|
| 7 | 0.612 | 0.593 |
| 14 | **0.600** | 0.573 |
| 28 (default) | 0.604 | 0.565 |
| 56 | 0.611 | 0.562 |
| 112 | 0.615 | 0.562 |
| none | 0.621 | **0.562** |

End-of-season error compared with no fading in the same season (s/500, negative = fading helped):
- With improvers: −0.045 at 14 days and −0.038 at 28 days.
- When nobody changes: +0.019 at 14 days and +0.006 at 28 days.

So the cost of fading when nobody changes is about a third of what it buys when four athletes
improve. The 28-day default is a compromise between the two scenarios. It is not the best in either.

## Calibration (Figure 4, and `tests/test_robust.py`)

Source: `paper/figures/fig4_calibration.csv`.
- 500 squads, each racing two sessions of four 4s (16 pieces).
- Brackets are a 95% bootstrap interval over squads.

| Nominal range | Athlete scores holding the truth | Same-side comparisons holding the truth |
|---|---|---|
| 50% | 49.4% (47.8–51.0) | 50.4% (49.3–51.5) |
| 68% | 68.0% (66.2–69.6) | 68.6% (67.4–69.7) |
| 90% | 90.2% (89.1–91.3) | 89.7% (88.9–90.5) |
| 95% | 95.2% (94.4–96.0) | 94.6% (94.0–95.2) |
| 99% | 98.8% (98.5–99.2) | 98.7% (98.4–98.9) |

- `test_comparisons_mean_95_percent_without_widening_single_scores`: 300 other squads with the same
  racing. 94.9% of 16,800 same-side gaps and 95.3% of 4,800 scores fall inside their 95% range.
  The test requires 94–96% for both.
- `test_the_robust_error_bars_still_mean_95_percent`: 60 squads with only 2 sessions of
  `drifting_season`. 98.3% of scores fall inside (robust fit) against 97.7% (plain fit). With this
  little racing the ranges are a little cautious, not over-confident. The test accepts 92–99%.
- `tests/test_uncertainty.py`: the formula for P(A quicker than B) agrees with counting
  200,000 draws from the fit (39.7% v 39.6%).

## Pieces needed to be 90% sure (Figure 5)

Source: `paper/figures/fig5_pieces_to_90.csv`.
- The figure gives the median pieces of four 4s (8 per session, new lane biases each session)
  before the model is 90% sure which of two same-side athletes is quicker.
- It uses 560 pair-and-rotation cases per cell. "out of reach" means more than 64 pieces (8 sessions).

| Noise \ true gap (s/500) | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 |
|---|---|---|---|---|---|
| 0.25 s | 23 | 11 | 8 | 7 | 5 |
| 0.5 s (app default) | 62 | 21 | 12 | 8 | 6 |
| 0.75 s | out of reach | 36 | 20 | 12 | 7 |
| 1.0 s | out of reach | 60 | 28 | 18 | 8 |

- At 0.5 s noise the upper quartile for a 0.25 s/500 gap is already out of reach.
- `tests/test_uncertainty.py`: when the Plan page asks for "12 more pieces" for a pair at 66%,
  3 of 3 seeded rotations reach 90% with exactly that many.

## Outlier handling (`tests/test_robust.py`)

Set-up: three weekly sessions of four 4s (24 pieces, 72 margins), with one margin made 15 s wrong.
Results over seeds 0, 1 and 2:

| Measure | Plain fit | Robust fit |
|---|---|---|
| Largest change in anyone's score from the bad margin | 0.91–1.36 s/500 | 0.023–0.033 s/500 |
| Measured noise (truth without the bad piece: 0.43–0.54 s) | 2.05–2.20 s | 0.51–0.61 s |

- The bad piece's automatic weight is 0.008. The other 23 pieces range from 0.66 to 1.48, median 1.09.
- Weight against miss, in noise-widths:

  | Miss (noise-widths) | 0 | 1 | 2 | 5 | 30 |
  |---|---|---|---|---|---|
  | Weight | 1.17 | 0.96 | 0.62 | 0.18 | 0.006 |

- With no bad piece, robust and plain scores agree to within 0.07–0.10 s/500, against ranges of
  about ±1.3. Error bars change by a factor of 1.001–1.009.
- Error-bar corrections: the t widening at 24 spare rows is ×1.053, and the robust inflation for
  3 margins is ×1.085.
- A piece the coach marks void moves the biggest score by 0.0 s/500.

## The wind finding (`scripts/wind_study.py`; `tests/test_gps_results.py`)

Set-up: 30 simulated seasons per case of four-boat rotation sessions. The table gives the RMS error
of the boat-moving scores (s/500, lower is better).

| Wind (m/s) | Start stagger (s) | Wind wobble per margin (s) | Plain | Forecast-corrected | Perfect knowledge |
|---|---|---|---|---|---|
| 0 | 0 | 0.00 | 0.60 | 0.60 | 0.60 |
| 4 | 0 | 0.48 | 0.66 | 0.66 | 0.65 |
| 4 | 60 | 1.51 | 0.73 | 0.73 | 0.64 |
| 8 | 0 | 1.13 | 0.65 | 0.62 | 0.60 |
| 8 | 20 | 2.25 | 0.76 | 0.76 | 0.64 |
| 8 | 60 | 4.07 | 0.91 | 0.93 | 0.66 |

- A forecast headwind term helps only when boats start together in strong wind (0.03 s/500).
  It does not help with staggered starts.
- A fitted "headwind × coefficient" term on a forecast alone has nothing to fit: within a piece
  every boat shares the forecast and the heading.
- Physics assumed: air drag is about a tenth of total drag in still air, which gives roughly
  1.5 s/500 slower per 1 m/s of headwind. Forecast error is 1 m/s and 15°. Gusts are a quarter of
  the wind speed, with a 40-second memory.
- From the test: a 4 m/s headwind stretches a 3.8 s margin to 4.4 s.

## Other model checks (`tests/test_model.py`)

- Recovery of hidden scores on the tracked fake season (`sim_pieces.csv` against `sim_truth.csv`;
  44 pieces in 7 sessions): correlation **0.948**, with or without the robust fit.
  - This is the README's "about 0.95". It was checked again for this sheet.
- An 8 s lane bias moves the biggest score by 8e-13 s/500. Lane bias is absorbed by the boat's offset.
- An athlete is worth the same in fours and eights: 1.200 v 1.199 s/500, against a true 1.2.
- Agreement with the old one-swap model on pure swap data:
  - worst gap 0.28 s/500;
  - RMS 0.14;
  - rank agreement 0.986.
- Hidden-score correlation in other set-ups:
  - 0.85 in one four-boat session;
  - 0.98 in eights;
  - 0.99 for three boats from 60 margins.
- An athlete who never changes boat gets no score (+0.00 ± 2.94 against a true 2.0): the model
  does not invent information.

## GPS timing (`tests/test_gps.py`, `tests/test_gps_results.py`)

- Timing a margin from average speed over shared water gives a typical error of 0.52 s, against
  2.06 s from the positions at the ends of the piece. These are simulated phone tracks.
- Pieces found in a simulated track:

  | Found | Truth |
  |---|---|
  | 219 s at 1:49.8 | 220 s at 1:49.9 |
  | 199 s at 1:44.3 | 200 s at 1:44.2 |
  | 239 s at 1:58.8 | 240 s at 1:59.0 |

- Gate timing: 216.8 s and 217.6 s against a true 217.4 s, whatever each boat's start.

## Test counts and run times

| Branch | Tests | Time |
|---|---|---|
| main, at 6bb7b00 | 107, in 12 files | 21.9 s (MacBook, Python 3.14) |
| faster-tests (PR #22) | 108 | 12.9 s; 2.3 s with `--skip-slow` |

- Open PRs each add tests: #19 +4, #20 +1, #21 +4, #22 +1. With all of them merged the suite
  would be 117.
- Tests per file on main:

  | File | Tests |
  |---|---|
  | uncertainty | 13 |
  | recency | 14 |
  | gps | 11 |
  | model | 11 |
  | session_design | 10 |
  | gps_results | 9 |
  | robust | 9 |
  | import_history | 7 |
  | storage | 7 |
  | recording | 6 |
  | selection_report | 6 |
  | paper_figures | 4 |

- GitHub Actions runs the whole suite on every push and pull request.

## Limitations: the assumptions behind these numbers

- **The simulation matches the model.**
  - Hidden scores are Normal(0, 1.5), and the prior is exactly 0 ± 1.5.
  - Noise is Gaussian, and a lane bias is constant for a whole session.
  - Real athletes, real wobble and real lanes will fit less well, so the calibration figures are a
    best case.
- **The noise level is assumed, not measured.** 0.5 s per margin over 1000 m is a guess at a well-run
  session. Figure 5 shows how strongly the pieces needed depend on it.
- **Everyone's true speed is fixed within a session**, and except in Figure 3 within a season.
  Fatigue across 8 runs, learning a new seat, and good and bad days are not simulated.
- **No crew-combination effects.** A boat is the average of its rowers plus a stroke effect. Two
  athletes who row especially well (or badly) together are not modelled.
- **The erg is assumed honest.** The prior starts everyone at their 2k, and the simulation's
  truth is erg speed plus a boat-moving score, so erg errors are not simulated separately.
  (PR #21's 5k and 30r20 conversions widen the prior but are not in these figures.)
- **One squad shape.** All figures use 16 athletes, 8 a side, mostly in fours. Eights are checked in
  tests, but not studied in a figure.
- **Wind is simulated, not measured.** The wind finding depends on the assumed physics, forecast
  error and gust model.
- **Recency is tested on one improvement pattern**: four athletes gaining a steady 0.1 s/500 a
  week. Sudden jumps (injury, illness) are not tested.
- **The calibration claims hold at 16 pieces** of four 4s. Figure 4 does not test very little racing
  (the 2-session robust test is 98%, a little cautious) or a lot of racing.
