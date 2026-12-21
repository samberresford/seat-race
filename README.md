# Seat Racing

[![tests](https://github.com/samberresford/seat-race/actions/workflows/tests.yml/badge.svg)](https://github.com/samberresford/seat-race/actions/workflows/tests.yml)

A crew selection tool I built for the University of Exeter Boat Club (about 300 members). It plans seat races, records results on the launch, and learns from every result how much each athlete really moves a boat compared with what their erg score predicts. Every number comes with how sure it is.

**Try the demo:** [seat-race-demo.streamlit.app](https://seat-race-demo.streamlit.app). It uses a made-up squad and a pretend season, so there's no real athlete data, and anything you change stays in your own browser tab. The app may take about 30 seconds to wake up.

![The Plan page's multi-boat session designer: four 4s over eight runs, with a 95% range of 1.61 s/500 per comparison against 3.20 s/500 for one swap at a time](screenshot.png)

<table>
<tr>
<td width="33%"><img src="docs/selection.png" alt="The Selection page: who's in on each side, with boat-moving scores and pieces rowed"></td>
<td width="33%"><img src="docs/learning.png" alt="The Learning page: margins learned from, how much ergs explain, the noise per margin, and each athlete's boat-moving score with a 95% range"></td>
<td width="33%"><img src="docs/gps-pieces.png" alt="The GPS pieces page saving a made-up outing as results: each boat timed over the same water, with the margin, heading and a confirm button"></td>
</tr>
<tr>
<td align="center"><b>Selection</b>: who's in, and how sure</td>
<td align="center"><b>Learning</b>: scores with 95% ranges</td>
<td align="center"><b>GPS pieces</b>: tracks saved as results</td>
</tr>
</table>

## Try it in 2 minutes

Open the [demo](https://seat-race-demo.streamlit.app) (give it about 30 seconds to wake up). Everything below uses the made-up squad and its pretend season, and nothing you do is kept.

1. **Plan.** Open *Multi-boat session*, set **Boats** to 4, and add athletes until each side shows 8. Switch on **Design the session**. In a second or two it shows how tight this session's comparisons would be (about 1.6 s/500) against swapping one athlete at a time (about 3.2 s/500), and the run sheet. Press **Use this session** to save it.
2. **Enter Piece.** The first run comes up with every boat's crew filled in. Type a time for each boat and save; the next run comes up.
3. **Selection.** Pick the boat you're selecting for. You'll see who's in on each side, the chance each athlete is quicker than the next, and how many more pieces would settle each close call.
4. **Learning.** Each athlete's boat-moving score: how much better or worse than their erg they move a boat, in seconds per 500 m, with a 95% range.
5. **GPS pieces.** Leave *Try it with a made-up outing* on to see three pieces found and timed in two pretend boats' tracks.

## The problem

Crew selection usually leans on erg scores plus a coach's eye for technique. Ergs miss technique and rhythm, and "technique scores" are guesses that vary from coach to coach. Seat racing measures both, but it's easy to run badly: unbalanced crews, predictable swaps, results lost in notebooks, and seats decided by one noisy piece.

## What it does

| Page | What it's for |
|---|---|
| **Squad** | Athletes, sides and best 2ks, plus the current order on the water |
| **Plan** | Two ways to plan. Two boats swapping one athlete at a time, with the swaps a coach would want (close calls, seats on the line) in an order athletes can't predict. Or a whole **multi-boat session**: 2-4 boats, everyone racing every run, designed so its results come out as tight as possible |
| **Enter Piece** | On the launch, a saved plan comes up run by run with every boat's crew filled in, so the coach only types each boat's time. A run can be marked void, and a crew corrected if someone sat in the wrong boat |
| **Selection** | Who's in, the **chance** each athlete is quicker than the next, **how many more pieces** would settle each close call, which results look wrong, and a one-page printable report per side for the coaches |
| **Results** | Every head-to-head between two athletes, including old results that survive only as a margin |
| **Learning** | What the model has learned: how much ergs explain, each athlete's boat-moving score with a 95% range, and each stroke's effect |
| **Access** | For the admin: each squad's password in the club version |
| **Half life** | Tests, on your own racing, how fast old results should fade |
| **GPS pieces** | Finds and times the pieces in a phone's GPS track (Gpx2go or GPSLogger), optionally between two fixed points on the course, and sets boats side by side. Once every boat of a piece is matched to its crew, times each boat over the same water and saves the margins as results, marked as from GPS, after a confirm button. The wind from a forecast can be stored with them |

## How it works

- **Every piece counts.** Each boat in each piece is one equation: the gap to Boat 1 comes from the difference in the two crews' average ability, plus an offset for that boat that day (its lane, cox and rigging). Solving them all at once uses pieces where half a crew rotated, two athletes swapped, or four boats raced together. The old approach needed a clean single swap and threw everything else away. Dividing by crew size puts eights, fours and pairs on one scale.
- **Honest about uncertainty.** Everyone starts at "as quick as their erg says" and only moves as the racing backs it up (Bayesian ridge regression). The noise in a timed margin is measured from the data itself, and every score carries a 95% range that allows for that measurement being only an estimate.
- **Sessions designed before they're rowed.** How precise a session's results will be depends only on who races whom, not on the margins. So the Plan page tries a few thousand valid line-ups and keeps the best. On the made-up squad, four 4s rotating over eight runs gives a 95% range of **1.6 s/500** on a comparison, against **3.2 s/500** for one swap at a time with the same athletes, boats and number of runs: half the uncertainty.
- **How sure, and how much more racing.** For any two athletes, the Selection page gives the chance one is genuinely quicker, from the fit's full covariance. For each pair on the selection line, it says how many more standard sessions would get them to 90% sure, or that they're too close to call. The multi-boat designer can then favour those pairs.
- **Recent racing counts more.** Each result fades with age, by default to half its weight after 28 days and never below 5%, so an athlete who improved in November isn't held back by March. The date comes from the session's name. The half-life page replays your season, predicting each session from the ones before it, and shows which half-life predicts best, or says honestly that several can't be told apart yet.
- **One bad piece can't decide a seat.** A crab or a steering mistake gives a margin far outside the stopwatch's usual wobble. Instead of assuming every margin wobbles like a bell curve, the fit assumes a Student-t, which allows the odd wild one, and works out from the racing itself how much to believe each piece: an ordinary piece keeps a weight near 1, a wild one falls towards 0. The Selection page lists each doubtful piece with its automatic weight, and has a switch to turn this off. A coach's own "check" and "void" marks still work on top.
- **Old seasons too.** Most seat racing leaves only "A beat B by 1.4 s" in a notebook. Those results go into the same equations, halved, because a swap moves the gap between the boats by twice what the two athletes differ by. `tools/import_history.py` turns old spreadsheets into the app's tables: void runs are dropped, doubtful ones count half, and a 2k typed in by hand is never overwritten.

## Tested

`pytest tests -q` runs 108 automated checks in about 13 seconds, and **GitHub Actions runs them all on every push and pull request**. While working, `pytest tests -q --skip-slow` leaves out the 13 slow statistical checks and takes about 2 seconds. A wrong score here sends the wrong person to the bank. The tests run on made-up data where the right answer is known: `simulate_season.py` builds a pretend season with hidden scores and lane biases, and the fit recovers the scores with a correlation of about 0.95. They also check that:

- the session designer only builds sessions a coach could row, and its promised error bars are the ones the fit delivers;
- a designed four-boat session recorded run by run on Enter Piece fits correctly, voids and crew corrections included;
- GPS pieces are found with the right durations and splits on made-up tracks, and points the phone wasn't sure of are dropped;
- the chance that one athlete is quicker than another matches a simulation of the same racing;
- fading by age tracks improving athletes without distorting the noise estimate;
- a result remembered only as a margin reads exactly as the race it came from, and an import drops void runs and never wipes a 2k typed in by hand;
- one piece 15 s out (a crab) barely moves the robust scores or the noise estimate, while it drags the plain fit by about a second;
- a 95% range on the gap between two athletes holds the true gap 95% of the time, and a single athlete's range does too without being made wider than it needs to be;
- the figures for the write-up still build, and the same seeds give the same numbers.

## Reproducing the figures

Every figure in the write-up is rebuilt from simulations of the made-up squad, with fixed seeds, so anyone gets the same numbers:

```
python scripts/make_paper_figures.py           # about three minutes on a laptop
python scripts/make_paper_figures.py --quick   # a few seeds each, a couple of seconds: checks it all still builds
```

The full run writes a PNG for each figure into `paper/figures/`, and beside it a CSV of the numbers that were drawn. `--quick` writes to a temporary folder instead, so it never overwrites them; `--only 2,4` rebuilds just some.

| Figure | What it shows |
|---|---|
| 1 | How close the fitted speeds get to the true ones as pieces are added: one pair swapping at a time against half of each crew rotating, both in four 4s, averaged over 200 simulated squads with the middle 80% shaded |
| 2 | The 95% range left on a comparison by one-swap, four 4s rotating at random, the session designer's optimised four 4s (the best of 2,000, as on the Plan page) and two 8s rotating, for one session of 8 and of 16 runs. Worked out from the line-ups alone, so it needs no simulated margins |
| 3 | The half-life test on twelve-week seasons, one where four athletes improve and one where nobody changes |
| 4 | Calibration: how often the true score, and the true gap between two athletes, lands inside the model's own 50% to 99% ranges |
| 5 | How many pieces of four 4s it takes to be 90% sure who is quicker, by the true gap between them and the noise in a margin |

The figures are drawn with Pillow, which comes with Streamlit, so there is nothing extra to install.

## Keeping athlete data private

- **The public demo** runs on a made-up squad ("Athlete 01" to "Athlete 16"), and each visitor gets a private copy that vanishes when the tab closes.
- **The club version** saves to a private Google Sheet. Each squad signs in with its own password and only sees its own athletes.
- **Nothing real goes on GitHub.** The club's files (names, ergs, results, imported seasons, the Google key, passwords) are gitignored. A guard script runs from git's pre-commit hook and from Claude Code's hook, and refuses any commit that would include one of them.
- **GPS tracks never leave memory.** A track shows where people were, so uploads are never saved to disk, and the guard refuses any `.gpx`, `.fit` or GPS CSV file. Only the margins, the length of water, each boat's heading and the wind are saved.
- **Imported history stays on the laptop.** `SEAT_RACE_DATA=some/folder streamlit run app.py` reads a folder of files and never opens Google Sheets.

## Run it yourself

```
pip install -r requirements.txt
git config core.hooksPath .githooks   # turn on the guard against committing real data
python simulate_season.py             # optional: a pretend season for the Learning page
pytest tests -q                       # optional: the checks above
streamlit run app.py
```

Without any setup it runs on `sample_squad.csv`, a made-up squad, and saves to local files. To look at a season imported from old spreadsheets:

```
python tools/import_history.py                   # old run and margin files -> the app's tables
SEAT_RACE_DATA=some/folder streamlit run app.py   # reads only that folder; nothing is uploaded
```

The public demo starts from `demo_app.py` with `demo = true` in its secrets.

<!-- TODO (Sam): update "What I learned" for the newer work - the multi-boat session designer, the chance-quicker and pieces-needed figures, recency weighting and the half-life backtest, the history import, CI, and the data-protection hook. Left as it was on purpose. -->
## What I learned

- Turning a coaching problem into rules a program can follow, and deciding where the program should refuse to decide.
- Python, pandas, NumPy and Streamlit, starting from close to zero.
- Building a model that is honest about uncertainty, and testing it on simulated data where the right answers are known.
- Why fitting every piece at once beats fitting the differences between pieces: overlapping differences aren't independent measurements, and treating them as if they were makes the error bars look better than they are.
- Building for real users: captains, a phone on a launch, and data that has to stay private.

<!-- TODO (Sam): update the line below on how Claude was used. Left as it was on purpose. -->
Built with Python, pandas, NumPy, Streamlit and Google Sheets. I used Claude (AI) as a tutor and pair-programmer while learning; the design decisions are mine.
