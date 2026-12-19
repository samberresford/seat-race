# Seat Racing

[![tests](https://github.com/samberresford/seat-race/actions/workflows/tests.yml/badge.svg)](https://github.com/samberresford/seat-race/actions/workflows/tests.yml)

A crew selection tool I built for the University of Exeter Boat Club (about 300 members). It plans seat races, records results on the launch, and learns from every result how much each athlete really moves a boat compared with what their erg score predicts.

**Try the demo:** [seat-race-demo.streamlit.app](https://seat-race-demo.streamlit.app). It uses a made-up squad and a pretend season, so there's no real athlete data, and anything you change stays in your own browser tab. The app may take about 30 seconds to wake up.

![The Plan page](screenshot.png)

## The problem

Crew selection usually leans on erg scores plus a coach's eye for technique. Ergs miss technique and rhythm, and "technique scores" are guesses that vary from coach to coach. Seat racing measures both, but it's easy to run badly: unbalanced crews, predictable swaps, results lost in notebooks, and seats decided by one noisy piece.

## What it does

| Page | What it's for |
|---|---|
| **Squad** | Athletes, sides and best 2ks, plus the current order on the water |
| **Plan** | Picks who races, keeps the strokes fixed, builds even crews and chooses the swaps a coach would want (close calls, unanswered questions, seats on the line), with randomness so athletes can't predict them. Also designs a whole multi-boat session: 2-4 boats, everyone racing every run |
| **Enter Piece** | On the launch: record each piece's margin or every boat's time, straight from the saved plan. Two, three or four boats |
| **Selection** | Who's in, how sure the evidence is, which results look wrong, and which pieces would settle the remaining seats (these feed back into the next plan) |
| **Results** | Every head-to-head (two boats, one athlete swapped), plus older results that survive only as a margin, and a direct-race check for any two athletes |
| **Learning** | What the model has learned: how much ergs explain, each athlete's boat-moving score, and each stroke's effect |

## How it works

- **The learning model:** every boat in every piece is one equation. For each boat racing against Boat 1,

  *margin per 500 m = (Boat 1's total ability − that boat's total ability) ÷ crew size + that boat's offset for the session*,

  where *ability = erg weight × erg speed + boat-moving score*, and the stroke of each boat adds their stroke effect on top. Dividing by the crew size is what puts 8s, 4s and 2s on one scale: a boat travels at the **mean** ability of its crew, so a seat in an eight counts for an eighth and a seat in a four for a quarter.
- **The offsets:** each boat gets a free number per session, which soaks up its lane, its cox's weight, its rigging — anything that stays the same for that boat all session. Nothing has to be assumed about them: the model works them out alongside everything else, and a mid-session lane change simply starts a fresh one. That's the job the old version of this model did by subtracting one piece from the next, and it's what lets the new one use pieces where half a crew rotated, where two athletes swapped, or where three or four boats raced at once — all of which the old one threw away.
- **Solving it:** regularised least squares (Bayesian ridge regression). Every athlete starts at "as quick as their erg predicts" and only moves away as the pieces back it up, with a 95% range on every score. The noise level — how much a single timed margin wobbles — is measured from the leftovers once there are enough pieces. With three or four boats, every margin is measured against Boat 1 and so shares Boat 1's own timing wobble; each piece's margins are whitened before the fit, which is what keeps the error bars honest.
- **Designing a session before it's rowed:** the error bars a session will produce don't depend on the margins at all - they come out of who races whom, and nothing else. So the Plan page can try a few thousand valid sessions and keep the one whose comparisons would come out tightest, before anyone pushes off the pontoon. You give it the athletes, 2 to 4 boats and a number of runs; every athlete races every run, keeps their side, and one stroke-sider and one bow-sider move to another boat between runs, with each boat keeping its hull and cox all session so its own bias cancels out. On the made-up squad, four 4s over eight runs gives an average 95% range of **1.6 s/500** on a same-side comparison against **3.2 s/500** for swapping one athlete at a time - the same athletes, boats and number of runs, but about half the uncertainty. In two 8s the gain is only about 7%: a swap there moves an eighth of the boat rather than a quarter, and with two boats there's nowhere else for anyone to go.
- **Results that are only a margin:** most seat racing leaves nothing but "A beat B by so many seconds" — a line in a notebook, or a message after the session, long after the boats' times are gone. Those go into the very same equations as a timed piece, so a squad whose older racing is only remembered that way is ranked on one scale with everything it has rowed since. The one thing to get right is what the margin means: a swap moves the quicker athlete into one boat and out of the other, so the gap between the boats changes by **twice** what the two athletes differ by, and the recorded margin is halved before it goes in. A remembered margin also carries no offset — the bias cancelled when the swap was raced — and twice the wobble of a single timed margin, because it is the difference of two of them. `tests/test_model.py` pins that down: the same race entered as a margin and entered as both timed pieces gives the same scores and the same error bars, to twelve decimal places.
- **Results the coach half believes:** a run with an odd time or an estimated margin is still evidence, just not a whole piece of it. A weight of 0.5 makes it count half, which is exactly the same as saying its margin is √2 times as noisy; a weight of 0 throws a void run away entirely.
- **Spotting swaps:** the Results page still reads head-to-heads the old way — consecutive two-boat pieces where exactly one athlete swapped, lanes unchanged — because "have these two actually raced each other?" is a separate question from "how quick is everyone?". A swap changes both boats, so the athlete difference is half the change in margin.
- **Testing it:** `simulate_season.py` makes a pretend season with hidden boat-moving scores: six sessions of one-at-a-time swaps, plus one session of four 4s rotating half of each crew every piece with a lane bias on every boat. The model recovers the hidden scores with a correlation of about 0.95, and recovers the lane biases it was never told about. `tests/test_model.py` checks the rest: that 4s and 8s land on the same scale, that a lane bias moves nobody's score, that an athlete who never changes boat comes out at 0 with a wide range rather than a confident wrong number, and that the noise it measures is the noise that was put in. `tests/test_session_design.py` does the same for the session designer: that every session it builds is one a coach could actually run, that it beats one swap per run, that the same seed gives the same session, and that the error bars it promises in advance are the ones the fit really produces.
- **How sure the ranking is:** the Selection page says, next to every seat call and in a grid for each side, the chance that one athlete is genuinely quicker than another. It is worked out from the fit's whole covariance, not from two error bars: two athletes who raced each other share some of their doubt, and that shared part cancels in the comparison. In plain terms, 60% is a lean (you'd expect to be wrong about 1 time in 2.5), 80% fairly sure, and 95% firm (wrong about 1 time in 20). It is the model's belief, so it leans on the erg order until pieces say otherwise.
- **How much more racing it would take:** for each athlete just inside or outside the cut, the page works out how many more pieces of a standard session (four fours, eight pieces, a stroke-sider and a bow-sider rotating out of every boat) it would take to get their comparison with the athlete next to them to 90% sure, using the same machinery as the session designer with the pieces already rowed counted in. It assumes the gap stays where it is now; if the pair can't be separated even after four more sessions it says "too close to call", and says how big a gap would have been callable. The Plan page's multi-boat designer can then count those pairs extra, so it favours the athletes who most need racing.
- **Recent racing counts more:** each piece and margin is weighted by `0.5 ^ (days before the latest session / half-life)`, with a 28-day half-life unless the Learning page says otherwise. The date is read from the session's name (`2026-11-14 Sat`); last season has none, so `recency.py` gives each season one approximate date in a single place (2025/26 = 1 March 2026 for now). A result never drops below 5% of full weight, so old racing fades to a starting point instead of vanishing, and a session with no date is not faded.
- **Choosing the half-life:** `backtest.py` goes through the sessions in date order, fits only the earlier ones, and measures how well that predicts the next session's margins (each boat's own offset is fitted on the session being scored, since no earlier session could know it). Run it with a few half-lives once there is a season of real data and keep the one that misses least. On a pretend season where four athletes improve it prefers a short half-life (19 of 20 seeds); where nobody changes it prefers a long one (20 of 20). The **Which half-life fits?** page runs it for you on your own racing: it tabulates each half-life's typical miss, says which are clearly worse than the best and which simply can't be told apart yet (with only a few sessions, most can't), and can save the winner as the app's half-life.
- **Selection:** a seat is only called when the two athletes have raced directly, the margin is clear, and the overall evidence agrees.

## Run it yourself

```
pip install -r requirements.txt
python simulate_season.py      # optional: a pretend season for the Learning page
python tests/test_model.py     # optional: checks the maths (or: pytest tests)
streamlit run app.py
```

To look at a season that lives in a folder of files instead — one imported from old
spreadsheets, say — point the app at that folder and it will never open Google Sheets or ask
for a password:

```
python tools/import_history.py             # old run and margin files -> the app's tables
SEAT_RACE_DATA=some/folder streamlit run app.py
```

Old files rarely have anyone's erg in them. Add a `best_2k` column to the athlete file, or
type the times into the `squad.csv` the import writes — re-running won't wipe them. With no
2k anywhere, everyone gets the same placeholder, which makes the erg column of the fit
exactly zero, so the ergs say nothing and the ranking is the racing alone; an athlete missing
a 2k among real ones gets the squad average instead, which says nothing about them either
way rather than claiming they are slow.

Without any setup it runs on `sample_squad.csv`, a made-up squad, and saves to local files. The public demo starts from `demo_app.py` with `demo = true` in its secrets, which gives every visitor their own copy of the made-up data. The club version saves to a private Google Sheet: each squad signs in with its own password and only sees its own athletes and results, and nobody using the app can see the sheet itself. Real athlete data never goes on GitHub: the club's own files are gitignored, and `git config core.hooksPath .githooks` turns on a pre-commit hook that refuses a commit holding one of them.

## What I learned

- Turning a coaching problem into rules a program can follow, and deciding where the program should refuse to decide.
- Python, pandas, NumPy and Streamlit, starting from close to zero.
- Building a model that is honest about uncertainty, and testing it on simulated data where the right answers are known.
- Why fitting every piece at once beats fitting the differences between pieces: overlapping differences aren't independent measurements, and treating them as if they were makes the error bars look better than they are.
- Building for real users: captains, a phone on a launch, and data that has to stay private.

Built with Python, pandas, NumPy, Streamlit and Google Sheets. I used Claude (AI) as a tutor and pair-programmer while learning; the design decisions are mine.
