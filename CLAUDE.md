# Working on this repo

A Streamlit app that works out how fast each rower is from seat-racing margins.
`model.py` holds the maths (`recency.py` the date weighting, `backtest.py` the half-life test), `session_design.py` the planning of a multi-boat session,
`recording.py` the saved plan and recording it run by run on Enter Piece,
`gps.py` finding and timing pieces in a phone's GPS track,
`storage.py` the CSV/Sheets layer, `pages/` the screens, `tools/` the odd jobs,
`scripts/make_paper_figures.py` the write-up's figures, rebuilt from simulations into `paper/figures/`.

## Real athlete data never goes on GitHub

The club's own data lives in files that are gitignored and must stay untracked:

- `private/` — the whole folder, and everything under it. Old seasons imported from the
  club's own spreadsheets: real names, crews and margins. `tools/import_history.py` reads
  and writes only in here.
- `squad.csv`, `pieces.csv`, `seat_races.csv`, `margins.csv` — real names, ergs and margins
- `gsheets_key.json` — a live Google service-account key. Never read it, move it,
  print it or commit it.
- `.streamlit/secrets.toml` — squad passwords
- GPS tracks — any `.gpx` or `.fit` file, and GPS CSVs (named by date like GPSLogger's
  `20260110.csv`, or with "gps" in the name). A track says where real people were. The GPS
  pieces page only ever holds uploads in memory and never writes them to disk; keep it that
  way, and make test tracks in code (see `tests/test_gps.py`).

Everything tracked here runs on the fakes instead: `sample_squad.csv` and
`sim_pieces.csv`, whose athletes are called "Athlete 01"…"Athlete 16". New
fixtures, tests and examples use generated or "Athlete NN" names too. Never copy
a real name into a tracked file, a test, a comment or a commit message, and never
`git add -f` an ignored file.

`tools/real_data_guard.py` refuses a commit that stages one of those files. Two
hooks call it: git's own `pre-commit`, which catches every commit from anywhere,
and Claude Code's, which refuses the command before git runs. In a fresh clone,
point git at the hook once:

```bash
git config core.hooksPath .githooks
```

It is a backstop, not permission to try, and `--no-verify` walks straight past
it. The guard reads file names only, never contents — `gsheets_key.json` is a
live key.

## Running it on a folder of files

`SEAT_RACE_DATA=some/folder streamlit run app.py` reads `squad.csv`, `pieces.csv` and
`margins.csv` from that folder, never opens Google Sheets and never asks for a password.
That is how the club's own imported history is looked at, so point it at a folder inside
`private/` and nothing leaves the laptop.

## Run the tests before every commit

```bash
pytest tests -q
```

Ninety-two checks. Eleven in `tests/test_model.py` that the fit recovers scores
it was given, agrees with the old single-swap model, puts fours and eights on
one scale, estimates its own noise, and reads a result remembered only as a
margin as exactly the race it came from; seven in `tests/test_storage.py` on
reading and writing the pieces table and the demo's dated pretend season; ten in `tests/test_session_design.py` that
every designed session is one a coach could row, that it beats swapping one
athlete at a time, and that a seed always gives the same session; seven in
`tests/test_import_history.py` that an import drops the void runs, halves the
doubtful ones, and never wipes a 2k somebody typed in by hand; thirteen in
`tests/test_uncertainty.py` that "the chance A is quicker than B" matches a
simulation, that the "more pieces needed" promise really gets a pair to 90% sure,
and that favouring a pair in the designer helps it; fourteen in
`tests/test_recency.py` that old results fade by the half-life (never to nothing),
that fading doesn't distort the noise estimate, and that a short half-life tracks
improving athletes while a long one is steadier when nobody changes, and that
the half-life comparison names one best and says which others can't be told apart; six in
`tests/test_recording.py` that a saved four-boat, eight-run plan records run by run and
fits, that old two-boat plans still load, that a corrected crew is the one saved, and that
void runs, re-recording and moving a session to another date behave; eleven in
`tests/test_gps.py` on made-up tracks that GPX and CSV read alike, that the three pieces
are found with the right durations and splits, that unsure points are dropped, that gates
time the same water whatever the start, and that the guard refuses GPS tracks; four in
`tests/test_paper_figures.py` that every paper figure still builds in `--quick` mode, that the
same seeds give the same numbers, that rotating four 4s still beats one swap, and that the
designer's optimised sessions beat random rotations; nine in
`tests/test_robust.py` that one piece 15 s out barely moves the robust scores or the noise while
it drags the plain fit, that the bad piece gets almost no weight and is still shown, that clean
racing comes out nearly unchanged, that a voided run is still gone entirely, and that the robust
95% ranges still hold the truth 95% of the time, for comparisons between two athletes as well as
for single scores. Each file also
runs on its own as a script. Fix a failure before committing —
a wrong score here sends the wrong person to the bank.

## Explain each change in plain English

Comments and docstrings are aimed at a physics student with basic probability,
not at a statistician: say what a line is for and why, not just what it does.
Keep the units explicit everywhere — scores are **seconds per 500 m for one
rower, positive = faster** — and keep showing a coach the uncertainty next to
every number. The same register applies to commit messages and to README.md:
describe what changed and why in a sentence anyone in the boathouse could read.

Python 3 with numpy, pandas and streamlit only. No new dependencies.
