# Working on this repo

A Streamlit app that works out how fast each rower is from seat-racing margins.

## File map

- `model.py` the fit; `recency.py` date weighting; `backtest.py` the half-life test
- `session_design.py` plans a multi-boat session; `recording.py` the saved plan, recorded run by run
- `gps.py` finds and times pieces in a phone's GPS track; `gps_results.py` times every boat of a
  piece over the same water and turns it into a pieces-table row (`scripts/wind_study.py` is why wind isn't modelled)
- `selection_report.py` the coach's printable selection report, one page per side
- `storage.py` the CSV/Sheets layer; `pages/` the screens; `tools/` odd jobs
- `scripts/make_paper_figures.py` rebuilds the write-up's figures into `paper/figures/`

## Key modelling facts

- Scores are **seconds per 500 m for one rower, positive = faster**.
- Each boat in each piece is one equation: its gap to Boat 1 = difference in crew average
  ability + that boat's offset for the day. Dividing by crew size puts 8s, 4s and 2s on one scale.
- Bayesian ridge: everyone starts at their erg prediction. Margin noise is estimated from the data.
- Student-t robust fit: wild pieces get a weight near 0 but are still shown.
- Results fade with age (half-life default 28 days, never below 5%); the date comes from the session name.
- A result known only as "A beat B by x s" is halved: a swap moves the gap between boats by
  twice the difference between the two athletes. It has no boat offset (the swap cancels it).

## Real athlete data never goes on GitHub

These are gitignored and must stay untracked. Never `git add -f` them:

- `private/` and everything under it (imported seasons; `tools/import_history.py` works only here)
- `squad.csv`, `pieces.csv`, `seat_races.csv`, `margins.csv`
- `gsheets_key.json`: a live key. Never read, move, print or commit it.
- `.streamlit/secrets.toml`: squad passwords
- GPS tracks: any `.gpx`/`.fit`, and CSVs named by date (`20260110.csv`) or with "gps" in the name.
  Uploaded tracks stay in memory and are never written to disk; tests build tracks in code.

Tracked files use only fakes (`sample_squad.csv`, `sim_pieces.csv`, "Athlete 01"…"Athlete 16").
Never put a real name in a tracked file, test, comment or commit message.

`tools/real_data_guard.py` (git `pre-commit` and Claude Code hooks) refuses commits that stage
those files, by name only. It is a backstop, not permission to try; never use `--no-verify`.
In a fresh clone: `git config core.hooksPath .githooks`.

To look at real data locally: `SEAT_RACE_DATA=private/<folder> streamlit run app.py` reads
`squad.csv`, `pieces.csv` and `margins.csv` there, never opens Google Sheets or asks for a password.

## Run the tests before every commit

`pytest tests -q`. All must pass; fix a failure before committing. `--skip-slow` is only for
quick looks in between (CI ignores it). A wrong score sends the
wrong person to the bank. Each test file also runs on its own as a script.

## Explain each change in plain English

- Comments and docstrings are for a physics student with basic probability: say what a line is
  for and why, not just what it does.
- Keep units explicit, and show a coach the uncertainty next to every number.
- Commit messages and README.md: one sentence anyone in the boathouse could read.
- Python 3 with numpy, pandas and streamlit only. No new dependencies.
