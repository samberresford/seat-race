import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
from model import fit_learning
from recency import MIN_RECENCY_WEIGHT, SEASON_DATES, session_date
from storage import (MARGIN_COLUMNS, current_backup, load_half_life, load_margins, load_pieces, load_robust,
                     load_squad, require_password, save_half_life)

require_password()

st.title("What the app has learned")

test_mode = st.toggle("Use the pretend test season",
                      value=load_pieces().empty and load_margins().empty)

if test_mode:
    if not os.path.exists("sim_pieces.csv"):
        st.info("No test season yet. In Terminal run:  python simulate_season.py")
        st.stop()
    pieces = pd.read_csv("sim_pieces.csv")
    squad = pd.read_csv("sample_squad.csv")
    margins = pd.DataFrame(columns=MARGIN_COLUMNS)       # the pretend season is all pieces
else:
    pieces = load_pieces()
    squad = load_squad()
    margins = load_margins()
    if squad.empty:
        st.info("No athletes yet. Add your squad on the Squad page first.")
        st.stop()

if pieces.empty and margins.empty:
    st.info("No pieces to learn from yet. Enter some pieces first.")
    st.stop()

# ---- How fast old results fade -------------------------------------------------
# Athletes change, so a result from last month says less than one from last week. A result loses
# half its weight every `half-life` days, counted back from the latest session. The setting is
# saved and shared: Squad, Plan and Selection use the same one, so every page ranks alike.
saved = load_half_life()
st.subheader("Recent racing counts more")
c1, c2 = st.columns([1, 2])
fade_on = c1.toggle("Fade older results", value=saved is not None)
chosen = c2.number_input("Half-life (days)", 1, 730, int(saved or 28), 1, disabled=not fade_on,
                         help="After this many days a result counts half as much as the newest "
                              "one; after twice as many, a quarter. Short follows improvement "
                              "quickly but is noisier; long is steadier but slower to notice "
                              "an athlete who has changed.")
half_life = float(chosen) if fade_on else None
if half_life != saved:
    save_half_life(chosen, fade_on)

out = fit_learning(pieces, squad, margins=margins, half_life=half_life, robust=load_robust())
if out is None:
    st.info("None of the recorded pieces match athletes in the squad file.")
    st.stop()

if half_life:
    weights = out["recency"]
    undated = [label for label in weights if session_date(label) is None]
    st.caption(f"A result's weight is 0.5 ^ (days before the latest session / {half_life:g}), "
               f"and never drops below {MIN_RECENCY_WEIGHT:g}, so old racing fades to a faint "
               "starting point rather than vanishing.")
    if undated:
        st.caption(f"{len(undated)} session(s) have no date in their name (they start with "
                   "year-month-day, like 2026-11-14), so they count in full.")
    old_seasons = {season: when for season, when in SEASON_DATES.items()
                   if any(label.startswith(season) for label in weights)}
    if old_seasons:
        st.caption("Seasons with no recorded dates are given an approximate one: "
                   + "; ".join(f"{season} = {when:%d %B %Y}" for season, when in old_seasons.items())
                   + ". Change them in recency.py (SEASON_DATES).")
    with st.expander("What each session counts for"):
        st.dataframe(pd.DataFrame({"session": list(weights), "date": [session_date(label)
                     for label in weights], "weight": [round(w, 3) for w in weights.values()]}),
                     hide_index=True)

# ---- Headline numbers --------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Margins learned from", out["results_used"],
          help="Every boat in every piece is fitted directly: a piece with two boats gives one "
               "measured margin, a piece with four boats gives three. A result remembered only "
               "as a margin counts as one more.")
if out["margins_used"]:
    st.caption(f"{out['pieces_used']} recorded pieces, plus {out['margins_used']} older results "
               "that survive only as a margin. A margin is the change in the gap between the "
               "boats, so it is worth twice what the two athletes differ by, and it is halved "
               "before it goes in.")
c2.metric("Erg explains", f"{out['erg_share']:.0%}" if out["results_used"] >= 10 else "Not yet", help="Share of the differences between athletes "
          "on the water that their ergs account for. The rest is boat-moving: technique, rhythm, skill.")
c3.metric("Noise per margin", f"±{out['noise']:.2f} s", help="How much a single timed margin wobbles, "
          "in seconds. Measured from the data once there are 10+ margins.")

if out["results_used"] < 15:
    st.warning("Early days: with fewer than about 15 margins the scores lean heavily on ergs.")

# ---- Boat-moving scores --------------------------------------------------------
st.subheader("Boat-moving scores")
st.write("Seconds per 500 m each athlete moves a boat better (+) or worse (−) than their erg predicts. "
         "Everyone starts at 0 and only moves when the pieces back it up. The ± is a 95% range, and it "
         "is the honest measure of how well someone is pinned down: 'races' counts the pieces they "
         "rowed, which is not the same thing.")
scores = out["scores"].copy()
scores["clear"] = np.where(scores["boat_moving"].abs() > scores["plus_minus"], "yes", "not yet")

truth = pd.DataFrame(columns=["athlete"])
if test_mode and os.path.exists("sim_truth.csv"):
    truth = pd.read_csv("sim_truth.csv").rename(columns={"name": "athlete"})
    scores = scores.merge(truth, on="athlete", how="left")
    found = np.corrcoef(scores["boat_moving"], scores["true_boat_moving"])[0, 1]
    st.success(f"Test check: the app's scores match the hidden true scores with a correlation of "
               f"{found:.2f} (1.00 = perfect).")

st.dataframe(scores.round(2), hide_index=True)

# ---- Stroke effects ------------------------------------------------------------
st.subheader("Stroke effects")
strokes = out["strokes"].copy()
if strokes.empty:
    st.write("Nobody has both stroked and rowed another seat yet, so stroking can't be told apart "
             "from their boat-moving score. Move a stroke into another seat to measure it.")
else:
    st.write("Seconds per 500 m each stroke lifts (+) or drags (−) a crew compared with their boat-moving "
             "score alone. Needs several stroke swaps before the ranges get narrow.")
    if test_mode and "true_stroke" in truth:
        strokes = strokes.merge(truth[["athlete", "true_stroke"]], on="athlete", how="left")
    st.dataframe(strokes.round(2), hide_index=True)

# ---- A backup -------------------------------------------------------------------
st.subheader("Keep a backup")
st.caption("Everything this squad has entered - pieces, older margins, the squad list and the "
           "saved plan - as one zip of spreadsheet files, to keep on your own computer. It holds "
           "real names and results, so keep it somewhere private.")
st.download_button("Download a backup", current_backup(),
                   file_name=f"seat-race-backup-{date.today().isoformat()}.zip",
                   mime="application/zip")
