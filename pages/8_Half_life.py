import os

import numpy as np
import pandas as pd
import streamlit as st
from backtest import compare_half_lives
from recency import session_date
from simulate_season import drifting_season, hidden_scores
from storage import (MARGIN_COLUMNS, load_half_life, load_margins, load_pieces, load_robust,
                     load_squad, require_password, save_half_life)

require_password()

st.title("Which half-life fits?")
st.write("A half-life says how fast athletes change: after that many days a result counts half as "
         "much. Nobody can know the right number in advance, but your own racing can say. For each "
         "session in turn this pretends it is the day before, fits only the earlier sessions, and "
         "sees how well that predicts the margins that then happened. The half-life that misses "
         "least is the one your squad's history backs.")

demo = st.toggle("Use a made-up season where four athletes improve",
                 value=load_pieces().empty and load_margins().empty,
                 help="A pretend squad: twelve weekly sessions, four athletes gaining 0.1 s/500 "
                      "a week. Shows what a clear answer looks like.")
if demo:
    squad = pd.read_csv("sample_squad.csv")
    rng = np.random.default_rng(3)
    truth = hidden_scores(squad, rng)
    pieces = drifting_season(truth, rng, improvers=set(sorted(truth["name"])[:4]), gain_per_week=0.1)
    margins = pd.DataFrame(columns=MARGIN_COLUMNS)
else:
    pieces, squad, margins = load_pieces(), load_squad(), load_margins()
    if squad.empty or (pieces.empty and margins.empty):
        st.info("No racing yet to test on.")
        st.stop()

labels = list(dict.fromkeys([str(s) for s in pieces["session"]] + [str(s) for s in margins["session"]]))
undated = [label for label in labels if session_date(label) is None]
if undated:
    st.warning(f"{len(undated)} session(s) have no date, and a session has to have one to be "
               "tested. Name sessions starting with the date, like 2026-11-14 Sat. First few "
               "without one: " + ", ".join(undated[:4]))
    st.stop()
if len(labels) < 5:
    st.info(f"Only {len(labels)} session(s) so far. At least 5 are needed before the sessions "
            "that can be tested say anything.")
    st.stop()

choices = st.multiselect("Half-lives to compare (days)", [3, 7, 14, 21, 28, 42, 56, 84, 112, 180],
                         default=[7, 14, 28, 56, 112])
include_none = st.checkbox("Include 'no fading'", value=True)
candidates = sorted(choices) + ([None] if include_none else [])
if len(candidates) < 2:
    st.info("Pick at least two to compare.")
    st.stop()


@st.cache_data(show_spinner="Testing each half-life on every session...")
def compare_cached(pieces, squad, margins, candidates, robust):
    return compare_half_lives(pieces, squad, margins, half_lives=list(candidates), robust=robust)


result = compare_cached(pieces, squad, margins, tuple(candidates), load_robust())
if result.empty:
    st.info("Not enough earlier sessions to predict anything yet.")
    st.stop()

best = result[result["best"]].iloc[0]
shown = pd.DataFrame({
    "half-life": ["no fading" if pd.isna(h) else f"{h:g} days" for h in result["half_life"]],
    "typical miss (s)": result["rmse"].round(3),
    "worse than the best?": ["the best" if b else ("clearly" if d else "can't tell apart")
                             for b, d in zip(result["best"], result["distinguishable"])],
})
st.dataframe(shown, hide_index=True)
st.bar_chart(shown.set_index("half-life")["typical miss (s)"])

name = "no fading" if pd.isna(best["half_life"]) else f"a {best['half_life']:g}-day half-life"
close = int((~result["distinguishable"] & ~result["best"]).sum())
st.write(f"**{name.capitalize()} predicted best**, over {int(best['sessions'])} tested sessions. "
         + (f"{close} other choice(s) are not reliably worse: with this few sessions the data can't "
            "separate them, so lean towards the one that is easier to defend."
            if close else "Every other choice is clearly worse."))
st.caption("'Typical miss' is in seconds per margin, the same unit as the Learning page's noise "
           "figure. Even a perfect model misses by about that noise (around 0.5 s), so the "
           "differences here are small by nature; what matters is whether they are bigger than "
           "their own wobble across sessions. 'Clearly worse' means over two standard errors "
           "behind the best, measured session by session. The first two sessions are only "
           "history, and results older than the fade are still never worth less than 5%.")

current = load_half_life()
if not demo and st.button(f"Use {name} everywhere"):
    if pd.isna(best["half_life"]):
        save_half_life(current or 28, False)
    else:
        save_half_life(best["half_life"], True)
    st.success("Saved. Squad, Plan, Selection and Learning now use it.")
