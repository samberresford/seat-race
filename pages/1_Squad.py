import pandas as pd
import streamlit as st
from ergs import ERG_COLUMNS, as_2k_time, erg_table, time_seconds
from model import fit_learning, on_water_order
from storage import load_half_life, load_pieces, load_robust, load_squad, save_squad

st.title("Squad")
st.caption("Who's in the squad, their side and their erg tests. Nobody types a technique score: "
           "the app learns that from seat racing.")

squad = load_squad()

# ---- Edit the squad ------------------------------------------------------------
st.subheader("Athletes")
st.caption("Each athlete needs at least one of a 2k, a 5k or 30 minutes at rate 20. A 5k or a "
           "30r20 is turned into an estimated 2k (Paul's law for the 5k; 2k split = 30r20 split "
           "- 15 s/500), and the app is a little less sure of that athlete until they race. With "
           "dates, a much older test counts for less than a recent one. Peak power is kept but "
           "not used yet.")
for column in ERG_COLUMNS:
    if column not in squad:
        squad[column] = None
edited = st.data_editor(
    squad[["name", "side", "best_2k", "best_5k", "best_30r20", "peak_power", "coach_rank",
           "date_2k", "date_5k", "date_30r20"]],
    num_rows="dynamic", hide_index=True, width="stretch",
    column_config={
        "name": st.column_config.TextColumn("Name", required=True),
        "side": st.column_config.SelectboxColumn("Side", options=["S", "B"], required=True),
        "best_2k": st.column_config.TextColumn("Best 2k", help="Like 6:31.8"),
        "best_5k": st.column_config.TextColumn("Best 5k", help="Like 17:12.0"),
        "best_30r20": st.column_config.NumberColumn("30' r20 (m)", help="Metres in 30 minutes at rate 20",
                                                    min_value=3000, max_value=12000, step=1),
        "peak_power": st.column_config.NumberColumn("Peak power (W)", min_value=0, step=1,
                                                    help="Stored only: not used by the model yet"),
        "date_2k": st.column_config.TextColumn("2k date", help="Year-month-day, e.g. 2026-11-30"),
        "date_5k": st.column_config.TextColumn("5k date", help="Year-month-day"),
        "date_30r20": st.column_config.TextColumn("30r20 date", help="Year-month-day"),
        "coach_rank": st.column_config.NumberColumn("Your side rank (optional)", min_value=1, step=1),
    },
)

def problems(table):
    found = []
    for r in table.to_dict("records"):
        checks = [("best_2k", "2k", 300, 600, "6:31.8"), ("best_5k", "5k", 840, 1500, "17:12.0")]
        for column, label, low, high, example in checks:
            text = r.get(column)
            if text is None or (isinstance(text, float) and pd.isna(text)) or not str(text).strip():
                continue
            secs = time_seconds(text)
            if not secs or not low < secs < high:
                found.append(f"{r['name']}: {label} should look like {example}")
        if erg_table(pd.DataFrame([r]))["split"].isna().all():
            found.append(f"{r['name']}: needs at least one of a 2k, a 5k or a 30r20")
    if table["name"].duplicated().any():
        found.append("Two athletes have the same name")
    return found

if st.button("Save squad", type="primary"):
    issues = problems(edited.dropna(subset=["name"]))
    if issues:
        for issue in issues:
            st.error(issue)
    else:
        save_squad(edited.dropna(subset=["name"]))
        st.success(f"Saved {len(edited.dropna(subset=['name']))} athletes.")

# ---- On-water order ------------------------------------------------------------
st.subheader("Order on the water")
pieces = load_pieces()
learned = (fit_learning(pieces, squad, half_life=load_half_life(), robust=load_robust())
           if not pieces.empty else None)
st.write("Erg speed plus what seat racing has shown so far." if learned else
         "No seat racing yet, so this is the erg order. It updates as results come in.")
order = on_water_order(squad, learned)
col_s, col_b = st.columns(2)
for col, side, label in [(col_s, "S", "Stroke side"), (col_b, "B", "Bow side")]:
    with col:
        st.markdown(f"**{label}**")
        side_order = order[order["side"] == side].reset_index(drop=True)
        side_order.index += 1
        ergs = erg_table(squad).set_index("name")
        side_order["erg (as a 2k)"] = [as_2k_time(ergs.loc[n, "split"]) + (
            "" if ergs.loc[n, "source"] == "2k" else f" from {ergs.loc[n, 'source']}")
            for n in side_order["name"]]
        st.dataframe(side_order[["name", "erg (as a 2k)", "boat_moving", "races"]].round(2).rename(
            columns={"boat_moving": "boat-moving", "races": "pieces"}))
