"""
Where the app keeps its data, and who can see it.

With a Google Sheet set up (online, or on your Mac with gsheets_key.json), everything is saved
to the sheet. Each squad gets its own tabs and its own password, and only ever sees its own data.
Nobody using the app sees the sheet itself: only you and the app's service account can open it.
Without a sheet, the app falls back to CSV and JSON files in this folder. Setting
SEAT_RACE_DATA to a folder moves those files there and switches Google Sheets off entirely,
which is how the club's own imported history is looked at on a laptop without uploading it.
In the public demo (demo = true in its secrets), every visitor gets their own copy of the
made-up squad and pretend season, kept only in their browser tab, so nobody can change it for anyone else.
"""
import hmac
import json
import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from recency import DEFAULT_HALF_LIFE

# A piece can have 2, 3 or 4 boats. Boat 1 is the reference: "margin" is Boat 2's gap to it,
# "margin3" and "margin4" are Boat 3's and Boat 4's, all positive when Boat 1 is ahead.
# Pieces saved before 3- and 4-boat pieces existed leave the extra columns blank.
PIECE_COLUMNS = ["session", "piece", "boat_class", "piece_length", "boat1", "boat2",
                 "margin", "lane1", "conditions"]
PIECE_COLUMNS += ["boat3", "boat4", "margin3", "margin4"]
# Pieces timed from GPS tracks (pages/9_GPS_pieces.py): marked source = "gps", with the wind the
# coach entered from a forecast (m/s, and the compass direction it blows from) and each boat's
# heading. Stored for a later look at wind; the model does not read them.
PIECE_COLUMNS += ["source", "wind_speed", "wind_from", "heading1", "heading2", "heading3", "heading4"]
SQUAD_COLUMNS = ["name", "side", "best_2k", "coach_rank"]
# Other erg tests an athlete may have instead of (or as well as) a 2k, and when each was done.
# Any of them may be blank; ergs.py turns whatever there is into an estimated 2k. Peak power
# (watts) is kept but not used by the model.
SQUAD_COLUMNS += ["best_5k", "best_30r20", "peak_power", "date_2k", "date_5k", "date_30r20"]

# A result where the boats' times are long gone and only the margin survives: who beat whom, by
# how many seconds, over what. "margin" is the change in the gap between the boats, which is
# twice what the swapped athletes differ by (model.margin_rows does the halving). "weight" is
# how much of a say it gets - 0.5 for one the coach only half believes, blank for a full one.
MARGIN_COLUMNS = ["session", "boat_class", "piece_length", "winner", "loser", "margin",
                  "weight", "note"]


def data_folder():
    """The folder named by SEAT_RACE_DATA, if one is set, else None.

    Point it at a folder and the app keeps squad.csv, pieces.csv, margins.csv and its small JSON
    settings there, and never opens Google Sheets or asks for a password. That is how a season
    imported from old spreadsheets is looked at: the files stay where they are - for the club's
    own data, in a gitignored folder - and nothing leaves the laptop.
    """
    return os.environ.get("SEAT_RACE_DATA") or None


def _file(name):
    """Where a local file lives: in SEAT_RACE_DATA's folder if there is one, else beside the app."""
    folder = data_folder()
    return os.path.join(folder, name) if folder else name


# ---- A backup of everything a squad has entered ------------------------------------
def backup_zip(tables, plan=None, when=None):
    """A zip file's bytes holding each table as a CSV, plus the saved plan as JSON.

    `tables` is {"pieces": table, "squad": table, ...}. A zip of plain CSV files needs nothing
    beyond Python itself and opens in any spreadsheet program, so a coach can keep a copy on
    their own laptop in case the sheet is ever lost, and see exactly what is in it."""
    import io
    import zipfile
    when = when or date.today()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as book:
        for name, table in tables.items():
            if table is not None:
                book.writestr(f"{name}.csv", table.to_csv(index=False))
        if plan:
            book.writestr("saved_plan.json", json.dumps(plan, indent=1))
        book.writestr("README.txt",
                      f"Seat Racing backup made {when.isoformat()}.\n"
                      "pieces.csv: every recorded piece; margins.csv: results kept only as a margin;\n"
                      "squad.csv: athletes, sides and ergs; saved_plan.json: the plan on Enter Piece.\n"
                      "Margins are seconds over the piece, positive when Boat 1 was ahead.\n")
    return out.getvalue()


def current_backup():
    """backup_zip of whatever this squad has now, wherever it is kept."""
    return backup_zip({"pieces": load_pieces(), "margins": load_margins(), "squad": load_squad()},
                      plan=load_json("saved_plan"))


# ---- Settings and the sheet ---------------------------------------------------------
def _setting(name):
    """A value from .streamlit/secrets.toml (or Streamlit Cloud's secrets), if there is one."""
    try:
        return st.secrets[name]
    except Exception:
        return None


@st.cache_resource
def _sheet():
    """The Google Sheet, or None if it isn't set up (then we use local files)."""
    if data_folder():
        return None                                  # reading a folder of files, on purpose
    url = _setting("sheet_url")
    if not url:
        return None
    import gspread
    if os.path.exists("gsheets_key.json"):                       # on your Mac
        client = gspread.service_account(filename="gsheets_key.json")
    elif _setting("gcp_service_account"):                         # online
        client = gspread.service_account_from_dict(dict(_setting("gcp_service_account")))
    else:
        return None
    return client.open_by_url(url)


def demo():
    return bool(_setting("demo")) and not data_folder()


def where():
    if demo():
        return "this browser tab only (it's a demo: changes vanish when you close it)"
    if data_folder():
        return f"the files in {data_folder()} (nothing is sent anywhere)"
    return "Google Sheet" if _sheet() is not None else "files on this computer"


def _demo_data(name, start):
    """The demo keeps each visitor's data in their own session, starting from the made-up files."""
    if name not in st.session_state:
        st.session_state[name] = start()
    return st.session_state[name]


def _squads():
    """Squad name -> password. Empty means a single squad."""
    found = _setting("squads")
    return dict(found) if found else {}


def current_squad():
    return st.session_state.get("squad")


# ---- Reading and writing tabs --------------------------------------------------------
def _make_room(tab, rows, columns):
    """Grow the tab if the table has outgrown it.

    A tab is created only as wide as the columns it was created with, so a 'pieces' tab
    written before 3- and 4-boat pieces existed is nine columns wide. Sheets refuses a write
    that runs off the edge of the grid, so the first save of a thirteen-column table into
    that tab would fail and nothing would be saved. Widen it first. This only ever grows the
    grid: shrinking it would throw away rows.
    """
    if rows > tab.row_count or columns > tab.col_count:
        tab.resize(rows=max(rows, tab.row_count), cols=max(columns, tab.col_count))


def _write_tab(tab, table):
    """Save a whole table into a tab, so that a save cut off part-way can never lose data.

    The old way cleared the tab and then wrote the table: two requests to Google, and a
    connection dropped between them left an empty tab. Now the save is ONE request. The new
    table is written from the top-left cell, and every cell of the grid beyond it - rows that
    held pieces since deleted, columns no longer used - is written blank in the same request.
    A single values.update request to the Sheets API is applied all together or not at all, so
    after any failure the tab holds either the whole old table or the whole new one.

    (Growing the grid first, in _make_room, is a separate request, but it only adds empty
    cells: if the save stops after it, the old table is still all there.) Blank cells at the
    bottom and right are not read back: Sheets leaves trailing empty rows off a read.
    """
    rows = [list(table.columns)] + table.astype(object).where(table.notna(), "").values.tolist()
    _make_room(tab, len(rows), len(table.columns))
    width, depth = max(tab.col_count, len(table.columns)), max(tab.row_count, len(rows))
    padded = [list(row) + [""] * (width - len(row)) for row in rows]
    padded += [[""] * width for _ in range(depth - len(rows))]
    tab.update(padded, value_input_option="RAW")      # RAW stops Sheets turning 6:31.8 into a time


def _tab(base, columns, local_file, squad):
    """A squad's tab (e.g. 'Senior Men | pieces'), created empty the first time it's needed.
    Shared tabs (like the list of accounts) have no squad in their name."""
    book = _sheet()
    title = f"{squad} | {base}" if squad else base
    try:
        return book.worksheet(title)
    except Exception:
        pass
    start = pd.DataFrame(columns=columns)
    if not squad and local_file and os.path.exists(local_file):
        start = pd.read_csv(local_file)                  # single-squad mode: bring in local files
    tab = book.add_worksheet(title=title, rows=1000, cols=max(len(start.columns), 2))
    _write_tab(tab, start)
    return tab


@st.cache_data(ttl=15)
def _read_tab(base, columns, local_file, squad):
    records = _tab(base, columns, local_file, squad).get_all_records(numericise_ignore=["all"])
    table = pd.DataFrame(records) if records else pd.DataFrame(columns=columns)
    return table.replace("", None)


def _read(base, columns, local_file=None):
    return _read_tab(base, columns, local_file, current_squad())


def _write(base, columns, table):
    _write_tab(_tab(base, columns, None, current_squad()), table)
    _read_tab.clear()


# ---- The squad and the pieces ----------------------------------------------------------
def _local_squad_file():
    return _file("squad.csv") if os.path.exists(_file("squad.csv")) else "sample_squad.csv"


def load_squad():
    if demo():
        table = _demo_data("demo_squad", lambda: pd.read_csv("sample_squad.csv")).copy()
    elif _sheet() is not None:
        table = _read("squad", SQUAD_COLUMNS, _local_squad_file())
    else:
        table = pd.read_csv(_local_squad_file())
    for column in SQUAD_COLUMNS:
        if column not in table:
            table[column] = None
    table["coach_rank"] = pd.to_numeric(table["coach_rank"], errors="coerce")
    return table.dropna(subset=["name"])


def save_squad(table):
    if demo():
        st.session_state["demo_squad"] = table.copy()
    elif _sheet() is not None:
        _write("squad", SQUAD_COLUMNS, table)
    else:
        table.to_csv(_local_squad_file(), index=False)


# The day the demo's pretend season starts; its sessions are a week apart from here.
DEMO_FIRST_SESSION = date(2026, 1, 10)


def demo_pieces():
    """The pretend season the public demo starts from, with a date on every session.

    sim_pieces.csv calls its sessions "Sim 1" to "Sim 7" with no date, and the tests rely on
    that. But recency fading reads a session's date from its name, so without one the demo could
    never show it. Here each session gets a Saturday, a week apart in the order they were made:
    "2026-01-10 Sim 1" to "2026-02-21 Sim 7". Sim 7 is the multi-boat one - four 4s rotating
    half of each crew every run - so the newest racing in the demo is a multi-boat session."""
    if not os.path.exists("sim_pieces.csv"):
        return pd.DataFrame(columns=PIECE_COLUMNS)
    pieces = pd.read_csv("sim_pieces.csv")
    order = {name: week for week, name in enumerate(dict.fromkeys(pieces["session"].astype(str)))}
    pieces["session"] = [f"{DEMO_FIRST_SESSION + timedelta(weeks=order[str(name)])} {name}"
                         for name in pieces["session"]]
    return pieces


def load_pieces():
    if demo():
        table = _demo_data("demo_pieces", demo_pieces).copy()
    elif _sheet() is not None:
        table = _read("pieces", PIECE_COLUMNS, "pieces.csv")
    elif os.path.exists(_file("pieces.csv")):
        table = pd.read_csv(_file("pieces.csv"))
    else:
        table = pd.DataFrame(columns=PIECE_COLUMNS)
    # A sheet or CSV written before 3- and 4-boat pieces existed has none of the extra
    # columns, and one written by hand may have them in another order. Fill in whatever is
    # missing and put them back in the documented order, so what gets saved is consistent
    # however it arrived. Anything else in the table is kept, at the end.
    for column in PIECE_COLUMNS:
        if column not in table:
            table[column] = None
    table = table[PIECE_COLUMNS + [c for c in table.columns if c not in PIECE_COLUMNS]]
    for column in ["piece", "piece_length", "margin", "margin3", "margin4", "weight"]:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce")
    return table.dropna(subset=["session"])


def save_pieces(table):
    """Saves the whole pieces table, so anything removed here is removed from the sheet too."""
    if demo():
        st.session_state["demo_pieces"] = table.copy()
    elif _sheet() is not None:
        _write("pieces", PIECE_COLUMNS, table)
    else:
        table.to_csv(_file("pieces.csv"), index=False)


def load_margins():
    """Results that survive only as a margin: who beat whom, by how many seconds, over what.

    Older seasons often leave nothing else - the boats' times are gone and what is left is a
    line in a notebook or a message. The fit reads these alongside the pieces (see
    model.margin_rows), so a squad is ranked on one scale whichever way its racing was recorded.
    """
    if demo():
        table = _demo_data("demo_margins", lambda: pd.DataFrame(columns=MARGIN_COLUMNS)).copy()
    elif _sheet() is not None:
        table = _read("margins", MARGIN_COLUMNS, "margins.csv")
    elif os.path.exists(_file("margins.csv")):
        table = pd.read_csv(_file("margins.csv"))
    else:
        table = pd.DataFrame(columns=MARGIN_COLUMNS)
    for column in MARGIN_COLUMNS:
        if column not in table:
            table[column] = None
    table = table[MARGIN_COLUMNS + [c for c in table.columns if c not in MARGIN_COLUMNS]]
    for column in ["piece_length", "margin", "weight"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table.dropna(subset=["winner", "loser", "margin"])


def save_margins(table):
    """Saves the whole margins table, so anything removed here is removed from the sheet too."""
    if demo():
        st.session_state["demo_margins"] = table.copy()
    elif _sheet() is not None:
        _write("margins", MARGIN_COLUMNS, table)
    else:
        table.to_csv(_file("margins.csv"), index=False)


# ---- Small settings: the saved plan, pairs to race next --------------------------------
def load_json(name):
    if demo():
        return _demo_data("demo_settings", dict).get(name)
    if _sheet() is not None:
        settings = _read("settings", ["key", "value"])
        found = settings[settings["key"] == name]["value"] if not settings.empty else []
        return json.loads(found.iloc[0]) if len(found) else None
    if os.path.exists(_file(f"{name}.json")):
        with open(_file(f"{name}.json")) as f:
            return json.load(f)
    return None


def save_json(name, value):
    if demo():
        _demo_data("demo_settings", dict)[name] = value
    elif _sheet() is not None:
        settings = _read("settings", ["key", "value"])
        settings = settings[settings["key"] != name] if not settings.empty else pd.DataFrame(columns=["key", "value"])
        settings = pd.concat([settings, pd.DataFrame([{"key": name, "value": json.dumps(value)}])])
        _write("settings", ["key", "value"], settings)
    else:
        with open(_file(f"{name}.json"), "w") as f:
            json.dump(value, f, indent=1)


def load_half_life():
    """How many days it takes a result to count half as much, or None if fading is switched off.

    Kept as one saved setting so every page that fits the model - Squad, Plan, Selection and
    Learning - ranks athletes with the same half-life and so shows the same order."""
    saved = load_json("half_life")
    if not saved:
        return DEFAULT_HALF_LIFE
    return float(saved.get("days", DEFAULT_HALF_LIFE)) if saved.get("on", True) else None


def save_half_life(days, on=True):
    save_json("half_life", {"days": float(days), "on": bool(on)})


def load_robust():
    """Whether the fit down-weights results that don't fit on its own (see model.fit_learning's
    `robust`). On unless a coach has switched it off. One saved setting, like the half-life, so
    every page ranks athletes the same way."""
    saved = load_json("robust_fit")
    return bool(saved.get("on", True)) if isinstance(saved, dict) else True


def save_robust(on):
    save_json("robust_fit", {"on": bool(on)})


# ---- Accounts: one password per squad, at your club or another club --------------------
ACCOUNT_COLUMNS = ["name", "salt", "hash", "created"]
WORDS = ["catch", "drive", "finish", "feather", "square", "slide", "rigger", "gate", "blade", "spoon",
         "stroke", "bow", "cox", "eight", "pair", "quad", "scull", "sweep", "river", "regatta", "head",
         "launch", "bank", "lock", "weir", "buoy", "wash", "ratio", "rhythm", "power", "swing", "crew"]


def _hash(password, salt):
    import hashlib
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def load_accounts():
    if _sheet() is None:
        return pd.DataFrame(columns=ACCOUNT_COLUMNS)
    return _read_tab("access", ACCOUNT_COLUMNS, None, None)


def add_account(name):
    """Makes a squad account and returns its new password. Only a scrambled version is stored,
    so the password can't be read back later: note it down when it's shown."""
    import secrets
    from datetime import date
    password = "-".join(secrets.choice(WORDS) for _ in range(3)) + "-" + str(secrets.randbelow(90) + 10)
    salt = secrets.token_hex(16)
    accounts = load_accounts()
    accounts = accounts[accounts["name"] != name] if not accounts.empty else accounts
    row = pd.DataFrame([{"name": name, "salt": salt, "hash": _hash(password, salt), "created": str(date.today())}])
    _write_tab(_tab("access", ACCOUNT_COLUMNS, None, None), pd.concat([accounts, row], ignore_index=True))
    _read_tab.clear()
    return password


def remove_account(name):
    """Stops a password working. The squad's data stays in the sheet."""
    accounts = load_accounts()
    _write_tab(_tab("access", ACCOUNT_COLUMNS, None, None), accounts[accounts["name"] != name])
    _read_tab.clear()


def copy_old_data_into(squad):
    """Copies the squad and pieces saved before squads existed into one squad's tabs."""
    for base, columns in [("squad", SQUAD_COLUMNS), ("pieces", PIECE_COLUMNS)]:
        try:
            old = _sheet().worksheet(base).get_all_records(numericise_ignore=["all"])
        except Exception:
            old = []
        if old:
            _write_tab(_tab(base, columns, None, squad), pd.DataFrame(old))
    _read_tab.clear()


def all_squads():
    names = list(_squads())
    accounts = load_accounts()
    if not accounts.empty:
        names += [n for n in accounts["name"] if n not in names]
    return names


def is_admin():
    return bool(st.session_state.get("admin"))


# ---- Signing in ------------------------------------------------------------------------
def require_password():
    """Each squad signs in with its own password and only ever sees its own squad.
    The admin password (yours) can switch between squads. With no passwords set
    (the public demo, or local files on your Mac) the app is open. So is a run pointed at a
    folder with SEAT_RACE_DATA: whoever started it already has the files in front of them, and
    the passwords are there to keep one squad out of another squad's tabs in the shared sheet."""
    if data_folder():
        st.session_state.admin = True
        return
    squads, admin, single = _squads(), _setting("admin_password"), _setting("password")
    if not (squads or admin or single):
        st.session_state.admin = True                    # open app (demo, or your Mac without passwords)
        if demo():
            st.sidebar.info("Demo with a made-up squad and a pretend season. Try anything: "
                            "your changes only last until you close the tab.")
        return

    if not st.session_state.get("signed_in"):
        st.title("Seat Racing")
        entered = st.text_input("Squad password", type="password")
        if entered:
            same = lambda pw: pw is not None and hmac.compare_digest(entered, str(pw))
            match = next((name for name, pw in squads.items() if same(pw)), None)
            if not match:
                for r in load_accounts().itertuples():
                    if hmac.compare_digest(_hash(entered, r.salt), r.hash):
                        match = r.name
                        break
            if same(admin):
                st.session_state.update(signed_in=True, admin=True, squad=next(iter(all_squads()), None))
                st.rerun()
            elif match or same(single):
                st.session_state.update(signed_in=True, admin=False, squad=match)
                st.rerun()
            st.error("That password isn't right.")
        st.stop()

    with st.sidebar:
        names = all_squads()
        if st.session_state.get("admin") and names:
            chosen = st.selectbox("Squad", names, index=names.index(st.session_state.squad)
                                  if st.session_state.get("squad") in names else 0)
            st.session_state.squad = chosen
        elif st.session_state.get("squad"):
            st.write(f"Squad: **{st.session_state.squad}**")
        if st.button("Sign out"):
            for key in ["signed_in", "admin", "squad"]:
                st.session_state.pop(key, None)
            st.rerun()
