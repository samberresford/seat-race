"""
Tests for reading and writing the pieces table in storage.py, with an eye on the sheets that
were written before 3- and 4-boat pieces existed.

Run them either way:
    python tests/test_storage.py
    pytest tests

Nothing here talks to Google. A stand-in tab holds the rows in memory and copies the one piece
of Sheets behaviour that matters here: a write that runs off the edge of the grid is refused.
Nothing here touches real athlete data either - the made-up rows use "Athlete NN" names.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import storage                                                            # noqa: E402
from storage import PIECE_COLUMNS                                         # noqa: E402

SAID = []


def say(text):
    """A line about what the test actually found, printed when these are run as a script."""
    SAID.append(text)


# ---- The nine columns a 'pieces' tab had before 3- and 4-boat pieces -----------------------
OLD_COLUMNS = ["session", "piece", "boat_class", "piece_length", "boat1", "boat2",
               "margin", "lane1", "conditions"]

OLD_ROWS = [
    ["Sim 1", "1", "4- / 4+", "1000", "Athlete 01|Athlete 02|Athlete 03|Athlete 04",
     "Athlete 05|Athlete 06|Athlete 07|Athlete 08", "2.4", "stroke", "flat"],
    ["Sim 1", "2", "4- / 4+", "1000", "Athlete 05|Athlete 02|Athlete 03|Athlete 04",
     "Athlete 01|Athlete 06|Athlete 07|Athlete 08", "-1.1", "stroke", "flat"],
]


class FakeTab:
    """One tab of the sheet, as much of it as storage.py uses, kept as a grid of cells.

    `columns` is how wide the grid is, which is not the same as how many columns have
    anything in them: a tab created with nine columns stays nine wide until something
    resizes it, and Sheets refuses a write that runs past that edge. Reading back works like
    Sheets: trailing empty rows and columns are left off, so cells blanked by a save vanish.

    Each call to the sheet is all-or-nothing, as a single Sheets API request is. `fail_on`
    makes the call with that number (0 = the first) fail before it does anything, the way a
    dropped connection would: so a test can stop a save at every point and look at what's left.
    """

    def __init__(self, header, rows, columns=None, depth=1000, fail_on=None):
        self.cells = {}
        for r, row in enumerate([list(header)] + [list(row) for row in rows]):
            for c, value in enumerate(row):
                self.cells[(r, c)] = value
        self.row_count = depth
        self.col_count = columns if columns is not None else len(header)
        self.resizes = []
        self.clears = 0
        self.calls = 0
        self.fail_on = fail_on

    def _call(self, name):
        """Count a call to the sheet, and fail it if this is the one chosen to fail."""
        number = self.calls
        self.calls += 1
        if self.fail_on is not None and number == self.fail_on:
            raise ConnectionError(f"connection dropped during call {number} ({name})")

    def get_all_values(self):
        filled = [(r, c) for (r, c), v in self.cells.items() if v not in ("", None)]
        if not filled:
            return []
        depth = max(r for r, _ in filled) + 1
        width = max(c for _, c in filled) + 1
        return [[self.cells.get((r, c), "") for c in range(width)] for r in range(depth)]

    def get_all_records(self, numericise_ignore=None):
        values = self.get_all_values()
        if not values:
            return []
        header = values[0]
        return [dict(zip(header, row)) for row in values[1:]]

    def resize(self, rows=None, cols=None):
        self._call("resize")
        self.resizes.append((rows, cols))
        self.row_count, self.col_count = rows, cols

    def clear(self):
        self._call("clear")
        self.clears += 1
        self.cells = {}

    def update(self, values, value_input_option=None):
        self._call("update")
        widest = max(len(row) for row in values)
        if len(values) > self.row_count or widest > self.col_count:
            raise AssertionError(
                f"write of {len(values)}x{widest} runs off the edge of a "
                f"{self.row_count}x{self.col_count} grid - Sheets would refuse this")
        for r, row in enumerate(values):              # written from A1, cell by cell
            for c, value in enumerate(row):
                self.cells[(r, c)] = value

    def as_table(self):
        """What a later read would see."""
        values = self.get_all_values()
        return pd.DataFrame(values[1:], columns=values[0]) if values else pd.DataFrame()


def with_sheet(tab):
    """Point storage.py at a stand-in sheet holding this one tab, and hand back a way to undo
    it. The read is cached for 15 seconds in the real app, so the cache is emptied too."""
    before = (storage.demo, storage._sheet, storage._tab, storage.current_squad)
    storage.demo = lambda: False
    storage._sheet = lambda: "a stand-in for the sheet"
    storage._tab = lambda base, columns, local_file, squad: tab
    storage.current_squad = lambda: None
    storage._read_tab.clear()

    def undo():
        storage.demo, storage._sheet, storage._tab, storage.current_squad = before
        storage._read_tab.clear()
    return undo


# ---- The tests ----------------------------------------------------------------------------
def test_loads_a_tab_without_the_new_columns():
    """A sheet written before 3- and 4-boat pieces has nine columns. Loading it should give
    back all thirteen, with the four new ones empty, and not lose or mangle a single row."""
    tab = FakeTab(OLD_COLUMNS, OLD_ROWS)
    undo = with_sheet(tab)
    try:
        pieces = storage.load_pieces()
    finally:
        undo()

    assert list(pieces.columns) == PIECE_COLUMNS, f"got columns {list(pieces.columns)}"
    assert len(pieces) == len(OLD_ROWS), f"{len(pieces)} rows back from {len(OLD_ROWS)}"
    for column in ["boat3", "boat4", "margin3", "margin4"]:
        assert pieces[column].isna().all(), f"{column} should be empty, got {list(pieces[column])}"
    # the old columns still carry what they carried, with the numbers read as numbers
    assert list(pieces["margin"]) == [2.4, -1.1], list(pieces["margin"])
    assert list(pieces["piece"]) == [1, 2], list(pieces["piece"])
    assert pieces["boat1"].iloc[0].startswith("Athlete 01|"), pieces["boat1"].iloc[0]
    say(f"{len(OLD_ROWS)} nine-column rows loaded as {len(pieces.columns)} columns, "
        f"the four new ones empty, margins read as numbers")


def test_the_first_save_widens_the_tab_instead_of_failing():
    """The first save of a thirteen-column table into a nine-column tab. Sheets refuses a write
    that runs off the grid, so the tab has to be widened first - otherwise nothing is saved and
    the rows that were there are lost behind a cleared tab."""
    tab = FakeTab(OLD_COLUMNS, OLD_ROWS, columns=len(OLD_COLUMNS))
    undo = with_sheet(tab)
    try:
        pieces = storage.load_pieces()
        storage.save_pieces(pieces)                 # would raise if the grid were not grown
    finally:
        undo()

    assert tab.resizes, "the tab was never widened"
    assert tab.col_count >= len(PIECE_COLUMNS), f"still only {tab.col_count} columns wide"
    written = tab.as_table()
    assert list(written.columns) == PIECE_COLUMNS, list(written.columns)
    assert len(written) == len(OLD_ROWS), f"{len(written)} rows written from {len(OLD_ROWS)}"
    assert list(written["session"]) == ["Sim 1", "Sim 1"], list(written["session"])
    assert list(written["margin3"]) == ["", ""], list(written["margin3"])
    say(f"nine-column tab widened to {tab.col_count} on the first save, "
        f"all {len(written)} rows still there")


def test_an_old_tab_takes_a_four_boat_piece_without_losing_the_old_ones():
    """The whole round trip: load an old nine-column tab, add a four-boat piece, save, read
    back. The old pieces must survive, and the new one must keep all three margins."""
    tab = FakeTab(OLD_COLUMNS, OLD_ROWS, columns=len(OLD_COLUMNS))
    undo = with_sheet(tab)
    try:
        pieces = storage.load_pieces()
        fresh = pd.DataFrame([{
            "session": "Sim 7", "piece": 1, "boat_class": "4- / 4+", "piece_length": 1000,
            "boat1": "Athlete 01|Athlete 02|Athlete 03|Athlete 04",
            "boat2": "Athlete 05|Athlete 06|Athlete 07|Athlete 08",
            "boat3": "Athlete 09|Athlete 10|Athlete 11|Athlete 12",
            "boat4": "Athlete 13|Athlete 14|Athlete 15|Athlete 16",
            "margin": 1.0, "margin3": 2.0, "margin4": 3.0,
            "lane1": "stroke", "conditions": "flat"}])
        storage.save_pieces(pd.concat([pieces, fresh], ignore_index=True))
        again = storage.load_pieces()
    finally:
        undo()

    assert len(again) == len(OLD_ROWS) + 1, f"{len(again)} rows, expected {len(OLD_ROWS) + 1}"
    assert list(again["session"]) == ["Sim 1", "Sim 1", "Sim 7"], list(again["session"])
    added = again[again["session"] == "Sim 7"].iloc[0]
    assert (added["margin"], added["margin3"], added["margin4"]) == (1.0, 2.0, 3.0)
    assert added["boat4"].endswith("Athlete 16"), added["boat4"]
    old = again[again["session"] == "Sim 1"]
    assert old["boat3"].isna().all(), "the old pieces grew a Boat 3 from somewhere"
    say(f"four-boat piece saved into an old tab: {len(again)} rows back, all three margins "
        f"kept, the old pieces still have no Boat 3")


def test_a_hand_sorted_tab_is_put_back_in_order():
    """Someone reordering the columns in the sheet by hand must not shuffle the data. Loading
    puts them back in the documented order, keyed by name, so nothing ends up in the wrong
    column when it is saved again."""
    shuffled = ["margin", "boat2", "session", "piece_length", "boat1",
                "piece", "conditions", "lane1", "boat_class"]
    rows = [[row[OLD_COLUMNS.index(name)] for name in shuffled] for row in OLD_ROWS]
    tab = FakeTab(shuffled, rows, columns=len(shuffled))
    undo = with_sheet(tab)
    try:
        pieces = storage.load_pieces()
    finally:
        undo()

    assert list(pieces.columns) == PIECE_COLUMNS, list(pieces.columns)
    assert list(pieces["margin"]) == [2.4, -1.1], list(pieces["margin"])
    assert pieces["boat_class"].iloc[0] == "4- / 4+", pieces["boat_class"].iloc[0]
    assert pieces["boat1"].iloc[0].startswith("Athlete 01|"), pieces["boat1"].iloc[0]
    say("columns shuffled in the sheet came back in the documented order, data still "
        "with its own column")


def test_an_empty_tab_still_has_every_column():
    """A squad that has never recorded a piece gets an empty tab. The pages read the column
    names off this table, so all thirteen have to be there."""
    tab = FakeTab(PIECE_COLUMNS, [])
    undo = with_sheet(tab)
    try:
        pieces = storage.load_pieces()
    finally:
        undo()

    assert list(pieces.columns) == PIECE_COLUMNS, list(pieces.columns)
    assert pieces.empty, f"{len(pieces)} rows out of an empty tab"
    say("an empty tab still reads back as all thirteen columns")


def test_an_old_csv_loads_too():
    """Clubs on local files have the same old-format problem, so check that path as well."""
    scratch = os.path.join(HERE, "fixtures", "old_format_pieces.csv")
    pd.DataFrame(OLD_ROWS, columns=OLD_COLUMNS).to_csv(scratch, index=False)
    before = (storage.demo, storage._sheet)
    storage.demo = lambda: False
    storage._sheet = lambda: None                       # the local-files path
    here = os.getcwd()
    try:
        os.chdir(os.path.dirname(scratch))
        os.replace("old_format_pieces.csv", "pieces.csv")   # load_pieces reads it by name
        pieces = storage.load_pieces()
    finally:
        os.remove(os.path.join(os.path.dirname(scratch), "pieces.csv"))
        os.chdir(here)
        storage.demo, storage._sheet = before

    assert list(pieces.columns) == PIECE_COLUMNS, list(pieces.columns)
    assert len(pieces) == len(OLD_ROWS)
    assert pieces["margin4"].isna().all()
    say("an old nine-column pieces.csv loads as thirteen columns too")


def test_the_demo_season_is_dated_and_ends_with_a_multi_boat_session():
    """The public demo's pretend season: every session dated a week apart, so recency fading
    has something to work on, and a four-boat session in it, so the multi-boat features have
    something to show. The file itself keeps its undated "Sim n" names for the other tests."""
    from model import fit_learning
    from recency import recency_weights, session_date

    pieces = storage.demo_pieces()
    raw = pd.read_csv("sim_pieces.csv")
    assert len(pieces) == len(raw) and (pieces["piece"].values == raw["piece"].values).all()
    sessions = list(dict.fromkeys(pieces["session"]))
    dates = [session_date(name) for name in sessions]
    assert None not in dates, sessions
    assert all((later - earlier).days == 7 for earlier, later in zip(dates, dates[1:]))
    assert all(name.endswith(old) for name, old in zip(sessions, dict.fromkeys(raw["session"])))

    multi = pieces[pieces["boat3"].notna() & pieces["boat4"].notna()]
    assert not multi.empty and multi["session"].nunique() == 1
    assert multi["session"].iloc[0] == sessions[-1], "the multi-boat session should be the newest"

    weights = recency_weights(sessions, 28)
    assert weights[sessions[-1]] == 1.0 and weights[sessions[0]] < 0.5
    squad = pd.read_csv("sample_squad.csv")
    faded = fit_learning(pieces, squad, half_life=28)
    plain = fit_learning(pieces, squad, half_life=None)
    assert faded["results_used"] == plain["results_used"] == 6 * 6 + 8 * 3
    assert not np.allclose(faded["scores"]["boat_moving"], plain["scores"]["boat_moving"])
    say(f"{sessions[0]} to {sessions[-1]}; the first counts {weights[sessions[0]]:.2f} at a 28-day "
        f"half-life; {len(multi)} four-boat runs")


# ---- Saves cut off part-way -----------------------------------------------------------------
def pieces_table(count, start=1):
    """`count` made-up two-boat pieces, numbered from `start`, with every column filled in."""
    rows = []
    for n in range(start, start + count):
        rows.append({"session": "2026-01-10 Sim", "piece": n, "boat_class": "4- / 4+",
                     "piece_length": 1000, "boat1": "Athlete 01|Athlete 02|Athlete 03|Athlete 04",
                     "boat2": "Athlete 05|Athlete 06|Athlete 07|Athlete 08", "margin": 0.1 * n})
    return pd.DataFrame(rows, columns=PIECE_COLUMNS)


def saved_rows(tab):
    """The pieces a later read would find, as (session, piece) pairs."""
    table = tab.as_table()
    if table.empty:
        return []
    return [(row["session"], str(row["piece"])) for _, row in table.iterrows()]


def save_cut_off_at(old, new, fail_on, columns=None):
    """Start with `old` saved in a tab, then save `new` with the connection dropping on call
    number `fail_on`. Returns (what a read finds afterwards, whether the save went through)."""
    tab = FakeTab([], [], columns=columns or len(PIECE_COLUMNS))
    storage._write_tab(tab, old)
    tab.fail_on, tab.calls = fail_on, 0
    try:
        storage._write_tab(tab, new)
        finished = True
    except ConnectionError:
        finished = False
    return saved_rows(tab), finished


def test_a_save_cut_off_at_any_point_loses_nothing():
    """Drop the connection at every call a save makes, for a save that adds pieces, one that
    deletes some, and one into a tab too narrow for it (so the grid is widened first). Each
    time, a read afterwards must find either the whole old table or the whole new one: never
    an empty tab, never half of either."""
    old = pieces_table(6)
    cases = {"adds pieces": pieces_table(9), "deletes pieces": pieces_table(3, start=2),
             "needs a wider tab": pieces_table(6)}
    checked = 0
    for name, new in cases.items():
        columns = 9 if name == "needs a wider tab" else None
        before = [(r.session, str(r.piece)) for r in old.itertuples()]
        after = [(r.session, str(r.piece)) for r in new.itertuples()]
        if columns:
            tab = FakeTab(OLD_COLUMNS, [[v for v in row[:9]] for row in
                                        old.astype(str).values.tolist()], columns=9)
            before = [(r[0], r[1]) for r in old.astype(str).values.tolist()]
        fail_on = 0
        while True:
            if columns:
                tab.cells = FakeTab(OLD_COLUMNS, [row[:9] for row in old.astype(str).values.tolist()],
                                    columns=9).cells
                tab.row_count, tab.col_count, tab.fail_on, tab.calls = 1000, 9, fail_on, 0
                try:
                    storage._write_tab(tab, new.astype(str))
                    finished = True
                except ConnectionError:
                    finished = False
                found = saved_rows(tab)
            else:
                found, finished = save_cut_off_at(old, new, fail_on)
            assert found == (after if finished else before), \
                f"{name}, cut off at call {fail_on}: found {found}"
            checked += 1
            if finished:
                break
            fail_on += 1
    say(f"{checked} cut-off points across adding, deleting and widening: nothing ever lost")


def test_the_old_clear_then_write_would_have_lost_everything():
    """The check above really can catch the problem: the old save (clear the tab, then write)
    cut off between its two calls leaves nothing behind."""
    tab = FakeTab([], [], columns=len(PIECE_COLUMNS))
    storage._write_tab(tab, pieces_table(6))
    tab.fail_on, tab.calls = 1, 0
    rows = [PIECE_COLUMNS] + pieces_table(7).astype(object).values.tolist()
    try:
        tab.clear()
        tab.update(rows)
    except ConnectionError:
        pass
    assert saved_rows(tab) == [], "the old way would have kept the rows"


def test_deleted_pieces_do_not_come_back():
    """Saving a shorter table blanks the rows it no longer has, so a deleted piece stays gone."""
    tab = FakeTab([], [], columns=len(PIECE_COLUMNS))
    storage._write_tab(tab, pieces_table(6))
    storage._write_tab(tab, pieces_table(2))
    assert saved_rows(tab) == [("2026-01-10 Sim", "1"), ("2026-01-10 Sim", "2")], saved_rows(tab)
    assert tab.clears == 0, "a save should never clear the tab"


def test_the_backup_holds_every_table_and_the_plan():
    import io
    import zipfile
    pieces, squad = pieces_table(4), pd.read_csv("sample_squad.csv")
    plan = {"version": 2, "boat_class": "4- / 4+", "piece_length": 1000, "sessions": []}
    data = storage.backup_zip({"pieces": pieces, "squad": squad, "margins": None}, plan=plan)
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        names = set(book.namelist())
        assert names == {"pieces.csv", "squad.csv", "saved_plan.json", "README.txt"}, names
        back = pd.read_csv(book.open("pieces.csv"))
        assert len(back) == 4 and list(back["margin"].round(1)) == [0.1, 0.2, 0.3, 0.4]
        assert list(pd.read_csv(book.open("squad.csv"))["name"]) == list(squad["name"])
        import json
        assert json.load(book.open("saved_plan.json")) == plan
    say(f"backup zip of {len(data)} bytes: {sorted(names)}")


# ---- Running them --------------------------------------------------------------------------
def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        SAID.clear()
        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as problem:
            failures += 1
            print(f"FAIL  {test.__name__}\n      {problem}")
        for line in SAID:
            print(f"      {line}")
    print(f"\n{len(tests) - failures} of {len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
