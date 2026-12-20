"""
Recording a planned session on the launch, run by run.

The Plan page saves a plan ("saved_plan") and Enter Piece reads it back, so the coach in the
launch only has to type each boat's time: the crews are already filled in. This file holds the
parts of that which are worth testing on their own - the saved format, which run is next, and
turning a run into a row of the pieces table - with no Streamlit in it.

Units are the app's usual ones: times and margins in seconds over the whole piece, a margin
positive when Boat 1 was ahead. Crews are always written stroke to bow, the order
session_design.crew_order uses and the order the pieces table stores, so a planned crew and a
raced crew look the same to the model.

THE SAVED FORMAT
----------------
A plan saved before multi-boat sessions existed looks like this, and still loads:

    {"boat_class": "4- / 4+", "piece_length": 1000,
     "sessions": [{"name": "2026-12-10 S1",
                   "pieces": [{"boat1": [...], "boat2": [...], "swap": "Start crews"}]}]}

It can only hold two boats, and its session name carries the day it was PLANNED. The current
format (version 2) holds any number of boats and leaves the date out until the session is rowed:

    {"version": 2, "boat_class": "4- / 4+", "piece_length": 1000,
     "sessions": [{"tag": "Multi-boat", "boats": 4,
                   "pieces": [{"crews": [[stroke ... bow], [...], [...], [...]],
                               "swap": "Start crews"}],
                   "rowed": "2026-12-20",          # set when the first run is saved
                   "void": {"3": "timer failed"}}]}  # runs called off on the water

The date matters for more than tidiness: recency.py reads a session's date out of its label to
decide how much its results count, so a session must be labelled with the day it was raced.
"""
import copy
import re
from datetime import date

import pandas as pd

from recency import session_date
from session_design import crew_order

PLAN_VERSION = 2

# A label that starts with a date, as the old format's session names did: "2026-12-10 S1".
_LEADING_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}\s*")


# ---- Building and reading saved plans ------------------------------------------------------
def make_plan(boat_class, piece_length, sessions):
    """A plan in the current format.

    `sessions` is a list of (tag, pieces), where each piece is {"crews": [crew, crew, ...],
    "swap": what changed before it} and each crew is a list of names from stroke to bow. The tag
    is the session's name without a date ("S1", "Multi-boat"); the date is added on Enter Piece,
    on the day it is rowed."""
    return {
        "version": PLAN_VERSION,
        "boat_class": boat_class,
        "piece_length": int(piece_length),
        "sessions": [{"tag": tag, "boats": len(pieces[0]["crews"]) if pieces else 2,
                      "pieces": [{"crews": [list(c) for c in p["crews"]], "swap": p.get("swap", "")}
                                 for p in pieces],
                      "rowed": None, "void": {}}
                     for tag, pieces in sessions],
    }


def multi_boat_plan(schedule, boat_class, piece_length, tag="Multi-boat"):
    """A session from the multi-boat designer (session_design.design_session's "schedule"),
    ready to save for recording.

    Each run's note says who joins each boat, which is what the coach calls out between runs."""
    pieces = []
    for number, run in enumerate(schedule):
        crews = [crew_order(boat) for boat in run]
        if number == 0:
            note = "Start crews"
        else:
            before = [set(crew_order(boat)) for boat in schedule[number - 1]]
            joining = [f"Boat {j}: " + ", ".join(n for n in crew if n not in before[j - 1])
                       for j, crew in enumerate(crews, start=1)]
            note = "Joining - " + "; ".join(joining)
        pieces.append({"crews": crews, "swap": note})
    return make_plan(boat_class, piece_length, [(tag, pieces)])


def load_plan(saved):
    """Any saved plan, old two-boat format or current, in the current format. None if no plan.

    Nothing is lost from an old plan: its two crews become a list of two, and its dated name is
    split into a tag ("S1") plus a note of the old name, so runs already recorded under that name
    are still found (see default_rowed). The saved copy is not changed until a run is recorded,
    when the page saves it back in the current format."""
    if not saved or not saved.get("sessions"):
        return None
    plan = copy.deepcopy(saved)
    for session in plan["sessions"]:
        for piece in session.get("pieces", []):
            if "crews" not in piece:
                piece["crews"] = [piece[key] for key in ("boat1", "boat2", "boat3", "boat4")
                                  if piece.get(key)]
            piece.setdefault("swap", "")
        if "tag" not in session:
            old = str(session.get("name", "")).strip()
            session["tag"] = _LEADING_DATE.sub("", old) or old or "Session"
            session["legacy_name"] = old
        pieces = session.get("pieces", [])
        session.setdefault("boats", len(pieces[0]["crews"]) if pieces else 2)
        session.setdefault("rowed", None)
        session["void"] = {str(k): v for k, v in (session.get("void") or {}).items()}
    plan["version"] = PLAN_VERSION
    return plan


def session_label(rowed, tag):
    """What the pieces table calls the session: the day it was rowed, then its tag.

    "2026-12-20 Multi-boat". recency.py reads the date back out of this label."""
    return f"{rowed} {tag}".strip()


def default_rowed(session, recorded_sessions, today=None):
    """Which day to offer for a planned session on Enter Piece.

    The day its first run was saved, if any has been. For a plan saved in the old format, whose
    runs may already be in the pieces table under its old dated name, that name's date - so the
    rest of the session joins the runs already there. Otherwise today."""
    today = today or date.today()
    if session.get("rowed"):
        return date.fromisoformat(str(session["rowed"]))
    old = session.get("legacy_name")
    if old and old in set(str(s) for s in recorded_sessions):
        return session_date(old) or today
    return today


# ---- Where a session has got to --------------------------------------------------------------
def run_progress(session, recorded_numbers):
    """Each run's state, in order: "recorded", "void" or "to do".

    `recorded_numbers` are the piece numbers already in the pieces table under this session's
    label. A run that was recorded counts as recorded even if it was once marked void."""
    recorded = {int(n) for n in recorded_numbers}
    void = {int(k) for k in session.get("void", {})}
    states = []
    for number in range(1, len(session["pieces"]) + 1):
        if number in recorded:
            states.append("recorded")
        elif number in void:
            states.append("void")
        else:
            states.append("to do")
    return states


def next_run(session, recorded_numbers):
    """The first run that is neither recorded nor void, counting from 1, or None when all are."""
    for number, state in enumerate(run_progress(session, recorded_numbers), start=1):
        if state == "to do":
            return number
    return None


def mark_void(plan, session_index, number, reason=""):
    """A copy of the plan with this run called off: rowed (or not) but not to be used.

    A void run is kept in the plan, not the pieces table, because there is no result to keep -
    only the fact that the run happened and why it doesn't count, so Enter Piece moves on to the
    next one. Recording the run later takes it off the void list."""
    plan = copy.deepcopy(plan)
    plan["sessions"][session_index]["void"][str(int(number))] = reason
    return plan


def unmark_void(plan, session_index, number):
    plan = copy.deepcopy(plan)
    plan["sessions"][session_index]["void"].pop(str(int(number)), None)
    return plan


# ---- Turning a run into a row of the pieces table --------------------------------------------
def crew_problems(crews):
    """Anything that makes these crews impossible to have rowed, as sentences. [] if none.

    Somebody in two seats at once is the one thing a crew correction can get wrong that the
    model can't survive, so it is the one thing checked here."""
    seen, twice = set(), []
    for crew in crews:
        for name in crew:
            if name in seen and name not in twice:
                twice.append(name)
            seen.add(name)
    if twice:
        return [f"{', '.join(twice)} {'is' if len(twice) == 1 else 'are'} in more than one seat"]
    return []


def margins_from_times(seconds):
    """Every boat's gap to Boat 1, in seconds over the piece, from each boat's time.

    Positive means Boat 1 was ahead (the other boat took longer). {2: ..., 3: ..., 4: ...}."""
    return {boat: seconds[boat - 1] - seconds[0] for boat in range(2, len(seconds) + 1)}


def piece_record(label, number, boat_class, piece_length, crews, margins, lane1="", conditions=""):
    """One row of the pieces table for a run that was raced.

    `crews` is the crews that actually rowed - the corrected ones if somebody sat in the wrong
    boat - each stroke to bow. `margins` is {2: gap, 3: gap, 4: gap} in seconds, positive when
    Boat 1 was ahead. Margins are kept to a tenth of a second, the most a stopwatch on a launch
    can honestly claim."""
    if not 2 <= len(crews) <= 4:
        raise ValueError(f"a piece has 2 to 4 boats, not {len(crews)}")
    return {
        "session": label, "piece": int(number), "boat_class": boat_class,
        "piece_length": piece_length,
        "boat1": "|".join(crews[0]), "boat2": "|".join(crews[1]),
        "boat3": "|".join(crews[2]) if len(crews) > 2 else None,
        "boat4": "|".join(crews[3]) if len(crews) > 3 else None,
        "margin": round(margins[2], 1),
        "margin3": round(margins[3], 1) if 3 in margins else None,
        "margin4": round(margins[4], 1) if 4 in margins else None,
        "lane1": lane1, "conditions": conditions,
    }


def add_piece(pieces, row):
    """The pieces table with this row in it, in session and piece order.

    A row already there for the same session and piece number is replaced rather than doubled,
    so re-recording a run (after deleting it, or from a second phone) can't count it twice."""
    same = (pieces["session"].astype(str) == str(row["session"])) & \
           (pd.to_numeric(pieces["piece"], errors="coerce") == row["piece"])
    kept = pieces[~same]
    together = pd.concat([kept, pd.DataFrame([row])], ignore_index=True) if not kept.empty \
        else pd.DataFrame([row], columns=list(dict.fromkeys(list(pieces.columns) + list(row))))
    return together.sort_values(["session", "piece"], kind="stable").reset_index(drop=True)


def relabel(pieces, old, new):
    """The pieces table with every run of session `old` moved to `new`.

    For when the coach changes the date a session was rowed after some runs are saved: one
    session's runs under two labels would be read as two sessions, each with its own boat
    offsets, and the comparisons between them lost."""
    moved = pieces.copy()
    moved.loc[moved["session"].astype(str) == str(old), "session"] = new
    return moved.sort_values(["session", "piece"], kind="stable").reset_index(drop=True)


# ---- Stopping a double tap from saving twice ------------------------------------------------
def save_fingerprint(session, crews, margins):
    """What makes one save the same as another: the session, every crew and every margin.

    The piece number is left out on purpose: a piece entered by hand is numbered one after the
    last saved, so a second tap on Save would otherwise look like a new piece and be saved again
    as the next number."""
    return (str(session), tuple(tuple(crew) for crew in crews),
            tuple(sorted((int(boat), round(float(m), 1)) for boat, m in margins.items())))


def is_double_tap(last, fingerprint, now, window=30.0):
    """True if this save repeats the last one (same fingerprint) within `window` seconds.

    `last` is (fingerprint, time in seconds) of the previous save, or None. With cold, wet
    fingers on a phone in a launch, a tap can easily land twice; two identical results from
    the same session half a minute apart are far more likely a double tap than a real dead
    heat repeated exactly, and if they really were, the coach can save it again after the
    window or change a tenth."""
    if not last:
        return False
    before, when = last
    return before == fingerprint and 0 <= now - when < window
