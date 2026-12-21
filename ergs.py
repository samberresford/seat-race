"""
Turning whatever erg tests an athlete has into one estimated 2k, and saying how sure that is.

The model starts everyone at "as quick on the water as their erg says" (see model.design). That
used to mean their best 2k and nothing else. A squad tests four ways - 2k, 5k, 30 minutes at
rate 20, and peak power - and plenty of athletes miss a 2k test, so this file turns any of the
first three into an estimated 2k split.

UNITS. Everything comes out as a 2k SPLIT: seconds per 500 m for one rower, as the rest of the
model uses (a 6:30.0 2k is a 97.5 s split). Smaller is quicker. Uncertainties are one standard
deviation, in the same seconds per 500 m.

THE CONVERSIONS
---------------
  * 2k: the real thing. Split = time / 4, no extra doubt.

  * 5k: Paul's law - every time the distance doubles, the split slows by about 5 s/500. A 5k is
    5000 / 2000 = 2.5 times as far as a 2k, which is log2(2.5) = 1.32 doublings, so the 2k split
    is the 5k split minus 5 x 1.32 = 6.6 s/500. Athletes differ from the law (some are
    "diesels", some sprinters) by a couple of seconds, so it is given 2.0 s/500 of doubt.

  * 30 minutes at rate 20 (the distance rowed, in metres): this one is not a flat-out test, so
    Paul's law alone isn't enough. The distance is about 8 km, about 2.1 doublings beyond 2k, so
    Paul's law says about +10 s/500; holding the rate down to 20 costs roughly another 5. In all
    the 2k split is taken as the 30r20 split minus 15 s/500. This is our working assumption,
    not a published law, and it varies more between athletes, so it gets 4.0 s/500 of doubt.
    Check it against your own athletes who have done both tests (CONVERSIONS below).

  * Peak power is stored but not used: how a few seconds of power relates to a 2k depends too
    much on the athlete to turn one into the other honestly.

WHICH TEST
----------
An athlete with several tests gets the one the model can trust most: the one with the least
doubt once its age is counted. A test older than the athlete's newest one picks up
AGE_DRIFT s/500 of doubt per month between them, because athletes in training get quicker (or
slower) over a season. With no dates at all, a real 2k beats a 5k, which beats a 30r20.

WHAT THE DOUBT DOES
-------------------
The model's starting belief is that an athlete is exactly as quick as their erg split says,
give or take TECH_SPREAD (1.5 s/500). If the split itself is an estimate with doubt `extra`,
the athlete's true speed is that much less pinned down, so their starting range is widened to
sqrt(TECH_SPREAD^2 + extra^2) - more room for the racing to move them. An athlete with a real,
current 2k gets exactly the old starting range, so a squad file with only best_2k behaves
exactly as before.
"""
import math
from datetime import date

import pandas as pd

# The erg columns a squad file may hold. Times are "m:ss.s"; the 30r20 is metres; peak power is
# watts; dates are year-month-day. Any of them may be blank.
ERG_COLUMNS = ["best_2k", "best_5k", "best_30r20", "peak_power", "date_2k", "date_5k", "date_30r20"]

PAUL_PER_DOUBLING = 5.0                     # s/500 slower for each doubling of distance
FIVE_K_TO_2K = PAUL_PER_DOUBLING * math.log2(5000 / 2000)   # 6.61 s/500
# ASSUMPTION, NOT A MEASURED FACT: a 30r20 split is about 15 s/500 slower than the same athlete's
# 2k split (Paul's law gives ~10, holding the rate at 20 adds a guessed ~5). Check it against
# athletes who have done both tests, and change this number if their data disagrees.
THIRTY_R20_TO_2K = 15.0                     # s/500
# Doubt (one standard deviation, s/500) on a 2k split estimated each way.
CONVERSIONS = {"2k": 0.0, "5k": 2.0, "30r20": 4.0}
AGE_DRIFT = 0.3                             # s/500 of extra doubt per month older than the newest test


def time_seconds(text):
    """'6:22.8' -> 382.8 (also '1:05:12.0'), or None for a blank or unreadable cell."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    text = str(text).strip()
    if not text:
        return None
    try:
        parts = [float(p) for p in text.split(":")]
    except ValueError:
        return None
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds if seconds > 0 else None


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _date(value):
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except (TypeError, ValueError):
        return None


def split_from_5k(seconds):
    """A 5k time (s) -> estimated 2k split (s/500), by Paul's law."""
    return seconds / 10 - FIVE_K_TO_2K


def split_from_30r20(metres):
    """Metres rowed in 30 minutes at rate 20 -> estimated 2k split (s/500)."""
    return 1800 * 500 / metres - THIRTY_R20_TO_2K


def athlete_erg(row):
    """One athlete's estimated 2k split, which test it came from, and its doubt (s/500).

    `row` is a mapping with any of ERG_COLUMNS. Returns (split, source, extra) or
    (None, None, None) if the athlete has no usable test."""
    found = []
    two = time_seconds(row.get("best_2k"))
    if two:
        found.append((two / 4, "2k", _date(row.get("date_2k"))))
    five = time_seconds(row.get("best_5k"))
    if five:
        found.append((split_from_5k(five), "5k", _date(row.get("date_5k"))))
    thirty = _number(row.get("best_30r20"))
    if thirty:
        found.append((split_from_30r20(thirty), "30r20", _date(row.get("date_30r20"))))
    if not found:
        return None, None, None
    newest = max((when for _, _, when in found if when), default=None)

    def doubt(test):
        split, source, when = test
        months = (newest - when).days / 30.44 if newest and when else 0.0
        return math.hypot(CONVERSIONS[source], AGE_DRIFT * months)

    order = {"2k": 0, "5k": 1, "30r20": 2}
    best = min(found, key=lambda test: (doubt(test), order[test[1]]))
    return best[0], best[1], doubt(best)


def erg_table(squad):
    """Every athlete's estimated 2k split, its source and its doubt, one row per athlete."""
    rows = []
    for record in squad.to_dict("records"):
        split, source, extra = athlete_erg(record)
        rows.append({"name": record["name"], "split": split, "source": source, "extra": extra})
    return pd.DataFrame(rows, columns=["name", "split", "source", "extra"])


def erg_splits(squad):
    """{name: estimated 2k split in s/500}, for athletes with any usable test."""
    table = erg_table(squad).dropna(subset=["split"])
    return dict(zip(table["name"], table["split"].astype(float)))


def erg_doubts(squad):
    """{name: extra doubt in s/500} for athletes whose split is an estimate (others left out)."""
    table = erg_table(squad).dropna(subset=["split"])
    return {name: float(extra) for name, extra in zip(table["name"], table["extra"]) if extra > 0}


def as_2k_time(split):
    """A split (s/500) as the 2k time it stands for: 95.7 -> '6:22.8'."""
    seconds = split * 4
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"
