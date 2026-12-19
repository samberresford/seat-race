"""
Letting recent racing count for more than old racing.

An athlete who was slow in March may be quick by November, so a result from March should
say less about them than a result from last week. Each piece or margin gets a weight between 0
and 1 that depends only on how long before the latest session it was raced:

    weight = 0.5 ** (days back / half_life)

so a result one half-life old counts half as much as the newest, two half-lives old counts a
quarter, and so on. The half-life is in days (the app defaults to 28).

A session has no date column - it is just a label the coach typed - so the date is read out of
the label: "2026-11-14 Sat" is 14 November 2026. Last season's results were never dated, and
carry a season label such as "2025/26 ..." instead. SEASON_DATES below is the ONE place those
seasons are given an approximate date; change a line there and every page follows.
"""
import re
from datetime import date, datetime

# An approximate date for each season whose sessions have no real date. 2025/26 is a placeholder
# (1 March 2026) until the real dates are found. A session whose label starts with the season
# (for example "2025/26 Tue") is treated as having been raced on that day.
SEASON_DATES = {
    "2025/26": date(2026, 3, 1),
}

# How often the app fades results, in days, until a coach picks another number.
DEFAULT_HALF_LIFE = 28.0

# The least a dated result is ever worth, however old. Without a floor a 9-month-old season at a
# 28-day half-life would be worth 0.2% - gone, rather than faded into a starting point. A
# floor of 0.05 keeps old racing as a faint prior: still there, easily outvoted by recent racing.
MIN_RECENCY_WEIGHT = 0.05

_ISO_DATE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})")


def session_date(label):
    """The date a session was raced, read from its label, or None if the label has no date.

    A label starting with a year-month-day date uses it. Failing that, a label starting with one
    of the seasons in SEASON_DATES uses that season's approximate date."""
    text = str(label)
    found = _ISO_DATE.match(text)
    if found:
        try:
            return datetime(int(found[1]), int(found[2]), int(found[3])).date()
        except ValueError:
            return None
    for season, when in SEASON_DATES.items():
        if text.strip().startswith(season):
            return when
    return None


def recency_weights(labels, half_life, floor=MIN_RECENCY_WEIGHT):
    """How much each session's results count, as {session label: weight between floor and 1}.

    Ages are measured back from the LATEST dated session among `labels`, so the newest racing
    always counts in full. A session whose label has no date is not faded at all (weight 1):
    guessing how old it is would be inventing evidence. `half_life=None` switches fading off.
    """
    labels = list(dict.fromkeys(str(label) for label in labels))
    if not half_life or half_life <= 0:
        return {label: 1.0 for label in labels}
    dates = {label: session_date(label) for label in labels}
    known = [when for when in dates.values() if when is not None]
    if not known:
        return {label: 1.0 for label in labels}
    latest = max(known)
    weights = {}
    for label, when in dates.items():
        if when is None:
            weights[label] = 1.0
        else:
            days = max(0, (latest - when).days)
            weights[label] = max(floor, 0.5 ** (days / half_life))
    return weights
