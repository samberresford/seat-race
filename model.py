"""
Shared seat racing maths, used by every page.
Keeping it in one file means every page ranks athletes the same way.
"""
import functools
import math
import os

import numpy as np
import pandas as pd

from recency import recency_weights
from ergs import erg_doubts, erg_splits


# seats in each boat class
BOATS = {"8+": 8, "4- / 4+": 4, "2-": 2}

# How far from "exactly as quick as their erg predicts" an athlete is assumed to be before any
# piece has been rowed, in seconds per 500 m: one standard deviation of the prior in fit_learning.
# Someone the pieces say nothing about comes out of the fit at 0 with this much uncertainty, so
# the pages use it for anyone who hasn't raced at all and the two agree by construction.
TECH_SPREAD = 1.5

# How heavy-tailed the robust fit assumes a margin's wobble is: the "degrees of freedom" of a
# Student-t distribution. A bell curve says a margin five noise-widths out essentially never
# happens, so one crab or one steering mistake drags the whole fit towards it. A Student-t with
# a few degrees of freedom says such a margin is rare but possible, and gives it little say
# instead. Smaller numbers distrust odd margins more; very large ones turn back into the bell
# curve. 6 is a middle way: on clean data the scores are only about 4% less precise than the bell
# curve's (8% in variance, worked out for normal noise; see _robust_inflation), while a margin
# 15 s off over 1000 m - thirty noise-widths - keeps under 1% of its say. See robust_weight below.
ROBUST_DF = 6.0

# rough club men's boat speeds in metres per second (about a 6:00 8+, 6:40 4-, 7:20 2-)
# only used to turn a power gap into a predicted margin in seconds
BOAT_SPEED = {"8+": 5.6, "4- / 4+": 5.0, "2-": 4.5}


# turn "6:31.8" into seconds (391.8)
def to_seconds(t):
    mins, secs = t.split(":")
    return int(mins) * 60 + float(secs)


# turn seconds back into "6:31.8"
def to_time(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


# short name for diagrams: "Firstname Middle Surname" -> "Firstname M", but "Athlete 01" stays whole
def short_name(name):
    parts = name.split()
    if len(parts) == 1 or any(ch.isdigit() for ch in parts[1]):
        return name
    return f"{parts[0]} {parts[1][0]}"


def on_water_order(squad, learned):
    """Everyone's estimated speed on the water (s/500 for one rower, bigger = faster):
    erg speed scaled by what's been learned, plus their boat-moving score (0 until raced)."""
    erg_weight = learned["erg_weight"] if learned else 1.0
    known = learned["scores"].set_index("athlete") if learned else None
    table = squad[["name", "side", "best_2k"]].copy()
    split = erg_splits(squad)
    table = table[table["name"].isin(split)]             # nobody without a usable erg test
    table["boat_moving"] = table["name"].map(known["boat_moving"]).fillna(0.0) if known is not None else 0.0
    unraced = 1.96 * TECH_SPREAD              # what the fit gives someone it knows nothing about
    table["plus_minus"] = table["name"].map(known["plus_minus"]).fillna(unraced) if known is not None else unraced
    table["races"] = table["name"].map(known["races"]).fillna(0).astype(int) if known is not None else 0
    table["on_water"] = -erg_weight * table["name"].map(split) + table["boat_moving"]
    return table.sort_values("on_water", ascending=False)


def lanes_differ(lane_before, lane_after):
    """True only when both pieces recorded a lane and they're different."""
    known = [lane for lane in (lane_before, lane_after) if isinstance(lane, str) and lane]
    return len(known) == 2 and known[0] != known[1]


def head_to_heads(pieces):
    """Turn consecutive pieces into seat race results.
    A result only counts when exactly one athlete left Boat 1 and one joined it."""
    rows = []
    for session, group in pieces.groupby("session", sort=False):
        group = group.sort_values("piece")
        previous = None
        for current in group.itertuples():
            if previous is not None and current.boat_class == previous.boat_class \
                    and current.piece_length == previous.piece_length:
                before = previous.boat1.split("|")
                after = current.boat1.split("|")
                before2 = previous.boat2.split("|")
                after2 = current.boat2.split("|")
                left = [name for name in before if name not in after]
                joined = [name for name in after if name not in before]
                if len(left) == 1 and len(joined) == 1:
                    rows.append({
                        "date": session,
                        "athlete_a": left[0],      # was in Boat 1 for the first piece
                        "athlete_b": joined[0],    # moved into Boat 1 for the second
                        "m1": previous.margin,
                        "m2": current.margin,
                        "piece_length": current.piece_length,
                        "boat_class": current.boat_class,
                        "difference": (previous.margin - current.margin) / 2,
                        "stroke_swap": before[0] != after[0],
                        # the two strokes swapped boats and both kept stroking: this measures stroking
                        "strokes_swapped": before[0] == after2[0] and after[0] == before2[0] and before[0] != after[0],
                        "pieces": f"{previous.piece}-{current.piece}",
                        # boats must keep their lanes between the two pieces, or lane bias creeps in
                        "lanes_changed": lanes_differ(getattr(previous, "lane1", None), getattr(current, "lane1", None)),
                    })
            previous = current
    return pd.DataFrame(rows)


def margin_results(margins):
    """Margin-only results in the same shape head_to_heads gives, so one table can hold both.

    `difference` is the seconds one athlete is worth over the other, which is half the recorded
    change in the gap between the boats - see margin_rows for why. m1 and m2 are left blank on
    purpose: the two boats' times are what these results no longer have.
    """
    rows = []
    for result in margins.itertuples():
        winner, loser = getattr(result, "winner", None), getattr(result, "loser", None)
        if not isinstance(winner, str) or not isinstance(loser, str):
            continue
        margin = getattr(result, "margin", None)
        if margin is None or pd.isna(margin):
            continue
        rows.append({
            "date": getattr(result, "session", ""),
            "athlete_a": winner.strip(), "athlete_b": loser.strip(),
            "m1": None, "m2": None,
            "piece_length": getattr(result, "piece_length", None),
            "boat_class": getattr(result, "boat_class", None),
            "difference": float(margin) / 2,
            "stroke_swap": False, "strokes_swapped": False,
            "pieces": "", "lanes_changed": False,
        })
    return pd.DataFrame(rows)


def load_results():
    """Every seat race result there is: the head-to-heads hiding in the recorded pieces, and the
    older results that are remembered only as a margin."""
    from storage import load_margins, load_pieces
    found = head_to_heads(load_pieces())
    if not found.empty:
        found = found[~found["lanes_changed"]].reset_index(drop=True)
        found["source"] = "pieces"
    remembered = margin_results(load_margins())
    if not remembered.empty:
        remembered["source"] = "margin"
    if found.empty:
        return remembered.reset_index(drop=True)
    if remembered.empty:
        return found
    return pd.concat([found, remembered], ignore_index=True)


# ---- Reading pieces into equations ----------------------------------------------------
# One piece can have 2, 3 or 4 boats. Boat 1 is the reference: every other boat's margin is
# measured against it, so a piece with B boats gives B - 1 measurements.
BOAT_CELLS = ["boat1", "boat2", "boat3", "boat4"]
MARGIN_CELLS = [None, "margin", "margin3", "margin4"]


def weight_of(record):
    """How much of a say this piece or result gets, 1 by default.

    A coach who writes down "check" against a run - an odd time, a stopwatch they don't quite
    believe - wants it to count, but to count less. A weight of 0.5 does exactly that: the row
    is scaled so it adds half as much to the fit as a trusted one, which is the same as saying
    its margin is sqrt(2) times as noisy. A weight of 0 drops it altogether, like a void run.
    """
    found = getattr(record, "weight", None)
    if found is None or (not isinstance(found, str) and pd.isna(found)):
        return 1.0
    try:
        return max(0.0, float(found))
    except (TypeError, ValueError):
        return 1.0


def crew(cell):
    """The names in a boat's cell ('Ann|Bea|Cat|Dee'), or [] if that boat wasn't used."""
    if not isinstance(cell, str):
        return []
    return [name for name in (part.strip() for part in cell.split("|")) if name]


def piece_rows(pieces, known_names):
    """Every piece turned into measurement rows, kept grouped by piece.

    One row per boat racing against Boat 1:

        margin x 500 / length  =  (total ability of Boat 1 - total ability of that boat) / k
                                  + an offset for that boat in that session
                                  + noise

    Both sides are in seconds per 500 m, and dividing the ability totals by the crew size k
    is what puts 8s, 4s and 2s on one scale: a boat travels at the MEAN ability of its crew,
    so a seat in an eight counts for an eighth and a seat in a four for a quarter.
    The margin keeps its recorded sign: positive means Boat 1 was ahead.
    """
    blocks = []
    for piece in pieces.itertuples():
        length = getattr(piece, "piece_length", None)
        if not length or not (length > 0):
            continue
        boat1 = crew(getattr(piece, "boat1", None))
        if not boat1 or any(name not in known_names for name in boat1):
            continue                                   # can't use a piece whose Boat 1 is a mystery
        weight = weight_of(piece)
        if weight == 0:
            continue                                   # a void run: recorded, but not raced
        seats = BOATS.get(getattr(piece, "boat_class", None), len(boat1))
        lane = getattr(piece, "lane1", None)
        lane = lane if isinstance(lane, str) and lane else ""
        rows = []
        for number in (2, 3, 4):
            other = crew(getattr(piece, BOAT_CELLS[number - 1], None))
            margin = getattr(piece, MARGIN_CELLS[number - 1], None)
            if not other or any(name not in known_names for name in other):
                continue
            if margin is None or pd.isna(margin):
                continue
            rows.append({
                "session": str(piece.session), "piece": getattr(piece, "piece", None), "boat": number,
                "boat_class": getattr(piece, "boat_class", None), "piece_length": float(length),
                "seats": seats, "lane1": lane, "margin": float(margin),
                "crew1": boat1, "crew_other": other,
                "offset_key": (str(piece.session), number, lane),
                "kind": "piece", "weight": weight,
            })
        if rows:
            blocks.append(rows)
    return blocks


def margin_rows(margins, known_names):
    """Results where all that survives is "A beat B by so many seconds", turned into the same
    measurement rows piece_rows produces, so the fit can read both together.

    This is what most seat racing leaves behind: a line in a notebook or a message, long after
    the boats' times are gone. The one thing to get right is what the margin means. A seat race
    swaps two athletes between the boats, so the faster athlete's boat gains and the slower
    athlete's boat loses: the gap between the boats changes by TWICE the difference between the
    two athletes. The recorded margin is that change in the gap, so halving it gives the
    difference one athlete is worth over the other - the same halving head_to_heads does.

    Each result becomes a block of one row:

        margin / 2 x 500 / length  =  (winner's ability - loser's ability) / crew size + noise

    Two things are deliberately missing compared with a piece. There is no offset: a seat race
    is a difference between two runs in the same boats and the same lanes, so whatever bias
    those boats carried has already cancelled, which is the whole point of racing a swap. And
    there is no stroke effect: the result does not say who was stroking, or whether anyone
    changed seats, so assuming anything there would be inventing evidence.

    The price of that cancelling is noise: the result is the difference of two timed margins, so
    it carries two margins' worth of wobble. block_scale puts that right.
    """
    blocks = []
    for number, result in enumerate(margins.itertuples(), start=1):
        length = getattr(result, "piece_length", None)
        if not length or not (length > 0):
            continue
        winner = getattr(result, "winner", None)
        loser = getattr(result, "loser", None)
        winner = winner.strip() if isinstance(winner, str) else None
        loser = loser.strip() if isinstance(loser, str) else None
        if not winner or not loser or winner == loser:
            continue
        if winner not in known_names or loser not in known_names:
            continue                                   # one of them isn't in the squad file
        margin = getattr(result, "margin", None)
        if margin is None or pd.isna(margin):
            continue
        weight = weight_of(result)
        if weight == 0:
            continue
        boat_class = getattr(result, "boat_class", None)
        blocks.append([{
            "session": str(getattr(result, "session", "")), "piece": number, "boat": 2,
            "boat_class": boat_class, "piece_length": float(length),
            "seats": BOATS.get(boat_class, 4), "lane1": "",
            # the per-boat difference, which is half the change in the gap between the boats
            "margin": float(margin) / 2,
            "crew1": [winner], "crew_other": [loser],
            "offset_key": None, "kind": "margin", "weight": weight,
        }])
    return blocks


def read_blocks(pieces, margins, split, half_life=None):
    """Every piece and margin-only result as measurement blocks, faded by how old it is.

    Returns (blocks, how many of them are pieces, {session: recency weight}). Two weights end up
    on each row and they mean different things:

      * "weight" is how much of a say the row gets - a coach's own "check" mark times the
        recency weight. This is what block_scale reads.
      * "recency" is the recency weight alone, kept so the noise estimate in fit_learning can
        tell a row that is merely OLD (its noise is the same, it just matters less) from a row
        the coach doesn't trust (its noise really is bigger).

    `half_life` is in days and None means no fading; see recency.py.
    """
    blocks = piece_rows(pieces, split)
    from_pieces = len(blocks)
    if margins is not None and not margins.empty:
        blocks = blocks + margin_rows(margins, split)
    labels = [str(s) for s in pieces["session"]] if pieces is not None and "session" in pieces else []
    if margins is not None and "session" in margins:
        labels += [str(s) for s in margins["session"]]
    fade = recency_weights(labels, half_life)
    for block in blocks:
        factor = fade.get(block[0]["session"], 1.0)
        for row in block:
            row["recency"] = factor
            row["weight"] = row["weight"] * factor
    return blocks, from_pieces, fade


def block_scale(block):
    """How one piece's margins are turned into rows with the same, independent noise.

    Four things happen here, and they all have to happen in one place, because the fit undoes
    this scaling again to show a coach a real margin:

      * length / 500. A margin wobbles by about the same number of seconds whatever the piece
        length, so measured over 500 m a short piece is noisier. This leaves every row with the
        same noise, the single number `noise` the caller supplies.
      * the whitener. Margins in one piece are all measured against Boat 1, so they share Boat
        1's own timing wobble; this turns them into the same number of independent ones.
      * sqrt(2) for a margin-only result, because it is the difference of two timed margins and
        so carries twice the variance of one. Without it the fit would believe a remembered
        margin more than the two pieces it came from.
      * sqrt(weight), so a run the coach only half believes counts half.
    """
    first = block[0]
    scale = (first["piece_length"] / 500) * _whitener(len(block))
    if first["kind"] == "margin":
        scale = scale * np.sqrt(2.0)
    if first["weight"] != 1.0:
        scale = scale * np.sqrt(first["weight"])
    return scale


def opposing_pieces(pieces):
    """For every pair of athletes, how many pieces they rowed in opposite boats.

    This is weaker evidence than a head-to-head. A head-to-head swaps just those two and holds
    everything else still, so the change in margin is about them. Being in opposite boats only
    says they raced each other on the same water on the same day, with everything else moving
    around them. It is still the thing a coach means by "have these two actually raced?", and
    it is the only answer available when half a crew rotates or three boats race at once, where
    no head-to-head can ever form.

    It deliberately reports no margin. The gap between two boats belongs to the eight or twelve
    people sitting in them, not to one pair; dividing it up is fit_learning's job, and how well
    it managed is in that pair's error bars, not in a count of pieces.
    """
    faced = {}
    for piece in pieces.itertuples():
        crews = [crew(getattr(piece, BOAT_CELLS[0], None))]
        for number in (2, 3, 4):                         # a boat with no margin measured nothing
            margin = getattr(piece, MARGIN_CELLS[number - 1], None)
            if margin is not None and not pd.isna(margin):
                crews.append(crew(getattr(piece, BOAT_CELLS[number - 1], None)))
        crews = [names for names in crews if names]
        for i, one in enumerate(crews):
            for other in crews[i + 1:]:
                for a in one:
                    for b in other:
                        pair = frozenset((a, b))
                        faced[pair] = faced.get(pair, 0) + 1
    return faced


def _whitener(size):
    """Margins in one piece are all measured against Boat 1, so they share Boat 1's own timing
    wobble: any two of them are correlated by a half, not independent. Writing one margin's
    noise as having variance 1, the block of margins has covariance (I + ones) / 2.
    Multiplying the block by the inverse square root of that turns the correlated margins into
    the same number of independent ones, which is what least squares expects.
    With a single margin (two boats) this is just 1, so nothing changes."""
    covariance = 0.5 * (np.eye(size) + np.ones((size, size)))
    values, vectors = np.linalg.eigh(covariance)
    return vectors @ np.diag(values ** -0.5) @ vectors.T


def design(blocks, split, tech_spread=TECH_SPREAD, stroke_spread=1.0, extra=None):
    """Turn measurement rows into the left-hand side of the equations the fit solves.

    `blocks` is what piece_rows and margin_rows return - measurement rows grouped by piece, or
    one row for a result that is only a margin - and `split` maps each name to their 2k split in
    seconds per 500 m. What comes back is the whitened design
    matrix X, a note of which column means what, and how tightly the prior holds each column.
    Not one measured margin goes into any of it.

    That is worth saying out loud, because a whole feature rests on it. The uncertainty the fit
    reports is read off cov = inv(X.T X / noise^2 + P), and neither X nor P contains a margin.
    So the error bars a session WILL leave behind can be worked out before anyone pushes off the
    pontoon: that is what schedule_covariance below, and the session designer on the Plan page,
    are for. Keeping the matrix in one function is what stops the planner and the fit drifting
    apart - a planner with its own copy of this would quietly start scoring a different model.

    `extra` is {name: s/500} for athletes whose erg split is only an estimate (a 5k or a 30r20
    turned into a 2k, see ergs.py). Their starting range is widened to
    sqrt(tech_spread^2 + extra^2): an athlete's ability is erg weight x split + boat-moving, so
    an error in the split lands in the boat-moving score, and the prior on it has to allow for it.
    """
    rows = [row for block in blocks for row in block]
    extra = extra or {}

    # everyone who rowed, and everyone we can separate a stroke effect for: that needs an athlete
    # seen both stroking and not stroking, otherwise their stroking and their boat-moving score
    # are the same column twice and only the priors would tell them apart
    names, stroked, sat_elsewhere = set(), set(), set()
    for row in rows:
        for boat in (row["crew1"], row["crew_other"]):
            names.update(boat)
            if row["kind"] == "piece":        # a margin-only result never says who stroked
                stroked.add(boat[0])
                sat_elsewhere.update(boat[1:])
    names = sorted(names)
    strokes = sorted(stroked & sat_elsewhere)
    # a margin-only result carries no offset: the bias cancelled when the swap was raced
    offsets = sorted({row["offset_key"] for row in rows if row["offset_key"] is not None})

    at = {name: 1 + i for i, name in enumerate(names)}                 # column 0 is the erg weight
    stroke_at = {name: 1 + len(names) + i for i, name in enumerate(strokes)}
    offset_at = {key: 1 + len(names) + len(strokes) + i for i, key in enumerate(offsets)}
    width = 1 + len(names) + len(strokes) + len(offsets)

    X = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        per_seat = 1.0 / row["seats"]
        for sign, boat in ((1.0, row["crew1"]), (-1.0, row["crew_other"])):
            for name in boat:
                X[i, at[name]] += sign * per_seat
                X[i, 0] += sign * -split[name] * per_seat     # ability = erg_weight x (-split) + ...
            if row["kind"] == "piece" and boat[0] in stroke_at:
                X[i, stroke_at[boat[0]]] += sign * per_seat
        if row["offset_key"] is not None:
            X[i, offset_at[row["offset_key"]]] = 1.0

    # Put every row on the same footing: block_scale above says how, and why. The same scaling
    # has to be applied to the margins, which is why the scale matrices come back with
    # everything else - and why the fit can undo it again to show a coach a real margin.
    scales, start = [], 0
    for block in blocks:
        stop = start + len(block)
        scale = block_scale(block)
        X[start:stop] = scale @ X[start:stop]
        scales.append(scale)
        start = stop

    # the priors: trust the ergs to start with, and assume nobody moves a boat better or worse
    # than their erg until the pieces show otherwise. The offsets get no prior at all (a
    # precision of 0): they are nuisances we have to fit, not beliefs about anybody, and the
    # smallest pull towards 0 would leak a little lane bias back into the athletes' scores.
    # The fit is still safe without one, because each offset covers its own pieces and no other
    # column can stand in for it.
    precision = np.concatenate(([1 / 0.5 ** 2],
                               np.array([1 / (tech_spread ** 2 + extra.get(n, 0.0) ** 2)
                                         for n in names]),
                               np.full(len(strokes), 1 / stroke_spread ** 2),
                               np.zeros(len(offsets))))
    prior_mean = np.zeros(width)
    prior_mean[0] = 1.0

    return {"X": X, "rows": rows, "scales": scales, "names": names, "strokes": strokes,
            "offsets": offsets, "at": at, "stroke_at": stroke_at, "offset_at": offset_at,
            "precision": precision, "prior_mean": prior_mean}


def schedule_covariance(schedule, squad, boat_class, piece_length, noise=0.5,
                        tech_spread=TECH_SPREAD, stroke_spread=1.0, session="Planned",
                        already=None, session_length=None):
    """How well a session would pin everybody down, worked out before it is rowed.

    `schedule` is a list of runs; each run is a list of crews, stroke to bow, boat by boat, so
    crew number 1 sits in Boat 1. It gives back (cov, at): the covariance of every score the fit
    would produce, and which row and column of it belongs to which athlete. The number a coach
    cares about comes straight out of it -

        var(score_a - score_b) = cov[a, a] + cov[b, b] - 2 cov[a, b]

    - because the uncertainty on "is A quicker than B?" is the uncertainty on the difference,
    not on the two scores separately: whatever both scores get wrong together cancels.

    Why this works with no margins at all: cov = inv(X.T X / noise^2 + P), and the margins only
    ever enter through y, which is nowhere in that expression. A schedule fixes who is in which
    boat in which run; that fixes X; and X fixes the error bars. The margins decide WHERE each
    score lands, the schedule alone decides HOW WELL it can be known. So a session can be chosen
    for the answers it will give before a blade is wet.

    Each boat keeps its hull and its cox for the whole session, so each boat number gets exactly
    one free offset with no prior on it - the same nuisance number fit_learning gives a boat in a
    real session, soaking up its lane, its cox's weight and its rigging.

    Two optional extras let it answer "what would more racing buy us?":

      * `already` is (pieces, margins, half_life), or blocks from read_blocks: racing already
        done. Its rows go into the same
        equations, so the covariance returned is for the old and the planned pieces TOGETHER.
        Information only ever adds, which is why more racing can only shrink the error bars.
        The planned pieces are counted at full weight, as if raced on the latest day so far.
      * `session_length` splits the schedule into separate sessions of that many runs, each with
        its own free offsets, the way separate days on the water would have.
    """
    split = erg_splits(squad)
    rows = []
    for number, run in enumerate(schedule, start=1):
        label = session if not session_length else f"{session} {1 + (number - 1) // session_length}"
        row = {"session": label, "piece": number, "boat_class": boat_class,
               "piece_length": float(piece_length)}
        for j, boat in enumerate(run, start=1):
            row[BOAT_CELLS[j - 1]] = "|".join(boat)
            if j > 1:
                # piece_rows only counts a boat that has a margin against Boat 1, so each one
                # needs a number here. Which number is neither known nor needed: see above.
                row[MARGIN_CELLS[j - 1]] = 0.0
        rows.append(row)
    blocks = piece_rows(pd.DataFrame(rows), split)
    for block in blocks:
        for row in block:
            row["recency"] = 1.0
    planned_blocks = len(blocks)
    if already is not None:
        if isinstance(already, tuple):
            old_pieces, old_margins, old_half_life = already
            already, _, _ = read_blocks(old_pieces, old_margins, split, old_half_life)
        blocks = already + blocks         # `already` may also be blocks read earlier, to save time
    built = design(blocks, split, tech_spread, stroke_spread, extra=erg_doubts(squad))
    # Every athlete in the schedule must have ended up with a column, or the covariance that
    # comes back is quietly about a different session than the one asked about. piece_rows drops
    # a boat whose names it doesn't recognise, so a crew given in the wrong shape, or a name not
    # in the squad, would otherwise sail through and give confident nonsense.
    planned = {name for run in schedule for boat in run for name in boat}
    missing = sorted(planned - set(built["at"]))
    if missing or planned_blocks != len(schedule):
        raise ValueError(f"the schedule didn't turn into usable pieces: {planned_blocks} of "
                         f"{len(schedule)} runs read, {len(missing)} athletes with no column"
                         + (f" (first: {missing[0]})" if missing else ""))
    X = built["X"]
    cov = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(built["precision"]))
    return cov, built["at"]


@functools.lru_cache(maxsize=None)
def _t_scale(size, df=ROBUST_DF):
    """How much narrower a Student-t's own "width" comes out than the noise, on clean data.

    A Student-t fitted to margins that really do wobble like a bell curve settles on a width a
    little smaller than their standard deviation, because it shrugs off the largest ordinary
    wobbles. This is the ratio, worked out once by drawing a large fixed set of bell-curve
    blocks of `size` margins and solving for the width the fit would settle on. It comes back
    squared, as the robust fit uses it. The fit allows for it, so the noise it reports still
    means "the standard deviation of one good margin" - the same number the plain fit reports -
    and the error bars stay the same size on clean data. For 6 degrees of freedom the width is
    about 0.87 of the noise for one margin (0.77 squared)."""
    squares = np.random.default_rng(0).normal(size=(200_000, size)) ** 2
    q = squares.sum(axis=1)
    c2 = 1.0
    for _ in range(200):
        u = (df + size) / (df + q / c2)
        fresh = float(np.mean(u * q)) / size
        if abs(fresh - c2) < 1e-10:
            break
        c2 = fresh
    return c2


@functools.lru_cache(maxsize=None)
def _robust_inflation(size, df=ROBUST_DF):
    """How much more the robust fit's scores really wobble than the bell-curve error-bar formula
    says, on clean data, for pieces of `size` margins. About 1.07 for one margin, 1.08 for three.

    The robust weights average exactly 1 on clean data, so the usual formula (one piece = one
    piece's worth of information) quotes the same error bars as the plain fit. But the robust
    scores ARE a little less precise than the plain ones: every piece's weight is itself read
    off that piece's own miss, so a lucky piece gets a bit more say and an unlucky one a bit
    less, and that extra choosing adds wobble the formula never sees. This is the standard
    "sandwich" ratio for a fit like this, worked out once from a large fixed set of bell-curve
    pieces (in noise-widths, so the noise itself drops out):

        inflation = E[w] x E[w^2 q] / size / E[w - 2 w^2 q / (size x t-width^2 x (df + size))]^2

    with q a piece's squared miss and w its weight. The fit divides each piece's say in the
    error bars by it, so they widen by its square root (about 4%) and mean 95% again."""
    q = (np.random.default_rng(0).normal(size=(200_000, size)) ** 2).sum(axis=1)
    c2 = _t_scale(size, df)
    w = (df + size) / (df + q / c2)
    spread = float(np.mean(w * w * q)) / size
    slope = float(np.mean(w - 2 * w * w * q / (size * c2 * (df + size))))
    return float(np.mean(w)) * spread / slope ** 2


def _t_widening(spare, z=1.959964):
    """How much wider a 95% range has to be because the noise is measured from only `spare`
    rows' worth of leftovers, rather than known. With 24 spare rows the noise estimate is itself
    about 15% uncertain, and allowing for that turns 1.96 noise-widths into 2.06 (Student's t
    distribution). This is the usual Cornish-Fisher series for Student's t, good to 0.001 from
    5 spare rows up, so no statistics library is needed. Ranges at other levels come out right
    too (checked in figure 4): the extra width matters most for the 95% and 99% ranges."""
    nu = max(spare, 2.0)
    t = z + (z ** 3 + z) / (4 * nu) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * nu ** 2)
    return t / z


def robust_weight(squared_miss, size, df=ROBUST_DF):
    """The automatic weight, between 0 and about 1 + size/df, of a piece whose margins miss the
    fit by `squared_miss` noise-widths squared in all (`size` margins in the piece).

    This is the Student-t's way of saying how far to believe a result:

        weight = (df + size) / (df + squared miss / t-width^2)

    A piece that misses by about what the stopwatch's wobble would give gets a weight near 1,
    sometimes a touch above. One that misses by five noise-widths gets under a fifth, and one
    that misses by thirty (a crab, a boat that steered into the bank) almost nothing. It is the
    same kind of weight as a coach's "check", applied automatically, and it falls smoothly
    rather than at a cut-off, so no piece is ever thrown away by a rule.

    The piece is weighed as a whole, not boat by boat: its margins are all measured against
    Boat 1, so a crab in Boat 1 spoils every one of them, and taking the piece together catches
    that case as well as a crab in one of the other boats."""
    size = np.asarray(size)
    narrower = np.vectorize(lambda k: _t_scale(int(k), df))(size)
    return (df + size) / (df + np.asarray(squared_miss) / narrower)


def _row_quadratic(X, cov):
    """x_i' cov x_i for every row x_i of X: how much of row i's own value the fit already
    explains (its leverage, before the noise and weights are put in). Worked out as the row-wise
    sum of (X @ cov) * X, which is the same number as np.einsum("ij,jk,ik->i", X, cov, X) but
    lets the fast matrix-multiply routines do the work: the einsum form was most of the time a
    refit took."""
    return np.sum((X @ cov) * X, axis=1)


def fit_learning(pieces, squad, tech_spread=TECH_SPREAD, stroke_spread=1.0, noise=0.5,
                 margins=None, half_life=None, robust=True):
    """Learn from every recorded piece how much each athlete moves a boat beyond their erg,
    and how much each stroke lifts a crew.

    Every boat in every piece is fitted directly, instead of only pieces where exactly one
    athlete swapped. Each measured margin is one equation (see piece_rows above):

        margin per 500 m = (Boat 1's total ability - the other boat's total ability) / crew size
                           + an offset for that boat in that session

    Ability = erg_weight x erg speed + boat-moving score, and the stroke of each boat also
    contributes their stroke effect. The offset is a free number per boat per session: it soaks
    up lane bias, cox weight, rigging and anything else that stays the same for that boat all
    session. That is the job the old model did by subtracting one piece from the next, except
    that it needed a clean single swap to do it, and it threw away every other piece.

    `margins` is optional: results from seasons where the boats' times are long gone and only
    "A beat B by so many seconds" survives. They go into the very same equations (see
    margin_rows), so a squad whose older racing is only remembered as margins is ranked on one
    scale with the pieces it has rowed since.

    `half_life` (days, None = off) makes recent racing count for more: each result is weighted
    by 0.5 ** (days before the latest session / half_life), so an athlete who has improved is
    judged on what they are doing now. See recency.py for how a session's date is read.

    `robust` (on by default) stops one bad piece - a crab, a steering mistake, a stopwatch
    started late - from dragging everyone's scores towards it. Instead of assuming every margin
    wobbles like a bell curve, it assumes a Student-t (ROBUST_DF above), which allows the odd
    wild margin, and works out from the fit itself how much to believe each piece: an ordinary
    piece keeps a weight near 1, a wild one falls towards 0 (see robust_weight). The weights are
    in `checked["auto_weight"]`. They sit on top of the coach's own "check" and "void" marks,
    which still work as before. With robust=False the fit is exactly the plain one.

    Scores start at 0 and only move away when the pieces back it up (a ridge prior).
    All numbers are in seconds per 500 m for one rower, so 8s, 4s and 2s compare.
    """
    split = erg_splits(squad)
    blocks, from_pieces, fade = read_blocks(pieces, margins, split, half_life)
    rows = [row for block in blocks for row in block]
    if not rows:
        return None
    recency = np.array([row["recency"] for row in rows])
    # the equations themselves (matrix, columns and priors) come from design(), which knows
    # nothing about the margins; all that is left to do here is the right-hand side
    extra = erg_doubts(squad)
    built = design(blocks, split, tech_spread, stroke_spread, extra=extra)
    X, names, strokes, offsets = built["X"], built["names"], built["strokes"], built["offsets"]
    precision, prior_mean = built["precision"], built["prior_mean"]

    y = np.array([row["margin"] * 500 / row["piece_length"] for row in rows])
    start = 0
    for block, scale in zip(blocks, built["scales"]):     # whiten the margins the same way as X
        stop = start + len(block)
        y[start:stop] = scale @ y[start:stop]
        start = stop

    # Which rows belong to which piece, and how many margins each piece has: the robust weights
    # below are worked out a whole piece at a time.
    piece_of = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    size_of = np.array([len(blocks[b]) for b in piece_of])
    # The automatic weight of each row (the same for every row of one piece), and how much
    # narrower the Student-t's width is than the noise for a piece that size (see _t_scale).
    # Both start at 1, which is exactly the plain bell-curve fit.
    auto = np.ones(len(rows))
    narrower = np.ones(len(rows))

    def solve(noise):
        A = X.T @ (auto[:, None] * X) / noise ** 2 + np.diag(precision)
        b = X.T @ (auto * y) / noise ** 2 + precision * prior_mean
        cov = np.linalg.inv(A)
        return cov @ b, cov

    def settle_noise(noise):
        """Fit, measure the noise from the leftovers, refit, until the noise stops changing."""
        coef, cov = solve(noise)
        for _ in range(5):
            resid = y - X @ coef
            # How many rows' worth of noise there is left to measure from. Each row's "leverage"
            # is how much of it the fit has already used up on its own parameters: a boat's
            # offset swallows one whole row's worth between its pieces, a shrunk score less than
            # one. For ordinary rows this adds up to the usual ridge count, trace of the hat matrix.
            #
            # A faded row is the same stopwatch, merely less relevant, so it is worth only its
            # recency weight as a measure of noise AND only that much of whatever it spent: an old
            # session's offsets are fitted almost entirely from its own faint rows, so they cost
            # that session's faint weight, not a whole parameter each. Counting them whole made
            # the noise estimate read about 50% too high once old sessions were faded.
            #
            # In the robust fit a row also counts by its automatic weight - so a crab, weighted
            # almost to nothing, adds almost nothing to the noise either - and is divided by how
            # much narrower the Student-t runs than the noise, so the answer is still the wobble
            # of one good margin, on the same scale as the plain fit's.
            leverage = auto * _row_quadratic(X, cov) / noise ** 2
            spare = float(np.sum(recency * (1.0 - leverage)))
            if len(rows) < 10 or spare < 2:
                break                                    # too little data: keep the starting noise
            fresh = max(0.05, float(np.sqrt(float(np.sum(auto * resid ** 2 / narrower)) / spare)))
            if abs(fresh - noise) < 1e-4:
                noise = fresh
                break
            noise = fresh
            coef, cov = solve(noise)
        return noise, coef, cov

    noise, coef, cov = settle_noise(noise)
    if robust:
        # Iteratively reweighted least squares: weigh each piece by how far it misses the fit,
        # refit with those weights, and repeat until the weights stop moving. It starts from the
        # plain fit, which an outlier has dragged towards itself, so the outlier's first weight is
        # only moderately low; each round the fit moves back towards the other pieces, the miss
        # grows and the weight falls further. This is the standard way of fitting Student-t
        # errors, and every round can only improve the fit, so it settles.
        narrower = np.array([_t_scale(int(size)) for size in size_of])
        for _ in range(100):
            resid = y - X @ coef
            # Each piece's miss in noise-widths squared, added over its margins. Two corrections
            # make it a fair measure of how surprising the piece is:
            #   * dividing by recency undoes the fading only: an old piece is judged against the
            #     same stopwatch as a new one, while a piece the coach marked "check" is (rightly)
            #     allowed a bigger miss, since its rows were scaled by the coach's weight too;
            #   * dividing by (1 - leverage) undoes what the fit has already bent towards that
            #     row (see settle_noise), because a leftover is always a little smaller than the
            #     row's real error. Without this every piece looks a little too good, gets a
            #     weight a little above 1, and the noise came out about 12% too high on clean data.
            leverage = auto * _row_quadratic(X, cov) / noise ** 2
            room = np.maximum(1.0 - leverage, 1e-6)
            miss = np.bincount(piece_of, weights=resid ** 2 / (recency * room), minlength=len(blocks))
            fresh = robust_weight(miss[piece_of] / noise ** 2, size_of)
            if np.max(np.abs(fresh - auto)) < 1e-4:
                break
            auto = fresh
            noise, coef, cov = settle_noise(noise)

    # The error bars. The scores are settled; what's left is to say honestly how sure they are.
    # Two things make the formula above slightly over-confident, and both widen comparisons more
    # than single scores, which lean partly on the prior (that's why only comparisons fell short):
    #   * the robust weights are chosen from the data itself, which adds wobble the formula
    #     doesn't see, so in the error bars each piece's say is divided by _robust_inflation;
    #   * the noise is measured, not known: with ~24 spare rows it is itself ~15% uncertain, so
    #     the ranges are worked out at a noise widened by _t_widening. Not when there were too few
    #     rows to measure it at all - then it is the starting guess, and widening it means nothing.
    # The noise the fit reports stays the plain measurement; the widened one is "range_noise".
    bar_say = auto / np.array([_robust_inflation(int(k)) for k in size_of]) if robust else auto
    leverage = auto * _row_quadratic(X, cov) / noise ** 2
    spare = float(np.sum(recency * (1.0 - leverage)))
    range_noise = noise * (_t_widening(spare) if len(rows) >= 10 and spare >= 2 else 1.0)
    cov = np.linalg.inv(X.T @ (bar_say[:, None] * X) / range_noise ** 2 + np.diag(precision))

    se = np.sqrt(np.diag(cov))
    weighted_blocks, start = [], 0
    for block in blocks:
        weighted_blocks.append([dict(row, weight=row["weight"] * bar_say[start]) for row in block])
        start += len(block)
    rowed = {name: 0 for name in names}
    for block in blocks:
        for name in set(sum([block[0]["crew1"]] + [row["crew_other"] for row in block], [])):
            rowed[name] += 1
    scores = pd.DataFrame({
        "athlete": names,
        "boat_moving": coef[1:1 + len(names)],
        "plus_minus": 1.96 * se[1:1 + len(names)],
        "races": [rowed[name] for name in names],        # pieces rowed, not head-to-heads
    }).sort_values("boat_moving", ascending=False)
    stroke_scores = pd.DataFrame({
        "athlete": strokes,
        "stroke_effect": coef[1 + len(names):1 + len(names) + len(strokes)],
        "plus_minus": 1.96 * se[1 + len(names):1 + len(names) + len(strokes)],
    }).sort_values("stroke_effect", ascending=False)
    offset_table = pd.DataFrame({
        "session": [key[0] for key in offsets],
        "boat": [key[1] for key in offsets],
        "lane1": [key[2] for key in offsets],
        "offset": coef[1 + len(names) + len(strokes):],
        "plus_minus": 1.96 * se[1 + len(names) + len(strokes):],
    })

    # how surprising each measured margin is, given everything else: big surprises are worth
    # a second look at the stopwatch, or a re-race
    checked = pd.DataFrame([{k: row[k] for k in
                             ["session", "piece", "boat", "boat_class", "piece_length"]} for row in rows])
    checked["crew1"] = ["|".join(row["crew1"]) for row in rows]
    checked["crew_other"] = ["|".join(row["crew_other"]) for row in rows]
    unwhitened = np.zeros(len(rows))
    expected = np.zeros(len(rows))
    start = 0
    for block, scale in zip(blocks, built["scales"]):    # undo the scaling to show real margins
        stop = start + len(block)
        back = np.linalg.inv(scale)
        unwhitened[start:stop] = back @ y[start:stop]
        expected[start:stop] = back @ (X[start:stop] @ coef)
        start = stop
    checked["actual_per_500"] = unwhitened
    checked["expected_per_500"] = expected
    # a single margin is worth `noise` seconds of wobble, which over 500 m of a long piece is less
    checked["surprise"] = ((checked["actual_per_500"] - checked["expected_per_500"]).abs()
                           / (noise * 500 / checked["piece_length"]))
    # the robust fit's own say on each margin: about 1 for an ordinary piece, near 0 for one it
    # has decided not to believe (always 1 with robust=False). On top of any "check" weight.
    checked["auto_weight"] = auto

    erg_part = np.var([coef[0] * -split[name] for name in names])
    tech_part = np.var(coef[1:1 + len(names)])
    return {
        "erg_weight": coef[0], "erg_weight_pm": 1.96 * se[0],
        "erg_share": erg_part / (erg_part + tech_part) if erg_part + tech_part else 1.0,
        "noise": noise, "range_noise": range_noise,
        "results_used": len(rows), "scores": scores, "strokes": stroke_scores,
        "checked": checked, "offsets": offset_table, "pieces_used": from_pieces,
        "margins_used": len(blocks) - from_pieces,
        # what the probability and planning functions need: every coefficient with its covariance,
        # and which column belongs to whom (column 0 is the erg weight)
        "coef": coef, "cov": cov, "at": built["at"], "split": split,
        "half_life": half_life, "recency": fade, "robust": bool(robust),
        # each athlete's extra starting doubt from an erg estimated from another test (ergs.py)
        "extra": extra,
        # the pieces as the error bars weigh them (robust weights and _robust_inflation included),
        # so a planner adding pieces on top (schedule_covariance's `already`, at range_noise)
        # starts from this very fit's covariance
        "blocks": weighted_blocks,
    }


# ---- How sure are we that A is quicker than B? ---------------------------------------------
def difference_sd(cov, at, split, a, b, extra=None):
    """The standard deviation, in seconds per 500 m for one rower, of "A's speed on the water
    minus B's", read from a covariance matrix.

    An athlete's speed on the water is -erg_weight x split + boat_moving, so the difference
    involves three kinds of unknown: A's score, B's score, and the erg weight (which multiplies
    the gap between their splits). All three come from `cov`, and what they get wrong TOGETHER
    cancels - exactly the cancelling comparison_spread in session_design relies on:

        var = d' cov d,   with d = +1 on A, -1 on B, and -(split_a - split_b) on the erg weight.

    Someone who isn't in the fit at all (no usable piece) has no column, so they are given the
    spread the model assumes before any racing, TECH_SPREAD (widened by `extra`, {name: s/500},
    when their erg is an estimate from another test - see design).
    """
    extra = extra or {}
    d = np.zeros(cov.shape[0])
    d[0] = -(split[a] - split[b])
    unknown = 0.0
    for name, sign in ((a, 1.0), (b, -1.0)):
        if name in at:
            d[at[name]] += sign
        else:
            unknown += TECH_SPREAD ** 2 + extra.get(name, 0.0) ** 2
    return math.sqrt(max(float(d @ cov @ d) + unknown, 0.0))


def gap_on_water(learned, split, a, b):
    """(best estimate, standard deviation) of how much quicker A is than B on the water, in
    seconds per 500 m for one rower: positive = A quicker. `learned` is fit_learning's answer, or
    None before any racing, when only the ergs (and the prior's doubt about them) are known."""
    gap_in_split = split[a] - split[b]
    if learned is None:
        # nothing raced: the erg weight is 1 give or take 0.5, nobody's boat-moving is known
        return -gap_in_split, math.sqrt(2 * TECH_SPREAD ** 2 + (0.5 * gap_in_split) ** 2)
    at, coef = learned["at"], learned["coef"]
    mean = -coef[0] * gap_in_split
    mean += (coef[at[a]] if a in at else 0.0) - (coef[at[b]] if b in at else 0.0)
    return float(mean), difference_sd(learned["cov"], at, split, a, b, learned.get("extra"))


def chance_faster(learned, split, a, b):
    """The probability, between 0 and 1, that A is genuinely quicker than B on the water.

    The fit says A is quicker by `gap` seconds per 500 m, give or take `sd`. Reading that as a
    bell curve centred on the gap, the chance the true gap is above zero is the chance a bell
    curve lands above -gap/sd. This is the model's own belief given everything it has seen (and
    its prior that nobody beats their erg until pieces show it) - not a promise about the water:
    it can only be as good as the margins and the noise estimate behind it.
    """
    gap, sd = gap_on_water(learned, split, a, b)
    if sd <= 0:
        return 0.5
    return 0.5 * (1 + math.erf(gap / sd / math.sqrt(2)))


def show_chance(p):
    """A probability as a whole-number percentage, never "0%" or "100%": a model can't be
    certain, and a coach who reads 100% will stop double-checking."""
    return ">99%" if p > 0.995 else "<1%" if p < 0.005 else f"{p:.0%}"


def describe_confidence(p):
    """What a probability means to a coach, in a few words. Works for p or 1 - p alike: 95% that
    A is quicker and 5% that A is quicker are equally firm calls, just opposite ones."""
    firm = max(p, 1 - p)
    wrong = 1 / (1 - firm) if firm < 0.99 else 100
    if firm < 0.60:
        return "a toss-up: the evidence barely separates them"
    if firm >= 0.99:
        return "firm: you'd expect to be wrong less than 1 time in 100"
    if firm < 0.80:
        return f"a lean, not a call: you'd expect to be wrong about 1 time in {wrong:.0f}"
    if firm < 0.90:
        return f"fairly sure: you'd expect to be wrong about 1 time in {wrong:.0f}"
    return f"firm: you'd expect to be wrong about 1 time in {wrong:.0f}"
