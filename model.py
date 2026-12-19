"""
Shared seat racing maths, used by every page.
Keeping it in one file means every page ranks athletes the same way.
"""
import os

import numpy as np
import pandas as pd


# seats in each boat class
BOATS = {"8+": 8, "4- / 4+": 4, "2-": 2}

# How far from "exactly as quick as their erg predicts" an athlete is assumed to be before any
# piece has been rowed, in seconds per 500 m: one standard deviation of the prior in fit_learning.
# Someone the pieces say nothing about comes out of the fit at 0 with this much uncertainty, so
# the pages use it for anyone who hasn't raced at all and the two agree by construction.
TECH_SPREAD = 1.5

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


# short name for diagrams: "Elliott Lynch Warden" -> "Elliott L", but "Athlete 01" stays whole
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
    table["boat_moving"] = table["name"].map(known["boat_moving"]).fillna(0.0) if known is not None else 0.0
    unraced = 1.96 * TECH_SPREAD              # what the fit gives someone it knows nothing about
    table["plus_minus"] = table["name"].map(known["plus_minus"]).fillna(unraced) if known is not None else unraced
    table["races"] = table["name"].map(known["races"]).fillna(0).astype(int) if known is not None else 0
    table["on_water"] = -erg_weight * table["best_2k"].apply(to_seconds) / 4 + table["boat_moving"]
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


def load_results():
    """Every seat race result found in the recorded pieces."""
    from storage import load_pieces
    found = head_to_heads(load_pieces())
    if found.empty:
        return found
    found = found[~found["lanes_changed"]].reset_index(drop=True)
    found["source"] = "pieces"
    return found


# ---- Reading pieces into equations ----------------------------------------------------
# One piece can have 2, 3 or 4 boats. Boat 1 is the reference: every other boat's margin is
# measured against it, so a piece with B boats gives B - 1 measurements.
BOAT_CELLS = ["boat1", "boat2", "boat3", "boat4"]
MARGIN_CELLS = [None, "margin", "margin3", "margin4"]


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
            })
        if rows:
            blocks.append(rows)
    return blocks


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


def design(blocks, split, tech_spread=TECH_SPREAD, stroke_spread=1.0):
    """Turn measurement rows into the left-hand side of the equations the fit solves.

    `blocks` is what piece_rows returns - measurement rows grouped by piece - and `split` maps
    each name to their 2k split in seconds per 500 m. What comes back is the whitened design
    matrix X, a note of which column means what, and how tightly the prior holds each column.
    Not one measured margin goes into any of it.

    That is worth saying out loud, because a whole feature rests on it. The uncertainty the fit
    reports is read off cov = inv(X.T X / noise^2 + P), and neither X nor P contains a margin.
    So the error bars a session WILL leave behind can be worked out before anyone pushes off the
    pontoon: that is what schedule_covariance below, and the session designer on the Plan page,
    are for. Keeping the matrix in one function is what stops the planner and the fit drifting
    apart - a planner with its own copy of this would quietly start scoring a different model.
    """
    rows = [row for block in blocks for row in block]

    # everyone who rowed, and everyone we can separate a stroke effect for: that needs an athlete
    # seen both stroking and not stroking, otherwise their stroking and their boat-moving score
    # are the same column twice and only the priors would tell them apart
    names, stroked, sat_elsewhere = set(), set(), set()
    for row in rows:
        for boat in (row["crew1"], row["crew_other"]):
            names.update(boat)
            stroked.add(boat[0])
            sat_elsewhere.update(boat[1:])
    names = sorted(names)
    strokes = sorted(stroked & sat_elsewhere)
    offsets = sorted({row["offset_key"] for row in rows})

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
            if boat[0] in stroke_at:
                X[i, stroke_at[boat[0]]] += sign * per_seat
        X[i, offset_at[row["offset_key"]]] = 1.0

    # Whiten each piece's block, and put every row on the same footing. A margin's noise is
    # about the same number of seconds whatever the piece length, so measured over 500 m a short
    # piece is noisier: scaling the row by length/500 fixes that, and leaves every row with the
    # same noise, which is the single number `noise` the caller supplies (in seconds on one
    # measured margin). The same scaling has to be applied to the margins, which is why the
    # scale matrices come back with everything else.
    scales, start = [], 0
    for block in blocks:
        stop = start + len(block)
        scale = (block[0]["piece_length"] / 500) * _whitener(len(block))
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
                               np.full(len(names), 1 / tech_spread ** 2),
                               np.full(len(strokes), 1 / stroke_spread ** 2),
                               np.zeros(len(offsets))))
    prior_mean = np.zeros(width)
    prior_mean[0] = 1.0

    return {"X": X, "rows": rows, "scales": scales, "names": names, "strokes": strokes,
            "offsets": offsets, "at": at, "stroke_at": stroke_at, "offset_at": offset_at,
            "precision": precision, "prior_mean": prior_mean}


def schedule_covariance(schedule, squad, boat_class, piece_length, noise=0.5,
                        tech_spread=TECH_SPREAD, stroke_spread=1.0, session="Planned"):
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
    """
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    rows = []
    for number, run in enumerate(schedule, start=1):
        row = {"session": session, "piece": number, "boat_class": boat_class,
               "piece_length": float(piece_length)}
        for j, boat in enumerate(run, start=1):
            row[BOAT_CELLS[j - 1]] = "|".join(boat)
            if j > 1:
                # piece_rows only counts a boat that has a margin against Boat 1, so each one
                # needs a number here. Which number is neither known nor needed: see above.
                row[MARGIN_CELLS[j - 1]] = 0.0
        rows.append(row)
    blocks = piece_rows(pd.DataFrame(rows), split)
    built = design(blocks, split, tech_spread, stroke_spread)
    # Every athlete in the schedule must have ended up with a column, or the covariance that
    # comes back is quietly about a different session than the one asked about. piece_rows drops
    # a boat whose names it doesn't recognise, so a crew given in the wrong shape, or a name not
    # in the squad, would otherwise sail through and give confident nonsense.
    planned = {name for run in schedule for boat in run for name in boat}
    missing = sorted(planned - set(built["at"]))
    if missing or len(blocks) != len(schedule):
        raise ValueError(f"the schedule didn't turn into usable pieces: {len(blocks)} of "
                         f"{len(schedule)} runs read, {len(missing)} athletes with no column"
                         + (f" (first: {missing[0]})" if missing else ""))
    X = built["X"]
    cov = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(built["precision"]))
    return cov, built["at"]


def fit_learning(pieces, squad, tech_spread=TECH_SPREAD, stroke_spread=1.0, noise=0.5):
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

    Scores start at 0 and only move away when the pieces back it up (a ridge prior).
    All numbers are in seconds per 500 m for one rower, so 8s, 4s and 2s compare.
    """
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    blocks = piece_rows(pieces, split)
    rows = [row for block in blocks for row in block]
    if not rows:
        return None

    # the equations themselves (matrix, columns and priors) come from design(), which knows
    # nothing about the margins; all that is left to do here is the right-hand side
    built = design(blocks, split, tech_spread, stroke_spread)
    X, names, strokes, offsets = built["X"], built["names"], built["strokes"], built["offsets"]
    precision, prior_mean = built["precision"], built["prior_mean"]

    y = np.array([row["margin"] * 500 / row["piece_length"] for row in rows])
    start = 0
    for block, scale in zip(blocks, built["scales"]):     # whiten the margins the same way as X
        stop = start + len(block)
        y[start:stop] = scale @ y[start:stop]
        start = stop

    def solve(noise):
        A = X.T @ X / noise ** 2 + np.diag(precision)
        b = X.T @ y / noise ** 2 + precision * prior_mean
        cov = np.linalg.inv(A)
        return cov @ b, cov

    coef, cov = solve(noise)
    for _ in range(5):                                   # measure the noise from the leftovers
        resid = y - X @ coef
        # how many parameters the data actually pays for: offsets cost a whole one each, shrunk
        # scores cost less than one. This is the usual ridge count, trace of the hat matrix.
        spent = float(np.trace(cov @ (X.T @ X))) / noise ** 2
        spare = len(rows) - spent
        if len(rows) < 10 or spare < 2:
            break                                        # too little data: keep the starting noise
        fresh = max(0.05, float(np.sqrt(float(resid @ resid) / spare)))
        if abs(fresh - noise) < 1e-4:
            noise = fresh
            break
        noise = fresh
        coef, cov = solve(noise)

    se = np.sqrt(np.diag(cov))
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
    for block in blocks:                                 # undo the whitening to show real margins
        stop = start + len(block)
        back = np.linalg.inv((block[0]["piece_length"] / 500) * _whitener(len(block)))
        unwhitened[start:stop] = back @ y[start:stop]
        expected[start:stop] = back @ (X[start:stop] @ coef)
        start = stop
    checked["actual_per_500"] = unwhitened
    checked["expected_per_500"] = expected
    # a single margin is worth `noise` seconds of wobble, which over 500 m of a long piece is less
    checked["surprise"] = ((checked["actual_per_500"] - checked["expected_per_500"]).abs()
                           / (noise * 500 / checked["piece_length"]))

    erg_part = np.var([coef[0] * -split[name] for name in names])
    tech_part = np.var(coef[1:1 + len(names)])
    return {
        "erg_weight": coef[0], "erg_weight_pm": 1.96 * se[0],
        "erg_share": erg_part / (erg_part + tech_part) if erg_part + tech_part else 1.0,
        "noise": noise, "results_used": len(rows), "scores": scores, "strokes": stroke_scores,
        "checked": checked, "offsets": offset_table, "pieces_used": len(blocks),
    }
