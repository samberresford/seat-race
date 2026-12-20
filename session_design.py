"""
Designing a multi-boat seat racing session: who sits in which boat for every run.

A seat racing session is a question put to the water, and some sessions ask better questions
than others. The trick this file rests on is that we can tell which is which BEFORE anyone
pushes off: model.py's schedule_covariance works out the error bars a session would leave
behind from the line-ups alone, with no margins anywhere, because the uncertainty comes out of
the design matrix and the priors and nothing else. Read its docstring for why that is true.

So the job here is: generate a few thousand sessions that a coach could actually run, score
each one on the error bars it would leave on the comparisons a coach actually makes, and keep
the best. Everything is in seconds per 500 m for one rower, positive = faster, and every
uncertainty quoted is a 95% range (1.96 standard deviations), like the rest of the app.

The rules a session has to obey, which come from how the club rows rather than from the maths:

- 2 to 4 boats. Each boat number keeps its hull and its cox for the whole session, so whatever
  that boat gains or loses from its rigging, its cox's weight and its lane is the same in every
  run, and the model can take it out with one free offset per boat.
- Every athlete is in exactly one boat in every run - nobody sits out - and everybody keeps
  their side.
- Every boat has its normal side split: half the crew each side, so 2 and 2 in a four, 4 and 4
  in an eight.
- The default rotation: in each boat, one stroke-sider and one bow-sider move to another boat
  between one run and the next.
"""
import math
import time
from statistics import NormalDist

import numpy as np
from model import BOATS, difference_sd, gap_on_water, schedule_covariance, to_seconds

SIDES = ("S", "B")


def crew_order(boat):
    """A boat's crew written out from stroke to bow.

    Sides alternate down the boat and the stroke is a stroke-sider, so a four reads
    stroke (S), 3 (B), 2 (S), bow (B). This is the order the Plan page's diagrams use and the
    order crews are written into the pieces table, so a planned crew and a raced crew look the
    same to the model."""
    order = []
    for stroke_sider, bow_sider in zip(boat["S"], boat["B"]):
        order.append(stroke_sider)
        order.append(bow_sider)
    return order


def copy_run(run):
    """A run you can change without disturbing the one it came from."""
    return [{side: list(boat[side]) for side in SIDES} for boat in run]


def check_entry(stroke_side, bow_side, boats, seats):
    """Can these athletes actually fill these boats? A sentence a coach can read, or None.

    Everybody races every run and every boat takes half its crew from each side, so the numbers
    have to come out exactly: nine stroke-siders will not fill two fours however they are
    arranged, and the honest thing is to say so rather than quietly drop somebody."""
    per_side = seats // 2
    want = boats * per_side
    troubles = []
    for names, label in ((stroke_side, "stroke side"), (bow_side, "bow side")):
        if len(set(names)) != len(names):
            troubles.append(f"somebody is listed twice on {label}")
        elif len(names) != want:
            troubles.append(f"{len(names)} on {label}, but {boats} boats need exactly {want} "
                            f"({per_side} per boat)")
    both = set(stroke_side) & set(bow_side)
    if both:
        troubles.append(f"{len(both)} athlete(s) listed on both sides")
    return "; ".join(troubles) if troubles else None


# ---- Building sessions a coach could run ------------------------------------------------
def _derangement(count, rng):
    """A reshuffle of the boat numbers in which no boat gets its own athlete back.

    This is what turns "somebody leaves each boat" into a real rotation. Without it a boat could
    send an athlete away and receive the same one, which is no move at all, and the run would be
    a copy of the one before it: no new information, a wasted piece of racing."""
    while True:
        order = [int(number) for number in rng.permutation(count)]
        if all(order[i] != i for i in range(count)):
            return order


def first_run(stroke_side, bow_side, boats, seats, rng):
    """The line-ups for the first run: everybody dealt out at random, sides kept, boats full."""
    per_side = seats // 2
    dealt = {"S": [str(name) for name in rng.permutation(sorted(stroke_side))],
             "B": [str(name) for name in rng.permutation(sorted(bow_side))]}
    return [{side: dealt[side][i * per_side:(i + 1) * per_side] for side in SIDES}
            for i in range(boats)]


def next_run(run, rng):
    """The default rotation: one stroke-sider and one bow-sider leave every boat.

    Each boat gives up one seat on each side and fills it with the athlete arriving from
    somewhere else, so every boat still has its normal side split and everybody is still racing.
    The boats pass their movers round in a derangement, so nobody is handed back their own.

    The arrival takes the exact seat the departing athlete vacated, so the rest of the crew
    stays put and only one seat per side changes hands. That also means a boat's stroke only
    changes when the stroke is the one who moves - which does happen, and is useful, because an
    athlete seen both stroking and sitting elsewhere is the only way the model can separate how
    much someone lifts a crew from the stroke from how much they are worth anywhere."""
    boats = len(run)
    fresh = copy_run(run)
    for side in SIDES:
        here = len(run[0][side])
        leaving = [int(rng.integers(here)) for _ in range(boats)]   # which seat empties, per boat
        goes_to = _derangement(boats, rng)
        for source in range(boats):
            target = goes_to[source]
            fresh[target][side][leaving[target]] = run[source][side][leaving[source]]
    return fresh


def rotation_schedule(stroke_side, bow_side, boats, seats, runs, rng):
    """A whole session built from the default rotation: one random valid start, then a
    rotation between every pair of runs."""
    schedule = [first_run(stroke_side, bow_side, boats, seats, rng)]
    for _ in range(runs - 1):
        schedule.append(next_run(schedule[-1], rng))
    return schedule


def one_swap_schedule(stroke_side, bow_side, boats, seats, runs, rng):
    """What the club does now: between one run and the next, a single pair of same-side athletes
    change boats and nobody else moves.

    This is the thing the designer is measured against. It is built here with the same side
    rules, the same seat rules and the same random start as the designer's own sessions, so the
    comparison is like for like and any difference in the error bars is down to the rotation
    itself rather than to how the two were put together."""
    schedule = [first_run(stroke_side, bow_side, boats, seats, rng)]
    for _ in range(runs - 1):
        run = copy_run(schedule[-1])
        side = SIDES[int(rng.integers(len(SIDES)))]
        here, there = (int(number) for number in rng.permutation(boats)[:2])   # two boats, never one
        seat_here = int(rng.integers(len(run[0][side])))
        seat_there = int(rng.integers(len(run[0][side])))
        run[here][side][seat_here], run[there][side][seat_there] = \
            run[there][side][seat_there], run[here][side][seat_here]
        schedule.append(run)
    return schedule


def is_valid(schedule, stroke_side, bow_side, seats):
    """Does this session obey the rules? A sentence saying what is wrong, or None.

    Checked against the line-ups themselves rather than against the code that built them, so it
    catches a generator that drifts as well as a hand-edited session."""
    per_side = seats // 2
    want = {"S": sorted(stroke_side), "B": sorted(bow_side)}
    for number, run in enumerate(schedule, start=1):
        seen = {"S": [], "B": []}
        for boat in run:
            for side in SIDES:
                if len(boat[side]) != per_side:
                    return f"run {number}: a boat has {len(boat[side])} on {side}, not {per_side}"
                seen[side].extend(boat[side])
        for side in SIDES:
            if sorted(seen[side]) != want[side]:
                return (f"run {number}: the {side} athletes racing are not the {side} athletes "
                        f"entered, each exactly once")
    return None


# ---- Scoring a session before it is rowed ------------------------------------------------
def same_side_pairs(stroke_side, bow_side):
    """Every "which of these two is quicker?" a coach could act on.

    Only same-side pairs, because those are the only swaps that can be made: a stroke-sider and
    a bow-sider are never competing for the same seat, so however precisely the session compared
    them it would not help anybody pick a crew."""
    pairs = []
    for names in (sorted(stroke_side), sorted(bow_side)):
        for i, one in enumerate(names):
            for other in names[i + 1:]:
                pairs.append((one, other))
    return pairs


def comparison_spread(cov, at, pairs):
    """The 95% range each comparison would come out with, in seconds per 500 m.

    The uncertainty on "is A quicker than B?" is the uncertainty on the DIFFERENCE of their two
    scores, not the two error bars added together:

        var(a - b) = cov[a, a] + cov[b, b] - 2 cov[a, b]

    Whatever the session gets wrong about both of them at once drops out of the difference -
    above all how quick the squad is on average, which no piece can ever show, since a margin
    only reveals how two crews compare with each other.

    Worth being careful about how much that buys, because it is easy to overstate. The scores of
    two athletes are usually positively correlated, so the comparison comes out tighter than the
    two error bars added in quadrature - about 0.8 of it for a squad of sixteen in four fours.
    But it is NOT generally tighter than one score's own range, and a pair who spend the session
    in opposite boats can even come out slightly wider: racing against each other constantly
    makes their scores negatively correlated, and subtracting then adds the two uncertainties
    instead of cancelling them. What makes this the number to design around is not that it is
    small but that it is the question being asked - which of these two should have the seat."""
    spread = {}
    for one, other in pairs:
        variance = cov[at[one], at[one]] + cov[at[other], at[other]] - 2 * cov[at[one], at[other]]
        spread[(one, other)] = 1.96 * float(np.sqrt(max(variance, 0.0)))
    return spread


def unraced_pairs(schedule, pairs):
    """Same-side pairs who never once sit in opposite boats.

    A pair who spend the whole session in the same boat are never put to the test: every margin
    moves the two of them together, so nothing in the session separates them, and the fit has
    only their ergs and the prior to go on. One run in opposite boats is weak evidence, but it
    is the difference between a question being asked and not being asked at all."""
    opposed = set()
    for run in schedule:
        boat_of = {}
        for number, boat in enumerate(run):
            for side in SIDES:
                for name in boat[side]:
                    boat_of[name] = number
        for pair in pairs:
            if boat_of[pair[0]] != boat_of[pair[1]]:
                opposed.add(pair)
    return [pair for pair in pairs if pair not in opposed]


def design_session(squad, stroke_side, bow_side, boats, boat_class, piece_length, runs=8,
                   seed=1, candidates=2000, baselines=200, noise=0.5, priorities=None):
    """Generate many sessions a coach could run and keep the one that answers the most, tightest.

    Candidates are ranked on two things, in this order:

    1. how many same-side pairs never meet in opposite boats (fewer is better, and none at all
       means every question gets asked at least once);
    2. the average 95% range over all those comparisons (smaller is better).

    Coverage comes first because a pair who never race leave a question completely unanswered,
    and no amount of precision elsewhere makes up for that. Among sessions that ask everything,
    the tightest wins.

    It also builds `baselines` sessions of the kind the club runs now - one swap between runs -
    and scores them exactly the same way, so what comes back says not just how good the chosen
    session is but how much better than current practice. The baseline is reported as a median
    rather than a best, because current practice is not optimised and pretending otherwise would
    flatter the designer.

    `priorities` (optional) is {(a, b): extra weight} for pairs that most need an answer, such
    as the ones pieces_needed says are far from settled. Step 2 above then averages the ranges
    with each pair counted 1 + its extra weight times, so the search leans towards sessions that
    pin THOSE athletes down. The figure reported as `mean_pm`, and the one-swap comparison, stay
    plain unweighted averages so they mean the same thing with or without priorities. Pairs
    with no entry count once; with no priorities at all nothing changes.

    Cost: one covariance is about a millisecond for 16 athletes in four fours, so a 2,000
    candidate search is a second or two. Everything comes from one seeded generator, drawn in a
    fixed order, so the same seed gives the same session every time.
    """
    seats = BOATS[boat_class]
    trouble = check_entry(stroke_side, bow_side, boats, seats)
    if trouble:
        return {"problem": trouble}

    rng = np.random.default_rng(seed)
    pairs = same_side_pairs(stroke_side, bow_side)
    extra = {frozenset(pair): float(weight) for pair, weight in (priorities or {}).items()}
    pair_weight = np.array([1.0 + extra.get(frozenset(pair), 0.0) for pair in pairs])

    def score(schedule, favour=False):
        """(what to rank on, every comparison's range, the pairs who never meet).

        With `favour` the second number to rank on is the priority-weighted average range; the
        plain average is what gets reported either way."""
        crews = [[crew_order(boat) for boat in run] for run in schedule]
        cov, at = schedule_covariance(crews, squad, boat_class, piece_length, noise=noise)
        spread = comparison_spread(cov, at, pairs)
        missing = unraced_pairs(schedule, pairs)
        ranges = np.array(list(spread.values()))
        plain = float(np.mean(ranges))
        wanted = float(np.sum(pair_weight * ranges) / np.sum(pair_weight)) if favour and extra else plain
        return (len(missing), wanted), spread, missing, plain

    started = time.perf_counter()
    best = None
    for _ in range(int(candidates)):
        schedule = rotation_schedule(stroke_side, bow_side, boats, seats, runs, rng)
        rank, spread, missing, plain = score(schedule, favour=True)
        if best is None or rank < best[0]:          # strictly better, so the first of a tie wins
            best = (rank, schedule, spread, missing, plain)

    # the same measurement on current practice, for the comparison the PR and the page report
    swap_ranks = []
    for _ in range(int(baselines)):
        schedule = one_swap_schedule(stroke_side, bow_side, boats, seats, runs, rng)
        swap_ranks.append(score(schedule)[0])      # plain average: the same yardstick as mean_pm
    searched = time.perf_counter() - started

    swap_spreads = sorted(rank[1] for rank in swap_ranks)
    rank, schedule, spread, missing, plain = best
    return {
        "problem": None,
        "schedule": schedule,
        "spread": spread,                            # (a, b) -> 95% range, s/500
        "mean_pm": plain,                            # plain average range, whatever was favoured
        "unraced": missing,                          # same-side pairs who never meet
        "pairs": pairs,
        "one_swap_median": float(np.median(swap_spreads)),
        "one_swap_best": float(swap_spreads[0]),
        "one_swap_unraced": float(np.median([rank[0] for rank in swap_ranks])),
        "candidates": int(candidates),
        "baselines": int(baselines),
        "seconds": searched,
        "seats": seats,
    }


# ---- How much more racing would settle a close call? --------------------------------------
# The standard session a coach would run to find out: four fours, eight runs, 1000 m, rotating
# one stroke-sider and one bow-sider out of every boat between runs (rotation_schedule).
STANDARD_BOATS, STANDARD_RUNS, STANDARD_LENGTH = 4, 8, 1000


def rotation_roster(squad, pairs, closeness, boats=STANDARD_BOATS):
    """Who takes part in the hypothetical sessions, as (stroke side, bow side), or None.

    A rotation needs the same number of athletes on each side and a full set of seats. The
    athletes in `pairs` always get a seat, because the question is about them; the rest are
    the ones closest to the cut-off (smallest `closeness`), because they are the ones whose
    results could change who is in. Fewer boats are used if the squad is too small for four."""
    sides = {"S": sorted(squad[squad["side"] == "S"]["name"]), "B": sorted(squad[squad["side"] == "B"]["name"])}
    boats = min(boats, len(sides["S"]) // 2, len(sides["B"]) // 2)
    if boats < 2:
        return None
    wanted = {name for pair in pairs for name in pair}
    chosen = {}
    for side, names in sides.items():
        must = [n for n in names if n in wanted]
        if len(must) > 2 * boats:
            return None
        rest = sorted((n for n in names if n not in wanted), key=lambda n: (closeness.get(n, 99), n))
        chosen[side] = sorted(must + rest[:2 * boats - len(must)])
    return chosen["S"], chosen["B"]


def pieces_needed(learned, pieces, margins, squad, pairs, roster, half_life=None, target=0.90,
                  max_sessions=4, seeds=(1, 2, 3, 4, 5), boat_class="4- / 4+",
                  piece_length=STANDARD_LENGTH, runs=STANDARD_RUNS):
    """For each pair, how many more pieces of a standard rotation session it would take before
    the comparison is `target` sure (or that it is too close to call).

    How it works, with no margins from the future (we haven't raced them yet): the best guess
    at the gap between the two athletes stays where it is now, and only the doubt about it
    shrinks as racing is added. So the question becomes "when does the doubt get small enough
    that this gap is `target` sure?" - the gap divided by its standard deviation has to reach the
    bell curve's 90% point, 1.28. The doubt after extra racing comes from schedule_covariance
    with the pieces already rowed counted in (`already`), one planned piece at a time, up to
    `max_sessions` full sessions.

    A random rotation is just one of many a coach might run, so the count is the MEDIAN over
    several seeded rotations. A pair that does not get there within the cap in most of them is
    "too close to call": either they really are the same speed, or they are so close that a
    month of racing would not separate them. For those the answer also says the smallest gap
    that WOULD be callable at the cap, so a coach can judge whether that is a gap worth
    chasing.

    Returns {(a, b): {gap, sd_now, sure_now, pieces, sessions, callable_gap}} where `gap` is how
    much quicker a is than b now (s/500), `sure_now` is the chance the quicker one really is
    quicker, `pieces` is 0 if already sure, None if too close to call, and `sessions` is
    pieces expressed in whole sessions of `runs` runs.
    """
    from model import read_blocks
    z = NormalDist().inv_cdf(target)             # 90% sure = 1.28 standard deviations clear of zero
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    # the noise the fit's own error bars are worked out at (see fit_learning), so the pieces
    # planned on top are priced on the same footing as the doubt a coach sees now
    noise = learned["range_noise"] if learned else 0.5
    cap = max_sessions * runs

    out, open_pairs, gap_of = {}, [], {}
    for pair in pairs:
        gap, sd = gap_on_water(learned, split, *pair)
        gap_of[pair] = (gap, sd)
        sure = 0.5 * (1 + math.erf(abs(gap) / sd / math.sqrt(2))) if sd > 0 else 0.5
        out[pair] = {"gap": gap, "sd_now": sd, "sure_now": sure, "pieces": None, "sessions": None,
                     "callable_gap": None}
        if sure >= target:
            out[pair].update(pieces=0, sessions=0)
        else:
            open_pairs.append(pair)
    if not open_pairs or roster is None:
        return out

    if learned is not None and learned.get("blocks") is not None:
        old_blocks = learned["blocks"]           # as the fit weighed them, robust weights included
    else:
        old_blocks = read_blocks(pieces, margins, split, half_life)[0] if not (
            pieces.empty and (margins is None or margins.empty)) else []
    at_cap = {pair: [] for pair in open_pairs}
    firsts = {pair: [] for pair in open_pairs}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        schedule = rotation_schedule(roster[0], roster[1], len(roster[0]) // 2, BOATS[boat_class], cap, rng)
        crews = [[crew_order(boat) for boat in run] for run in schedule]
        waiting = list(open_pairs)
        for k in range(1, cap + 1):
            if not waiting:
                break
            cov, at = schedule_covariance(crews[:k], squad, boat_class, piece_length, noise=noise,
                                          already=old_blocks or None, session_length=runs)
            for pair in list(waiting):
                sd = difference_sd(cov, at, split, *pair)
                if sd > 0 and abs(gap_of[pair][0]) / sd >= z:
                    firsts[pair].append(k)
                    waiting.remove(pair)
                elif k == cap:
                    at_cap[pair].append(sd)
        for pair in waiting:
            firsts[pair].append(float("inf"))
    for pair in open_pairs:
        found = float(np.median(firsts[pair]))
        if found == float("inf"):
            out[pair]["callable_gap"] = z * float(np.median(at_cap[pair]))
        else:
            out[pair].update(pieces=int(found), sessions=int(np.ceil(found / runs)))
    return out


def need_priorities(needed, max_sessions=4, runs=STANDARD_RUNS):
    """Turn pieces_needed's answer into the designer's `priorities`: extra weight from 0 (settled)
    to 4 (needs the full cap of racing, or can't be separated at all - a coach still has an
    undecided seat there, and the designer should at least ask the question as sharply as it can)."""
    cap = max_sessions * runs
    extra = {}
    for pair, info in needed.items():
        if info["pieces"] == 0:
            continue
        extra[tuple(pair)] = 4.0 if info["pieces"] is None else 4.0 * min(info["pieces"], cap) / cap
    return extra
