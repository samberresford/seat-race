"""
Choosing the half-life: which one would have predicted each session best?

A half-life is a guess about how fast athletes change. Too long and an athlete who has improved
is still judged on how they used to row; too short and the scores jump around on noise because
too little racing is being listened to. Nobody can say which is right in advance, but once there
is a season of racing the data can: for each session in turn, pretend we are standing the day
before it, fit only what had already been raced, and see how well that fit predicts what then
happened. The half-life whose predictions miss by least is the one the squad's own history
backs.

The one subtlety is the offsets. Every boat in a session carries its own bias (its lane, its
cox, its rigging), a number no earlier session can predict. So the offsets are fitted on the
session being scored, and only what is LEFT after that is counted as a miss. That leftover is
the part of the margins that depends on who was in the boats, which is exactly what the
athletes' scores are supposed to predict.
"""
import numpy as np
import pandas as pd

from model import design, fit_learning, margin_rows, piece_rows, to_seconds
from recency import session_date


def backtest_half_life(pieces, squad, margins=None, half_life=28.0, min_training_sessions=2,
                       robust=True):
    """How well a half-life predicts each session from the sessions before it.

    Sessions are taken in date order (the date is read from the session's label, see
    recency.py; every session needs one). For each session that has at least
    `min_training_sessions` strictly earlier ones, the fit sees ONLY those, with the given
    half-life (None = no fading), and the session's own margins are predicted from it.

    Returns {"rmse", "scored", "sessions"}. `rmse` is the typical miss per margin, in seconds
    (the same unit as the app's "noise per margin", whitened so margins from different piece
    lengths and boat counts are comparable) - smaller is better, and the best a perfect model
    could do is the noise itself. `sessions` lists each scored session's own miss. `rmse` is
    NaN if no session had enough history to be scored.

    `robust` is passed to fit_learning: whether the fits that do the predicting down-weight
    pieces that don't fit. The session being scored is always scored in full, wild pieces and all.
    """
    margins = margins if margins is not None else pd.DataFrame(columns=["session"])
    split = dict(zip(squad["name"], squad["best_2k"].apply(to_seconds) / 4))
    pieces_in = pieces["session"].astype(str)
    margins_in = margins["session"].astype(str) if "session" in margins else pd.Series([], dtype=str)

    labels = list(dict.fromkeys(list(pieces_in) + list(margins_in)))
    dates = {label: session_date(label) for label in labels}
    undated = [label for label, when in dates.items() if when is None]
    if undated:
        raise ValueError(f"can't test a half-life on sessions with no date: {undated[:3]}")

    report, total_miss, total_dof = [], 0.0, 0
    for target in sorted(labels, key=lambda label: dates[label]):
        earlier = [label for label in labels if dates[label] < dates[target]]
        if len(earlier) < min_training_sessions:
            continue
        learned = fit_learning(pieces[pieces_in.isin(earlier)], squad,
                               margins=margins[margins_in.isin(earlier)] if len(margins) else None,
                               half_life=half_life, robust=robust)
        if learned is None:
            continue
        blocks = piece_rows(pieces[pieces_in == target], split)
        if len(margins):
            blocks += margin_rows(margins[margins_in == target], split)
        if not blocks:
            continue
        miss, dof = _session_miss(blocks, split, learned)
        if dof <= 0:
            continue
        total_miss += miss
        total_dof += dof
        report.append({"session": target, "rmse": float(np.sqrt(miss / dof)), "margins": dof})
    return {"rmse": float(np.sqrt(total_miss / total_dof)) if total_dof else float("nan"),
            "scored": len(report), "sessions": pd.DataFrame(report)}


def _session_miss(blocks, split, learned):
    """(sum of squared misses, degrees of freedom) for one session predicted from a fit.

    The prediction is the fit's erg weight, boat-moving scores and stroke effects applied to this
    session's crews (anyone the fit has never seen is predicted at 0, their prior). Each boat's
    offset is then fitted by least squares on the session itself, and each offset fitted costs
    the session one degree of freedom, so a session with many boats isn't flattered."""
    built = design(blocks, split)
    X = built["X"]
    y = np.array([row["margin"] * 500 / row["piece_length"] for row in built["rows"]])
    start = 0
    for block, scale in zip(blocks, built["scales"]):          # whiten exactly as the fit does
        stop = start + len(block)
        y[start:stop] = scale @ y[start:stop]
        start = stop

    beta = np.zeros(X.shape[1])
    beta[0] = learned["erg_weight"]
    moving = dict(zip(learned["scores"]["athlete"], learned["scores"]["boat_moving"]))
    for name, column in built["at"].items():
        beta[column] = moving.get(name, 0.0)
    lifts = dict(zip(learned["strokes"]["athlete"], learned["strokes"]["stroke_effect"]))
    for name, column in built["stroke_at"].items():
        beta[column] = lifts.get(name, 0.0)

    first_offset = 1 + len(built["names"]) + len(built["strokes"])
    left = y - X[:, :first_offset] @ beta[:first_offset]
    offsets = X[:, first_offset:]
    if offsets.shape[1] == 0:
        return float(left @ left), len(left)
    fitted, *_ = np.linalg.lstsq(offsets, left, rcond=None)
    left = left - offsets @ fitted
    return float(left @ left), len(left) - int(np.linalg.matrix_rank(offsets))


def compare_half_lives(pieces, squad, margins=None, half_lives=(7, 14, 28, 56, 112, None), robust=True):
    """Backtest several half-lives on the same sessions and say which can be told apart.

    One row per half-life (None = no fading): `rmse` is the typical miss per margin in seconds,
    and `behind_best` is how much worse its mean squared miss is than the best one's, taken
    session by session. Because every half-life is scored on the same sessions, comparing them
    session by session cancels how hard each session was; `behind_se` is the wobble of that
    difference across sessions. A half-life whose gap is under two of those wobbles is NOT
    reliably worse than the best - `distinguishable` is False - which is the honest reading when
    there are only a handful of sessions to judge by.
    """
    runs = {h: backtest_half_life(pieces, squad, margins, half_life=h, robust=robust) for h in half_lives}
    per = {h: r["sessions"].set_index("session") for h, r in runs.items() if r["scored"]}
    if not per:
        return pd.DataFrame(columns=["half_life", "rmse", "sessions", "behind_best", "behind_se",
                                     "distinguishable", "best"])
    mse = {h: (t["rmse"] ** 2) for h, t in per.items()}
    best = min(per, key=lambda h: runs[h]["rmse"])
    rows = []
    for h in half_lives:
        if h not in per:
            continue
        diff = (mse[h] - mse[best]).dropna()
        se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
        mean = float(diff.mean())
        rows.append({"half_life": h, "rmse": runs[h]["rmse"], "sessions": runs[h]["scored"],
                     "behind_best": mean, "behind_se": se,
                     "distinguishable": bool(h != best and not np.isnan(se) and mean > 2 * se),
                     "best": h == best})
    return pd.DataFrame(rows)
