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


def backtest_half_life(pieces, squad, margins=None, half_life=28.0, min_training_sessions=2):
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
                               half_life=half_life)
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
