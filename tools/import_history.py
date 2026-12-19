#!/usr/bin/env python3
"""Turn a squad's old seat racing files into the tables the app reads.

Seat racing leaves two kinds of record behind, and this reads both.

  * Runs. Every boat, every crew, every time. From consecutive runs the app can work out who
    beat whom, and the direct fit uses all of them at once. A run file becomes PIECES.
  * Margins. Everything else: a winner, a loser and a number of seconds, written down long
    after the boats' times were lost. These become MARGIN-ONLY RESULTS, which the fit now
    reads alongside the pieces (see model.margin_rows).

It writes, into the same folder it read from:

    pieces_history.csv     every run from every squad, in the app's pieces format
    margins_history.csv    every margin-only result from every squad
    app/<squad>/           squad.csv, pieces.csv and margins.csv for one squad, ready to run:
                               SEAT_RACE_DATA=<that folder> streamlit run app.py

Before it writes anything it prints every name it found, which squad it found them in, and how
each one was matched to the athlete list - because a name that quietly fails to match is an
athlete who silently drops out of the rankings.

Nobody's erg is in the old run and margin files. To use real 2k times, add a best_2k column to
the athlete file (as "6:22.8"), or type them straight into a squad.csv this has already
written - re-running will not wipe them. Without any, everyone gets the same placeholder,
which makes the ergs say nothing at all.

    python3 tools/import_history.py                     # report, then write
    python3 tools/import_history.py --dry-run           # report only
    python3 tools/import_history.py --from DIR --to DIR

The default folder is private/history, which is gitignored: these files are the club's own and
must never be committed. Nothing here contains a real name - the names live in the files.
"""

import argparse
import os
import sys
import unicodedata

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import to_seconds                                              # noqa: E402

DEFAULT_FOLDER = os.path.join("private", "history")

# What everyone's 2k is when nobody's erg is in the old files. One split for the whole squad
# makes the erg column of the fit exactly zero, so the ergs say nothing at all and every
# difference the app reports comes from the racing. That is not a guess about anybody, which is
# the point: a made-up number that differs between athletes would be.
PLACEHOLDER_2K = "7:00.0"

# Columns a coach fills in by hand, which an import must never quietly undo.
KEPT_BY_HAND = ["best_2k", "coach_rank"]


# ---- What each squad's files are, and what was raced -------------------------------------
# piece_length is in metres; boat_class has to be one of the app's own (model.BOATS).
SQUADS = {
    "women": {
        "title": "Women",
        "athletes": "women_athletes.csv",
        "runs": "women_runs.csv",
        "margins": "women_margins.csv",
        # Saturday 14 November 2026: coxed fours over 1250 m, timed run by run.
        "runs_boat_class": "4- / 4+",
        "runs_length": 1250,
        "runs_session": "{date} {session}",
        # Sunday 15 November 2026: fours over 1250 m, and only the margins survive.
        "margins_boat_class": "4- / 4+",
        "margins_length": 1250,
        "margins_session": "{date} {session}",
        # The files say "Side 1" and "Side 2". Which of those is strokeside is not written down
        # anywhere in them; Side 1 is taken as strokeside because it is listed first, and the
        # only thing it changes is which heading an athlete appears under on the Selection page.
        "sides": {"Side 1": "S", "Side 2": "B"},
    },
    "men": {
        "title": "Men",
        "athletes": "men_athletes.csv",
        "runs": "men_runs.csv",
        "margins": "men_margins.csv",
        # Last season: eights over about 1200 m. The dates were never written down, so the files
        # carry a placeholder one and the season is what the session is labelled with instead.
        "runs_boat_class": "8+",
        "runs_length": 1200,
        "runs_session": "2025/26 {session}",
        # Also last season: fours, about 1200 m, remembered only as margins.
        "margins_boat_class": "4- / 4+",
        "margins_length": 1200,
        "margins_session": "2025/26 {session}",
        "sides": {"Strokeside": "S", "Bowside": "B"},
    },
}

# What a status column means. Anything else stops the import rather than being guessed at.
WEIGHTS = {
    "ok": 1.0,
    "check": 0.5,     # an odd time or an estimate: real evidence, worth half of a clean one
    "void": 0.0,      # a timer that failed: not evidence at all, so it is left out entirely
}


# ---- Matching a name in a run to a name in the athlete list -------------------------------
def tidy(name):
    """A name with its spacing and its odd characters made ordinary, for comparing only."""
    name = unicodedata.normalize("NFKC", str(name))
    return " ".join(name.replace("\u00a0", " ").split())


class Names:
    """The athlete list, and how each name written in a run was matched back to it.

    Three rules, tried in order, and each match is remembered so the report can say which rule
    was used. Anything none of them catches is an error: an unmatched name is an athlete who
    would vanish out of the rankings without a word.
    """

    def __init__(self, listed):
        self.listed = list(listed)
        self.by_tidy = {tidy(n): n for n in self.listed}
        self.by_folded = {tidy(n).casefold(): n for n in self.listed}
        self.how = {}              # name as written -> (name in the list, which rule)
        self.unmatched = set()

    def match(self, written):
        if written in self.how:
            return self.how[written][0]
        clean = tidy(written)
        if written in self.by_tidy and self.by_tidy[written] == written:
            found, rule = written, "exactly"
        elif clean in self.by_tidy:
            found, rule = self.by_tidy[clean], "after tidying the spacing"
        elif clean.casefold() in self.by_folded:
            found, rule = self.by_folded[clean.casefold()], "ignoring capitals"
        else:
            self.unmatched.add(written)
            return None
        self.how[written] = (found, rule)
        return found

    def raced(self):
        return sorted({found for found, _ in self.how.values()})

    def never_raced(self):
        return [n for n in self.listed if n not in set(self.raced())]


# ---- Runs -> pieces -----------------------------------------------------------------------
def runs_to_pieces(runs, names, squad, settings):
    """Every run that was actually rowed, as one row of the app's pieces table.

    Boat 1 is the reference the app measures every margin against, and it is taken from the
    order the boats appear in the file. The same boat has to be first in every run of a session
    or the session's offset - its lane, its cox, its rigging - would be about a different hull
    from one run to the next, so that is checked rather than assumed.
    """
    pieces, skipped = [], []
    for (date, session), group in runs.groupby(["date", "session"], sort=False):
        label = settings["runs_session"].format(date=date, session=session)
        first_boat = None
        for run, boats in group.groupby("run", sort=True):
            if len(boats) != 2:
                raise SystemExit(f"{squad} {label} run {run}: {len(boats)} boats, expected 2")
            boats = boats.reset_index(drop=True)
            if first_boat is None:
                first_boat = boats.loc[0, "boat"]
            elif boats.loc[0, "boat"] != first_boat:
                raise SystemExit(
                    f"{squad} {label} run {run}: the boats are listed in a different order "
                    f"({boats.loc[0, 'boat']} first, but {first_boat} was first earlier). "
                    "Boat 1 has to be the same hull all session for its offset to mean anything.")

            # The status is written against each boat, but a margin is made of both their
            # times: if one boat's time can't be trusted, the margin can't either. So the run
            # takes the strictest status of the two - one "void" voids the run, one "check"
            # halves it.
            statuses = [str(s).strip().lower() for s in boats["status"]]
            for status in statuses:
                if status not in WEIGHTS:
                    raise SystemExit(f"{squad} {label} run {run}: status '{status}' means "
                                     f"nothing here; expected one of "
                                     f"{', '.join(sorted(WEIGHTS))}")
            weight = min(WEIGHTS[status] for status in statuses)

            crews = []
            for row in boats.itertuples():
                crew = []
                for written in str(row.crew).split(";"):
                    written = written.strip()
                    if not written:
                        continue
                    found = names.match(written)
                    crew.append(found if found else written)
                crews.append(crew)

            # whichever boat the coach wrote the note against
            why = next((str(n).strip() for n in boats["note"] if str(n).strip()), "")

            if weight == 0:                      # a void run: recorded on the day, never raced
                skipped.append((label, int(run), why))
                continue

            times = [to_seconds(str(row.time).strip()) for row in boats.itertuples()]
            pieces.append({
                "squad": squad,
                "session": label,
                "piece": int(run),
                "boat_class": settings["runs_boat_class"],
                "piece_length": settings["runs_length"],
                "boat1": "|".join(crews[0]),
                "boat2": "|".join(crews[1]),
                # positive = Boat 1 ahead, which is the sign the app uses everywhere
                "margin": round(times[1] - times[0], 2),
                "lane1": "",                     # never written down for these sessions
                "conditions": why,
                "weight": weight,
            })
    return pieces, skipped


# ---- Margin-only results -------------------------------------------------------------------
def margins_to_results(margins, names, squad, settings):
    """A winner, a loser and a margin, as one row of the app's margins table.

    The margin is left exactly as it was written down: the change in the gap between the boats.
    Halving it is the fit's job and the fit's alone (model.margin_rows), so that the number in
    this file is still the number in the coach's notebook.
    """
    results = []
    for row in margins.itertuples():
        status = str(row.status).strip().lower()
        if status not in WEIGHTS:
            raise SystemExit(f"{squad} margins: status '{status}' means nothing here")
        if WEIGHTS[status] == 0:
            continue
        winner = names.match(str(row.winner).strip())
        loser = names.match(str(row.loser).strip())
        results.append({
            "squad": squad,
            "session": settings["margins_session"].format(date=row.date, session=row.session),
            "boat_class": settings["margins_boat_class"],
            "piece_length": settings["margins_length"],
            "winner": winner or str(row.winner).strip(),
            "loser": loser or str(row.loser).strip(),
            "margin": float(row.margin_s),
            "weight": WEIGHTS[status],
            "note": str(row.note or "").strip(),
        })
    return results


# ---- The report ------------------------------------------------------------------------------
def report(squad, settings, names, pieces, skipped, results, ergs, source):
    """Every name found, and how. Printed before anything is written, on purpose."""
    print(f"\n{'=' * 78}\n{settings['title']}  ({settings['athletes']})\n{'=' * 78}")

    by_rule = {}
    for written, (found, rule) in sorted(names.how.items()):
        by_rule.setdefault(rule, []).append((written, found))
    raced = names.raced()
    print(f"\n  Raced: {len(raced)} of {len(names.listed)} athletes in the list")
    for rule in ("exactly", "after tidying the spacing", "ignoring capitals"):
        pairs = by_rule.get(rule, [])
        if not pairs:
            continue
        print(f"\n    matched {rule} ({len(pairs)}):")
        for written, found in pairs:
            shown = written if written == found else f"{written!r} -> {found!r}"
            print(f"      {shown}")

    idle = names.never_raced()
    if idle:
        print(f"\n    in the athlete list but in no run and no margin ({len(idle)}):")
        print("      " + ", ".join(idle))
    if names.unmatched:
        print(f"\n    *** NOT IN THE ATHLETE LIST ({len(names.unmatched)}) ***")
        print("      " + ", ".join(sorted(names.unmatched)))
        print("      These are kept under the name written in the run, so they will appear in "
              "the app\n      with no side and no 2k. Add them to the athlete file, or fix the "
              "spelling.")

    sides = {}
    for name in raced:
        sides.setdefault(names.side_of.get(name, "(none)"), []).append(name)
    print("\n  Sides, as the app will group them:")
    for side, who in sorted(sides.items()):
        print(f"    {side}: {len(who)}  ({', '.join(who)})")

    where = {}
    for name in names.raced():
        where.setdefault(source[name], []).append(name)
    print("\n  2k times:")
    for place, who in sorted(where.items()):
        if place == "placeholder":
            print(f"    {len(who)} on the placeholder {PLACEHOLDER_2K}, the same for everyone, "
                  "so the ergs say nothing")
        elif place == "the squad average":
            print(f"    {len(who)} with no 2k, given the squad average {ergs[who[0]]} so it "
                  f"says nothing about them: {', '.join(who)}")
        else:
            print(f"    {len(who)} read from {place}")

    sessions = sorted({p["session"] for p in pieces} | {s[0] for s in skipped})
    print(f"\n  Pieces: {len(pieces)} from {len(sessions)} session(s), "
          f"{settings['runs_boat_class']} over {settings['runs_length']} m")
    for session in sessions:
        rows = [p for p in pieces if p["session"] == session]
        half = [p["piece"] for p in rows if p["weight"] != 1.0]
        extra = f", half weight: run(s) {', '.join(map(str, half))}" if half else ""
        print(f"    {session}: runs {', '.join(str(p['piece']) for p in rows)}{extra}")
        for where, run, why in skipped:
            if where == session:
                print(f"      run {run} left out as void" + (f": {why}" if why else ""))

    if results:
        where = sorted({r["session"] for r in results})
        half = sum(1 for r in results if r["weight"] != 1.0)
        print(f"\n  Margin-only results: {len(results)} from {len(where)} session(s), "
              f"{settings['margins_boat_class']} over {settings['margins_length']} m"
              + (f", {half} at half weight" if half else ""))
        for session in where:
            rows = [r for r in results if r["session"] == session]
            print(f"    {session}: {len(rows)}")
            for r in rows:
                mark = "  (half)" if r["weight"] != 1.0 else ""
                print(f"      {r['winner']} beat {r['loser']} by {r['margin']:.2f} s{mark}")


# ---- Doing it ----------------------------------------------------------------------------------
def read(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise SystemExit(f"can't find {path}. Point --from at the folder holding the history "
                         f"files, or see the module docstring.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def already_written(target, squad):
    """What an earlier run of this already put in the app folder, if anything.

    Re-importing rewrites that squad.csv, and a coach who typed their 2ks into it would lose
    them. So it is read back first and anything filled in by hand is carried over.
    """
    path = os.path.join(target, "app", squad, "squad.csv")
    if not os.path.exists(path):
        return {}
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "name" not in old:
        return {}
    kept = {tidy(r["name"]): {column: str(r.get(column, "")).strip() for column in KEPT_BY_HAND}
            for _, r in old.iterrows()}

    # A squad.csv written by an earlier run with no real times has the placeholder in every
    # row. Reading that back would turn our own stand-in into a "2k the coach typed", and then
    # report it as one. If every 2k in the file is the placeholder, it is ours, not theirs.
    times = {row["best_2k"] for row in kept.values() if row["best_2k"]}
    if times == {PLACEHOLDER_2K}:
        for row in kept.values():
            row["best_2k"] = ""
    return kept


def best_2ks(athletes, kept, names, where):
    """Everyone's 2k, and a line saying where each one came from.

    Three places, in this order: a best_2k column in the athlete file, which is where a coach
    would naturally type them; a squad.csv an earlier run already wrote, so hand-typed times
    survive a re-import; and failing both, the placeholder.

    Anyone still without one is given the AVERAGE of the squad's real times rather than the
    placeholder. That matters. A placeholder among real 2ks is not a blank - it is a claim that
    this athlete pulled 7:00, which would drag their estimate down for no reason. The average
    is the one value that says nothing about them either way, and leaves their boat-moving
    score to carry everything the racing knows.
    """
    from_file = {}
    if "best_2k" in athletes:
        for row in athletes.itertuples():
            written = str(getattr(row, "best_2k", "")).strip()
            if written:
                from_file[tidy(row.name)] = written

    found, source = {}, {}
    for name in names.raced():
        if name in from_file:
            found[name], source[name] = from_file[name], where
        elif kept.get(name, {}).get("best_2k"):
            found[name], source[name] = kept[name]["best_2k"], "the squad.csv already written"

    for name, written in found.items():
        try:
            to_seconds(written)
        except (ValueError, AttributeError):
            raise SystemExit(f"{name}'s 2k is written as {written!r}, which isn't a time. "
                             f"Use minutes:seconds, like 6:22.8.")

    missing = [name for name in names.raced() if name not in found]
    if not found:                                  # no real times at all: the placeholder
        for name in missing:
            found[name], source[name] = PLACEHOLDER_2K, "placeholder"
    elif missing:                                  # some real times: the average of them
        average = sum(to_seconds(found[n]) for n in found) / len(found)
        as_time = f"{int(average // 60)}:{average % 60:04.1f}"
        for name in missing:
            found[name], source[name] = as_time, "the squad average"
    return found, source


def one_squad(folder, target, squad, settings):
    athletes = read(folder, settings["athletes"])
    names = Names(athletes["name"].map(tidy))
    names.side_of = {tidy(r.name): settings["sides"].get(str(r.side).strip(), "")
                     for r in athletes.itertuples()}

    runs = read(folder, settings["runs"])
    runs["run"] = runs["run"].astype(int)
    pieces, skipped = runs_to_pieces(runs, names, squad, settings)

    margins = read(folder, settings["margins"])
    results = margins_to_results(margins, names, squad, settings)

    kept = already_written(target, squad)
    ergs, source = best_2ks(athletes, kept, names, settings["athletes"])

    report(squad, settings, names, pieces, skipped, results, ergs, source)

    # Only the athletes who actually raced go into the squad file. Someone in the list who never
    # got in a boat has nothing to be ranked on, and putting them in would show a coach a row
    # that only ever says "no evidence".
    squad_table = pd.DataFrame([{"name": name,
                                 "side": names.side_of.get(name, ""),
                                 "best_2k": ergs[name],
                                 "coach_rank": kept.get(name, {}).get("coach_rank", "")}
                                for name in names.raced()])
    return squad_table, pd.DataFrame(pieces), pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from", dest="source", default=DEFAULT_FOLDER,
                        help=f"folder holding the history files (default {DEFAULT_FOLDER})")
    parser.add_argument("--to", dest="target", default=None,
                        help="where to write (default: the same folder)")
    parser.add_argument("--dry-run", action="store_true", help="print the report, write nothing")
    args = parser.parse_args()
    target = args.target or args.source

    everything = {}
    for squad, settings in SQUADS.items():
        everything[squad] = one_squad(args.source, target, squad, settings)

    print(f"\n{'=' * 78}")
    if args.dry_run:
        print("--dry-run: nothing written.")
        return 0

    os.makedirs(target, exist_ok=True)
    all_pieces = pd.concat([p for _, p, _ in everything.values()], ignore_index=True)
    all_margins = pd.concat([m for _, _, m in everything.values()], ignore_index=True)
    all_pieces.to_csv(os.path.join(target, "pieces_history.csv"), index=False)
    all_margins.to_csv(os.path.join(target, "margins_history.csv"), index=False)
    print(f"Wrote {os.path.join(target, 'pieces_history.csv')}  ({len(all_pieces)} pieces)")
    print(f"Wrote {os.path.join(target, 'margins_history.csv')} ({len(all_margins)} results)")

    for squad, (squad_table, pieces, margins) in everything.items():
        folder = os.path.join(target, "app", squad)
        os.makedirs(folder, exist_ok=True)
        squad_table.to_csv(os.path.join(folder, "squad.csv"), index=False)
        pieces.drop(columns=["squad"]).to_csv(os.path.join(folder, "pieces.csv"), index=False)
        margins.drop(columns=["squad"]).to_csv(os.path.join(folder, "margins.csv"), index=False)
        print(f"Wrote {folder}/  (squad.csv, pieces.csv, margins.csv)")

    print("\nTo look at one squad's rankings, with no Google Sheet and nothing uploaded:\n")
    for squad in everything:
        print(f"    SEAT_RACE_DATA={os.path.join(target, 'app', squad)} streamlit run app.py")
    print(f"\nTo use real 2k times, add a best_2k column to the athlete files (as \"6:22.8\") "
          f"or type\nthem into the squad.csv files above - re-running this will not wipe them. "
          f"Without any,\neveryone is on the placeholder {PLACEHOLDER_2K}, which makes the ergs "
          "say nothing and leaves\nthe rankings to the racing alone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
