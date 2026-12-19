#!/usr/bin/env python3
"""Stop a commit that would put real athlete data on GitHub.

The club's own files are gitignored, but ignoring is easy to undo by accident:
a `git add -f`, an edited .gitignore, a file that was tracked before the rule
existed. This is the backstop, and it runs from two places:

  --pre-commit   git's own pre-commit hook (.githooks/pre-commit), so every
                 commit is checked, whoever or whatever makes it.
  --hook         Claude Code's PreToolUse hook (.claude/settings.json), which
                 reads the command it is about to run as JSON on standard
                 input and can refuse it before git is even called.

Both ask the same question of the same list, which is why the list lives here
once instead of in each hook. The check only ever looks at file *names*, never
at what is inside them: one of the files it guards is a live Google key.

The list holds three kinds of entry: a bare name like "squad.csv", caught
wherever in the tree it sits; a path like ".streamlit/secrets.toml", which must
match from the repository root; and a folder like "private/", which catches
every file beneath it, however deep. GPS tracks are caught by the shape of their
names instead (TRACK_PATTERNS), because every outing's file is called something
different.

Run it by hand to check what is staged right now:

    python3 tools/real_data_guard.py --pre-commit
"""

import json
import re
import subprocess
import sys

# The club's own data. A bare name is matched wherever it sits in the tree; a
# path must match from the repository root; a name ending in "/" is a folder,
# and everything inside it is protected however deep it sits.
PROTECTED = [
    "private/",           # imported history: real runs, margins and names
    "squad.csv",          # real names, ergs and weights
    "pieces.csv",         # real recorded pieces
    "seat_races.csv",     # the older results file
    "gsheets_key.json",   # a live Google service-account key
    ".streamlit/secrets.toml",   # squad passwords
    "margins.csv",        # real results remembered only as a margin
]

# GPS tracks from a phone or watch in the boat: where real people were, and when. Each outing's
# file has its own name, so they are caught by pattern, on the file's name alone, case ignored:
# any .gpx or .fit file; a CSV named the way GPSLogger names one, by date (20260110.csv,
# 20260110083000.csv); and any CSV with "gps" in its name.
TRACK_PATTERNS = [
    re.compile(r"\.(gpx|fit)$", re.IGNORECASE),
    re.compile(r"^\d{8}[^/]*\.csv$", re.IGNORECASE),
    re.compile(r"gps[^/]*\.csv$", re.IGNORECASE),
]


def is_protected(path):
    """Is this path one of the files that must never be committed?

    Windows-style backslashes are turned into "/" first, so a path git reports
    one way and a hook reports the other are judged the same."""
    path = path.replace("\\", "/")
    if any(pattern.search(path.split("/")[-1]) for pattern in TRACK_PATTERNS):
        return True
    for name in PROTECTED:
        if name.endswith("/"):
            # A whole folder: "private/history/men_runs.csv" starts with it, and
            # so does the folder itself if git ever names it on its own.
            if path == name.rstrip("/") or path.startswith(name):
                return True
        elif "/" in name:
            if path == name:
                return True
        elif path.split("/")[-1] == name:
            return True
    return False


def changed_files(cached):
    """Paths git reports as changed: staged ones with cached=True, otherwise the
    tracked files that have been edited but not staged yet."""
    where = ["--cached"] if cached else []
    done = subprocess.run(["git", "diff", "--name-only", "-z"] + where,
                          capture_output=True, text=True)
    if done.returncode != 0:                 # not a repo, or git unavailable
        return []
    return [path for path in done.stdout.split("\0") if path]


def caught(files):
    """The protected files in this list, named once each, in order."""
    return sorted({path for path in files if is_protected(path)})


def pre_commit():
    """git's own hook: git has already staged everything the commit will use,
    `git commit -a` included, so the index is the whole story."""
    found = caught(changed_files(cached=True))
    if not found:
        return 0
    print("Commit stopped: this would put real athlete data on GitHub.\n",
          file=sys.stderr)
    for path in found:
        print("    " + path, file=sys.stderr)
    print("\nThese files are the club's own (see CLAUDE.md) and must stay off\n"
          "GitHub. Take them out of the commit:\n\n"
          "    git restore --staged " + " ".join(found) + "\n\n"
          "and check they are still ignored. If you are certain this is a\n"
          "false alarm, commit with --no-verify.", file=sys.stderr)
    return 1


def claude_hook():
    """Claude Code's hook: judge the command it is about to run, and answer with
    "deny" to stop it. Silence means the command is fine."""

    def deny(reason):
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }}))
        return 0

    try:
        command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    except (json.JSONDecodeError, AttributeError):
        return 0                              # nothing to judge; let it through

    # "git add -f" / "--force" is the only way an ignored file reaches the index.
    if re.search(r"\bgit\s+add\b[^&|;]*(\s-[A-Za-z]*f|\s--force\b)", command):
        return deny(
            "Blocked: 'git add -f' force-stages an ignored file. The ignored "
            "files here hold real athlete data and a live Google key, and they "
            "must stay off GitHub. See CLAUDE.md.")

    if not re.search(r"\bgit\s+(-\S+\s+)*commit\b", command):
        return 0                              # not a commit; nothing to check

    files = changed_files(cached=True)
    # `git commit -a` stages every edited tracked file as it runs, after this
    # hook has looked, so those have to be counted too. -am and friends count;
    # a long option like --amend starts with two dashes and is left alone.
    if re.search(r"\bgit\s+(?:-\S+\s+)*commit\b[^&|;]*"
                 r"(?:\s-[A-Za-z]*a[A-Za-z]*\b|\s--all\b)", command):
        files += changed_files(cached=False)

    found = caught(files)
    if found:
        return deny("Blocked: this commit stages real athlete data — "
                    + ", ".join(found)
                    + ". These files must never go on GitHub (see CLAUDE.md). "
                      "Take them out of the commit and try again.")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--pre-commit":
        sys.exit(pre_commit())
    elif mode == "--hook":
        sys.exit(claude_hook())
    else:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
