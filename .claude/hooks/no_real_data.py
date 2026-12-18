#!/usr/bin/env python3
"""Stop a git commit that would put real athlete data on GitHub.

Claude Code runs this before every Bash command (see .claude/settings.json). It
reads the command from the JSON on standard input, and if that command is a
`git commit` it looks at what is staged. If any of the club's own files are in
there, it answers "deny" and the commit never runs. It also refuses any
`git add -f`, since forcing is the only way an ignored file gets staged.

The check only ever looks at file *names*, never at what is inside them: one of
the files it guards is a live Google service-account key.
"""

import json
import re
import subprocess
import sys

# The club's own data. Files are matched by name wherever they sit in the tree;
# paths (anything with a "/") must match from the repository root.
PROTECTED = [
    "squad.csv",          # real names, ergs and weights
    "pieces.csv",         # real recorded pieces
    "seat_races.csv",     # the older results file
    "gsheets_key.json",   # a live Google service-account key
    ".streamlit/secrets.toml",   # squad passwords
]


def is_protected(path):
    """Is this staged path one of the files that must never be committed?"""
    for name in PROTECTED:
        if "/" in name:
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


def going_in(command):
    """What this commit would include. Normally that is whatever is staged, but
    `git commit -a` stages every edited tracked file as it runs, after this hook
    has looked, so those have to be counted too."""
    files = changed_files(cached=True)
    # -a, or any bundle of short flags containing it such as -am. A long
    # option like --amend starts with two dashes and is left alone.
    if re.search(r"\bgit\s+(?:-\S+\s+)*commit\b[^&|;]*"
                 r"(?:\s-[A-Za-z]*a[A-Za-z]*\b|\s--all\b)", command):
        files += changed_files(cached=False)
    return files


def deny(reason):
    """Tell Claude Code to block the command, and say why."""
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }}))
    sys.exit(0)


def main():
    try:
        command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    except (json.JSONDecodeError, AttributeError):
        return                                # nothing to judge; let it through

    # "git add -f" / "--force" is the only way an ignored file reaches the index.
    if re.search(r"\bgit\s+add\b[^&|;]*(\s-[A-Za-z]*f|\s--force\b)", command):
        deny("Blocked: 'git add -f' force-stages an ignored file. The ignored "
             "files here hold real athlete data and a live Google key, and they "
             "must stay off GitHub. See CLAUDE.md.")

    if not re.search(r"\bgit\s+(-\S+\s+)*commit\b", command):
        return                                # not a commit; nothing to check

    caught = sorted({path for path in going_in(command) if is_protected(path)})
    if caught:
        deny("Blocked: this commit stages real athlete data — "
             + ", ".join(caught)
             + ". These files must never go on GitHub (see CLAUDE.md). Take "
               "them out of the commit and try again.")


if __name__ == "__main__":
    main()
