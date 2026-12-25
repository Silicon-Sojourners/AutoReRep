"""Opt in to replaying a fixed historical recipe before it can write a project."""

import sys


def confirm_replay(description):
    flag = "--reproduce-historical"
    note = (
        "Historical reproduction only. This tool uses an existing study's fixed sample "
        "selection, splits or training settings. For new studies import the original "
        "project and protocol. To replay this case pass " + flag + "."
    )
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(description, note, sep="\n\n")
        raise SystemExit(0)
    if sys.argv[1:].count(flag) != 1:
        raise SystemExit(note)
    sys.argv.remove(flag)
