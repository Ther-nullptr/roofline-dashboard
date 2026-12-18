"""One append-only record stream per experiment. lookup.json is derived from it."""
import json
from pathlib import Path
import time

from .contracts import encode, file_hash, digest

SCHEMA = 9


def code_id():
    # The resolved configuration is bound separately in registration.json.
    root = Path(__file__).resolve().parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*"))
                   if p.suffix in (".py", ".cpp", ".cu", ".h")
                   and p.relative_to(root).parts[0] != "tests"})


def read_registration(root):
    return json.loads((root / "registration.json").read_text())


def verified_registration(root):
    registration = read_registration(root)
    first = next(rows(root), {})
    if first.get("event") != "registered" or first.get("registration") != digest(registration):
        raise ValueError("registration changed")
    if registration.get("schema") not in (8, SCHEMA) or registration.get("mode") not in (None, "inspect", "functional", "diagnostic"):
        raise ValueError("unsupported run format")
    return registration


def append(root, event, **details):
    row = dict(event=event, time_ns=time.time_ns(), **details)
    line = encode(row)
    with (root / "results.jsonl").open("a") as fh:
        fh.write(line + "\n")
    return row


def rows(root, offset=0):
    with (root / "results.jsonl").open("rb") as fh:
        fh.seek(offset)
        for line in fh:
            yield json.loads(line)


def index(root):
    saved = dict(qualification_s=0., capture={}, discovery={}, shortlist={}, formal={}, replay={}, validation={}, execution={}, aggregate={}, linear={})
    for row in rows(root):
        if row["event"] == "qualification_pass":
            saved["qualification_s"] += row["seconds"]
        elif row["event"] in ("validated", "validation_error"):
            saved["validation"][row["key"], row["id"], row["source"]] = row
        elif row["event"] in saved:
            saved[row["event"]][row["key"]] = row
    return saved
