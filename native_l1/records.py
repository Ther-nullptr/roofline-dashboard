"""One append-only record stream per experiment. lookup.json is derived from it."""
import json
from pathlib import Path
import time

from .contracts import encode, file_hash, digest


def code_id(*, core=False):
    # Experiments keep their own complete snapshot. The core consumes the
    # resolved configuration in registration.json, never the template again.
    root = Path(__file__).resolve().parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*"))
                   if p.suffix in (".py", ".cpp", ".cu", ".h", ".json")
                   and p.relative_to(root).parts[0] != "tests"
                   and not (core and p.relative_to(root).parts[0] in ("experiments", "configs"))})


def read_registration(root):
    return json.loads((root / "registration.json").read_text())


def verified_registration(root):
    registration = read_registration(root)
    first = next(rows(root), {})
    if first.get("event") != "registered" or first.get("registration") != digest(registration):
        raise ValueError("registration changed")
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
    saved = dict(capture={}, discovery={}, formal={}, replay={}, validation={})
    for row in rows(root):
        if row["event"] in ("validated", "validation_error"):
            saved["validation"][row["key"], row["id"], row["source"]] = row
        elif row["event"] in saved:
            saved[row["event"]][row["key"]] = row
    return saved
