"""Verify distributed inputs and isolate new runs from archived measurements."""

import csv
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from study_config import ROOT

ARCHIVE = ROOT / "results" / "study"
REPLAY = ROOT / "results" / "replay"


def service_input(name):
    """Read the local replay when available, otherwise use the published ledger."""
    local = ROOT / "results" / "service" / name
    if local.is_file():
        return local
    return ARCHIVE / "service" / name


def check_inputs():
    with (ROOT / "data" / "checksums.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            with (ROOT / row["path"]).open("rb") as handle:
                actual = file_digest(handle, "sha256").hexdigest()
            if actual != row["sha256"]:
                raise ValueError(f"File differs from the published input: {row['path']}")


def read_table(name):
    filename = "quota_" + name + ".csv"
    directory = ARCHIVE
    if os.getenv("TSC_USE_REPLAY") == "1" and (REPLAY / filename).is_file():
        directory = REPLAY
    return pd.read_csv(directory / filename, dtype={"cluster": str}, low_memory=False)


def save(rows, stem):
    REPLAY.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        dir=REPLAY, suffix=".part", delete=False, mode="w", newline="", encoding="utf8"
    )
    path = Path(temporary.name)
    try:
        with temporary:
            pd.DataFrame(rows).to_csv(temporary, index=False)
        path.replace(REPLAY / (stem + ".csv"))
    finally:
        path.unlink(missing_ok=True)
