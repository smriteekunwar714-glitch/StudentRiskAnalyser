"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Data storage: the cleaned data set and the results of each run are kept in a
local SQLite database (Python standard library, no server, single file).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config


@contextmanager
def _connect(db_path: Path | str):
    """Open the database, commit on success, and always close the file."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        with con:              # commits, or rolls back on error
            yield con
    finally:
        con.close()            # 'with con' alone does not close the connection


def save_students(df: pd.DataFrame, db_path: Path | str = config.DB_FILE) -> None:
    """Replace the 'students' table with the cleaned data."""
    with _connect(db_path) as con:
        df.to_sql("students", con, if_exists="replace", index=False)


def load_students(db_path: Path | str = config.DB_FILE) -> pd.DataFrame:
    """Read the cleaned data back from SQLite."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database not found: {db_path}. Run 'python main.py pipeline' first.")
    with _connect(db_path) as con:
        return pd.read_sql("SELECT * FROM students", con)


def log_run(metrics: pd.DataFrame, db_path: Path | str = config.DB_FILE) -> None:
    """Append the metrics of a training run to the 'runs' table (audit trail)."""
    out = metrics.copy()
    out.insert(0, "run_time", datetime.now().isoformat(timespec="seconds"))
    with _connect(db_path) as con:
        out.to_sql("runs", con, if_exists="append", index=False)
