"""Recompute a golden-set figure from its source, so no expected answer is typed by hand.

A source is either one facts row       {"ticker": "ADBE", "label": "revenue", "fiscal_year": 2025}
or a compute_ratio call on such rows   {"ratio": "growth", "inputs": {"old": {...}, "new": {...}}}
"""

from pathlib import Path

import duckdb

from filing_analyst.tools.compute_ratio import compute_ratio

FACT_SQL = """SELECT value FROM facts
WHERE ticker = ? AND label = ? AND fiscal_year = ? AND form = '10-K'"""


class SourceError(ValueError):
    """The source does not point to exactly one fact."""


def fact_value(con: duckdb.DuckDBPyConnection, row: dict) -> float:
    found = con.execute(FACT_SQL, [row["ticker"], row["label"], row["fiscal_year"]]).fetchall()
    if len(found) != 1:
        raise SourceError(f"{row} matches {len(found)} facts, need exactly 1")
    return found[0][0]


def expected(con: duckdb.DuckDBPyConnection, source: dict) -> float | str:
    """A dollar value for a fact, or the compute_ratio percent string for a ratio."""
    if "ratio" not in source:
        return fact_value(con, source)
    inputs = {name: fact_value(con, row) for name, row in source["inputs"].items()}
    return compute_ratio(source["ratio"], inputs).percent


def connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False})
