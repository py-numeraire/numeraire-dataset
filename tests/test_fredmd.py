"""Tests for the FRED-MD point-in-time builder, on tiny synthetic FRED-MD-format vintages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from numeraire_dataset.builders import fredmd


def _write_vintage(path: Path, rows: list[tuple[str, float, float]]) -> None:
    """Write a minimal FRED-MD-format file: header, ``Transform:`` row (tcodes 5, 2), then data."""
    lines = ["sasdate,SER_A,SER_B", "Transform:,5,2"]
    lines += [f"{d},{a},{b}" for d, a, b in rows]
    path.write_text("\n".join(lines) + "\n")


def test_read_vintage_extracts_tcodes_and_month_end_levels(tmp_path: Path) -> None:
    p = tmp_path / "2000-03.csv"
    _write_vintage(p, [("1/1/2000", 100, 10), ("2/1/2000", 101, 12), ("3/1/2000", 102, 11)])
    levels, tcodes = fredmd.read_vintage(p)
    assert tcodes["SER_A"] == 5
    assert tcodes["SER_B"] == 2
    assert list(levels.columns) == ["SER_A", "SER_B"]
    assert levels.index[0] == pd.Timestamp("2000-01-31")  # sasdate anchored to month-end
    assert levels.loc[pd.Timestamp("2000-02-29"), "SER_A"] == 101.0


def test_build_table_vintage_column_and_revision(tmp_path: Path) -> None:
    v1 = tmp_path / "2000-03.csv"
    v2 = tmp_path / "2000-04.csv"
    _write_vintage(v1, [("1/1/2000", 100, 10), ("2/1/2000", 101, 12), ("3/1/2000", 102, 11)])
    # The 2000-04 vintage revises February (101 -> 101.5) and appends April.
    _write_vintage(
        v2,
        [
            ("1/1/2000", 100, 10),
            ("2/1/2000", 101.5, 12),
            ("3/1/2000", 102, 11),
            ("4/1/2000", 103, 13),
        ],
    )
    table = fredmd.build_table([v1, v2], transform=False)

    assert list(table.columns) == ["ref_date", "vintage", "SER_A", "SER_B"]
    assert set(table["vintage"].unique()) == {
        pd.Timestamp("2000-03-31"),
        pd.Timestamp("2000-04-30"),
    }
    feb = table[table["ref_date"] == pd.Timestamp("2000-02-29")].set_index("vintage")["SER_A"]
    assert feb[pd.Timestamp("2000-03-31")] == 101.0  # real-time value...
    assert feb[pd.Timestamp("2000-04-30")] == 101.5  # ...revised in the next vintage


def test_apply_tcode_dlog_is_causal() -> None:
    x = np.array([100.0, 101.0, 102.0])
    out = fredmd.apply_tcode(x, 5)  # 5 = Δlog
    assert np.isnan(out[0])  # NaN-padded at the start (no look-back available)
    np.testing.assert_allclose(out[1:], np.diff(np.log(x)))


def test_transform_applies_tcode_per_vintage(tmp_path: Path) -> None:
    v1 = tmp_path / "2000-03.csv"
    _write_vintage(v1, [("1/1/2000", 100, 10), ("2/1/2000", 101, 12), ("3/1/2000", 102, 11)])
    table = fredmd.build_table([v1], transform=True)
    a = table.set_index("ref_date")["SER_A"]
    assert np.isnan(a.loc[pd.Timestamp("2000-01-31")])  # first obs has no Δlog
    np.testing.assert_allclose(a.loc[pd.Timestamp("2000-02-29")], np.log(101.0) - np.log(100.0))
