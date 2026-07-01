"""Tests for zip/archive handling and the three FRED-MD filename conventions."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from numeraire_dataset.builders import fredmd


def _vintage_csv(rows: list[tuple[str, float, float]]) -> str:
    lines = ["sasdate,SER_A,SER_B", "Transform:,5,1"]
    lines += [f"{d},{a},{b}" for d, a, b in rows]
    return "\n".join(lines) + "\n"


def test_vintage_label_handles_three_conventions() -> None:
    assert fredmd._vintage_label("2023-08") == "2023-08"  # zip / legacy
    assert fredmd._vintage_label("2025-04-md") == "2025-04"  # new site suffix
    assert fredmd._vintage_label("FRED-MD_2024m03") == "2024-03"  # 2024-03+ individual
    assert fredmd._vintage_label("Changes to Historical Vintages") is None  # not a vintage


def test_build_from_zip_mixed_naming_subdir_and_revision(tmp_path: Path) -> None:
    zp = tmp_path / "hist.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        # YYYY-MM in a subdirectory (like Historical_FRED-MD.zip)
        zf.writestr(
            "Vintages Final/2000-03.csv", _vintage_csv([("1/1/2000", 100, 1), ("2/1/2000", 101, 2)])
        )
        # FRED-MD_YYYYmMM naming; this vintage revises February and appends March
        zf.writestr(
            "FRED-MD_2000m04.csv",
            _vintage_csv([("1/1/2000", 100, 1), ("2/1/2000", 101.5, 2), ("3/1/2000", 102, 3)]),
        )
        zf.writestr("README.txt", "not a vintage csv")  # ignored

    table = fredmd.build_from_zip(zp, transform=False)
    assert set(table["vintage"].unique()) == {
        pd.Timestamp("2000-03-31"),
        pd.Timestamp("2000-04-30"),
    }
    feb = table[table["ref_date"] == pd.Timestamp("2000-02-29")].set_index("vintage")["SER_A"]
    assert feb[pd.Timestamp("2000-03-31")] == 101.0
    assert feb[pd.Timestamp("2000-04-30")] == 101.5
