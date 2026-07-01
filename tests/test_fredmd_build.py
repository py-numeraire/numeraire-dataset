"""Tests for the build_fredmd assembly entry point and the bundled representative sample."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from numeraire_dataset.builders import fredmd


def _vintage_csv(rows: list[tuple[str, float]]) -> str:
    lines = ["sasdate,SER_A", "Transform:,1"]
    lines += [f"{d},{a}" for d, a in rows]
    return "\n".join(lines) + "\n"


def test_build_fredmd_stitches_and_dedups(tmp_path: Path) -> None:
    z = tmp_path / "hist.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("2000-03.csv", _vintage_csv([("1/1/2000", 10), ("2/1/2000", 11)]))
    extra = tmp_path / "2000-04.csv"
    extra.write_text(_vintage_csv([("1/1/2000", 10), ("2/1/2000", 11), ("3/1/2000", 12)]))
    dup = tmp_path / "2000-03.csv"  # same vintage as inside the zip — must dedup, not double
    dup.write_text(_vintage_csv([("1/1/2000", 10), ("2/1/2000", 11)]))

    table = fredmd.build_fredmd([z, extra, dup], transform=False)
    assert list(table.columns) == ["ref_date", "vintage", "SER_A"]
    assert set(table["vintage"].unique()) == {
        pd.Timestamp("2000-03-31"),
        pd.Timestamp("2000-04-30"),
    }
    # 2000-03 appears in both the zip and dup, but each (ref_date, vintage) pair is kept once
    assert not table.duplicated(["ref_date", "vintage"]).any()


def test_build_fredmd_writes_parquet(tmp_path: Path) -> None:
    src = tmp_path / "2000-03.csv"
    src.write_text(_vintage_csv([("1/1/2000", 10), ("2/1/2000", 11)]))
    out = tmp_path / "fredmd.parquet"
    fredmd.build_fredmd([src], transform=False, out=out)
    assert out.exists()
    round_trip = pd.read_parquet(out)
    assert list(round_trip.columns) == ["ref_date", "vintage", "SER_A"]


def test_representative_sample_loads_and_keeps_revision_regimes() -> None:
    df = fredmd.load_representative_sample()
    assert list(df.columns) == ["ref_date", "vintage", *fredmd.REPRESENTATIVE_SERIES]
    assert len(df) > 0
    # The trio's point: three revision regimes. T10YFFM (a rate spread) is never revised.
    rev = df.dropna(subset=["T10YFFM"]).groupby("ref_date")["T10YFFM"].std().max()
    assert rev == 0.0
    # ...INDPRO (output) is heavily revised across vintages.
    indpro_rev = df.dropna(subset=["INDPRO"]).groupby("ref_date")["INDPRO"].std().mean()
    assert indpro_rev > 0.1
