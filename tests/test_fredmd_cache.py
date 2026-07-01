"""Tests for load()/build() caching: auto-build on first use, cache-hit after, meta sidecar."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from numeraire_dataset.builders import fredmd


def _make_zip(tmp: Path) -> Path:
    def csv(rows: list[tuple[str, float]]) -> str:
        return "\n".join(["sasdate,SER_A", "Transform:,1", *[f"{d},{a}" for d, a in rows]]) + "\n"

    z = tmp / "hist.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("2000-03.csv", csv([("1/1/2000", 10), ("2/1/2000", 11)]))
        zf.writestr("2000-04.csv", csv([("1/1/2000", 10), ("2/1/2000", 11), ("3/1/2000", 12)]))
    return z


def test_load_auto_builds_then_hits_cache(tmp_path: Path) -> None:
    z = _make_zip(tmp_path)
    # First call: cache is empty → auto-build from the given offline sources.
    df1 = fredmd.load(series=["SER_A"], sources=[z], cache_dir=tmp_path)
    assert len(df1) > 0
    cache = fredmd._cache_path(["SER_A"], transform=False, cache_dir=tmp_path)
    assert cache.exists()
    assert cache.with_suffix(".meta.json").exists()
    # Second call WITHOUT sources: must serve from cache (a rebuild would need the network).
    df2 = fredmd.load(series=["SER_A"], cache_dir=tmp_path)
    assert df2.equals(df1)


def test_build_writes_meta_sidecar(tmp_path: Path) -> None:
    z = _make_zip(tmp_path)
    dest = fredmd.build(series=["SER_A"], sources=[z], cache_dir=tmp_path)
    meta = json.loads(dest.with_suffix(".meta.json").read_text())
    assert meta["dataset"] == "fredmd"
    assert meta["series"] == ["SER_A"]
    assert meta["n_vintages"] == 2
    assert meta["vintage_max"] == "2000-04-30"


def test_recent_vintages_span() -> None:
    v = fredmd._recent_vintages(start=(2025, 1))
    assert v[0] == "2025-01"
    assert all(len(x) == 7 and x[4] == "-" for x in v)
