#!/usr/bin/env python3
"""Fail closed when a distribution contains generated caches or raw data artifacts."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from itertools import pairwise
from pathlib import Path, PurePosixPath

_CACHE_PARTS = frozenset({".cache", ".pytest_cache", ".ruff_cache", "__pycache__"})
_RESTRICTED_SPREADSHEET_SUFFIXES = (".xls", ".xlsx", ".xlsm")
_RESTRICTED_ARCHIVE_SUFFIXES = (".tar.gz", ".zip")
_NONREDISTRIBUTABLE_BASENAMES = frozenset(
    {
        "d_m_pt_ind.txt",
        "d_m_pt_nyse_ind.txt",
        "d_m_pt_nyse_res.txt",
        "d_m_pt_nyse_tot.txt",
        "d_m_pt_res.txt",
        "d_m_pt_tot.txt",
        "he_kelly_manela_factors_and_test_assets.csv",
        "he_kelly_manela_factors_and_test_assets_monthly.csv",
        "he_kelly_manela_factors_daily.csv",
        "he_kelly_manela_factors_monthly.csv",
        "he_kelly_manela_factors_quarterly.csv",
        "he_kelly_manela_xs_tests.jl",
        "m_m_pt_ind.txt",
        "m_m_pt_nyse_ind.txt",
        "m_m_pt_nyse_res.txt",
        "m_m_pt_nyse_tot.txt",
        "m_m_pt_res.txt",
        "m_m_pt_tot.txt",
        "readme.txt",
        "q5_factors_monthly_2024.csv",
        "benportf_me_ia_roe_monthly_2024.csv",
    }
)


def _archive_members(archive: Path) -> list[str]:
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            return wheel.namelist()
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as sdist:
            return [member.name for member in sdist.getmembers()]
    raise ValueError(f"unsupported distribution archive {archive}")


def _is_forbidden(name: str) -> bool:
    parts = PurePosixPath(name).parts
    pairs = set(pairwise(parts))
    return (
        ("docs", "_build") in pairs
        or ("docs", "generated") in pairs
        or bool(_CACHE_PARTS.intersection(parts))
        or (bool(parts) and (parts[-1] == "_meta.json" or parts[-1].endswith(".parquet")))
        or (bool(parts) and parts[-1].casefold().endswith(_RESTRICTED_SPREADSHEET_SUFFIXES))
        or (bool(parts) and parts[-1].casefold().endswith(_RESTRICTED_ARCHIVE_SUFFIXES))
        or (bool(parts) and parts[-1].casefold() in _NONREDISTRIBUTABLE_BASENAMES)
    )


def main(arguments: list[str]) -> int:
    archives = [Path(argument) for argument in arguments]
    if not archives:
        raise SystemExit("usage: audit_dist.py DIST_ARCHIVE [DIST_ARCHIVE ...]")
    suffixes = {"wheel": False, "sdist": False}
    forbidden: list[str] = []
    member_count = 0
    for archive in archives:
        if not archive.is_file():
            raise SystemExit(f"distribution archive does not exist: {archive}")
        suffixes["wheel" if archive.suffix == ".whl" else "sdist"] = True
        members = _archive_members(archive)
        member_count += len(members)
        forbidden.extend(f"{archive.name}:{name}" for name in members if _is_forbidden(name))
    if not all(suffixes.values()):
        raise SystemExit("distribution audit requires both a wheel and an sdist")
    if forbidden:
        raise SystemExit(f"forbidden generated/raw artifacts in distribution: {forbidden}")
    print(f"distribution-audit-ok archives={len(archives)} members={member_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
