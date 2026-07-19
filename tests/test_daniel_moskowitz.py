"""Synthetic-only tests for the path-only Daniel--Moskowitz archive adapter."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numeraire_dataset._daniel_moskowitz as dm
from numeraire_dataset import (
    DANIEL_MOSKOWITZ_ARCHIVE_FILENAME,
    DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS,
    DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER,
    DANIEL_MOSKOWITZ_DATA_PAGE,
    DANIEL_MOSKOWITZ_DOCUMENTATION_URL,
    DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER,
    DanielMoskowitzArchiveContract,
    DanielMoskowitzMemberContract,
    frame_data_vintage,
    frame_provenance,
    load_daniel_moskowitz_momentum,
)

_PORTFOLIO_HEADERS = tuple(f"p{index}" for index in range(1, 11))
_DAILY_DATES = ("19270104", "19270105", "19270201", "19270202")
_MONTHLY_DATES = ("192701", "192702")


def _member_text(dates: tuple[str, ...], *, bump: float = 0.0) -> bytes:
    lines = [",".join(("date", *_PORTFOLIO_HEADERS))]
    for row, date in enumerate(dates):
        values = [0.1 * (column + 1) + 0.05 * row + bump for column in range(10)]
        lines.append(",".join((date, *(f"{value:.8f}" for value in values))))
    return ("\n".join(lines) + "\n").encode("ascii")


def _default_entries(
    *,
    daily: bytes | None = None,
    monthly: bytes | None = None,
) -> list[tuple[str, bytes, bytes | None, str]]:
    daily = _member_text(_DAILY_DATES) if daily is None else daily
    monthly = _member_text(_MONTHLY_DATES, bump=0.2) if monthly is None else monthly
    contents = {
        name: f"synthetic unparsed member {name}\n".encode("ascii")
        for name in DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS
    }
    contents[DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER] = daily
    contents[DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER] = monthly
    return [(name, content, None, "") for name, content in contents.items()]


def _write_archive(
    path: Path,
    *,
    entries: list[tuple[str, bytes, bytes | None, str]] | None = None,
    daily: bytes | None = None,
    monthly: bytes | None = None,
) -> Path:
    archive_entries = _default_entries(daily=daily, monthly=monthly) if entries is None else entries
    with tarfile.open(path, mode="w:gz") as archive:
        for name, content, member_type, linkname in archive_entries:
            info = tarfile.TarInfo(name)
            if member_type is None:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
            else:
                info.type = member_type
                info.linkname = linkname
                archive.addfile(info)
    return path


def _member_contract(
    *,
    member_name: str,
    frequency: str,
    source_unit: str = "percent",
    expected_sha256: str | None = None,
) -> DanielMoskowitzMemberContract:
    daily = frequency == "daily"
    return DanielMoskowitzMemberContract(
        member_name=member_name,
        delimiter=",",
        header_row=0,
        date_column="date",
        portfolio_columns=_PORTFOLIO_HEADERS,
        source_unit=source_unit,  # type: ignore[arg-type]
        date_format="%Y%m%d" if daily else "%Y%m",
        expected_start_date="1927-01-04" if daily else "1927-01",
        expected_end_date="1927-02-02" if daily else "1927-02",
        expected_rows=4 if daily else 2,
        expected_dates=(
            ("1927-01-04", "1927-01-05", "1927-02-01", "1927-02-02")
            if daily
            else ("1927-01", "1927-02")
        ),
        expected_sha256=expected_sha256,
    )


def _contract(
    *,
    archive_sha256: str | None = None,
    daily_sha256: str | None = None,
    monthly_sha256: str | None = None,
    alignment_atol: float | None = None,
) -> DanielMoskowitzArchiveContract:
    return DanielMoskowitzArchiveContract(
        daily=_member_contract(
            member_name=DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER,
            frequency="daily",
            expected_sha256=daily_sha256,
        ),
        monthly=_member_contract(
            member_name=DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER,
            frequency="monthly",
            expected_sha256=monthly_sha256,
        ),
        expected_archive_sha256=archive_sha256,
        daily_monthly_alignment_atol=alignment_atol,
    )


def _replace_regular_entry(
    entries: list[tuple[str, bytes, bytes | None, str]],
    member_name: str,
    content: bytes,
) -> list[tuple[str, bytes, bytes | None, str]]:
    return [
        (name, content if name == member_name else value, member_type, linkname)
        for name, value, member_type, linkname in entries
    ]


def test_loader_is_path_only_decimal_canonical_and_fully_path_free(tmp_path: Path) -> None:
    daily_bytes = _member_text(_DAILY_DATES)
    monthly_bytes = _member_text(_MONTHLY_DATES, bump=0.2)
    path = _write_archive(
        tmp_path / "caller-private-name.tar.gz",
        daily=daily_bytes,
        monthly=monthly_bytes,
    )
    archive_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    daily_sha = hashlib.sha256(daily_bytes).hexdigest()
    monthly_sha = hashlib.sha256(monthly_bytes).hexdigest()

    result = load_daniel_moskowitz_momentum(
        path,
        contract=_contract(
            archive_sha256=archive_sha,
            daily_sha256=daily_sha,
            monthly_sha256=monthly_sha,
        ),
    )

    expected_columns = ["date", *(f"decile_{index}" for index in range(1, 11)), "wml"]
    assert list(result.daily.columns) == expected_columns
    assert list(result.monthly.columns) == expected_columns
    assert result.daily["date"].tolist() == [pd.Timestamp(value) for value in _DAILY_DATES]
    assert result.monthly["date"].tolist() == [
        pd.Timestamp("1927-01-31"),
        pd.Timestamp("1927-02-28"),
    ]
    assert result.daily["decile_1"].iloc[0] == pytest.approx(0.001)
    assert result.daily["wml"].iloc[0] == pytest.approx(0.009)
    assert np.array_equal(
        result.daily["wml"].to_numpy(),
        (result.daily["decile_10"] - result.daily["decile_1"]).to_numpy(),
    )

    daily_provenance = frame_provenance(result.daily)
    monthly_provenance = frame_provenance(result.monthly)
    assert daily_provenance["backend"] == "daniel-moskowitz-local-archive"
    assert daily_provenance["source_page"] == DANIEL_MOSKOWITZ_DATA_PAGE
    assert daily_provenance["documentation_url"] == DANIEL_MOSKOWITZ_DOCUMENTATION_URL
    assert daily_provenance["archive_sha256"] == archive_sha
    assert daily_provenance["archive_members"] == "12"
    assert int(daily_provenance["archive_uncompressed_bytes"]) > 0
    assert daily_provenance["member_name"] == DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER
    assert daily_provenance["member_sha256"] == daily_sha
    assert daily_provenance["paired_member_name"] == DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER
    assert daily_provenance["paired_member_sha256"] == monthly_sha
    assert len(daily_provenance["member_manifest_sha256"]) == 64
    assert daily_provenance["redistributable"] == "false"
    assert daily_provenance["identity_validation"].startswith("expected_archive_and_member")
    assert daily_provenance["paper_exact_claim"] == "not_established_by_loader"
    assert daily_provenance["market_state_inputs"] == "absent-from-author-archive"
    assert daily_provenance["required_market_state_inputs"] == (
        "monthly_market_total_return,daily_market_excess_return,risk_free"
    )
    assert monthly_provenance["frequency"] == "monthly"
    assert str(tmp_path) not in repr(daily_provenance)
    assert str(tmp_path) not in repr(monthly_provenance)
    assert path.name not in repr(daily_provenance)
    assert str(tmp_path) not in frame_data_vintage(result.daily)


def test_documented_member_allowlist_is_exact_and_immutable() -> None:
    assert isinstance(DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS, tuple)
    assert DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS == (
        "d_m_pt_ind.txt",
        "d_m_pt_res.txt",
        "d_m_pt_tot.txt",
        "d_m_pt_nyse_ind.txt",
        "d_m_pt_nyse_res.txt",
        "d_m_pt_nyse_tot.txt",
        "m_m_pt_ind.txt",
        "m_m_pt_res.txt",
        "m_m_pt_tot.txt",
        "m_m_pt_nyse_ind.txt",
        "m_m_pt_nyse_res.txt",
        "m_m_pt_nyse_tot.txt",
    )
    assert DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER in DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS
    assert DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER in DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS
    assert len({name.casefold() for name in DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS}) == 12


def _headerless_whitespace_text(dates: tuple[str, ...]) -> bytes:
    lines = ["synthetic preamble outside the explicit data envelope"]
    for row, date in enumerate(dates):
        values = [0.1 * (column + 1) + 0.05 * row for column in range(10)]
        lines.append(" ".join((date, *(f"{value:.8f}" for value in values))))
    lines.append("synthetic footer outside the explicit data envelope")
    return ("\n".join(lines) + "\n").encode("ascii")


def test_explicit_contract_supports_headerless_whitespace_and_data_bounds(
    tmp_path: Path,
) -> None:
    path = _write_archive(
        tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME,
        daily=_headerless_whitespace_text(_DAILY_DATES),
        monthly=_headerless_whitespace_text(_MONTHLY_DATES),
    )
    contract = _contract()
    contract = replace(
        contract,
        daily=replace(
            contract.daily,
            delimiter="whitespace",
            header_row=None,
            data_start_row=1,
            data_end_row=5,
            date_column=0,
            portfolio_columns=tuple(range(1, 11)),
        ),
        monthly=replace(
            contract.monthly,
            delimiter="whitespace",
            header_row=None,
            data_start_row=1,
            data_end_row=3,
            date_column=0,
            portfolio_columns=tuple(range(1, 11)),
        ),
    )

    result = load_daniel_moskowitz_momentum(path, contract=contract)

    assert len(result.daily) == 4
    assert len(result.monthly) == 2
    assert result.daily["decile_1"].iloc[0] == pytest.approx(0.001)


def test_whitespace_contract_rejects_unicode_whitespace(tmp_path: Path) -> None:
    daily = _headerless_whitespace_text(_DAILY_DATES).decode("ascii")
    daily = daily.replace("19270104 ", "19270104\N{NO-BREAK SPACE}", 1).encode("utf-8")
    path = _write_archive(
        tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME,
        daily=daily,
        monthly=_headerless_whitespace_text(_MONTHLY_DATES),
    )
    contract = _contract()
    contract = replace(
        contract,
        daily=replace(
            contract.daily,
            delimiter="whitespace",
            encoding="utf-8",
            header_row=None,
            data_start_row=1,
            data_end_row=5,
            date_column=0,
            portfolio_columns=tuple(range(1, 11)),
        ),
        monthly=replace(
            contract.monthly,
            delimiter="whitespace",
            header_row=None,
            data_start_row=1,
            data_end_row=3,
            date_column=0,
            portfolio_columns=tuple(range(1, 11)),
        ),
    )

    with pytest.raises(ValueError, match="non-ASCII whitespace"):
        load_daniel_moskowitz_momentum(path, contract=contract)


@pytest.mark.parametrize(
    ("replacement_name", "pattern"),
    [
        ("unexpected.txt", "unexpected member"),
        ("../d_m_pt_ind.txt", "unsafe member path"),
        ("./d_m_pt_ind.txt", "non-canonical member path"),
        ("nested/d_m_pt_ind.txt", "root-level"),
        ("D_M_PT_IND.TXT", "unexpected member"),
    ],
)
def test_loader_rejects_wrong_or_unsafe_member_names(
    tmp_path: Path, replacement_name: str, pattern: str
) -> None:
    entries = _default_entries()
    name, content, member_type, linkname = entries[0]
    assert name == "d_m_pt_ind.txt"
    entries[0] = (replacement_name, content, member_type, linkname)
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME, entries=entries)
    with pytest.raises(ValueError, match=pattern):
        load_daniel_moskowitz_momentum(path, contract=_contract())


@pytest.mark.parametrize(
    ("member_type", "linkname", "pattern"),
    [
        (tarfile.SYMTYPE, "d_m_pt_tot.txt", "symbolic links"),
        (tarfile.LNKTYPE, "d_m_pt_tot.txt", "hard links"),
        (tarfile.DIRTYPE, "", "regular files"),
        (tarfile.FIFOTYPE, "", "regular files"),
    ],
)
def test_loader_rejects_links_and_nonregular_members(
    tmp_path: Path, member_type: bytes, linkname: str, pattern: str
) -> None:
    entries = _default_entries()
    name, _, _, _ = entries[0]
    entries[0] = (name, b"", member_type, linkname)
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME, entries=entries)
    with pytest.raises(ValueError, match=pattern):
        load_daniel_moskowitz_momentum(path, contract=_contract())


def test_loader_rejects_tar_metadata_extension_headers(tmp_path: Path) -> None:
    path = tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME
    with tarfile.open(path, mode="w:gz", format=tarfile.PAX_FORMAT) as archive:
        for index, (name, content, _, _) in enumerate(_default_entries()):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            if index == 0:
                info.pax_headers = {"comment": "synthetic metadata"}
            archive.addfile(info, io.BytesIO(content))

    with pytest.raises(ValueError, match="tar metadata extension headers"):
        load_daniel_moskowitz_momentum(path, contract=_contract())


def test_loader_rejects_payload_after_tar_end_marker(tmp_path: Path) -> None:
    source = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    tar_stream = gzip.decompress(source.read_bytes())
    path = tmp_path / "trailing-payload.tar.gz"
    path.write_bytes(gzip.compress(tar_stream + b"synthetic hidden payload", mtime=0))

    with pytest.raises(ValueError, match="trailing payload"):
        load_daniel_moskowitz_momentum(path, contract=_contract())


def test_loader_rejects_duplicate_and_incomplete_member_sets(tmp_path: Path) -> None:
    duplicate = _default_entries()[:-1]
    duplicate.append(duplicate[0])
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME, entries=duplicate)
    with pytest.raises(ValueError, match="duplicate member"):
        load_daniel_moskowitz_momentum(path, contract=_contract())

    incomplete_path = _write_archive(
        tmp_path / "incomplete.tar.gz",
        entries=_default_entries()[:-1],
    )
    with pytest.raises(ValueError, match="exactly the documented member set"):
        load_daniel_moskowitz_momentum(incomplete_path, contract=_contract())

    empty = _default_entries()
    name, _, member_type, linkname = empty[0]
    empty[0] = (name, b"", member_type, linkname)
    empty_path = _write_archive(tmp_path / "empty-member.tar.gz", entries=empty)
    with pytest.raises(ValueError, match="invalid or unsafe size"):
        load_daniel_moskowitz_momentum(empty_path, contract=_contract())


def test_loader_rejects_archive_member_total_and_ratio_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)

    monkeypatch.setattr(dm, "_MAX_ARCHIVE_BYTES", path.stat().st_size - 1)
    with pytest.raises(ValueError, match="compressed-size"):
        load_daniel_moskowitz_momentum(path, contract=_contract())
    monkeypatch.setattr(dm, "_MAX_ARCHIVE_BYTES", 100_000_000)

    monkeypatch.setattr(dm, "_MAX_MEMBER_BYTES", 10)
    with pytest.raises(ValueError, match="invalid or unsafe size"):
        load_daniel_moskowitz_momentum(path, contract=_contract())
    monkeypatch.setattr(dm, "_MAX_MEMBER_BYTES", 50_000_000)

    monkeypatch.setattr(dm, "_MAX_UNCOMPRESSED_BYTES", 20)
    with pytest.raises(ValueError, match="uncompressed-size"):
        load_daniel_moskowitz_momentum(path, contract=_contract())
    monkeypatch.setattr(dm, "_MAX_UNCOMPRESSED_BYTES", 300_000_000)

    monkeypatch.setattr(dm, "_MAX_COMPRESSION_RATIO", 0.1)
    with pytest.raises(ValueError, match="compression ratio"):
        load_daniel_moskowitz_momentum(path, contract=_contract())


@pytest.mark.parametrize(
    ("constant", "limit", "pattern"),
    [
        ("_MAX_TEXT_PHYSICAL_LINES", 2, "physical-line limit"),
        ("_MAX_TEXT_RECORDS", 2, "text-record limit"),
        ("_MAX_TEXT_COLUMNS", 5, "column-count limit"),
        ("_MAX_TEXT_FIELDS", 15, "aggregate-field limit"),
        ("_MAX_TEXT_RECORD_CHARS", 8, "line-length limit"),
    ],
)
def test_loader_rejects_text_object_memory_amplification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    constant: str,
    limit: int,
    pattern: str,
) -> None:
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    monkeypatch.setattr(dm, constant, limit)
    with pytest.raises(ValueError, match=pattern):
        load_daniel_moskowitz_momentum(path, contract=_contract())


def test_loader_rejects_bad_suffix_symlink_corrupt_and_digest_mismatch(tmp_path: Path) -> None:
    wrong_suffix = tmp_path / "archive.tgz"
    wrong_suffix.write_bytes(b"not relevant")
    with pytest.raises(ValueError, match=r"\.tar\.gz"):
        load_daniel_moskowitz_momentum(wrong_suffix, contract=_contract())

    original = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    symlink = tmp_path / "linked.tar.gz"
    symlink.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        load_daniel_moskowitz_momentum(symlink, contract=_contract())

    symlinked_parent = tmp_path / "linked-parent"
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    nested = _write_archive(real_parent / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    symlinked_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(ValueError, match="components must be readable non-symlink directories"):
        load_daniel_moskowitz_momentum(
            symlinked_parent / nested.name,
            contract=_contract(),
        )

    corrupt = tmp_path / "corrupt.tar.gz"
    corrupt.write_bytes(b"not a gzip tar")
    with pytest.raises(ValueError, match="valid gzip tar"):
        load_daniel_moskowitz_momentum(corrupt, contract=_contract())

    with pytest.raises(ValueError, match="expected_archive_sha256"):
        load_daniel_moskowitz_momentum(original, contract=_contract(archive_sha256="0" * 64))
    bad_member_contract = _contract()
    bad_member_contract = replace(
        bad_member_contract,
        daily=replace(bad_member_contract.daily, expected_sha256="0" * 64),
    )
    with pytest.raises(ValueError, match="does not match expected_sha256"):
        load_daniel_moskowitz_momentum(original, contract=bad_member_contract)


def test_loader_rejects_fifo_without_blocking_and_concurrent_file_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "source-fifo.tar.gz"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        load_daniel_moskowitz_momentum(fifo, contract=_contract())

    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    original_read = os.read
    mutated = False

    def _mutating_read(file_descriptor: int, size: int) -> bytes:
        nonlocal mutated
        if not mutated:
            mutated = True
            with path.open("ab") as stream:
                stream.write(b"concurrent mutation")
        return original_read(file_descriptor, size)

    monkeypatch.setattr(dm.os, "read", _mutating_read)
    with pytest.raises(ValueError, match="changed while it was being read"):
        load_daniel_moskowitz_momentum(path, contract=_contract())


def test_relative_source_is_immune_to_concurrent_working_directory_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_archive(tmp_path / DANIEL_MOSKOWITZ_ARCHIVE_FILENAME)
    other = tmp_path / "other-working-directory"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    original_open = os.open
    changed = False

    def _changing_open(
        path_value: str | bytes,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal changed
        if not changed:
            changed = True
            os.chdir(other)
        return original_open(path_value, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(dm.os, "open", _changing_open)
    result = load_daniel_moskowitz_momentum(Path(path.name), contract=_contract())
    assert len(result.daily) == 4


def test_loader_rejects_bad_date_duplicates_month_gap_and_alignment(tmp_path: Path) -> None:
    bad_date = _member_text(("19271340", *_DAILY_DATES[1:]))
    path = _write_archive(tmp_path / "bad-date.tar.gz", daily=bad_date)
    with pytest.raises(ValueError, match="invalid date"):
        load_daniel_moskowitz_momentum(path, contract=_contract())

    duplicate = _member_text((_DAILY_DATES[0], _DAILY_DATES[0], *_DAILY_DATES[2:]))
    path = _write_archive(tmp_path / "duplicate-date.tar.gz", daily=duplicate)
    with pytest.raises(ValueError, match="duplicate dates"):
        load_daniel_moskowitz_momentum(path, contract=_contract())

    gap = _member_text(("192701", "192703"), bump=0.2)
    path = _write_archive(tmp_path / "month-gap.tar.gz", monthly=gap)
    gap_contract = _contract()
    gap_contract = replace(
        gap_contract,
        monthly=replace(
            gap_contract.monthly,
            expected_end_date=None,
            expected_dates=None,
        ),
    )
    with pytest.raises(ValueError, match="monthly calendar gap"):
        load_daniel_moskowitz_momentum(path, contract=gap_contract)

    shifted = _member_text(("192702", "192703"), bump=0.2)
    path = _write_archive(tmp_path / "misaligned.tar.gz", monthly=shifted)
    shifted_contract = _contract()
    shifted_contract = replace(
        shifted_contract,
        monthly=replace(
            shifted_contract.monthly,
            expected_start_date=None,
            expected_end_date=None,
            expected_dates=None,
        ),
    )
    with pytest.raises(ValueError, match="different calendar months"):
        load_daniel_moskowitz_momentum(path, contract=shifted_contract)


def test_loader_rejects_schema_nonfinite_unit_and_row_envelope(tmp_path: Path) -> None:
    missing_header = _member_text(_DAILY_DATES).replace(b",p10\n", b",other\n", 1)
    path = _write_archive(tmp_path / "missing-column.tar.gz", daily=missing_header)
    with pytest.raises(ValueError, match="has no column 'p10'"):
        load_daniel_moskowitz_momentum(path, contract=_contract())

    nonfinite = _member_text(_DAILY_DATES).replace(b"0.10000000", b"nan", 1)
    path = _write_archive(tmp_path / "nonfinite.tar.gz", daily=nonfinite)
    with pytest.raises(ValueError, match="non-finite"):
        load_daniel_moskowitz_momentum(path, contract=_contract())

    wrong_unit = _member_text(_DAILY_DATES).replace(b"0.10000000", b"-50.000000", 1)
    path = _write_archive(tmp_path / "wrong-unit.tar.gz", daily=wrong_unit)
    unit_contract = _contract()
    unit_contract = replace(
        unit_contract,
        daily=replace(unit_contract.daily, source_unit="decimal"),
    )
    with pytest.raises(ValueError, match="unit envelope"):
        load_daniel_moskowitz_momentum(path, contract=unit_contract)

    path = _write_archive(tmp_path / "wrong-rows.tar.gz")
    row_contract = _contract()
    row_contract = replace(
        row_contract,
        daily=replace(row_contract.daily, expected_rows=5),
    )
    with pytest.raises(ValueError, match="expected_rows"):
        load_daniel_moskowitz_momentum(path, contract=row_contract)


def _compounded_monthly_text(*, bump: float = 0.0) -> bytes:
    daily = pd.read_csv(io.BytesIO(_member_text(_DAILY_DATES)))
    daily["month"] = pd.to_datetime(daily["date"].astype(str)).dt.to_period("M")
    monthly = daily.groupby("month", sort=False)[list(_PORTFOLIO_HEADERS)].agg(
        lambda series: (np.prod(1.0 + series.to_numpy(dtype=float) / 100.0) - 1.0) * 100.0
    )
    monthly.iloc[0, 0] += bump
    lines = [",".join(("date", *_PORTFOLIO_HEADERS))]
    for period, row in monthly.iterrows():
        lines.append(
            ",".join(
                (
                    period.strftime("%Y%m"),
                    *(f"{float(value):.12f}" for value in row.to_numpy()),
                )
            )
        )
    return ("\n".join(lines) + "\n").encode("ascii")


def test_optional_daily_monthly_compounding_alignment_bites(tmp_path: Path) -> None:
    aligned = _write_archive(
        tmp_path / "aligned.tar.gz",
        monthly=_compounded_monthly_text(),
    )
    result = load_daniel_moskowitz_momentum(
        aligned,
        contract=_contract(alignment_atol=1e-12),
    )
    assert len(result.monthly) == 2

    drifted = _write_archive(
        tmp_path / "drifted.tar.gz",
        monthly=_compounded_monthly_text(bump=0.1),
    )
    with pytest.raises(ValueError, match="do not compound"):
        load_daniel_moskowitz_momentum(
            drifted,
            contract=_contract(alignment_atol=1e-12),
        )


def test_contract_rejects_guesses_wrong_members_and_duplicate_column_references() -> None:
    with pytest.raises(ValueError, match="allowlist"):
        _member_contract(member_name="not-documented.txt", frequency="daily")

    daily = _member_contract(
        member_name=DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER,
        frequency="daily",
    )
    monthly = _member_contract(
        member_name=DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER,
        frequency="monthly",
    )
    with pytest.raises(ValueError, match="daily contract"):
        DanielMoskowitzArchiveContract(daily=monthly, monthly=monthly)
    with pytest.raises(ValueError, match="monthly contract"):
        DanielMoskowitzArchiveContract(daily=daily, monthly=daily)
    with pytest.raises(ValueError, match="exactly ten"):
        replace(daily, portfolio_columns=_PORTFOLIO_HEADERS[:-1])
    with pytest.raises(ValueError, match="duplicate references"):
        replace(daily, portfolio_columns=(*_PORTFOLIO_HEADERS[:-1], "p1"))
    with pytest.raises(ValueError, match="source_unit"):
        replace(daily, source_unit="guessed")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="string column references require"):
        replace(daily, header_row=None)
