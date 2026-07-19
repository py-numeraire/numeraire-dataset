"""Synthetic-only contracts for the fixed He--Kelly--Manela paper archive."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import stat
import zipfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

import numeraire_dataset
import numeraire_dataset._hkm as hkm
from numeraire_dataset import (
    HKM_ARCHIVE_MEMBERS,
    HKM_ARCHIVE_SHA256,
    HKM_ARCHIVE_URL,
    HKM_ASSET_CLASSES,
    HKM_DATA_PAGE,
    frame_data_vintage,
    frame_provenance,
    load_hkm_paper_data,
)

_QUARTERLY_MEMBER = "He_Kelly_Manela_Factors_And_Test_Assets.csv"
_MONTHLY_MEMBER = "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv"
_DAILY_FACTOR_MEMBER = "He_Kelly_Manela_Factors_daily.csv"
_MONTHLY_FACTOR_MEMBER = "He_Kelly_Manela_Factors_monthly.csv"
_QUARTERLY_FACTOR_MEMBER = "He_Kelly_Manela_Factors_quarterly.csv"
_README_MEMBER = "readme.txt"
_JULIA_MEMBER = "He_Kelly_Manela_XS_Tests.jl"
_ASSET_SPECS = (
    ("ff25", "FF25", 25),
    ("us_bonds", "US_bonds", 20),
    ("sovereign_bonds", "Sov_bonds", 6),
    ("options", "Options", 18),
    ("cds", "CDS", 20),
    ("commodities", "Commod", 23),
    ("fx", "FX", 12),
)
_ASSETS = tuple(
    f"{prefix}_{position:02d}"
    for _, prefix, count in _ASSET_SPECS
    for position in range(1, count + 1)
)
_ALL = tuple(f"All_{position:02d}" for position in range(1, 125))
_QUARTER_PREFIX = (
    "yyyyq",
    "intermediary_capital_ratio",
    "intermediary_leverage_ratio_squared",
    "aem_leverage_ratio",
    "intermediary_capital_risk_factor",
    "intermediary_value_weighted_investment_return",
    "aem_leverage_factor",
    "mkt_rf",
    "smb",
    "hml",
    "rf",
)
_MONTH_PREFIX = (
    "yyyymm",
    "intermediary_capital_ratio",
    "intermediary_leverage_ratio_squared",
    "intermediary_capital_risk_factor",
    "intermediary_value_weighted_investment_return",
    "mkt_rf",
    "smb",
    "hml",
    "rf",
)
_UPDATED_FIELDS = (
    "intermediary_capital_ratio",
    "intermediary_capital_risk_factor",
    "intermediary_value_weighted_investment_return",
    "intermediary_leverage_ratio_squared",
)


def _factor_cell(field: str, row: int) -> str:
    if field == "intermediary_capital_ratio":
        return f"{0.05 + row % 5 / 10_000:.4f}"
    if field == "intermediary_leverage_ratio_squared":
        return f"{100.0 + row % 17:.4f}"
    if field == "aem_leverage_ratio":
        return f"{10.0 + row % 7 / 10:.4f}"
    if field == "rf":
        return "0.0010"
    return f"{0.002 + row % 11 / 10_000:.4f}"


def _paper_csv(
    frequency: str,
    *,
    all_mismatch: bool = False,
    duplicate_date: bool = False,
    bad_header: bool = False,
    bad_unit: bool = False,
    nonfinite: bool = False,
) -> bytes:
    quarterly = frequency == "quarterly"
    prefix = _QUARTER_PREFIX if quarterly else _MONTH_PREFIX
    periods = pd.period_range(
        "1970Q1" if quarterly else "1970-01",
        "2012Q4" if quarterly else "2012-12",
        freq="Q-DEC" if quarterly else "M",
    )
    header = [*prefix, *_ASSETS, *_ALL]
    if bad_header:
        header[header.index("mkt_rf")] = "unexpected_market_column"
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    for row_number, period in enumerate(periods):
        source_date = (
            f"{period.year}{period.quarter}.0000"
            if quarterly
            else f"{period.year}{period.month:02d}.0000"
        )
        if duplicate_date and row_number == 1:
            source_date = (
                f"{periods[0].year}{periods[0].quarter}.0000"
                if quarterly
                else f"{periods[0].year}{periods[0].month:02d}.0000"
            )
        factor_cells = [_factor_cell(field, row_number) for field in prefix[1:]]
        if bad_unit and row_number == 0:
            factor_cells[prefix[1:].index("mkt_rf")] = "12.0000"
        if nonfinite and row_number == 0:
            factor_cells[prefix[1:].index("smb")] = "nan"
        assets = ["0.0100" for _ in range(124)]
        if row_number == 0:
            assets[_ASSETS.index("US_bonds_01")] = ""
        all_cells = assets.copy()
        if all_mismatch and row_number == 0:
            all_cells[0] = "0.999999"
        writer.writerow([source_date, *factor_cells, *assets, *all_cells])
    return output.getvalue().encode("ascii")


def _updated_csv(
    member: str,
    *,
    bad_header: bool = False,
    fill_initial_risk: bool = False,
) -> bytes:
    if member == _DAILY_FACTOR_MEMBER:
        date_header = "yyyymmdd"
        weekdays = pd.bdate_range("2000-01-03", "2018-12-11")
        dates = [*weekdays[:4_765], weekdays[-1]]
        source_dates = [stamp.strftime("%Y%m%d") for stamp in dates]
    elif member == _MONTHLY_FACTOR_MEMBER:
        date_header = "yyyymm"
        periods = pd.period_range("1970-01", "2018-11", freq="M")
        source_dates = [period.strftime("%Y%m") for period in periods]
    else:
        date_header = "yyyyq"
        periods = pd.period_range("1970Q1", "2018Q3", freq="Q-DEC")
        source_dates = [f"{period.year}{period.quarter}" for period in periods]
    if bad_header:
        date_header = "unexpected_date"
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([date_header, *_UPDATED_FIELDS])
    for row_number, source_date in enumerate(source_dates):
        cells = [_factor_cell(field, row_number) for field in _UPDATED_FIELDS]
        if member == _DAILY_FACTOR_MEMBER and row_number == 0 and not fill_initial_risk:
            cells[_UPDATED_FIELDS.index("intermediary_capital_risk_factor")] = ""
        writer.writerow([source_date, *cells])
    return output.getvalue().encode("ascii")


@pytest.fixture(scope="module")
def synthetic_entries() -> dict[str, bytes]:
    return {
        _README_MEMBER: b"Synthetic licence oracle; not author data.\n",
        _QUARTERLY_MEMBER: _paper_csv("quarterly"),
        _MONTHLY_MEMBER: _paper_csv("monthly"),
        _DAILY_FACTOR_MEMBER: _updated_csv(_DAILY_FACTOR_MEMBER),
        _MONTHLY_FACTOR_MEMBER: _updated_csv(_MONTHLY_FACTOR_MEMBER),
        _QUARTERLY_FACTOR_MEMBER: _updated_csv(_QUARTERLY_FACTOR_MEMBER),
        _JULIA_MEMBER: b"# Synthetic inert text; no author code.\n",
    }


def _zip_bytes(
    entries: Mapping[str, bytes] | list[tuple[str, bytes]],
    *,
    symlink_member: str | None = None,
) -> bytes:
    items = list(entries.items()) if isinstance(entries, Mapping) else entries
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w") as archive:
        for name, content in items:
            info = zipfile.ZipInfo(name, date_time=(2026, 7, 19, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.external_attr = 0
            if name == symlink_member:
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, content)
    return output.getvalue()


def _matching_release(payload: bytes) -> hkm._Release:
    return replace(
        hkm._RELEASE,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        byte_count=len(payload),
    )


def _metadata(payload: bytes) -> hkm._SourceMetadata:
    return {
        "source_mode": "synthetic_memory_download",
        "resolved_url": HKM_ARCHIVE_URL,
        "retrieved_at": "2026-07-19T00:00:00Z",
        "http_status": "200",
        "http_content_type": "application/zip",
        "http_content_length": str(len(payload)),
    }


def _install_download(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    monkeypatch.setattr(hkm, "_RELEASE", _matching_release(payload))

    def _download(*, timeout: float) -> tuple[bytes, hkm._SourceMetadata]:
        assert timeout > 0
        return payload, _metadata(payload)

    monkeypatch.setattr(hkm, "_download_official", _download)


def test_fixed_identity_member_and_class_oracles_are_independent_literals() -> None:
    assert HKM_DATA_PAGE == "https://asaf.manela.org/data/"
    assert HKM_ARCHIVE_URL == (
        "https://asaf.manela.org/papers/hkm/intermediarycapitalrisk/He_Kelly_Manela_Factors.zip"
    )
    assert HKM_ARCHIVE_SHA256 == (
        "0e9bac2d35c80e62b20fc71f222a41f71eb8e607963f7022da55b1bb143c3bbf"
    )
    assert HKM_ARCHIVE_MEMBERS == (
        "readme.txt",
        "He_Kelly_Manela_Factors_And_Test_Assets.csv",
        "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv",
        "He_Kelly_Manela_Factors_daily.csv",
        "He_Kelly_Manela_Factors_monthly.csv",
        "He_Kelly_Manela_Factors_quarterly.csv",
        "He_Kelly_Manela_XS_Tests.jl",
    )
    assert HKM_ASSET_CLASSES == (
        "ff25",
        "us_bonds",
        "sovereign_bonds",
        "options",
        "cds",
        "commodities",
        "fx",
    )


def test_quarterly_loader_normalizes_excess_returns_and_preserves_unbalanced_panel(
    synthetic_entries: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes(synthetic_entries)
    _install_download(monkeypatch, payload)

    result = load_hkm_paper_data(frequency="quarterly")

    assert result.frequency == "quarterly"
    assert result.factors.columns.tolist() == [
        "date",
        "intermediary_capital_ratio",
        "intermediary_leverage_ratio_squared",
        "aem_leverage_ratio",
        "intermediary_capital_risk_factor",
        "intermediary_value_weighted_investment_return",
        "aem_leverage_factor",
        "mkt_excess",
        "smb",
        "hml",
        "risk_free",
    ]
    assert result.excess_returns.columns.tolist() == ["date", *_ASSETS]
    assert result.factors.shape == (172, 11)
    assert result.excess_returns.shape == (172, 125)
    assert result.asset_metadata.shape == (124, 4)
    assert result.factors["date"].iloc[0] == pd.Timestamp("1970-03-31")
    assert result.factors["date"].iloc[-1] == pd.Timestamp("2012-12-31")
    assert result.excess_returns.loc[0, "FF25_01"] == pytest.approx(0.009)
    assert pd.isna(result.excess_returns.loc[0, "US_bonds_01"])
    assert result.excess_returns["US_bonds_01"].isna().sum() == 1
    assert not any(str(column).startswith("All_") for column in result.excess_returns)
    assert result.asset_metadata.groupby("asset_class", sort=False).size().to_dict() == {
        "ff25": 25,
        "us_bonds": 20,
        "sovereign_bonds": 6,
        "options": 18,
        "cds": 20,
        "commodities": 23,
        "fx": 12,
    }
    assert result.asset_metadata.iloc[0].to_dict() == {
        "asset": "FF25_01",
        "asset_class": "ff25",
        "class_position": 1,
        "source_all_column": "All_01",
    }

    provenance = frame_provenance(result.excess_returns)
    assert provenance["archive_sha256"] == hashlib.sha256(payload).hexdigest()
    assert provenance["source_url"] == HKM_ARCHIVE_URL
    assert provenance["member_name"] == _QUARTERLY_MEMBER
    assert provenance["frequency"] == "quarterly"
    assert provenance["output_return_unit"] == "decimal_excess_return"
    assert provenance["risk_free_subtraction"] == "test_asset_minus_same_period_rf"
    assert provenance["all_columns_validation"].startswith("exact_raw_cell_duplication")
    assert provenance["unbalanced_panel"] == "preserved"
    assert provenance["updated_factor_only_members"] == "validated_not_exposed"
    assert provenance["license_caveat"].startswith("free_noncommercial_use_as_is")
    assert provenance["redistributable"] == "false"
    assert provenance["frame_role"] == "excess_returns"
    assert hashlib.sha256(payload).hexdigest() in frame_data_vintage(result.factors)
    assert numeraire_dataset.HKMPaperData is hkm.HKMPaperData
    assert numeraire_dataset.load_hkm_paper_data is load_hkm_paper_data

    selected = result.complete_case("us_bonds")
    assert selected.asset_class == "us_bonds"
    assert selected.factors.shape[0] == 171
    assert selected.excess_returns.shape == (171, 21)
    assert selected.asset_metadata.shape == (20, 4)
    assert not selected.excess_returns.isna().any().any()
    assert frame_provenance(selected.excess_returns)["selected_rows"] == "171"


def test_monthly_loader_has_original_sample_without_aem_or_current_extension(
    synthetic_entries: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes(synthetic_entries)
    _install_download(monkeypatch, payload)

    result = load_hkm_paper_data(frequency="monthly")

    assert result.factors.shape == (516, 9)
    assert result.excess_returns.shape == (516, 125)
    assert [result.factors["date"].iloc[0], result.factors["date"].iloc[-1]] == [
        pd.Timestamp("1970-01-31"),
        pd.Timestamp("2012-12-31"),
    ]
    assert "aem_leverage_ratio" not in result.factors
    assert "aem_leverage_factor" not in result.factors
    assert result.factors.columns.tolist()[-4:] == [
        "mkt_excess",
        "smb",
        "hml",
        "risk_free",
    ]
    provenance = frame_provenance(result.factors)
    assert provenance["member_name"] == _MONTHLY_MEMBER
    assert provenance["paper_sample"] == "1970-01-2012-12"
    with pytest.raises(ValueError, match=r"quarterly.*monthly"):
        load_hkm_paper_data(frequency=cast(Any, "daily"))


def test_explicit_path_is_path_free_and_rejects_symlink_components(
    tmp_path: Path,
    synthetic_entries: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _zip_bytes(synthetic_entries)
    path = tmp_path / "caller-private-renamed.zip"
    path.write_bytes(payload)
    monkeypatch.setattr(hkm, "_RELEASE", _matching_release(payload))

    result = load_hkm_paper_data(path=path)
    provenance = frame_provenance(result.factors)
    assert provenance["source_mode"] == "caller_path_exact_official_archive"
    assert str(tmp_path) not in repr(provenance)
    assert path.name not in repr(provenance)

    final_link = tmp_path / "linked.zip"
    final_link.symlink_to(path)
    with pytest.raises(ValueError, match="non-symlink"):
        load_hkm_paper_data(path=final_link)

    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    nested = real_parent / "source.zip"
    nested.write_bytes(payload)
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(ValueError, match="components must be readable non-symlink"):
        load_hkm_paper_data(path=linked_parent / nested.name)


def test_explicit_path_rejects_fifo_and_concurrent_mutation_without_blocking(
    tmp_path: Path,
    synthetic_entries: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fifo = tmp_path / "source.zip"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        load_hkm_paper_data(path=fifo)

    payload = _zip_bytes(synthetic_entries)
    path = tmp_path / "mutable.zip"
    path.write_bytes(payload)
    monkeypatch.setattr(hkm, "_RELEASE", _matching_release(payload))
    original_read = os.read
    mutated = False

    def _mutating_read(file_descriptor: int, size: int) -> bytes:
        nonlocal mutated
        if not mutated:
            mutated = True
            with path.open("ab") as stream:
                stream.write(b"synthetic concurrent mutation")
        return original_read(file_descriptor, size)

    monkeypatch.setattr(hkm.os, "read", _mutating_read)
    with pytest.raises(ValueError, match="changed while it was being read"):
        load_hkm_paper_data(path=path)


@pytest.mark.parametrize(
    ("replacement", "pattern"),
    [
        ("../readme.txt", "unsafe member path"),
        ("nested/readme.txt", "root-level"),
        ("unexpected.txt", "unexpected member"),
    ],
)
def test_zip_member_allowlist_and_paths_bite(
    replacement: str,
    pattern: str,
    synthetic_entries: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = dict(synthetic_entries)
    content = entries.pop(_README_MEMBER)
    entries[replacement] = content
    payload = _zip_bytes(entries)
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match=pattern):
        load_hkm_paper_data()


def test_zip_duplicate_missing_and_link_members_bite(
    synthetic_entries: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    duplicate_entries = list(synthetic_entries.items())
    duplicate_entries[-1] = duplicate_entries[0]
    with pytest.warns(UserWarning, match="Duplicate name"):
        payload = _zip_bytes(duplicate_entries)
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="duplicate member"):
        load_hkm_paper_data()

    incomplete = dict(synthetic_entries)
    incomplete.pop(_JULIA_MEMBER)
    payload = _zip_bytes(incomplete)
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="exactly the documented member set"):
        load_hkm_paper_data()

    payload = _zip_bytes(synthetic_entries, symlink_member=_JULIA_MEMBER)
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="regular files, never links"):
        load_hkm_paper_data()


def test_release_digest_and_archive_size_ratio_envelopes_bite(
    synthetic_entries: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes(synthetic_entries)
    monkeypatch.setattr(
        hkm,
        "_RELEASE",
        replace(_matching_release(payload), content_sha256="0" * 64),
    )
    monkeypatch.setattr(hkm, "_download_official", lambda *, timeout: (payload, _metadata(payload)))
    with pytest.raises(ValueError, match="SHA-256"):
        load_hkm_paper_data()

    _install_download(monkeypatch, payload)
    monkeypatch.setattr(hkm, "_MAX_MEMBER_BYTES", 100)
    with pytest.raises(ValueError, match="invalid or unsafe size"):
        load_hkm_paper_data()

    monkeypatch.setattr(hkm, "_MAX_MEMBER_BYTES", 1_000_000)
    monkeypatch.setattr(hkm, "_MAX_COMPRESSION_RATIO", 0.5)
    with pytest.raises(ValueError, match="compression ratio"):
        load_hkm_paper_data()


def test_zip_rejects_payload_after_end_of_central_directory(
    synthetic_entries: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes(synthetic_entries) + b"synthetic hidden trailing payload"
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="trailing or prepended payload"):
        load_hkm_paper_data()


@pytest.mark.parametrize(
    ("member", "replacement", "pattern"),
    [
        (_QUARTERLY_MEMBER, _paper_csv("quarterly", bad_header=True), "paper schema"),
        (_QUARTERLY_MEMBER, _paper_csv("quarterly", all_mismatch=True), "All_01.*duplicate"),
        (_QUARTERLY_MEMBER, _paper_csv("quarterly", duplicate_date=True), "paper calendar"),
        (_QUARTERLY_MEMBER, _paper_csv("quarterly", bad_unit=True), "decimal-return unit"),
        (_QUARTERLY_MEMBER, _paper_csv("quarterly", nonfinite=True), "non-finite"),
        (_DAILY_FACTOR_MEMBER, _updated_csv(_DAILY_FACTOR_MEMBER, bad_header=True), "factor-only"),
        (
            _DAILY_FACTOR_MEMBER,
            _updated_csv(_DAILY_FACTOR_MEMBER, fill_initial_risk=True),
            "missing-data envelope",
        ),
    ],
    ids=[
        "paper-schema",
        "all-duplicates",
        "paper-calendar",
        "return-units",
        "nonfinite",
        "updated-schema",
        "updated-missing-envelope",
    ],
)
def test_schema_dates_all_duplicates_units_and_updated_members_bite(
    member: str,
    replacement: bytes,
    pattern: str,
    synthetic_entries: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = dict(synthetic_entries)
    entries[member] = replacement
    payload = _zip_bytes(entries)
    _install_download(monkeypatch, payload)
    with pytest.raises(ValueError, match=pattern):
        load_hkm_paper_data()


def test_download_contract_rejects_bad_timeout_and_untrusted_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        hkm._download_official(timeout=0.0)
    with pytest.raises(ValueError, match="untrusted URL"):
        hkm._validate_official_url("https://example.com/He_Kelly_Manela_Factors.zip")
    monkeypatch.setattr(hkm, "_RELEASE", replace(hkm._RELEASE, url="http://asaf.manela.org/x"))
    with pytest.raises(ValueError, match="untrusted URL"):
        hkm._download_official(timeout=1.0)


@pytest.mark.network
def test_hkm_fixed_official_archive_live() -> None:
    result = load_hkm_paper_data(frequency="quarterly", timeout=30.0)
    assert result.factors.shape == (172, 11)
    assert result.excess_returns.shape == (172, 125)
    assert frame_provenance(result.factors)["archive_sha256"] == HKM_ARCHIVE_SHA256
