"""Synthetic-only tests for the path-only AQR BAB Original workbook adapter."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook

from numeraire_dataset import (
    AQR_BAB_ORIGINAL_PAGE,
    AQR_TERMS_URL,
    frame_data_vintage,
    frame_provenance,
    load_aqr_bab_original,
)

_HYPERLINK_RELATIONSHIP = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
)
_PAPER_LINK = "http://www.sciencedirect.com/science/article/pii/S0304405X13002675"


def _write_original(path: Path, *, value: float = 0.02, yyyymm_dates: bool = False) -> Path:
    workbook = Workbook()
    factors = workbook.active
    factors.title = "BAB factors"
    disclosures = workbook.create_sheet("Disclosures")
    disclosures.cell(1, 1, "Synthetic disclosure for parser tests")
    factors.cell(11, 1, "Date")
    factors.cell(11, 2, "U.S. Equities")
    factors.cell(11, 3, "International Equities")
    periods = pd.period_range("1929-04", "2012-03", freq="M")
    for row, period in enumerate(periods, start=12):
        date_value = (
            int(period.strftime("%Y%m"))
            if yyyymm_dates
            else period.to_timestamp("M").to_pydatetime()
        )
        factors.cell(row, 1, date_value)
        us = factors.cell(row, 2, value + (row % 7) / 1000.0)
        international = factors.cell(row, 3, value / 2.0)
        us.number_format = "0.00%"
        international.number_format = "0.00%"
    workbook.save(path)
    workbook.close()
    return path


def test_original_loader_is_path_only_decimal_and_path_free(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "original.xlsx")
    raw_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = load_aqr_bab_original(path)

    assert list(frame.columns) == ["date", "bab"]
    assert len(frame) == 996
    assert frame["date"].iloc[0] == pd.Timestamp("1929-04-30")
    assert frame["date"].iloc[-1] == pd.Timestamp("2012-03-31")
    assert frame["bab"].iloc[0] == pytest.approx(0.025)

    provenance = frame_provenance(frame)
    assert provenance["backend"] == "aqr-local-workbook"
    assert provenance["source_page"] == AQR_BAB_ORIGINAL_PAGE
    assert provenance["terms_url"] == AQR_TERMS_URL
    assert provenance["content_sha256"] == raw_digest
    assert provenance["redistributable"] == "false"
    assert provenance["unit_contract"] == "source_decimal_percent-formatted_preserved"
    assert provenance["selected_rows"] == "996"
    assert str(tmp_path) not in repr(provenance)
    assert str(tmp_path) not in frame_data_vintage(frame)


def test_original_loader_slices_after_validating_complete_source(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "original.xlsx")
    frame = load_aqr_bab_original(
        path,
        series="International Equities",
        start_date="2000-01-15",
        end_date="2000-03-01",
    )
    assert frame["date"].tolist() == [
        pd.Timestamp("2000-01-31"),
        pd.Timestamp("2000-02-29"),
        pd.Timestamp("2000-03-31"),
    ]
    provenance = frame_provenance(frame)
    assert provenance["selected_series"] == "International Equities"
    assert provenance["requested_start_date"] == "2000-01"
    assert provenance["requested_end_date"] == "2000-03"


def test_original_loader_strictly_parses_official_yyyymm_integer_dates(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "original-yyyymm.xlsx", yyyymm_dates=True)
    frame = load_aqr_bab_original(path)
    assert len(frame) == 996
    assert frame["date"].iloc[[0, -1]].tolist() == [
        pd.Timestamp("1929-04-30"),
        pd.Timestamp("2012-03-31"),
    ]

    workbook = load_workbook(path)
    workbook["BAB factors"].cell(12, 1, 192913)
    workbook.save(path)
    workbook.close()
    with pytest.raises(ValueError, match="YYYYMM"):
        load_aqr_bab_original(path)


def test_original_loader_rejects_wrong_sheet_header_formula_and_release_range(
    tmp_path: Path,
) -> None:
    wrong_sheet = _write_original(tmp_path / "wrong-sheet.xlsx")
    workbook = load_workbook(wrong_sheet)
    workbook["Disclosures"].title = "Notes"
    workbook.save(wrong_sheet)
    workbook.close()
    with pytest.raises(ValueError, match="exactly the sheets"):
        load_aqr_bab_original(wrong_sheet)

    wrong_header = _write_original(tmp_path / "wrong-header.xlsx")
    workbook = load_workbook(wrong_header)
    workbook["BAB factors"].cell(11, 1, "Month")
    workbook.save(wrong_header)
    workbook.close()
    with pytest.raises(ValueError, match="row-11 header"):
        load_aqr_bab_original(wrong_header)

    formula = _write_original(tmp_path / "formula.xlsx")
    workbook = load_workbook(formula)
    workbook["BAB factors"].cell(20, 2, "=1+1")
    workbook.save(formula)
    workbook.close()
    with pytest.raises(ValueError, match="formula"):
        load_aqr_bab_original(formula)

    wrong_range = _write_original(tmp_path / "wrong-range.xlsx")
    workbook = load_workbook(wrong_range)
    workbook["BAB factors"].cell(12, 1, pd.Timestamp("1929-05-31").to_pydatetime())
    workbook.save(wrong_range)
    workbook.close()
    with pytest.raises(ValueError, match=r"duplicate|span"):
        load_aqr_bab_original(wrong_range)


@pytest.mark.parametrize(
    ("member", "pattern"),
    [
        ("xl/vbaProject.bin", "macros"),
        ("xl/macrosheets/sheet1.xml", "macros"),
        ("xl/externalLinks/externalLink1.xml", "external"),
        ("xl/connections.xml", "connections"),
    ],
)
def test_original_loader_rejects_active_content_archive_members(
    tmp_path: Path, member: str, pattern: str
) -> None:
    path = _write_original(tmp_path / f"unsafe-{pattern}.xlsx")
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, b"synthetic-prohibited-content")
    with pytest.raises(ValueError, match=pattern):
        load_aqr_bab_original(path)


def test_original_loader_rejects_external_relationship(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "external-rel.xlsx")
    relationship = b"""<?xml version="1.0" encoding="UTF-8"?>
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="bad" Type="test"
        Target="https://example.invalid/data" TargetMode="External"/>
    </Relationships>"""
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("custom/_rels/external.rels", relationship)
    with pytest.raises(ValueError, match="external relationship"):
        load_aqr_bab_original(path)


def test_original_loader_rejects_doctype_in_any_xml_member(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "doctype.xlsx")
    xml = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY y "z">]><x>&y;</x>'
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("custom/unsafe.xml", xml)
    with pytest.raises(ValueError, match="prohibited declaration"):
        load_aqr_bab_original(path)


def _inject_relationship(path: Path, *, relationship_type: str, target: str) -> None:
    relationship = f"""<?xml version="1.0" encoding="UTF-8"?>
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="link" Type="{relationship_type}" Target="{target}" TargetMode="External"/>
    </Relationships>""".encode()
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("custom/_rels/paper.rels", relationship)


def test_original_loader_allows_only_the_official_paper_hyperlink_tuple(tmp_path: Path) -> None:
    allowed = _write_original(tmp_path / "allowed-link.xlsx")
    _inject_relationship(
        allowed,
        relationship_type=_HYPERLINK_RELATIONSHIP,
        target=_PAPER_LINK,
    )
    assert len(load_aqr_bab_original(allowed)) == 996

    wrong_type = _write_original(tmp_path / "wrong-type.xlsx")
    _inject_relationship(wrong_type, relationship_type="test", target=_PAPER_LINK)
    with pytest.raises(ValueError, match="external relationship"):
        load_aqr_bab_original(wrong_type)

    changed_target = _write_original(tmp_path / "changed-target.xlsx")
    _inject_relationship(
        changed_target,
        relationship_type=_HYPERLINK_RELATIONSHIP,
        target=_PAPER_LINK + "?redirect=1",
    )
    with pytest.raises(ValueError, match="external relationship"):
        load_aqr_bab_original(changed_target)


def test_original_loader_rejects_corrupt_wrong_suffix_symlink_and_bad_bounds(
    tmp_path: Path,
) -> None:
    corrupt = tmp_path / "corrupt.xlsx"
    corrupt.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match=r"valid \.xlsx"):
        load_aqr_bab_original(corrupt)

    wrong_suffix = tmp_path / "workbook.xlsm"
    wrong_suffix.write_bytes(b"irrelevant")
    with pytest.raises(ValueError, match=r"\.xlsx"):
        load_aqr_bab_original(wrong_suffix)

    original = _write_original(tmp_path / "original.xlsx")
    symlink = tmp_path / "linked.xlsx"
    symlink.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        load_aqr_bab_original(symlink)

    with pytest.raises(ValueError, match="after"):
        load_aqr_bab_original(original, start_date="2001-01-01", end_date="2000-01-01")
    with pytest.raises(ValueError, match="no series"):
        load_aqr_bab_original(original, series="Not present")


def test_original_loader_rejects_month_gap_non_numeric_and_nonfinite(tmp_path: Path) -> None:
    gap = _write_original(tmp_path / "gap.xlsx")
    workbook = load_workbook(gap)
    workbook["BAB factors"].cell(100, 1, pd.Timestamp("1940-01-31").to_pydatetime())
    workbook.save(gap)
    workbook.close()
    with pytest.raises(ValueError, match=r"increasing|gap|duplicate"):
        load_aqr_bab_original(gap)

    text_value = _write_original(tmp_path / "text.xlsx")
    workbook = load_workbook(text_value)
    workbook["BAB factors"].cell(100, 2, "not-a-return")
    workbook.save(text_value)
    workbook.close()
    with pytest.raises(ValueError, match="non-numeric"):
        load_aqr_bab_original(text_value)

    too_large = _write_original(tmp_path / "too-large.xlsx")
    workbook = load_workbook(too_large)
    workbook["BAB factors"].cell(100, 2, 11.0).number_format = "0.00%"
    workbook.save(too_large)
    workbook.close()
    with pytest.raises(ValueError, match="safety bound"):
        load_aqr_bab_original(too_large)


def test_original_loader_rejects_unit_format_drift(tmp_path: Path) -> None:
    path = _write_original(tmp_path / "wrong-unit-format.xlsx")
    workbook = load_workbook(path)
    workbook["BAB factors"].cell(100, 2).number_format = "0.0000"
    workbook.save(path)
    workbook.close()
    with pytest.raises(ValueError, match=r"0\.00%"):
        load_aqr_bab_original(path)
