"""Strict runtime parser for the non-redistributable AQR BAB Original workbook.

The caller supplies a locally obtained ``.xlsx`` path.  This module never downloads, discovers,
copies, or caches workbook bytes.  It validates the Office zip envelope before importing the
optional spreadsheet engine, parses only the documented Original-paper layout, and returns a tidy
decimal-return frame plus path-free provenance.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd

AQR_BAB_ORIGINAL_PAGE = (
    "https://www.aqr.com/Insights/Datasets/Betting-Against-Beta-Original-Paper-Data"
)
AQR_TERMS_URL = "https://www.aqr.com/terms-of-use"

_MAX_XLSX_BYTES = 20_000_000
_MAX_ARCHIVE_MEMBERS = 512
_MAX_MEMBER_BYTES = 50_000_000
_MAX_UNCOMPRESSED_BYTES = 100_000_000
_MAX_COMPRESSION_RATIO = 1_000
_SHEETS = ("BAB factors", "Disclosures")
_HEADER_ROW = 11
_DATE_HEADER = "Date"
_US_SERIES = "U.S. Equities"
_US_START = pd.Period("1929-04", freq="M")
_US_END = pd.Period("2012-03", freq="M")
_US_ROWS = 996
_PERCENT_NUMBER_FORMAT = "0.00%"
_RECIPE = "aqr-bab-original-xlsx-header11-decimal-percent-format-preserved-v1"
_HYPERLINK_RELATIONSHIP = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
)
_PAPER_LINK = "http://www.sciencedirect.com/science/article/pii/S0304405X13002675"
_ALLOWED_EXTERNAL_RELATIONSHIPS = frozenset({(_HYPERLINK_RELATIONSHIP, _PAPER_LINK)})
_YYYYMM = re.compile(r"[0-9]{6}")


def _local_bytes(path: str | Path) -> bytes:
    source = Path(path).expanduser()
    if source.is_symlink():
        raise ValueError("AQR workbook path must not be a symlink")
    if source.suffix.casefold() != ".xlsx":
        raise ValueError("AQR Original input must be an .xlsx workbook")
    try:
        info = source.stat()
    except OSError as exc:
        raise ValueError("AQR workbook path is not a readable local file") from exc
    if not source.is_file():
        raise ValueError("AQR workbook path is not a regular file")
    if info.st_size <= 0:
        raise ValueError("AQR workbook is empty")
    if info.st_size > _MAX_XLSX_BYTES:
        raise ValueError("AQR workbook exceeds the compressed-size safety limit")
    try:
        content = source.read_bytes()
    except OSError as exc:
        raise ValueError("AQR workbook path is not readable") from exc
    if len(content) != info.st_size:
        raise ValueError("AQR workbook changed while it was being read")
    return content


def _safe_member_name(name: str) -> str:
    if not name or "\\" in name or "\0" in name:
        raise ValueError("AQR workbook contains an unsafe archive member name")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("AQR workbook contains an unsafe archive member path")
    return path.as_posix()


def _reject_external_relationships(name: str, content: bytes) -> None:
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise ValueError(f"AQR workbook relationship {name!r} is malformed") from exc
    for relationship in root.iter():
        attributes = {key.rsplit("}", 1)[-1]: value for key, value in relationship.attrib.items()}
        target = attributes.get("Target", "").strip()
        relationship_type = attributes.get("Type", "").strip()
        external = attributes.get("TargetMode", "").casefold() == "external"
        if external and (relationship_type, target) in _ALLOWED_EXTERNAL_RELATIONSHIPS:
            # The official Original workbook links its paper title to this exact published article.
            # This allowlist is deliberately relationship+target exact: it is not a host wildcard
            # and does not authorize any linked workbook, data connection, or alternate URL.
            continue
        if external:
            raise ValueError("AQR workbook contains an unapproved external relationship")
        lowered = target.casefold()
        if lowered.startswith(("http:", "https:", "file:", "ftp:")):
            raise ValueError("AQR workbook contains an unapproved external relationship target")


def _reject_xml_declarations(name: str, content: bytes) -> None:
    upper = content.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError(f"AQR workbook XML member {name!r} contains a prohibited declaration")


def _validate_xlsx_envelope(content: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if not members or len(members) > _MAX_ARCHIVE_MEMBERS:
                raise ValueError("AQR workbook has an invalid number of archive members")
            seen: set[str] = set()
            total = 0
            for member in members:
                name = _safe_member_name(member.filename)
                folded = name.casefold()
                if folded in seen:
                    raise ValueError("AQR workbook has duplicate archive member names")
                seen.add(folded)
                if member.flag_bits & 0x1:
                    raise ValueError("AQR workbook archive must not be encrypted")
                if member.file_size < 0 or member.file_size > _MAX_MEMBER_BYTES:
                    raise ValueError("AQR workbook archive member exceeds the safety limit")
                total += member.file_size
                if total > _MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("AQR workbook exceeds the uncompressed-size safety limit")
                if member.file_size and member.compress_size == 0:
                    raise ValueError("AQR workbook has an invalid compression envelope")
                if (
                    member.compress_size
                    and member.file_size / member.compress_size > _MAX_COMPRESSION_RATIO
                ):
                    raise ValueError("AQR workbook archive member has an unsafe compression ratio")
                if (
                    folded.endswith(("vbaproject.bin", "vbadata.xml"))
                    or folded.startswith("xl/macrosheets/")
                    or folded.startswith("xl/externallinks/")
                    or folded == "xl/connections.xml"
                    or folded.startswith("xl/embeddings/")
                ):
                    raise ValueError("AQR workbook contains macros, connections, or external links")

            required = {"[content_types].xml", "xl/workbook.xml", "_rels/.rels"}
            if not required.issubset(seen):
                raise ValueError("AQR workbook is missing required Office XML members")
            content_types = archive.read("[Content_Types].xml")
            lowered_types = content_types.lower()
            if (
                b"macroenabled" in lowered_types
                or b"macrosheet" in lowered_types
                or b"vba" in lowered_types
            ):
                raise ValueError("AQR workbook declares macro-enabled content")
            for member in members:
                folded = member.filename.casefold()
                if folded.endswith((".xml", ".rels")):
                    xml = archive.read(member)
                    _reject_xml_declarations(member.filename, xml)
                    if folded.endswith(".rels"):
                        _reject_external_relationships(member.filename, xml)
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"AQR workbook has a corrupt archive member {bad_member!r}")
    except zipfile.BadZipFile as exc:
        raise ValueError("AQR workbook is not a valid .xlsx zip archive") from exc


def _date_bound(value: str | None, *, label: str) -> pd.Period | None:
    if value is None:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid date") from exc
    if pd.isna(stamp):
        raise ValueError(f"{label} must be a valid date")
    if stamp.tz is not None:
        raise ValueError(f"{label} must be timezone-naive")
    return stamp.to_period("M")


def _month(value: Any, *, row: int) -> pd.Period:
    if isinstance(value, bool):
        raise ValueError(f"AQR workbook has an invalid date in row {row}")
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
        if _YYYYMM.fullmatch(text) is None:
            raise ValueError(f"AQR workbook has an invalid YYYYMM date in row {row}")
        year = int(text[:4])
        month = int(text[4:])
        if not 1900 <= year <= 2199 or not 1 <= month <= 12:
            raise ValueError(f"AQR workbook has an invalid YYYYMM date in row {row}")
        return pd.Period(year=year, month=month, freq="M")
    if isinstance(value, str) and _YYYYMM.fullmatch(value.strip()) is not None:
        text = value.strip()
        year = int(text[:4])
        month = int(text[4:])
        if not 1900 <= year <= 2199 or not 1 <= month <= 12:
            raise ValueError(f"AQR workbook has an invalid YYYYMM date in row {row}")
        return pd.Period(year=year, month=month, freq="M")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"AQR workbook has an invalid date in row {row}") from exc
    if pd.isna(stamp) or stamp.tz is not None:
        raise ValueError(f"AQR workbook has an invalid date in row {row}")
    return stamp.to_period("M")


def _formula_free(workbook: Any) -> None:
    for worksheet in workbook.worksheets:
        if worksheet.max_row > 10_000 or worksheet.max_column > 256:
            raise ValueError("AQR workbook worksheet dimensions exceed the safety limit")
        for row in worksheet.iter_rows():
            for cell in row:
                if cell.data_type == "f" or (
                    isinstance(cell.value, str) and cell.value.lstrip().startswith("=")
                ):
                    raise ValueError("AQR workbook contains a formula cell")


def _headers(values: tuple[Any, ...]) -> tuple[str, ...]:
    headers = tuple("" if value is None else str(value).strip() for value in values)
    while headers and not headers[-1]:
        headers = headers[:-1]
    if len(headers) < 2 or headers[0] != _DATE_HEADER:
        raise ValueError("AQR BAB factors sheet has the wrong row-11 header")
    if any(not header for header in headers) or len(set(headers)) != len(headers):
        raise ValueError("AQR BAB factors sheet has empty or duplicate headers")
    if _US_SERIES not in headers:
        raise ValueError("AQR Original workbook has no U.S. Equities series")
    return headers


def _append_record(
    records: list[tuple[pd.Period, float]],
    *,
    date_cell: Any,
    value_cell: Any,
    header: str,
    row: int,
) -> None:
    raw_date = date_cell.value
    raw_value = value_cell.value
    if raw_date is None and raw_value is None:
        return
    if raw_date is None:
        raise ValueError(f"AQR workbook {header!r} has a value without a date in row {row}")
    if raw_value is None:
        return
    period = _month(raw_date, row=row)
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(f"AQR workbook {header!r} has a non-numeric value in row {row}")
    if value_cell.number_format != _PERCENT_NUMBER_FORMAT:
        raise ValueError(
            f"AQR workbook {header!r} must use the exact {_PERCENT_NUMBER_FORMAT!r} "
            f"percent number format in row {row}"
        )
    value = float(raw_value)
    if not math.isfinite(value):
        raise ValueError(f"AQR workbook {header!r} has a non-finite value in row {row}")
    if abs(value) > 10.0:
        raise ValueError(f"AQR workbook {header!r} exceeds the decimal-return safety bound")
    records.append((period, value))


def _validate_records(
    records: list[tuple[pd.Period, float]], *, header: str
) -> list[tuple[pd.Period, float]]:
    if not records:
        raise ValueError(f"AQR workbook {header!r} contains no observations")
    periods = pd.PeriodIndex([period for period, _ in records], freq="M")
    if periods.has_duplicates:
        raise ValueError(f"AQR workbook {header!r} has duplicate months")
    if not periods.is_monotonic_increasing:
        raise ValueError(f"AQR workbook {header!r} months are not increasing")
    expected = pd.period_range(periods[0], periods[-1], freq="M")
    if not periods.equals(expected):
        raise ValueError(f"AQR workbook {header!r} has a calendar gap")
    return records


def _factor_records(
    worksheet: Any, *, selected_header: str
) -> tuple[list[tuple[pd.Period, float]], list[tuple[pd.Period, float]]]:
    """Read rows sequentially; random cell access on a read-only sheet rescans its XML."""
    rows = worksheet.iter_rows(
        min_row=_HEADER_ROW,
        max_row=worksheet.max_row,
        max_col=worksheet.max_column,
    )
    try:
        header_cells = tuple(next(rows))
    except StopIteration as exc:
        raise ValueError("AQR BAB factors sheet has no row-11 header") from exc
    headers = _headers(tuple(cell.value for cell in header_cells))
    if selected_header not in headers:
        raise ValueError(f"AQR Original workbook has no series {selected_header!r}")
    us_column = headers.index(_US_SERIES)
    selected_column = headers.index(selected_header)
    us_records: list[tuple[pd.Period, float]] = []
    selected_records = us_records if selected_header == _US_SERIES else []
    for row_number, cells in enumerate(rows, start=_HEADER_ROW + 1):
        cells = tuple(cells)
        if not cells:
            continue
        _append_record(
            us_records,
            date_cell=cells[0],
            value_cell=cells[us_column],
            header=_US_SERIES,
            row=row_number,
        )
        if selected_records is not us_records:
            _append_record(
                selected_records,
                date_cell=cells[0],
                value_cell=cells[selected_column],
                header=selected_header,
                row=row_number,
            )
    _validate_records(us_records, header=_US_SERIES)
    if selected_records is not us_records:
        _validate_records(selected_records, header=selected_header)
    return us_records, selected_records


def load_original(
    path: str | Path,
    *,
    series: str = _US_SERIES,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse a caller-supplied AQR BAB Original workbook without persisting its bytes."""
    if not isinstance(series, str) or not series.strip():
        raise ValueError("series must be a non-empty workbook header")
    series = series.strip()
    start = _date_bound(start_date, label="start_date")
    end = _date_bound(end_date, label="end_date")
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must not be after end_date")

    content = _local_bytes(path)
    _validate_xlsx_envelope(content)
    try:
        from openpyxl import load_workbook  # pyright: ignore[reportMissingModuleSource]
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise ImportError(
            "load_aqr_bab_original requires the optional 'aqr' extra: "
            "pip install 'numeraire-dataset[aqr]'"
        ) from exc
    try:
        workbook = load_workbook(
            io.BytesIO(content),
            read_only=True,
            data_only=False,
            keep_links=False,
        )
    except Exception as exc:  # openpyxl exposes several format-specific exception classes
        raise ValueError("AQR workbook could not be parsed as strict Office Open XML") from exc
    try:
        if tuple(workbook.sheetnames) != _SHEETS:
            raise ValueError(f"AQR Original workbook must contain exactly the sheets {_SHEETS!r}")
        _formula_free(workbook)
        worksheet = workbook[_SHEETS[0]]
        us_records, records = _factor_records(worksheet, selected_header=series)
        us_periods = pd.PeriodIndex([period for period, _ in us_records], freq="M")
        if len(us_records) != _US_ROWS or us_periods[0] != _US_START or us_periods[-1] != _US_END:
            raise ValueError(
                "AQR Original U.S. series must span 1929-04 through 2012-03 (996 months)"
            )
    finally:
        workbook.close()

    selected = [
        (period, value)
        for period, value in records
        if (start is None or period >= start) and (end is None or period <= end)
    ]
    if not selected:
        raise ValueError("no AQR BAB observations fall in the requested date range")
    dates = pd.PeriodIndex([period for period, _ in selected], freq="M").to_timestamp("M")
    values = np.asarray([value for _, value in selected], dtype=np.float64)
    frame = pd.DataFrame({"date": dates, "bab": values})

    digest = hashlib.sha256(content).hexdigest()
    selected_periods = pd.PeriodIndex([period for period, _ in selected], freq="M")
    vintage = f"aqr-bab-original@sha256:{digest}/recipe:{_RECIPE}"
    provenance = {
        "backend": "aqr-local-workbook",
        "dataset": "Betting Against Beta Original Paper Data",
        "release": "original",
        "source_page": AQR_BAB_ORIGINAL_PAGE,
        "terms_url": AQR_TERMS_URL,
        "content_sha256": digest,
        "source_as_of": "2012-03",
        "recipe": _RECIPE,
        "unit_contract": "source_decimal_percent-formatted_preserved",
        "selected_series": series,
        "requested_start_date": "unbounded" if start is None else str(start),
        "requested_end_date": "unbounded" if end is None else str(end),
        "selected_start_date": str(selected_periods[0]),
        "selected_end_date": str(selected_periods[-1]),
        "selected_rows": str(len(selected)),
        "vintage_semantics": "static_original_paper_release_non_pit",
        "redistributable": "false",
        "data_vintage": vintage,
    }
    return frame, provenance
