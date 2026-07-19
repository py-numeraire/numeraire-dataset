"""Strict direct-source adapters for official Ken French Data Library files.

This private module is deliberately narrow: it downloads into memory, validates the vendor's zip
and CSV envelope, and returns a tidy frame plus provenance. It never persists source bytes. Public
dispatch and the optional numeraire bridge stay in :mod:`numeraire_dataset.sources`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

KEN_FRENCH_DAILY_MOMENTUM_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"
)
"""Official Ken French Data Library CSV zip for the U.S. daily Mom factor."""

_KEN_FRENCH_HOST = "mba.tuck.dartmouth.edu"
_MAX_DOWNLOAD_BYTES = 10_000_000
_RECIPE = "official-csv-source-date-percent-to-decimal-v1"
_DATE_PATTERN = re.compile(r"[0-9]{8}")


def _source_as_of(last_modified: str | None) -> str:
    if last_modified is None:
        return "unreported"
    try:
        parsed = parsedate_to_datetime(last_modified)
    except (TypeError, ValueError) as exc:
        raise ValueError("Ken French download returned an invalid Last-Modified header") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _download_daily_momentum(*, timeout: float = 30.0) -> tuple[bytes, str]:
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    request = Request(
        KEN_FRENCH_DAILY_MOMENTUM_URL,
        headers={"User-Agent": "numeraire-dataset (public academic data loader)"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            final_url = response.geturl()
            parsed_url = urlsplit(final_url)
            if parsed_url.scheme != "https" or parsed_url.hostname != _KEN_FRENCH_HOST:
                raise ValueError(f"Ken French download redirected to untrusted URL {final_url!r}")
            content = response.read(_MAX_DOWNLOAD_BYTES + 1)
            last_modified = response.headers.get("Last-Modified")
    except URLError as exc:
        raise RuntimeError(
            "could not download the official Ken French daily momentum file"
        ) from exc
    if not content:
        raise ValueError("Ken French daily momentum download was empty")
    if len(content) > _MAX_DOWNLOAD_BYTES:
        raise ValueError("Ken French daily momentum download exceeded the safety limit")
    return content, _source_as_of(last_modified)


def _trim_csv_row(row: list[str]) -> list[str]:
    trimmed = [cell.strip() for cell in row]
    while trimmed and not trimmed[-1]:
        trimmed.pop()
    return trimmed


def _csv_text(content: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            csv_members = [
                member for member in members if member.filename.casefold().endswith(".csv")
            ]
            if len(members) != 1 or len(csv_members) != 1:
                raise ValueError("Ken French zip must contain exactly one CSV file")
            member = csv_members[0]
            if member.flag_bits & 0x1:
                raise ValueError("Ken French CSV zip must not be encrypted")
            if member.file_size > _MAX_DOWNLOAD_BYTES:
                raise ValueError("Ken French CSV exceeded the safety limit")
            raw_csv = archive.read(member)
    except zipfile.BadZipFile as exc:
        raise ValueError("Ken French daily momentum download is not a valid zip") from exc
    try:
        return raw_csv.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Ken French daily momentum CSV is not valid UTF-8") from exc


def _parse_rows(content: bytes) -> pd.DataFrame:
    rows = list(csv.reader(io.StringIO(_csv_text(content), newline="")))
    header_indexes = [
        index for index, row in enumerate(rows) if (trimmed := _trim_csv_row(row)) == ["", "Mom"]
    ]
    if len(header_indexes) != 1:
        raise ValueError("Ken French daily momentum CSV must contain one ',Mom' header")

    records: list[tuple[datetime, float]] = []
    footer_started = False
    copyright_seen = False
    for row in rows[header_indexes[0] + 1 :]:
        trimmed = _trim_csv_row(row)
        if not trimmed:
            if records:
                footer_started = True
            continue
        if footer_started:
            if not copyright_seen and len(trimmed) == 1 and trimmed[0].startswith("Copyright "):
                copyright_seen = True
                continue
            raise ValueError("Ken French daily momentum CSV has an unexpected footer row")
        if len(trimmed) != 2 or _DATE_PATTERN.fullmatch(trimmed[0]) is None:
            raise ValueError("Ken French daily momentum CSV has a malformed data row")
        try:
            date = datetime.strptime(trimmed[0], "%Y%m%d")
        except ValueError as exc:
            raise ValueError(f"invalid Ken French daily momentum date {trimmed[0]!r}") from exc
        try:
            percent = float(trimmed[1])
        except ValueError as exc:
            raise ValueError("Ken French daily momentum CSV has a non-numeric return") from exc
        if not np.isfinite(percent):
            raise ValueError("Ken French daily momentum CSV has a non-finite return")
        if percent in {-99.99, -999.0}:
            raise ValueError("Ken French daily momentum CSV contains a missing-data sentinel")
        records.append((date, percent / 100.0))

    if not records:
        raise ValueError("Ken French daily momentum CSV contains no observations")
    if not copyright_seen:
        raise ValueError("Ken French daily momentum CSV has no copyright footer")

    frame = pd.DataFrame(records, columns=["date", "mom"])
    date_index = pd.DatetimeIndex(frame["date"])
    if date_index.has_duplicates:
        raise ValueError("Ken French daily momentum CSV has duplicate observation dates")
    if not date_index.is_monotonic_increasing:
        raise ValueError("Ken French daily momentum CSV dates are not increasing")
    values = frame["mom"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Ken French daily momentum CSV has non-finite decimal returns")
    return frame


def _date_bound(value: str, *, name: str) -> pd.Timestamp:
    try:
        bound = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a valid date") from exc
    if pd.isna(bound):
        raise ValueError(f"{name} is not a valid date")
    if bound.tz is not None:
        raise ValueError(f"{name} must be timezone-naive")
    return bound.normalize()


def load_daily_momentum(
    *, start_date: str, end_date: str, timeout: float = 30.0
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and parse the official daily Mom release without persisting source bytes."""
    start = _date_bound(start_date, name="start_date")
    end = _date_bound(end_date, name="end_date")
    if start > end:
        raise ValueError("start_date must not be after end_date")

    content, source_as_of = _download_daily_momentum(timeout=timeout)
    frame = _parse_rows(content)
    selected = frame.loc[frame["date"].between(start, end)].reset_index(drop=True)
    if selected.empty:
        raise ValueError("no Ken French daily momentum observations in the requested date range")

    content_sha256 = hashlib.sha256(content).hexdigest()
    filename = KEN_FRENCH_DAILY_MOMENTUM_URL.rsplit("/", 1)[-1]
    vintage = (
        f"ken-french-direct:{filename}@sha256:{content_sha256}/asof:{source_as_of}/recipe:{_RECIPE}"
    )
    provenance = {
        "backend": "ken-french-direct",
        "dataset": "Momentum Factor (Mom) [Daily]",
        "download_url": KEN_FRENCH_DAILY_MOMENTUM_URL,
        "content_sha256": content_sha256,
        "source_as_of": source_as_of,
        "recipe": _RECIPE,
        "data_vintage": vintage,
    }
    return selected, provenance
