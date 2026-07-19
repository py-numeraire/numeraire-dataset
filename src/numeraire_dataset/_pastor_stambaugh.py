"""Strict in-memory adapters for Lubos Pastor's official liquidity data files.

The author releases are revision-prone snapshots whose filenames identify their terminal year.
This module therefore keeps the requested Booth URL and the exact response SHA-256 in provenance.
It never caches or writes response bytes. Public dispatch lives in :mod:`numeraire_dataset.sources`.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal, TypedDict
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

PASTOR_STAMBAUGH_LIQUIDITY_URL = (
    "https://faculty.chicagobooth.edu/-/media/faculty/lubos-pastor/data/liq_data_1962_2025.txt"
)
"""Official author file for aggregate liquidity levels, innovations, and traded LIQ_V."""

PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL = (
    "https://faculty.chicagobooth.edu/-/media/faculty/lubos-pastor/data/"
    "liq_vw_hist_deciles_1968_2025.txt"
)
"""Official author file for value-weighted historical-liquidity-beta decile returns."""

_OFFICIAL_HOST = "faculty.chicagobooth.edu"
_OFFICIAL_DIRECTORY = "/-/media/faculty/lubos-pastor/data/"
_MAX_DOWNLOAD_BYTES = 2_000_000
_LIQUIDITY_FILENAME = re.compile(r"liq_data_[0-9]{4}_[0-9]{4}\.txt")
_DECILES_FILENAME = re.compile(r"liq_vw_hist_deciles_[0-9]{4}_[0-9]{4}\.txt")
_FILENAME_YEARS = re.compile(r".*_(?P<start>[0-9]{4})_(?P<end>[0-9]{4})\.txt")
_YYYYMM = re.compile(r"[0-9]{6}")
_LIQUIDITY_TITLE = re.compile(
    r"% LIQUIDITY FACTORS OF PASTOR AND STAMBAUGH \(JPE 2003\) UPDATED THROUGH "
    r"(?P<month>[A-Z]{3}) (?P<year>[0-9]{4})"
)
_DECILE_RANGE = re.compile(
    r"%\s*VW returns of portfolios sorted on historical liquidity betas,\s*"
    r"(?P<start>[A-Z][a-z]{2} [0-9]{4})\s*--\s*"
    r"(?P<end>[A-Z][a-z]{2} [0-9]{4})\s*"
)
_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
_LIQUIDITY_RECIPE = "official-whitespace-month-end-raw-plus-paper-lt-v1"
_DECILES_RECIPE = "official-whitespace-header-range-month-end-decimal-v1"
_MISSING_SENTINELS = frozenset({-99.0, -99.99, -999.0})
_LIQUIDITY_START = pd.Period("1962-08", freq="M")
_TRADED_LIQUIDITY_START = pd.Period("1968-01", freq="M")


class _HttpMetadata(TypedDict):
    resolved_url: str
    retrieved_at: str
    source_as_of: str
    http_status: str
    http_etag: str
    http_content_type: str
    http_content_length: str
    http_cache_control: str


def _source_as_of(last_modified: str | None) -> str:
    if last_modified is None:
        return "unreported"
    try:
        parsed = parsedate_to_datetime(last_modified)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Pastor-Stambaugh download returned an invalid Last-Modified header"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _validate_official_url(url: str, *, kind: Literal["liquidity", "deciles"]) -> None:
    parsed = urlsplit(url)
    filename = parsed.path.rsplit("/", 1)[-1]
    directory = parsed.path.rpartition("/")[0] + "/"
    expected = _LIQUIDITY_FILENAME if kind == "liquidity" else _DECILES_FILENAME
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{kind} URL must be an official Chicago Booth author-data URL") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != _OFFICIAL_HOST
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or directory != _OFFICIAL_DIRECTORY
        or expected.fullmatch(filename) is None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{kind} URL must be an official Chicago Booth author-data URL")


def _header(headers: object, name: str) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Pastor-Stambaugh download returned a non-text {name} header")
    return value.strip()


def _download_official(
    *,
    url: str,
    kind: Literal["liquidity", "deciles"],
    timeout: float = 30.0,
) -> tuple[bytes, _HttpMetadata]:
    """Fetch one trusted Booth file into memory and retain an allowlist of response metadata."""
    _validate_official_url(url, kind=kind)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    request = Request(
        url,
        headers={"User-Agent": "numeraire-dataset (public academic data loader)"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            final_url = response.geturl()
            _validate_official_url(final_url, kind=kind)
            getcode = getattr(response, "getcode", None)
            status = getcode() if callable(getcode) else None
            if status is not None and status != 200:
                raise ValueError(f"Pastor-Stambaugh download returned HTTP status {status}")
            content = response.read(_MAX_DOWNLOAD_BYTES + 1)
            headers = response.headers
            last_modified = _header(headers, "Last-Modified")
            etag = _header(headers, "ETag")
            content_type = _header(headers, "Content-Type")
            content_length = _header(headers, "Content-Length")
            cache_control = _header(headers, "Cache-Control")
            retrieved_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    except URLError as exc:
        raise RuntimeError(f"could not download the official Pastor-Stambaugh {kind} file") from exc

    if not content:
        raise ValueError(f"Pastor-Stambaugh {kind} download was empty")
    if len(content) > _MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Pastor-Stambaugh {kind} download exceeded the safety limit")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as exc:
            raise ValueError(
                "Pastor-Stambaugh download returned an invalid Content-Length header"
            ) from exc
        if declared_length != len(content):
            raise ValueError("Pastor-Stambaugh Content-Length does not match response bytes")

    metadata: _HttpMetadata = {
        "resolved_url": final_url,
        "retrieved_at": retrieved_at,
        "source_as_of": _source_as_of(last_modified),
        "http_status": str(status) if status is not None else "unreported",
        "http_etag": etag or "unreported",
        "http_content_type": content_type or "unreported",
        "http_content_length": content_length or "unreported",
        "http_cache_control": cache_control or "unreported",
    }
    return content, metadata


def _decode(content: bytes, *, kind: str) -> str:
    try:
        return content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Pastor-Stambaugh {kind} file is not valid ASCII text") from exc


def _float(cell: str, *, kind: str) -> float:
    try:
        value = float(cell)
    except ValueError as exc:
        raise ValueError(f"Pastor-Stambaugh {kind} file has a non-numeric value") from exc
    if not np.isfinite(value):
        raise ValueError(f"Pastor-Stambaugh {kind} file has a non-finite value")
    return value


def _assert_complete_months(dates: pd.DatetimeIndex, *, kind: str) -> None:
    if dates.has_duplicates:
        raise ValueError(f"Pastor-Stambaugh {kind} file has duplicate observation dates")
    if not dates.is_monotonic_increasing:
        raise ValueError(f"Pastor-Stambaugh {kind} dates are not increasing")
    expected = pd.date_range(dates[0], dates[-1], freq="ME")
    if not dates.equals(expected):
        raise ValueError(f"Pastor-Stambaugh {kind} dates are not consecutive months")


def _parse_liquidity(content: bytes) -> pd.DataFrame:
    lines = _decode(content, kind="liquidity").splitlines()
    title_matches = [match for line in lines if (match := _LIQUIDITY_TITLE.fullmatch(line.strip()))]
    column_header = [
        line
        for line in lines
        if line.strip().startswith("% Month")
        and "Agg Liq." in line
        and "Innov Liq" in line
        and "Traded Liq" in line
    ]
    if len(title_matches) != 1 or len(column_header) != 1:
        raise ValueError("Pastor-Stambaugh liquidity file has an unexpected author header")

    records: list[tuple[pd.Timestamp, float, float, float]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        cells = stripped.split()
        if len(cells) != 4 or _YYYYMM.fullmatch(cells[0]) is None:
            raise ValueError("Pastor-Stambaugh liquidity file has a malformed data row")
        try:
            period = pd.Period(cells[0], freq="M")
        except ValueError as exc:
            raise ValueError(f"invalid Pastor-Stambaugh liquidity month {cells[0]!r}") from exc
        aggregate = _float(cells[1], kind="liquidity")
        innovation = _float(cells[2], kind="liquidity")
        traded_source = _float(cells[3], kind="liquidity")
        if aggregate in _MISSING_SENTINELS or innovation in _MISSING_SENTINELS:
            raise ValueError("Pastor-Stambaugh liquidity file has a missing core series value")
        if period < _TRADED_LIQUIDITY_START:
            if traded_source != -99.0:
                raise ValueError(
                    "Pastor-Stambaugh traded liquidity must be -99 before January 1968"
                )
            traded = np.nan
        else:
            if traded_source in _MISSING_SENTINELS:
                raise ValueError(
                    "Pastor-Stambaugh traded liquidity must be observed from January 1968"
                )
            traded = traded_source
        records.append((period.to_timestamp("M"), aggregate, innovation, traded))

    if not records:
        raise ValueError("Pastor-Stambaugh liquidity file contains no observations")
    frame = pd.DataFrame(records, columns=["date", "agg_liq", "innov_liq", "traded_liq"])
    _assert_complete_months(pd.DatetimeIndex(frame["date"]), kind="liquidity")
    if pd.Timestamp(frame["date"].iloc[0]) != _LIQUIDITY_START.to_timestamp("M"):
        raise ValueError("Pastor-Stambaugh liquidity rows must begin in August 1962")
    title_month = title_matches[0].group("month").title()
    title_end = _header_period(f"{title_month} {title_matches[0].group('year')}")
    if pd.Timestamp(frame["date"].iloc[-1]) != title_end.to_timestamp("M"):
        raise ValueError("Pastor-Stambaugh liquidity rows do not end at the title's terminal month")
    # Preserve the downloaded series verbatim and expose the explicit /100 contract used by the
    # paper-reproduction integration under the exact feature name expected by the zoo.
    frame.insert(3, "liquidity_innovation", frame["innov_liq"] / 100.0)
    return frame


def _header_period(label: str) -> pd.Period:
    month_label, year_label = label.split()
    try:
        month = _MONTHS[month_label]
        year = int(year_label)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid Pastor-Stambaugh decile range month {label!r}") from exc
    return pd.Period(year=year, month=month, freq="M")


def _parse_deciles(content: bytes) -> pd.DataFrame:
    lines = _decode(content, kind="historical-beta deciles").splitlines()
    range_matches = [match for line in lines if (match := _DECILE_RANGE.fullmatch(line.strip()))]
    expected_header = [str(decile) for decile in range(1, 11)] + ["10-1"]
    column_headers = [
        line
        for line in lines
        if line.strip().startswith("%") and line.strip()[1:].split() == expected_header
    ]
    if len(range_matches) != 1 or len(column_headers) != 1:
        raise ValueError("Pastor-Stambaugh decile file has an unexpected author header")
    start = _header_period(range_matches[0].group("start"))
    end = _header_period(range_matches[0].group("end"))
    if start > end:
        raise ValueError("Pastor-Stambaugh decile header has a reversed date range")

    rows: list[list[float]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        cells = stripped.split()
        if len(cells) != 11:
            raise ValueError("Pastor-Stambaugh decile file has a malformed data row")
        values = [_float(cell, kind="historical-beta decile") for cell in cells]
        if any(value in _MISSING_SENTINELS for value in values):
            raise ValueError("Pastor-Stambaugh decile file contains a missing-data sentinel")
        rows.append(values)

    dates = pd.date_range(start.to_timestamp("M"), end.to_timestamp("M"), freq="ME")
    if len(rows) != len(dates):
        raise ValueError("Pastor-Stambaugh decile row count does not match its header date range")
    if not rows:
        raise ValueError("Pastor-Stambaugh decile file contains no observations")
    values = np.asarray(rows, dtype=np.float64)
    # The supplied 10-1 column is authoritative. Validate its arithmetic while allowing one unit in
    # the file's eighth-decimal independent rounding.
    if not np.allclose(values[:, -1], values[:, 9] - values[:, 0], rtol=0.0, atol=1.1e-8):
        raise ValueError(
            "Pastor-Stambaugh decile 10-1 return is inconsistent with deciles 10 and 1"
        )
    columns = [f"decile_{decile}" for decile in range(1, 11)] + ["traded_liq"]
    frame = pd.DataFrame(values, columns=columns)
    frame.insert(0, "date", dates)
    _assert_complete_months(pd.DatetimeIndex(frame["date"]), kind="historical-beta decile")
    return frame


def _date_bound(value: str | None, *, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        bound = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a valid date") from exc
    if pd.isna(bound):
        raise ValueError(f"{name} is not a valid date")
    if bound.tz is not None:
        raise ValueError(f"{name} must be timezone-naive")
    return bound.normalize()


def _select(
    frame: pd.DataFrame,
    *,
    start_date: str | None,
    end_date: str | None,
    kind: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    start = _date_bound(start_date, name="start_date")
    end = _date_bound(end_date, name="end_date")
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must not be after end_date")
    mask = pd.Series(True, index=frame.index)
    if start is not None:
        mask &= frame["date"].ge(start)
    if end is not None:
        mask &= frame["date"].le(end)
    selected = frame.loc[mask].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"no Pastor-Stambaugh {kind} observations in the requested date range")
    selection = {
        "requested_start_date": start.date().isoformat() if start is not None else "unbounded",
        "requested_end_date": end.date().isoformat() if end is not None else "unbounded",
        "selected_start_date": pd.Timestamp(selected["date"].iloc[0]).date().isoformat(),
        "selected_end_date": pd.Timestamp(selected["date"].iloc[-1]).date().isoformat(),
        "selected_rows": str(len(selected)),
    }
    return selected, selection


def _validate_filename_years(frame: pd.DataFrame, *, url: str, kind: str) -> None:
    filename = urlsplit(url).path.rsplit("/", 1)[-1]
    match = _FILENAME_YEARS.fullmatch(filename)
    if match is None:  # guarded by _validate_official_url; keep this check local and explicit
        raise ValueError(f"Pastor-Stambaugh {kind} URL has no year range")
    first = pd.Timestamp(frame["date"].iloc[0])
    last = pd.Timestamp(frame["date"].iloc[-1])
    if first.year != int(match.group("start")) or last.year != int(match.group("end")):
        raise ValueError(f"Pastor-Stambaugh {kind} rows do not match the URL's year range")


def _provenance(
    *,
    content: bytes,
    metadata: _HttpMetadata,
    url: str,
    dataset: str,
    recipe: str,
    unit_contract: str,
    selection: dict[str, str],
) -> dict[str, str]:
    content_sha256 = hashlib.sha256(content).hexdigest()
    vintage = f"pastor-stambaugh:{dataset}@sha256:{content_sha256}/recipe:{recipe}"
    provenance = {
        "backend": "pastor-stambaugh-direct",
        "dataset": dataset,
        "download_url": url,
        "content_sha256": content_sha256,
        "recipe": recipe,
        "unit_contract": unit_contract,
        "vintage_semantics": "latest_revised_snapshot_non_pit",
        "availability_semantics": "reference_month_available_no_earlier_than_month_end",
        "data_vintage": vintage,
    }
    provenance.update({key: str(value) for key, value in metadata.items()})
    provenance.update(selection)
    return provenance


def load_liquidity(
    *,
    start_date: str | None,
    end_date: str | None,
    url: str,
    timeout: float,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and parse the official aggregate-liquidity snapshot without persisting it."""
    content, metadata = _download_official(url=url, kind="liquidity", timeout=timeout)
    frame = _parse_liquidity(content)
    _validate_filename_years(frame, url=url, kind="liquidity")
    selected, selection = _select(
        frame,
        start_date=start_date,
        end_date=end_date,
        kind="liquidity",
    )
    provenance = _provenance(
        content=content,
        metadata=metadata,
        url=url,
        dataset="aggregate-liquidity",
        recipe=_LIQUIDITY_RECIPE,
        unit_contract=(
            "agg_liq=author_raw;innov_liq=author_raw;"
            "liquidity_innovation=innov_liq/100;traded_liq=decimal_return"
        ),
        selection=selection,
    )
    return selected, provenance


def load_historical_beta_portfolios(
    *,
    start_date: str | None,
    end_date: str | None,
    url: str,
    timeout: float,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and parse official historical-beta deciles without persisting source bytes."""
    content, metadata = _download_official(url=url, kind="deciles", timeout=timeout)
    frame = _parse_deciles(content)
    _validate_filename_years(frame, url=url, kind="historical-beta decile")
    selected, selection = _select(
        frame,
        start_date=start_date,
        end_date=end_date,
        kind="historical-beta decile",
    )
    provenance = _provenance(
        content=content,
        metadata=metadata,
        url=url,
        dataset="historical-liquidity-beta-deciles",
        recipe=_DECILES_RECIPE,
        unit_contract="decile_1..decile_10=decimal_total_return;traded_liq=decimal_10_minus_1",
        selection=selection,
    )
    return selected, provenance
