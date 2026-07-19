"""Strict in-memory loaders for the frozen Global-q HXZ factor release.

The official CSV URLs are mutable carriers without a stated redistribution licence.  This module
therefore downloads only into memory, requires the byte identity of the 2025-02-16 release, and
never caches or writes the response.  Public wrappers live in :mod:`numeraire_dataset.sources`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from typing import Any, TypedDict
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
import pandas as pd

HXZ_Q4_FACTOR_COLUMNS = ("mkt_excess", "me", "ia", "roe")
"""Factor columns in the original Hou--Xue--Zhang (2015) q-factor model."""

_Q5_FACTORS_URL = "https://global-q.org/uploads/1/2/2/6/122679606/q5_factors_monthly_2024.csv"
_Q_FACTOR_LEGS_URL = (
    "https://global-q.org/uploads/1/2/2/6/122679606/benportf_me_ia_roe_monthly_2024.csv"
)
_OFFICIAL_HOST = "global-q.org"
_RELEASE_DATE = "2025-02-16"
_MAX_DOWNLOAD_BYTES = 1_000_000
_FACTOR_RECIPE = "official-q5-fixed-release-month-end-q4-select-percent-to-decimal-v1"
_LEGS_RECIPE = "official-2x3x3-fixed-release-month-end-percent-to-decimal-v1"
_FACTOR_HEADER = ("year", "month", "R_F", "R_MKT", "R_ME", "R_IA", "R_ROE", "R_EG")
_LEGS_HEADER = (
    "year",
    "month",
    "rank_ME",
    "rank_IA",
    "rank_ROE",
    "nstocks",
    "ret_vw",
    "retx_vw",
)
_FIRST_PERIOD = pd.Period("1967-01", freq="M")
_LAST_PERIOD = pd.Period("2024-12", freq="M")
_EXPECTED_PERIODS = pd.period_range(_FIRST_PERIOD, _LAST_PERIOD, freq="M")
_UNSIGNED_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)")


@dataclass(frozen=True)
class _Release:
    dataset: str
    url: str
    content_sha256: str
    byte_count: int
    line_count: int
    data_rows: int
    recipe: str


_FACTOR_RELEASE = _Release(
    dataset="hxz-q5-factors-monthly-2024",
    url=_Q5_FACTORS_URL,
    content_sha256="d2ec0d2e22bc0e94d3e10f4daa6c748303914046fd3ff97b8eaeee825d9639d1",
    byte_count=36_487,
    line_count=697,
    data_rows=696,
    recipe=_FACTOR_RECIPE,
)
_LEGS_RELEASE = _Release(
    dataset="hxz-size-ia-roe-2x3x3-monthly-2024",
    url=_Q_FACTOR_LEGS_URL,
    content_sha256="8c1037c8a11e601a452c790881e67cc94c6486846064ca6f58c8c5a629b4f991",
    byte_count=410_871,
    line_count=12_529,
    data_rows=12_528,
    recipe=_LEGS_RECIPE,
)


class _HttpMetadata(TypedDict):
    resolved_url: str
    retrieved_at: str
    http_status: str
    http_content_type: str
    http_content_length: str


def _validate_global_q_url(url: str) -> None:
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Global-q download resolved to an untrusted URL") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != _OFFICIAL_HOST
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Global-q download resolved to an untrusted URL {url!r}")


def _header(headers: object, name: str) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Global-q download returned a non-text {name} header")
    return value.strip()


class _OfficialRedirectHandler(HTTPRedirectHandler):
    """Reject an untrusted redirect before urllib sends the next HTTP request."""

    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        _validate_global_q_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_official(request: Request, *, timeout: float) -> Any:
    """Open one request with hop-by-hop redirect validation."""
    return build_opener(_OfficialRedirectHandler()).open(request, timeout=timeout)


def _download_official(
    release: _Release,
    *,
    timeout: float,
) -> tuple[bytes, _HttpMetadata]:
    """Fetch a fixed official URL into memory and retain only allowlisted HTTP metadata."""
    _validate_global_q_url(release.url)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    request = Request(
        release.url,
        headers={"User-Agent": "numeraire-dataset (public academic data loader)"},
    )
    try:
        with _open_official(request, timeout=timeout) as response:
            resolved_url = response.geturl()
            _validate_global_q_url(resolved_url)
            getcode = getattr(response, "getcode", None)
            status = getcode() if callable(getcode) else None
            if status is not None and status != 200:
                raise ValueError(f"Global-q download returned HTTP status {status}")
            content = response.read(_MAX_DOWNLOAD_BYTES + 1)
            headers = response.headers
            content_type = _header(headers, "Content-Type")
            content_length = _header(headers, "Content-Length")
            retrieved_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    # urllib normally wraps transport failures in ``URLError``, an ``OSError`` subclass,
    # but socket timeouts and response-body failures can surface directly as ``TimeoutError`` /
    # ``OSError`` or ``HTTPException`` depending on the handler and failure stage.  Normalize all
    # transport-layer failures so report runners can distinguish an unavailable public source from
    # a malformed or drifted release (the latter deliberately remain ``ValueError`` above/below).
    except (OSError, HTTPException) as exc:
        raise RuntimeError(
            f"could not download the official Global-q {release.dataset} file"
        ) from exc

    if not content:
        raise ValueError(f"Global-q {release.dataset} download was empty")
    if len(content) > _MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Global-q {release.dataset} download exceeded the safety limit")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as exc:
            raise ValueError("Global-q download returned an invalid Content-Length header") from exc
        if declared_length != len(content):
            raise ValueError("Global-q Content-Length does not match response bytes")

    return content, {
        "resolved_url": resolved_url,
        "retrieved_at": retrieved_at,
        "http_status": str(status) if status is not None else "unreported",
        "http_content_type": content_type or "unreported",
        "http_content_length": content_length or "unreported",
    }


def _validate_release(content: bytes, release: _Release) -> None:
    if len(content) != release.byte_count:
        raise ValueError(
            f"Global-q {release.dataset} does not match the frozen {_RELEASE_DATE} byte count"
        )
    if len(content.splitlines()) != release.line_count:
        raise ValueError(
            f"Global-q {release.dataset} does not match the frozen {_RELEASE_DATE} line count"
        )
    digest = hashlib.sha256(content).hexdigest()
    if digest != release.content_sha256:
        raise ValueError(
            f"Global-q {release.dataset} SHA-256 does not match the frozen {_RELEASE_DATE} release"
        )


def _rows(content: bytes, *, dataset: str) -> list[list[str]]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Global-q {dataset} is not valid UTF-8") from exc
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if any(not row for row in rows):
        raise ValueError(f"Global-q {dataset} contains a blank CSV row")
    return rows


def _integer(cell: str, *, field: str, dataset: str) -> int:
    if _UNSIGNED_INTEGER.fullmatch(cell) is None:
        raise ValueError(f"Global-q {dataset} has a non-integer {field}")
    return int(cell)


def _finite_float(cell: str, *, field: str, dataset: str) -> float:
    if not cell or cell != cell.strip():
        raise ValueError(f"Global-q {dataset} has a malformed {field}")
    try:
        value = float(cell)
    except ValueError as exc:
        raise ValueError(f"Global-q {dataset} has a non-numeric {field}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Global-q {dataset} has a non-finite {field}")
    return value


def _period(year: int, month: int, *, dataset: str) -> pd.Period:
    if year < 1 or not 1 <= month <= 12:
        raise ValueError(f"Global-q {dataset} has an invalid year/month")
    try:
        return pd.Period(year=year, month=month, freq="M")
    except ValueError as exc:
        raise ValueError(f"Global-q {dataset} has an invalid year/month") from exc


def _validate_month_calendar(periods: list[pd.Period], *, dataset: str) -> None:
    observed = pd.PeriodIndex(periods, freq="M")
    if not observed.equals(_EXPECTED_PERIODS):
        raise ValueError(
            f"Global-q {dataset} must contain every month from 1967-01 through 2024-12 exactly once"
        )


def _parse_factors(content: bytes, release: _Release) -> pd.DataFrame:
    rows = _rows(content, dataset=release.dataset)
    if tuple(rows[0]) != _FACTOR_HEADER:
        raise ValueError(f"Global-q {release.dataset} has an unexpected q5 header")
    if len(rows) - 1 != release.data_rows:
        raise ValueError(f"Global-q {release.dataset} has an unexpected data-row count")

    periods: list[pd.Period] = []
    values: list[tuple[float, float, float, float, float]] = []
    for row in rows[1:]:
        if len(row) != len(_FACTOR_HEADER):
            raise ValueError(f"Global-q {release.dataset} has a malformed q5 row")
        year = _integer(row[0], field="year", dataset=release.dataset)
        month = _integer(row[1], field="month", dataset=release.dataset)
        periods.append(_period(year, month, dataset=release.dataset))
        source_values = tuple(
            _finite_float(cell, field=field, dataset=release.dataset)
            for field, cell in zip(_FACTOR_HEADER[2:], row[2:], strict=True)
        )
        # Parse and validate R_EG as part of the q5 envelope, but deliberately do not expose it in
        # the original HXZ (2015) q4 surface.
        risk_free, market, me, ia, roe, _expected_growth = source_values
        values.append((risk_free / 100.0, market / 100.0, me / 100.0, ia / 100.0, roe / 100.0))

    _validate_month_calendar(periods, dataset=release.dataset)
    frame = pd.DataFrame(
        values,
        columns=["risk_free", *HXZ_Q4_FACTOR_COLUMNS],
    )
    frame.insert(0, "date", [period.to_timestamp("M") for period in periods])
    if not np.isfinite(frame.loc[:, ["risk_free", *HXZ_Q4_FACTOR_COLUMNS]].to_numpy()).all():
        raise ValueError(f"Global-q {release.dataset} has non-finite decimal returns")
    return frame


def _parse_legs(content: bytes, release: _Release) -> pd.DataFrame:
    rows = _rows(content, dataset=release.dataset)
    if tuple(rows[0]) != _LEGS_HEADER:
        raise ValueError(f"Global-q {release.dataset} has an unexpected 2x3x3 header")
    if len(rows) - 1 != release.data_rows:
        raise ValueError(f"Global-q {release.dataset} has an unexpected data-row count")

    records: list[tuple[pd.Timestamp, int, int, int, int, float, float]] = []
    for row in rows[1:]:
        if len(row) != len(_LEGS_HEADER):
            raise ValueError(f"Global-q {release.dataset} has a malformed 2x3x3 row")
        year = _integer(row[0], field="year", dataset=release.dataset)
        month = _integer(row[1], field="month", dataset=release.dataset)
        period = _period(year, month, dataset=release.dataset)
        rank_me = _integer(row[2], field="rank_ME", dataset=release.dataset)
        rank_ia = _integer(row[3], field="rank_IA", dataset=release.dataset)
        rank_roe = _integer(row[4], field="rank_ROE", dataset=release.dataset)
        nstocks = _integer(row[5], field="nstocks", dataset=release.dataset)
        ret_vw = _finite_float(row[6], field="ret_vw", dataset=release.dataset)
        retx_vw = _finite_float(row[7], field="retx_vw", dataset=release.dataset)
        if rank_me not in {1, 2} or rank_ia not in {1, 2, 3} or rank_roe not in {1, 2, 3}:
            raise ValueError(f"Global-q {release.dataset} has a rank outside the 2x3x3 grid")
        if nstocks <= 0:
            raise ValueError(f"Global-q {release.dataset} requires nstocks > 0 in every cell")
        records.append(
            (
                period.to_timestamp("M"),
                rank_me,
                rank_ia,
                rank_roe,
                nstocks,
                ret_vw / 100.0,
                retx_vw / 100.0,
            )
        )

    frame = pd.DataFrame(
        records,
        columns=["date", "rank_me", "rank_ia", "rank_roe", "nstocks", "ret_vw", "retx_vw"],
    )
    key_columns = ["date", "rank_me", "rank_ia", "rank_roe"]
    if frame.duplicated(key_columns).any():
        raise ValueError(f"Global-q {release.dataset} has a duplicate month/rank key")

    unique_periods = (
        pd.PeriodIndex(pd.DatetimeIndex(frame["date"]), freq="M").unique().sort_values()
    )
    if not unique_periods.equals(_EXPECTED_PERIODS):
        raise ValueError(
            f"Global-q {release.dataset} must cover every month from 1967-01 through 2024-12"
        )
    expected_grid = {(me, ia, roe) for me in (1, 2) for ia in (1, 2, 3) for roe in (1, 2, 3)}
    for _date, group in frame.groupby("date", sort=False):
        observed_grid = set(
            group.loc[:, ["rank_me", "rank_ia", "rank_roe"]].itertuples(index=False, name=None)
        )
        if observed_grid != expected_grid:
            label = pd.DatetimeIndex(group["date"])[0].date().isoformat()
            raise ValueError(f"Global-q {release.dataset} has an incomplete 2x3x3 grid at {label}")
    if not np.isfinite(frame.loc[:, ["ret_vw", "retx_vw"]].to_numpy()).all():
        raise ValueError(f"Global-q {release.dataset} has non-finite decimal returns")
    return frame.sort_values(key_columns).reset_index(drop=True)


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
    dataset: str,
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
        raise ValueError(f"no Global-q {dataset} observations in the requested date range")
    selected_dates = pd.DatetimeIndex(selected["date"])
    selection = {
        "requested_start_date": start.date().isoformat() if start is not None else "unbounded",
        "requested_end_date": end.date().isoformat() if end is not None else "unbounded",
        "selected_start_date": selected_dates.min().date().isoformat(),
        "selected_end_date": selected_dates.max().date().isoformat(),
        "selected_rows": str(len(selected)),
        "selected_months": str(selected_dates.nunique()),
    }
    return selected, selection


def _provenance(
    *,
    release: _Release,
    metadata: _HttpMetadata,
    selection: dict[str, str],
    source_carrier: str,
    unit_contract: str,
    excluded_source_columns: str,
) -> dict[str, str]:
    vintage = (
        f"global-q:{release.dataset}@release:{_RELEASE_DATE}/"
        f"sha256:{release.content_sha256}/recipe:{release.recipe}"
    )
    provenance = {
        "backend": "global-q-direct",
        "dataset": release.dataset,
        "download_url": release.url,
        "release": _RELEASE_DATE,
        "content_sha256": release.content_sha256,
        "content_bytes": str(release.byte_count),
        "content_lines": str(release.line_count),
        "recipe": release.recipe,
        "full_rows": str(release.data_rows),
        "full_start_date": _FIRST_PERIOD.to_timestamp("M").date().isoformat(),
        "full_end_date": _LAST_PERIOD.to_timestamp("M").date().isoformat(),
        "source_unit": "percent",
        "output_unit": "decimal_return",
        "unit_contract": unit_contract,
        "source_carrier": source_carrier,
        "selected_model": "HXZ-2015-original-q4",
        "excluded_source_columns": excluded_source_columns,
        "redistributable": "false",
        "vintage_semantics": "frozen_official_snapshot_non_pit",
        "availability_semantics": "reference_month_available_no_earlier_than_month_end",
        "data_vintage": vintage,
    }
    provenance.update({key: str(value) for key, value in metadata.items()})
    provenance.update(selection)
    return provenance


def load_q4_factors(
    *,
    start_date: str | None,
    end_date: str | None,
    timeout: float,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and parse the fixed official q5 carrier, exposing only original q4 factors."""
    release = _FACTOR_RELEASE
    content, metadata = _download_official(release, timeout=timeout)
    _validate_release(content, release)
    frame = _parse_factors(content, release)
    selected, selection = _select(
        frame,
        start_date=start_date,
        end_date=end_date,
        dataset=release.dataset,
    )
    provenance = _provenance(
        release=release,
        metadata=metadata,
        selection=selection,
        source_carrier="q5",
        unit_contract=("R_F,R_MKT,R_ME,R_IA,R_ROE=source_percent/100;R_EG=validated_but_excluded"),
        excluded_source_columns="R_EG",
    )
    return selected, provenance


def load_q_factor_legs(
    *,
    start_date: str | None,
    end_date: str | None,
    timeout: float,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and parse the fixed official 2x3x3 size/investment/profitability portfolios."""
    release = _LEGS_RELEASE
    content, metadata = _download_official(release, timeout=timeout)
    _validate_release(content, release)
    frame = _parse_legs(content, release)
    selected, selection = _select(
        frame,
        start_date=start_date,
        end_date=end_date,
        dataset=release.dataset,
    )
    provenance = _provenance(
        release=release,
        metadata=metadata,
        selection=selection,
        source_carrier="2x3x3-size-ia-roe-portfolios",
        unit_contract="ret_vw,retx_vw=source_percent/100;nstocks=count;ranks=ordinal",
        excluded_source_columns="none",
    )
    return selected, provenance
