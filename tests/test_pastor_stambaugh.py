"""Offline byte-level tests for the official Pastor--Stambaugh author files."""

from __future__ import annotations

import hashlib
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset import _pastor_stambaugh
from numeraire_dataset.sources import (
    PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL,
    PASTOR_STAMBAUGH_LIQUIDITY_URL,
    frame_data_vintage,
    frame_provenance,
    load_pastor_stambaugh_historical_beta_portfolios,
    load_pastor_stambaugh_liquidity,
)

_AUTHOR_DIRECTORY = "https://faculty.chicagobooth.edu/-/media/faculty/lubos-pastor/data/"
_SYNTHETIC_LIQUIDITY_URL = f"{_AUTHOR_DIRECTORY}liq_data_1962_1968.txt"
_SYNTHETIC_DECILES_URL = f"{_AUTHOR_DIRECTORY}liq_vw_hist_deciles_1968_1968.txt"


def _default_liquidity_rows() -> list[str]:
    rows = [
        f"{period.strftime('%Y%m')}\t-0.02000000\t 0.05000000\t-99"
        for period in pd.period_range("1962-08", "1967-12", freq="M")
    ]
    rows.extend(
        [
            "196801\t 0.03000000\t 0.06000000\t 0.09000000",
            "196802\t 0.01000000\t-0.04000000\t 0.09000000",
        ]
    )
    return rows


def _liquidity_payload(*, rows: list[str] | None = None, terminal: str = "FEB 1968") -> bytes:
    observations = rows if rows is not None else _default_liquidity_rows()
    lines = [
        f"% LIQUIDITY FACTORS OF PASTOR AND STAMBAUGH (JPE 2003) UPDATED THROUGH {terminal}",
        "% Column 1: Month",
        "% Column 2: Levels of aggregated liquidity (Figure 1 in the paper)",
        "% Column 3: Innovations in aggregated liquidity (non-traded liquidity factor)",
        "% Column 4: Traded liquidity factor (LIQ_V, 10-1 portfolio return)",
        "%",
        "% Month\tAgg Liq.\tInnov Liq (eq8)\tTraded Liq (LIQ_V)",
        *observations,
        "",
    ]
    return "\r\n".join(lines).encode("ascii")


def _liquidity_payload_replacing(index: int, row: str) -> bytes:
    rows = _default_liquidity_rows()
    rows[index] = row
    return _liquidity_payload(rows=rows)


def _liquidity_payload_with_pre1968_observed() -> bytes:
    rows = _default_liquidity_rows()
    rows[:65] = [row.rsplit("\t", 1)[0] + "\t 0.01000000" for row in rows[:65]]
    return _liquidity_payload(rows=rows)


def _decile_row(offset: float) -> str:
    deciles = np.arange(1, 11, dtype=np.float64) / 100.0 + offset
    values = [*deciles, deciles[-1] - deciles[0]]
    return "\t".join(f"{value:.8f}" for value in values)


def _decile_payload(
    *, rows: list[str] | None = None, date_range: str = "Jan 1968 -- Mar 1968"
) -> bytes:
    observations = rows or [_decile_row(0.0), _decile_row(-0.02), _decile_row(0.01)]
    lines = [
        "% VW returns of portfolios sorted on historical liquidity betas, " + date_range,
        "% 1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t10-1",
        *observations,
        "",
    ]
    return "\r\n".join(lines).encode("ascii")


def _metadata(url: str, payload: bytes, *, source_as_of: str = "2026-05-26T14:15:07Z") -> Any:
    return {
        "resolved_url": url,
        "retrieved_at": "2026-07-18T12:00:00Z",
        "source_as_of": source_as_of,
        "http_status": "200",
        "http_etag": "unreported",
        "http_content_type": "text/plain",
        "http_content_length": str(len(payload)),
        "http_cache_control": "private, max-age=604800",
    }


def test_liquidity_parser_preserves_raw_and_exposes_paper_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _liquidity_payload()

    def _download(**_: object) -> tuple[bytes, Any]:
        return payload, _metadata(_SYNTHETIC_LIQUIDITY_URL, payload)

    monkeypatch.setattr(_pastor_stambaugh, "_download_official", _download)
    frame = load_pastor_stambaugh_liquidity(url=_SYNTHETIC_LIQUIDITY_URL)

    assert frame.columns.tolist() == [
        "date",
        "agg_liq",
        "innov_liq",
        "liquidity_innovation",
        "traded_liq",
    ]
    assert len(frame) == 67
    assert (
        frame["date"].iloc[[0, -1]].tolist()
        == pd.to_datetime(["1962-08-31", "1968-02-29"]).tolist()
    )
    assert frame.loc[:64, "traded_liq"].isna().all()
    assert frame.loc[65:, "traded_liq"].notna().all()
    np.testing.assert_allclose(frame["innov_liq"].tail(2), [0.06, -0.04])
    np.testing.assert_allclose(frame["liquidity_innovation"].tail(2), [0.0006, -0.0004])

    provenance = frame_provenance(frame)
    digest = hashlib.sha256(payload).hexdigest()
    assert provenance["download_url"] == _SYNTHETIC_LIQUIDITY_URL
    assert provenance["content_sha256"] == digest
    assert provenance["unit_contract"].startswith("agg_liq=author_raw")
    assert provenance["vintage_semantics"] == "latest_revised_snapshot_non_pit"
    assert provenance["availability_semantics"].endswith("month_end")
    assert frame_data_vintage(frame) == (
        "pastor-stambaugh:aggregate-liquidity@"
        f"sha256:{digest}/recipe:official-whitespace-month-end-raw-plus-paper-lt-v1"
    )


def test_liquidity_slice_is_inclusive_and_auditable(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _liquidity_payload()
    monkeypatch.setattr(
        _pastor_stambaugh,
        "_download_official",
        lambda **_: (payload, _metadata(_SYNTHETIC_LIQUIDITY_URL, payload)),
    )

    frame = load_pastor_stambaugh_liquidity(
        start_date="1968-01-15",
        end_date="1968-02-29",
        url=_SYNTHETIC_LIQUIDITY_URL,
    )

    assert frame["date"].tolist() == pd.to_datetime(["1968-01-31", "1968-02-29"]).tolist()
    provenance = frame_provenance(frame)
    assert provenance["requested_start_date"] == "1968-01-15"
    assert provenance["requested_end_date"] == "1968-02-29"
    assert provenance["selected_start_date"] == "1968-01-31"
    assert provenance["selected_end_date"] == "1968-02-29"
    assert provenance["selected_rows"] == "2"


def test_historical_beta_parser_builds_dates_and_keeps_official_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _decile_payload()
    monkeypatch.setattr(
        _pastor_stambaugh,
        "_download_official",
        lambda **_: (payload, _metadata(_SYNTHETIC_DECILES_URL, payload)),
    )

    frame = load_pastor_stambaugh_historical_beta_portfolios(url=_SYNTHETIC_DECILES_URL)

    assert frame.columns.tolist() == [
        "date",
        *[f"decile_{decile}" for decile in range(1, 11)],
        "traded_liq",
    ]
    assert frame["date"].tolist() == pd.date_range("1968-01-31", periods=3, freq="ME").tolist()
    np.testing.assert_allclose(frame["traded_liq"], 0.09)
    np.testing.assert_allclose(frame["traded_liq"], frame["decile_10"] - frame["decile_1"])
    provenance = frame_provenance(frame)
    assert provenance["unit_contract"] == (
        "decile_1..decile_10=decimal_total_return;traded_liq=decimal_10_minus_1"
    )
    assert provenance["selected_rows"] == "3"
    assert hashlib.sha256(payload).hexdigest() in frame_data_vintage(frame)


def test_download_uses_only_trusted_url_and_allowlisted_http_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _liquidity_payload()
    calls: list[tuple[str, float]] = []

    class _Response:
        headers: ClassVar[dict[str, str]] = {
            "Last-Modified": "Tue, 26 May 2026 14:15:07 GMT",
            "Content-Type": "text/plain",
            "Content-Length": str(len(payload)),
            "Cache-Control": "private, max-age=604800",
            "Set-Cookie": "must-not-enter-provenance=secret",
        }

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def geturl(self) -> str:
            return PASTOR_STAMBAUGH_LIQUIDITY_URL

        def getcode(self) -> int:
            return 200

        def read(self, limit: int) -> bytes:
            assert limit > len(payload)
            return payload

    def _urlopen(request: Any, *, timeout: float) -> _Response:
        calls.append((request.full_url, timeout))
        return _Response()

    monkeypatch.setattr(_pastor_stambaugh, "urlopen", _urlopen)
    content, metadata = _pastor_stambaugh._download_official(
        url=PASTOR_STAMBAUGH_LIQUIDITY_URL,
        kind="liquidity",
        timeout=4.0,
    )

    assert content == payload
    assert calls == [(PASTOR_STAMBAUGH_LIQUIDITY_URL, 4.0)]
    assert metadata["source_as_of"] == "2026-05-26T14:15:07Z"
    assert metadata["http_content_length"] == str(len(payload))
    assert metadata["http_etag"] == "unreported"
    assert "cookie" not in " ".join(metadata).casefold()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _liquidity_payload(
                rows=[
                    "196712 -0.02 0.05 -99",
                    "196802 0.01 -0.04 0.09",
                ]
            ),
            "not consecutive months",
        ),
        (
            _liquidity_payload(
                rows=[
                    "196801 0.03 0.06 0.09",
                    "196801 0.01 -0.04 0.09",
                ]
            ),
            "duplicate observation dates",
        ),
        (
            _liquidity_payload(
                rows=[
                    "196801 0.03 0.06 0.09",
                    "196802 0.01 -0.04 -99",
                ]
            ),
            "must be observed from January 1968",
        ),
        (
            _liquidity_payload_with_pre1968_observed(),
            "must be -99 before January 1968",
        ),
        (
            _liquidity_payload_replacing(65, "196801 0.03 0.06 -99"),
            "must be observed from January 1968",
        ),
        (
            _liquidity_payload(rows=_default_liquidity_rows()[1:]),
            "must begin in August 1962",
        ),
        (
            _liquidity_payload(
                rows=[
                    "196801 -99 0.06 0.09",
                    "196802 0.01 -0.04 0.09",
                ]
            ),
            "missing core series value",
        ),
        (
            _liquidity_payload(rows=["196801 0.03 inf 0.09"], terminal="JAN 1968"),
            "non-finite value",
        ),
        (b"not the author envelope\n", "unexpected author header"),
    ],
)
def test_liquidity_rejects_malformed_author_bytes(payload: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _pastor_stambaugh._parse_liquidity(payload)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_decile_payload(rows=[_decile_row(0.0)]), "row count does not match"),
        (
            _decile_payload(
                rows=[_decile_row(0.0).rsplit("\t", 1)[0] + "\t0.50"],
                date_range="Jan 1968 -- Jan 1968",
            ),
            "10-1 return is inconsistent",
        ),
        (
            _decile_payload(
                rows=["\t".join(["-99", *["0.0"] * 10])],
                date_range="Jan 1968 -- Jan 1968",
            ),
            "missing-data sentinel",
        ),
        (b"% wrong header\n0 0 0\n", "unexpected author header"),
    ],
)
def test_deciles_reject_malformed_author_bytes(payload: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _pastor_stambaugh._parse_deciles(payload)


def test_loaders_reject_bad_bounds_and_non_official_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _liquidity_payload()
    monkeypatch.setattr(
        _pastor_stambaugh,
        "_download_official",
        lambda **_: (payload, _metadata(_SYNTHETIC_LIQUIDITY_URL, payload)),
    )
    with pytest.raises(ValueError, match="start_date must not be after"):
        load_pastor_stambaugh_liquidity(
            start_date="1968-02-01",
            end_date="1968-01-01",
            url=_SYNTHETIC_LIQUIDITY_URL,
        )
    with pytest.raises(ValueError, match="timezone-naive"):
        load_pastor_stambaugh_liquidity(
            start_date="1968-01-01T00:00:00Z",
            url=_SYNTHETIC_LIQUIDITY_URL,
        )
    with pytest.raises(ValueError, match="no Pastor-Stambaugh liquidity observations"):
        load_pastor_stambaugh_liquidity(
            start_date="1999-01-01",
            end_date="1999-12-31",
            url=_SYNTHETIC_LIQUIDITY_URL,
        )

    monkeypatch.undo()
    with pytest.raises(ValueError, match="official Chicago Booth"):
        load_pastor_stambaugh_liquidity(url="https://example.com/liq_data_1962_2025.txt")


def test_data_vintage_depends_on_bytes_not_http_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _liquidity_payload()
    as_of = "2026-05-26T14:15:07Z"

    def _download(**_: object) -> tuple[bytes, Any]:
        return payload, _metadata(_SYNTHETIC_LIQUIDITY_URL, payload, source_as_of=as_of)

    monkeypatch.setattr(_pastor_stambaugh, "_download_official", _download)
    first = load_pastor_stambaugh_liquidity(url=_SYNTHETIC_LIQUIDITY_URL)
    as_of = "2027-01-01T00:00:00Z"
    second = load_pastor_stambaugh_liquidity(url=_SYNTHETIC_LIQUIDITY_URL)
    payload = payload.replace(b"0.03000000", b"0.03100000", 1)
    third = load_pastor_stambaugh_liquidity(url=_SYNTHETIC_LIQUIDITY_URL)

    assert frame_data_vintage(first) == frame_data_vintage(second)
    assert frame_provenance(first)["source_as_of"] != frame_provenance(second)["source_as_of"]
    assert frame_data_vintage(second) != frame_data_vintage(third)


@pytest.mark.network
def test_pastor_stambaugh_official_files_live_and_paired() -> None:
    liquidity = load_pastor_stambaugh_liquidity()
    deciles = load_pastor_stambaugh_historical_beta_portfolios()

    assert len(liquidity) == 761
    assert len(deciles) == 696
    assert (
        liquidity["date"].iloc[[0, -1]].tolist()
        == pd.to_datetime(["1962-08-31", "2025-12-31"]).tolist()
    )
    assert (
        deciles["date"].iloc[[0, -1]].tolist()
        == pd.to_datetime(["1968-01-31", "2025-12-31"]).tolist()
    )
    paired = liquidity.loc[:, ["date", "traded_liq"]].merge(
        deciles.loc[:, ["date", "traded_liq"]],
        on="date",
        suffixes=("_aggregate", "_deciles"),
        validate="one_to_one",
    )
    np.testing.assert_array_equal(paired["traded_liq_aggregate"], paired["traded_liq_deciles"])
    assert len(frame_provenance(liquidity)["content_sha256"]) == 64
    assert len(frame_provenance(deciles)["content_sha256"]) == 64
    assert PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL.endswith("1968_2025.txt")
