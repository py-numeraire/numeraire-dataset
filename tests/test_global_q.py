"""Offline byte- and algebra-contract tests for the official Global-q HXZ releases."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from http.client import RemoteDisconnected
from typing import Any, ClassVar
from urllib.request import HTTPRedirectHandler, Request

import numpy as np
import pandas as pd
import pytest

import numeraire_dataset
from numeraire_dataset import _global_q
from numeraire_dataset.sources import (
    HXZ_Q4_FACTOR_COLUMNS,
    frame_data_vintage,
    frame_provenance,
    load_hxz_q4_factors,
    load_hxz_q_factor_legs,
)


def _factor_payload() -> bytes:
    lines = ["year,month,R_F,R_MKT,R_ME,R_IA,R_ROE,R_EG"]
    for index, period in enumerate(pd.period_range("1967-01", "2024-12", freq="M")):
        if index == 0:
            values = (0.3927, 8.1852, 6.8122, -2.9263, 1.8813, -2.5511)
        else:
            values = (
                0.1 + (index % 5) / 100.0,
                ((index % 21) - 10) / 5.0,
                ((index % 13) - 6) / 7.0,
                ((index % 11) - 5) / 8.0,
                ((index % 17) - 8) / 9.0,
                ((index % 19) - 9) / 10.0,
            )
        formatted = ",".join(f"{value:.4f}" for value in values)
        lines.append(f"{period.year},{period.month},{formatted}")
    return ("\n".join(lines) + "\n").encode()


def _legs_payload() -> bytes:
    lines = ["year,month,rank_ME,rank_IA,rank_ROE,nstocks,ret_vw,retx_vw"]
    row_index = 0
    for period in pd.period_range("1967-01", "2024-12", freq="M"):
        for rank_me in (1, 2):
            for rank_ia in (1, 2, 3):
                for rank_roe in (1, 2, 3):
                    if row_index == 0:
                        nstocks, ret_vw, retx_vw = 46, 17.2062, 17.0241
                    else:
                        nstocks = 5 + row_index % 101
                        ret_vw = ((row_index % 41) - 20) / 10.0
                        retx_vw = ret_vw - (row_index % 7) / 100.0
                    lines.append(
                        f"{period.year},{period.month},{rank_me},{rank_ia},{rank_roe},"
                        f"{nstocks},{ret_vw:.4f},{retx_vw:.4f}"
                    )
                    row_index += 1
    return ("\n".join(lines) + "\n").encode()


def _matching_release(release: _global_q._Release, payload: bytes) -> _global_q._Release:
    return replace(
        release,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        byte_count=len(payload),
        line_count=len(payload.splitlines()),
    )


def _metadata(url: str, payload: bytes) -> Any:
    return {
        "resolved_url": url,
        "retrieved_at": "2026-07-19T00:00:00Z",
        "http_status": "200",
        "http_content_type": "text/csv",
        "http_content_length": str(len(payload)),
    }


def _install_factor_payload(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    release = _matching_release(_global_q._FACTOR_RELEASE, payload)
    monkeypatch.setattr(_global_q, "_FACTOR_RELEASE", release)
    monkeypatch.setattr(
        _global_q,
        "_download_official",
        lambda selected, *, timeout: (payload, _metadata(selected.url, payload)),
    )


def _install_legs_payload(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    release = _matching_release(_global_q._LEGS_RELEASE, payload)
    monkeypatch.setattr(_global_q, "_LEGS_RELEASE", release)
    monkeypatch.setattr(
        _global_q,
        "_download_official",
        lambda selected, *, timeout: (payload, _metadata(selected.url, payload)),
    )


def test_frozen_release_identity_constants() -> None:
    factors = _global_q._FACTOR_RELEASE
    legs = _global_q._LEGS_RELEASE

    assert factors.url == (
        "https://global-q.org/uploads/1/2/2/6/122679606/q5_factors_monthly_2024.csv"
    )
    assert factors.content_sha256 == (
        "d2ec0d2e22bc0e94d3e10f4daa6c748303914046fd3ff97b8eaeee825d9639d1"
    )
    assert (factors.byte_count, factors.line_count, factors.data_rows) == (36_487, 697, 696)
    assert legs.url == (
        "https://global-q.org/uploads/1/2/2/6/122679606/benportf_me_ia_roe_monthly_2024.csv"
    )
    assert legs.content_sha256 == (
        "8c1037c8a11e601a452c790881e67cc94c6486846064ca6f58c8c5a629b4f991"
    )
    assert (legs.byte_count, legs.line_count, legs.data_rows) == (410_871, 12_529, 12_528)


def test_q4_loader_selects_original_model_converts_units_and_stamps_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _factor_payload()
    _install_factor_payload(monkeypatch, payload)

    frame = load_hxz_q4_factors()

    assert HXZ_Q4_FACTOR_COLUMNS == ("mkt_excess", "me", "ia", "roe")
    assert numeraire_dataset.HXZ_Q4_FACTOR_COLUMNS is HXZ_Q4_FACTOR_COLUMNS
    assert frame.columns.tolist() == ["date", "risk_free", *HXZ_Q4_FACTOR_COLUMNS]
    assert len(frame) == 696
    assert (
        frame["date"].iloc[[0, -1]].tolist()
        == pd.to_datetime(["1967-01-31", "2024-12-31"]).tolist()
    )
    np.testing.assert_allclose(
        frame.loc[0, ["risk_free", *HXZ_Q4_FACTOR_COLUMNS]].to_numpy(dtype=float),
        [0.003927, 0.081852, 0.068122, -0.029263, 0.018813],
    )
    assert "R_EG" not in frame.columns

    provenance = frame_provenance(frame)
    digest = hashlib.sha256(payload).hexdigest()
    assert provenance["release"] == "2025-02-16"
    assert provenance["content_sha256"] == digest
    assert provenance["full_rows"] == "696"
    assert provenance["selected_rows"] == "696"
    assert provenance["source_unit"] == "percent"
    assert provenance["output_unit"] == "decimal_return"
    assert provenance["source_carrier"] == "q5"
    assert provenance["selected_model"] == "HXZ-2015-original-q4"
    assert provenance["excluded_source_columns"] == "R_EG"
    assert provenance["redistributable"] == "false"
    assert digest in frame_data_vintage(frame)
    assert not any("/Users/" in value or "\\Users\\" in value for value in provenance.values())


def test_leg_loader_requires_complete_grid_and_converts_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _legs_payload()
    _install_legs_payload(monkeypatch, payload)

    frame = load_hxz_q_factor_legs()

    assert frame.columns.tolist() == [
        "date",
        "rank_me",
        "rank_ia",
        "rank_roe",
        "nstocks",
        "ret_vw",
        "retx_vw",
    ]
    assert len(frame) == 12_528
    assert frame["date"].nunique() == 696
    assert frame.groupby("date", sort=False).size().eq(18).all()
    assert not frame.duplicated(["date", "rank_me", "rank_ia", "rank_roe"]).any()
    assert frame["nstocks"].gt(0).all()
    assert frame.loc[0, ["rank_me", "rank_ia", "rank_roe", "nstocks"]].tolist() == [
        1,
        1,
        1,
        46,
    ]
    assert frame.loc[0, "ret_vw"] == pytest.approx(0.172062)
    assert frame.loc[0, "retx_vw"] == pytest.approx(0.170241)
    provenance = frame_provenance(frame)
    assert provenance["full_rows"] == "12528"
    assert provenance["selected_rows"] == "12528"
    assert provenance["selected_months"] == "696"
    assert provenance["source_carrier"] == "2x3x3-size-ia-roe-portfolios"
    assert provenance["redistributable"] == "false"


def test_slices_are_inclusive_and_only_after_full_release_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factors = _factor_payload()
    _install_factor_payload(monkeypatch, factors)
    selected_factors = load_hxz_q4_factors(
        start_date="1972-01-01",
        end_date="1972-02-29",
    )
    assert (
        selected_factors["date"].tolist() == pd.to_datetime(["1972-01-31", "1972-02-29"]).tolist()
    )
    factor_provenance = frame_provenance(selected_factors)
    assert factor_provenance["full_rows"] == "696"
    assert factor_provenance["selected_rows"] == "2"
    assert factor_provenance["requested_start_date"] == "1972-01-01"
    assert factor_provenance["requested_end_date"] == "1972-02-29"

    legs = _legs_payload()
    _install_legs_payload(monkeypatch, legs)
    selected_legs = load_hxz_q_factor_legs(
        start_date="1972-01-01",
        end_date="1972-02-29",
    )
    assert len(selected_legs) == 36
    assert selected_legs["date"].nunique() == 2
    assert frame_provenance(selected_legs)["full_rows"] == "12528"
    assert frame_provenance(selected_legs)["selected_rows"] == "36"


def test_fixed_release_digest_bites_outside_requested_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _factor_payload()
    release = _matching_release(_global_q._FACTOR_RELEASE, payload)
    mutated = bytearray(payload)
    position = payload.rfind(b"0", 0, len(payload) - 1)
    assert position > 0
    mutated[position] = ord("1")
    mutated_payload = bytes(mutated)
    assert len(mutated_payload) == len(payload)
    assert len(mutated_payload.splitlines()) == len(payload.splitlines())
    monkeypatch.setattr(_global_q, "_FACTOR_RELEASE", release)
    monkeypatch.setattr(
        _global_q,
        "_download_official",
        lambda selected, *, timeout: (
            mutated_payload,
            _metadata(selected.url, mutated_payload),
        ),
    )

    with pytest.raises(ValueError, match=r"SHA-256.*frozen"):
        load_hxz_q4_factors(start_date="1967-01-01", end_date="1967-01-31")


def test_q5_excluded_expected_growth_is_still_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _factor_payload().decode().splitlines()
    lines[2] = lines[2].rsplit(",", 1)[0] + ",nan"
    payload = ("\n".join(lines) + "\n").encode()
    _install_factor_payload(monkeypatch, payload)

    with pytest.raises(ValueError, match="non-finite R_EG"):
        load_hxz_q4_factors()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda lines: [lines[0].replace("R_EG", "R_X"), *lines[1:]],
            "unexpected q5 header",
        ),
        (
            lambda lines: [lines[0], lines[1], lines[2].replace("1967,2,", "1967,1,"), *lines[3:]],
            "every month from 1967-01",
        ),
    ],
)
def test_factor_loader_rejects_schema_and_calendar_drift(
    monkeypatch: pytest.MonkeyPatch,
    mutate: Any,
    message: str,
) -> None:
    lines = _factor_payload().decode().splitlines()
    payload = ("\n".join(mutate(lines)) + "\n").encode()
    _install_factor_payload(monkeypatch, payload)
    with pytest.raises(ValueError, match=message):
        load_hxz_q4_factors()


@pytest.mark.parametrize(
    ("replace_from", "replace_to", "message"),
    [
        ("rank_ME", "rank_SIZE", "unexpected 2x3x3 header"),
        ("1967,2,", "1966,12,", "must cover every month"),
        ("1967,1,1,1,2,", "1967,1,1,1,1,", "duplicate month/rank key"),
        ("1967,1,1,1,1,46,", "1967,1,1,1,1,0,", "nstocks > 0"),
        ("1967,1,1,1,1,46,17.2062", "1967,1,1,1,1,46,nan", "non-finite ret_vw"),
    ],
)
def test_leg_loader_rejects_grid_count_and_return_drift(
    monkeypatch: pytest.MonkeyPatch,
    replace_from: str,
    replace_to: str,
    message: str,
) -> None:
    text = _legs_payload().decode()
    assert replace_from in text
    payload = text.replace(replace_from, replace_to, 1).encode()
    _install_legs_payload(monkeypatch, payload)
    with pytest.raises(ValueError, match=message):
        load_hxz_q_factor_legs()


def test_loaders_reject_bad_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _factor_payload()
    _install_factor_payload(monkeypatch, payload)
    with pytest.raises(ValueError, match="start_date must not be after"):
        load_hxz_q4_factors(start_date="2020-02-01", end_date="2020-01-31")
    with pytest.raises(ValueError, match="timezone-naive"):
        load_hxz_q4_factors(start_date="2020-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="no Global-q"):
        load_hxz_q4_factors(start_date="2030-01-01")


@pytest.mark.parametrize(
    "resolved_url",
    [
        "http://global-q.org/uploads/file.csv",
        "https://evil.example/uploads/file.csv",
        "https://user:secret@global-q.org/uploads/file.csv",
        "https://global-q.org:443/uploads/file.csv",
        "https://global-q.org/uploads/file.csv?token=secret",
    ],
)
def test_download_rejects_untrusted_redirects(
    monkeypatch: pytest.MonkeyPatch,
    resolved_url: str,
) -> None:
    payload = b"safe"

    class _Response:
        headers: ClassVar[dict[str, str]] = {
            "Content-Length": str(len(payload)),
            "Content-Type": "text/csv",
        }

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def geturl(self) -> str:
            return resolved_url

        def getcode(self) -> int:
            return 200

        def read(self, limit: int) -> bytes:
            assert limit > len(payload)
            return payload

    monkeypatch.setattr(_global_q, "_open_official", lambda request, *, timeout: _Response())
    with pytest.raises(ValueError, match="untrusted URL"):
        _global_q._download_official(_global_q._FACTOR_RELEASE, timeout=3.0)


def test_download_keeps_only_allowlisted_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"safe"
    calls: list[tuple[str, float]] = []

    class _Response:
        headers: ClassVar[dict[str, str]] = {
            "Content-Length": str(len(payload)),
            "Content-Type": "text/csv",
            "Set-Cookie": "credential=must-not-enter-provenance",
        }

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def geturl(self) -> str:
            return _global_q._FACTOR_RELEASE.url

        def getcode(self) -> int:
            return 200

        def read(self, limit: int) -> bytes:
            assert limit > len(payload)
            return payload

    def _open_official(request: Any, *, timeout: float) -> _Response:
        calls.append((request.full_url, timeout))
        return _Response()

    monkeypatch.setattr(_global_q, "_open_official", _open_official)
    content, metadata = _global_q._download_official(_global_q._FACTOR_RELEASE, timeout=4.0)

    assert content == payload
    assert calls == [(_global_q._FACTOR_RELEASE.url, 4.0)]
    assert metadata["http_content_type"] == "text/csv"
    assert "cookie" not in " ".join(metadata).casefold()


@pytest.mark.parametrize("failure", [TimeoutError("timed out"), RemoteDisconnected("closed")])
@pytest.mark.parametrize("stage", ["open", "read"])
def test_download_normalizes_transport_failures_at_open_and_read(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    stage: str,
) -> None:
    class _Response:
        headers: ClassVar[dict[str, str]] = {"Content-Type": "text/csv"}

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def geturl(self) -> str:
            return _global_q._FACTOR_RELEASE.url

        def getcode(self) -> int:
            return 200

        def read(self, limit: int) -> bytes:
            assert limit > 0
            raise failure

    def failing_open(request: Any, *, timeout: float) -> _Response:
        assert request.full_url == _global_q._FACTOR_RELEASE.url
        assert timeout == 3.0
        if stage == "open":
            raise failure
        return _Response()

    monkeypatch.setattr(_global_q, "_open_official", failing_open)
    with pytest.raises(RuntimeError, match="could not download the official Global-q") as caught:
        _global_q._download_official(_global_q._FACTOR_RELEASE, timeout=3.0)
    assert caught.value.__cause__ is failure


def test_redirect_handler_rejects_an_untrusted_intermediate_hop_before_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    followed: list[str] = []

    def parent_redirect(
        self: HTTPRedirectHandler,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request:
        del self, req, fp, code, msg, headers
        followed.append(newurl)
        return Request(newurl)

    monkeypatch.setattr(HTTPRedirectHandler, "redirect_request", parent_redirect)
    handler = _global_q._OfficialRedirectHandler()
    initial = Request(_global_q._FACTOR_RELEASE.url)
    official_hop = "https://global-q.org/uploads/intermediate.csv"
    assert handler.redirect_request(initial, None, 302, "Found", {}, official_hop) is not None
    assert followed == [official_hop]

    # A global-q -> evil.example -> global-q chain is stopped before evil.example is contacted;
    # checking only response.geturl() after the chain would not provide this property.
    with pytest.raises(ValueError, match="untrusted URL"):
        handler.redirect_request(initial, None, 302, "Found", {}, "https://evil.example/hop")
    assert followed == [official_hop]


def test_semantic_validation_bites_outside_requested_slice_after_digest_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _factor_payload().decode().splitlines()
    assert lines[2].startswith("1967,2,")
    lines[2] = lines[2].replace("1967,2,", "1967,1,", 1)
    payload = ("\n".join(lines) + "\n").encode()
    # Re-freeze the synthetic byte identity so only complete-release semantic validation can bite.
    _install_factor_payload(monkeypatch, payload)
    with pytest.raises(ValueError, match="every month from 1967-01"):
        load_hxz_q4_factors(start_date="1972-01-01", end_date="1972-01-31")


@pytest.mark.network
def test_global_q_fixed_release_live() -> None:
    factors = load_hxz_q4_factors()
    legs = load_hxz_q_factor_legs()

    assert len(factors) == 696
    assert len(legs) == 12_528
    assert frame_provenance(factors)["content_sha256"] == (
        "d2ec0d2e22bc0e94d3e10f4daa6c748303914046fd3ff97b8eaeee825d9639d1"
    )
    assert frame_provenance(legs)["content_sha256"] == (
        "8c1037c8a11e601a452c790881e67cc94c6486846064ca6f58c8c5a629b4f991"
    )
    np.testing.assert_allclose(
        factors.loc[0, ["risk_free", *HXZ_Q4_FACTOR_COLUMNS]].to_numpy(dtype=float),
        [0.003927, 0.081852, 0.068122, -0.029263, 0.018813],
    )
    assert legs.loc[0, "ret_vw"] == pytest.approx(0.172062)

    by_me = legs.pivot_table(index="date", columns="rank_me", values="ret_vw", aggfunc="mean")
    by_ia = legs.pivot_table(index="date", columns="rank_ia", values="ret_vw", aggfunc="mean")
    by_roe = legs.pivot_table(index="date", columns="rank_roe", values="ret_vw", aggfunc="mean")
    rebuilt = pd.DataFrame(
        {
            "me": by_me[1] - by_me[2],
            "ia": by_ia[1] - by_ia[3],
            "roe": by_roe[3] - by_roe[1],
        }
    ).reset_index()
    comparison = factors.merge(rebuilt, on="date", suffixes=("_official", "_rebuilt"))
    for factor in ("me", "ia", "roe"):
        error = (comparison[f"{factor}_official"] - comparison[f"{factor}_rebuilt"]).abs().max()
        assert error <= 1e-6  # 0.0001 percentage point, the published CSV rounding envelope
