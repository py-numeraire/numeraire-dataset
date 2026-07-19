"""tidyfinance-backed loader tests.

Offline by default: view transforms and loaders use monkeypatched backends or deterministic
in-memory zip bytes. Live ``@pytest.mark.network`` checks exercise tidyfinance and the official Ken
French download; they are deselected by default (``-m 'not network'``), and run with
``pytest -m network``.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset import _ken_french, sources
from numeraire_dataset.sources import (
    KEN_FRENCH_DAILY_MOMENTUM_URL,
    frame_data_vintage,
    frame_provenance,
    load_ff_factors,
    load_ff_momentum,
    load_ff_portfolio_view,
    load_ff_portfolios,
    load_gw_view,
    to_multiasset_view,
    to_timeseries_view,
)


def _synthetic_gw(n: int = 60) -> pd.DataFrame:
    """A tidy Goyal-Welch-shaped frame: date + rp_div + two predictors, one leading NaN row."""
    dates = pd.date_range("1990-01-01", periods=n, freq="MS")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": dates,
            "rp_div": rng.normal(0.005, 0.04, n),
            "dp": rng.normal(-3.4, 0.2, n),
            "tbl": rng.normal(0.03, 0.01, n),
        }
    )
    df.loc[0, "dp"] = np.nan  # predictor not yet available at the first date
    return df


def _synthetic_ff(n: int = 12) -> pd.DataFrame:
    """A Ken French portfolio-shaped frame with month-start source labels and one missing return."""
    dates = pd.date_range("2000-01-01", periods=n, freq="MS")
    frame = pd.DataFrame(
        {
            "date": dates,
            "asset_a": np.linspace(-0.02, 0.04, n),
            "asset_b": np.linspace(0.03, -0.01, n),
        }
    )
    frame.loc[0, "asset_b"] = np.nan
    return frame


def _synthetic_momentum(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=n, freq="MS"),
            "Mom": np.linspace(-0.02, 0.04, n),
        }
    )


def _synthetic_factors(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=n, freq="MS"),
            "mkt_excess": np.linspace(-0.02, 0.02, n),
            "smb": np.linspace(0.01, -0.01, n),
            "hml": np.linspace(-0.01, 0.03, n),
            "risk_free": np.full(n, 0.003),
        }
    )


def _daily_momentum_zip(
    rows: list[str] | None = None,
    *,
    header: str = ",Mom,",
    footer: str = "Copyright 2026 Eugene F. Fama and Kenneth R. French,,",
) -> bytes:
    observations = rows or [
        "20000103,1.25,",
        "20000104,-0.50,",
        "20000105,0.00,",
    ]
    text = "\n".join(
        [
            "This file was created from a fixed synthetic release.,,",
            "Missing data are indicated by -99.99 or -999.,,",
            ",,",
            header,
            *observations,
            ",,",
            footer,
            "",
        ]
    )
    return _fixed_zip({"F-F_Momentum_Factor_daily.CSV": text})


def _fixed_zip(entries: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename, text in entries.items():
            member = zipfile.ZipInfo(filename, date_time=(2026, 7, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(member, text)
    return buffer.getvalue()


def test_to_timeseries_view_shape_and_dropna() -> None:
    view = to_timeseries_view(_synthetic_gw(60), ret_col="rp_div", horizon=1)
    assert view.feature_names == ["dp", "tbl"]  # every col except date + ret
    assert view.assets == ["mkt"]
    assert len(view.calendar) == 59  # the leading NaN-predictor row is dropped
    assert view.calendar.is_monotonic_increasing and view.calendar.is_unique
    assert view.horizon == 1


def test_to_timeseries_view_explicit_features() -> None:
    view = to_timeseries_view(_synthetic_gw(40), ret_col="rp_div", feature_cols=["tbl"])
    assert view.feature_names == ["tbl"]
    np.testing.assert_allclose(
        view.returns_frame().to_numpy().ravel(), _synthetic_gw(40)["rp_div"].to_numpy()
    )


def _numeraire_supports_return_type() -> bool:
    """True when the installed numeraire view constructor accepts ``return_type`` (>= 0.3)."""
    import inspect

    from numeraire.core.data import TimeSeriesView

    return "return_type" in inspect.signature(TimeSeriesView).parameters


def test_to_timeseries_view_forwards_return_type() -> None:
    if not _numeraire_supports_return_type():
        pytest.skip("installed numeraire has no return_type parameter (< 0.3)")
    view = to_timeseries_view(_synthetic_gw(40), ret_col="rp_div", return_type="log")
    assert view.assets == ["mkt"]  # constructor accepted the declaration without error


def test_to_timeseries_view_return_type_requires_new_numeraire() -> None:
    if _numeraire_supports_return_type():
        pytest.skip("installed numeraire supports return_type; nothing to gate")
    with pytest.raises(ValueError, match="requires numeraire"):
        to_timeseries_view(_synthetic_gw(40), ret_col="rp_div", return_type="log")


def test_to_multiasset_view_forwards_return_type() -> None:
    if not _numeraire_supports_return_type():
        pytest.skip("installed numeraire has no return_type parameter (< 0.3)")
    frame = _synthetic_ff()
    view = to_multiasset_view(frame, asset_cols=["asset_a", "asset_b"], return_type="log")
    assert view.assets == ["asset_a", "asset_b"]


def test_load_gw_view_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch the tidyfinance fetch: the loader must build a view + a version-stamped vintage.
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_gw(80))
    view, vintage = load_gw_view(freq="monthly")
    assert view.feature_names == ["dp", "tbl"]
    assert vintage.startswith("tidyfinance:macro_predictors_monthly@")


@pytest.mark.parametrize("freq", ["monthly", "daily"])
def test_load_ff_factors_normalizes_calendar_and_stamps_provenance(
    monkeypatch: pytest.MonkeyPatch, freq: str
) -> None:
    calls: list[dict[str, object]] = []

    def _download(**kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        return _synthetic_factors()

    monkeypatch.setattr(sources.tf, "download_data", _download)
    frame = load_ff_factors(freq=cast(Any, freq), start_date="2000-01-01", end_date="2000-03-31")

    assert calls == [
        {
            "domain": "Fama-French",
            "dataset": (
                "Fama/French 3 Factors" if freq == "monthly" else "Fama/French 3 Factors [Daily]"
            ),
            "start_date": "2000-01-01",
            "end_date": "2000-03-31",
        }
    ]
    expected_dates = _synthetic_factors()["date"]
    expected_recipe = "source-date-complete-v1"
    if freq == "monthly":
        expected_dates = expected_dates.dt.to_period("M").dt.to_timestamp("M")
        expected_recipe = "availability-month-end-complete-v1"
    pd.testing.assert_series_equal(frame["date"], expected_dates, check_names=False)
    assert frame.columns.tolist() == ["date", "mkt_excess", "smb", "hml", "risk_free"]
    provenance = frame_provenance(frame)
    assert provenance["backend"] == "tidyfinance"
    assert provenance["dataset"] == (
        "Fama/French 3 Factors" if freq == "monthly" else "Fama/French 3 Factors [Daily]"
    )
    assert provenance["recipe"] == expected_recipe
    assert "content_sha256" not in provenance


def test_load_ff_factors_applies_midmonth_bounds_after_month_end_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def _download(**kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        return _synthetic_factors()

    monkeypatch.setattr(sources.tf, "download_data", _download)
    frame = load_ff_factors(
        freq="monthly",
        start_date="2000-01-15",
        end_date="2000-02-15",
    )

    assert calls == [
        {
            "domain": "Fama-French",
            "dataset": "Fama/French 3 Factors",
            "start_date": "2000-01-01",
            "end_date": "2000-02-29",
        }
    ]
    assert frame["date"].tolist() == [pd.Timestamp("2000-01-31")]
    provenance = frame_provenance(frame)
    assert provenance["requested_start_date"] == "2000-01-15"
    assert provenance["requested_end_date"] == "2000-02-15"
    assert provenance["backend_query_start_date"] == "2000-01-01"
    assert provenance["backend_query_end_date"] == "2000-02-29"
    assert provenance["selected_start_date"] == "2000-01-31"
    assert provenance["selected_end_date"] == "2000-01-31"
    assert provenance["selected_rows"] == "1"


def test_load_ff_factors_rejects_unknown_frequency_or_malformed_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unknown freq"):
        load_ff_factors(freq=cast(Any, "weekly"))
    with pytest.raises(ValueError, match="start_date must not be after"):
        load_ff_factors(start_date="2000-02-01", end_date="2000-01-31")
    with pytest.raises(ValueError, match="timezone-naive"):
        load_ff_factors(start_date="2000-01-01T00:00:00Z")

    missing = _synthetic_factors()
    missing.loc[1, "risk_free"] = np.nan
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: missing)
    with pytest.raises(ValueError, match="missing factor values"):
        load_ff_factors()

    wrong_schema = _synthetic_factors().rename(columns={"risk_free": "rf"})
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: wrong_schema)
    with pytest.raises(ValueError, match="must contain exactly"):
        load_ff_factors()


@pytest.mark.parametrize(
    ("portfolio_set", "freq", "dataset"),
    [
        ("industry_10", "monthly", "10 Industry Portfolios"),
        ("industry_10", "daily", "10 Industry Portfolios [Daily]"),
        ("size_bm_25", "monthly", "25 Portfolios Formed on Size and Book-to-Market (5 x 5)"),
        (
            "size_bm_25",
            "daily",
            "25 Portfolios Formed on Size and Book-to-Market (5 x 5) [Daily]",
        ),
        ("momentum", "monthly", "Momentum Factor (Mom)"),
    ],
)
def test_load_ff_portfolios_dispatches_to_supported_dataset(
    monkeypatch: pytest.MonkeyPatch, portfolio_set: str, freq: str, dataset: str
) -> None:
    calls: list[dict[str, object]] = []

    def _download(**kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        if kwargs.get("dataset") == "Momentum Factor (Mom)":
            return _synthetic_momentum()
        return _synthetic_ff()

    monkeypatch.setattr(sources.tf, "download_data", _download)
    frame = load_ff_portfolios(
        portfolio_set=cast(Any, portfolio_set),
        freq=cast(Any, freq),
        start_date="2000-01-01",
        end_date="2000-12-31",
    )

    assert calls == [
        {
            "domain": "Fama-French",
            "dataset": dataset,
            "start_date": "2000-01-01",
            "end_date": "2000-12-31",
        }
    ]
    expected_source = _synthetic_momentum() if portfolio_set == "momentum" else _synthetic_ff()
    expected_dates = expected_source["date"]
    if freq == "monthly":
        expected_dates = expected_dates.dt.to_period("M").dt.to_timestamp("M")
    pd.testing.assert_series_equal(frame["date"], expected_dates, check_names=False)
    expected_recipe = (
        "availability-month-end-preserve-missing-v1"
        if freq == "monthly"
        else "source-date-preserve-missing-v1"
    )
    assert frame_provenance(frame)["recipe"] == expected_recipe
    if portfolio_set == "momentum":
        assert frame.columns.tolist() == ["date", "mom"]
    else:
        assert np.isnan(frame.loc[0, "asset_b"])  # frame loader preserves source missingness


def test_load_ff_portfolios_rejects_unknown_or_malformed_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unknown portfolio_set"):
        load_ff_portfolios(portfolio_set=cast(Any, "not-a-set"))
    with pytest.raises(ValueError, match="unknown freq"):
        load_ff_portfolios(freq=cast(Any, "weekly"))

    monkeypatch.setattr(sources.tf, "download_data", lambda **_: pd.DataFrame())
    with pytest.raises(ValueError, match="no observations"):
        load_ff_portfolios()

    malformed = _synthetic_ff().drop(columns="date")
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: malformed)
    with pytest.raises(ValueError, match="no date column"):
        load_ff_portfolios()


def test_daily_momentum_download_uses_fixed_official_https_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _daily_momentum_zip()
    calls: list[tuple[str, float]] = []

    class _Response:
        headers: ClassVar[dict[str, str]] = {"Last-Modified": "Wed, 01 Jul 2026 15:56:48 GMT"}

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def geturl(self) -> str:
            return KEN_FRENCH_DAILY_MOMENTUM_URL

        def read(self, limit: int) -> bytes:
            assert limit > len(payload)
            return payload

    def _urlopen(request: Any, *, timeout: float) -> _Response:
        calls.append((request.full_url, timeout))
        return _Response()

    monkeypatch.setattr(_ken_french, "urlopen", _urlopen)
    content, source_as_of = _ken_french._download_daily_momentum(timeout=4.0)

    assert content == payload
    assert source_as_of == "2026-07-01T15:56:48Z"
    assert calls == [(KEN_FRENCH_DAILY_MOMENTUM_URL, 4.0)]


def test_load_daily_momentum_parses_filters_and_stamps_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _daily_momentum_zip()
    monkeypatch.setattr(
        _ken_french,
        "_download_daily_momentum",
        lambda **_: (payload, "2026-07-01T15:56:48Z"),
    )

    frame = load_ff_momentum(freq="daily", start_date="2000-01-04", end_date="2000-01-05")

    assert frame.columns.tolist() == ["date", "mom"]
    pd.testing.assert_series_equal(
        frame["date"],
        pd.Series(pd.to_datetime(["2000-01-04", "2000-01-05"]), name="date"),
    )
    np.testing.assert_allclose(frame["mom"], [-0.005, 0.0])
    provenance = frame_provenance(frame)
    digest = hashlib.sha256(payload).hexdigest()
    assert provenance == {
        "backend": "ken-french-direct",
        "dataset": "Momentum Factor (Mom) [Daily]",
        "download_url": KEN_FRENCH_DAILY_MOMENTUM_URL,
        "content_sha256": digest,
        "source_as_of": "2026-07-01T15:56:48Z",
        "recipe": "official-csv-source-date-percent-to-decimal-v1",
        "data_vintage": frame_data_vintage(frame),
    }
    assert f"sha256:{digest}" in frame_data_vintage(frame)
    assert "asof:2026-07-01T15:56:48Z" in frame_data_vintage(frame)


def test_daily_momentum_portfolio_compatibility_and_view_bridge_keep_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _daily_momentum_zip()
    monkeypatch.setattr(
        _ken_french,
        "_download_daily_momentum",
        lambda **_: (payload, "2026-07-01T15:56:48Z"),
    )
    monkeypatch.setattr(
        sources.tf,
        "download_data",
        lambda **_: pytest.fail("daily momentum must not be requested from tidyfinance"),
    )

    frame = load_ff_portfolios(
        portfolio_set="momentum",
        freq="daily",
        start_date="2000-01-03",
        end_date="2000-01-05",
    )
    view, vintage = load_ff_portfolio_view(
        portfolio_set="momentum",
        freq="daily",
        start_date="2000-01-03",
        end_date="2000-01-05",
    )

    assert frame.columns.tolist() == ["date", "mom"]
    assert view.assets == ["mom"]
    assert (
        view.calendar.tolist()
        == pd.to_datetime(["2000-01-03", "2000-01-04", "2000-01-05"]).tolist()
    )
    assert vintage == f"{frame_data_vintage(frame)}/view:source-date-complete-case-v1"
    assert hashlib.sha256(payload).hexdigest() in vintage


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_daily_momentum_zip(header=",MOM,"), "one ',Mom' header"),
        (_daily_momentum_zip(footer=""), "copyright footer"),
        (
            _daily_momentum_zip(rows=["20000103,1.0,", "20000103,2.0,"]),
            "duplicate observation dates",
        ),
        (_daily_momentum_zip(rows=["20000103,-99.99,"]), "missing-data sentinel"),
        (_daily_momentum_zip(rows=["20000103,inf,"]), "non-finite return"),
        (b"not a zip", "not a valid zip"),
        (
            _fixed_zip({"one.csv": ",Mom,\n20000103,1.0,", "two.csv": "extra"}),
            "exactly one CSV",
        ),
    ],
)
def test_daily_momentum_rejects_malformed_official_csv(
    monkeypatch: pytest.MonkeyPatch, payload: bytes, message: str
) -> None:
    monkeypatch.setattr(
        _ken_french,
        "_download_daily_momentum",
        lambda **_: (payload, "unreported"),
    )
    with pytest.raises(ValueError, match=message):
        load_ff_momentum(freq="daily", start_date="2000-01-01", end_date="2000-01-31")


def test_daily_momentum_rejects_bad_bounds_or_empty_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _daily_momentum_zip()
    monkeypatch.setattr(
        _ken_french,
        "_download_daily_momentum",
        lambda **_: (payload, "unreported"),
    )
    with pytest.raises(ValueError, match="start_date must not be after"):
        load_ff_momentum(freq="daily", start_date="2000-02-01", end_date="2000-01-01")
    with pytest.raises(ValueError, match="no Ken French daily momentum observations"):
        load_ff_momentum(freq="daily", start_date="1999-01-01", end_date="1999-01-31")


def test_monthly_momentum_provenance_is_honestly_tidyfinance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_momentum())
    frame = load_ff_momentum(freq="monthly")
    provenance = frame_provenance(frame)

    assert frame.columns.tolist() == ["date", "mom"]
    assert provenance["backend"] == "tidyfinance"
    assert "content_sha256" not in provenance
    assert frame_data_vintage(frame).startswith(
        "tidyfinance:Momentum Factor (Mom)/availability-month-end-preserve-missing-v1@"
    )


def test_monthly_momentum_prepares_download_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = sources._prepare_ff_portfolios
    calls = 0

    def _tracked_prepare(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return original(*args, **cast(Any, kwargs))

    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_momentum())
    monkeypatch.setattr(sources, "_prepare_ff_portfolios", _tracked_prepare)

    frame = load_ff_momentum(freq="monthly")

    assert frame.columns.tolist() == ["date", "mom"]
    assert calls == 1


def test_to_multiasset_view_selects_assets_sorts_and_drops_incomplete_rows() -> None:
    frame = _synthetic_ff(12).assign(metadata="not a return").iloc[::-1].reset_index(drop=True)
    view = to_multiasset_view(frame, asset_cols=["asset_a", "asset_b"], horizon=2)

    assert view.assets == ["asset_a", "asset_b"]
    assert view.feature_names == []
    assert view.horizon == 2
    assert len(view.calendar) == 11
    assert view.calendar.is_monotonic_increasing and view.calendar.is_unique
    assert not view.returns_frame().isna().any().any()


def test_to_multiasset_view_rejects_ambiguous_or_invalid_values() -> None:
    duplicate = pd.concat([_synthetic_ff(3), _synthetic_ff(3).iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate dates"):
        to_multiasset_view(duplicate)
    duplicate_columns = _synthetic_ff(3)
    duplicate_columns.columns = ["date", "asset_a", "asset_a"]
    with pytest.raises(ValueError, match="duplicate columns"):
        to_multiasset_view(duplicate_columns)
    with pytest.raises(ValueError, match="missing asset columns"):
        to_multiasset_view(_synthetic_ff(), asset_cols=["absent"])

    infinite = _synthetic_ff()
    infinite.loc[2, "asset_a"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        to_multiasset_view(infinite)


def test_load_ff_portfolio_view_offline_preserves_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_ff(24))
    view, vintage = load_ff_portfolio_view(
        portfolio_set="industry_10", start_date="2000-01-01", end_date="2001-12-31"
    )

    assert view.assets == ["asset_a", "asset_b"]
    assert len(view.calendar) == 23
    assert view.calendar[0] == pd.Timestamp("2000-02-29")
    assert vintage.startswith(
        "tidyfinance:10 Industry Portfolios/availability-month-end-complete-case-v1@"
    )


def test_view_drives_walk_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    # The view is engine-ready: a trivial historical-mean estimator runs through backtest_weights.
    from numeraire.core import capabilities
    from numeraire.core.data import TimeSeriesView
    from numeraire.core.engine import ForecastOutput, backtest_forecast

    class _HistoricalMean:
        def fit(self, view: TimeSeriesView) -> _HistoricalMean:
            return self

        def capabilities(self) -> set[str]:
            return {capabilities.TO_FORECAST}

        def forecast(self, view: TimeSeriesView) -> pd.Series:
            return view.returns_frame().mean()

    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_gw(80))
    view, _ = load_gw_view()
    out = backtest_forecast(_HistoricalMean(), view, min_train=20, method="hm")
    assert isinstance(out, ForecastOutput)
    # 80 rows - 1 NaN = 79; origins range(min_train-1, n-horizon) = range(19, 78) -> 59 forecasts.
    assert len(out.forecasts) == 59


@pytest.mark.network
def test_load_gw_view_live() -> None:
    view, vintage = load_gw_view(start_date="1970-01-01", end_date="2000-12-31")
    assert len(view.calendar) > 300
    assert "dp" in view.feature_names and "tbl" in view.feature_names
    assert vintage.startswith("tidyfinance:macro_predictors_monthly@")


@pytest.mark.network
def test_load_ff_portfolio_view_live() -> None:
    view, vintage = load_ff_portfolio_view(
        portfolio_set="industry_10", start_date="2000-01-01", end_date="2001-12-31"
    )
    assert len(view.calendar) == 24
    assert len(view.assets) == 10
    assert view.calendar[0].is_month_end and view.calendar[-1].is_month_end
    assert vintage.startswith("tidyfinance:10 Industry Portfolios/")


@pytest.mark.network
def test_load_ff_factors_live_month_end_and_provenance() -> None:
    frame = load_ff_factors(start_date="2000-01-01", end_date="2000-03-31")

    assert (
        frame["date"].tolist()
        == pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"]).tolist()
    )
    assert frame.columns.tolist() == ["date", "mkt_excess", "smb", "hml", "risk_free"]
    assert np.isfinite(frame.loc[:, ["mkt_excess", "smb", "hml", "risk_free"]]).all().all()
    provenance = frame_provenance(frame)
    assert provenance["recipe"] == "availability-month-end-complete-v1"
    assert "content_sha256" not in provenance


@pytest.mark.network
def test_load_ff_daily_portfolio_view_live() -> None:
    view, vintage = load_ff_portfolio_view(
        portfolio_set="industry_10",
        freq="daily",
        start_date="2000-01-03",
        end_date="2000-01-14",
    )
    assert len(view.calendar) == 10
    assert len(view.assets) == 10
    assert view.calendar[0] == pd.Timestamp("2000-01-03")
    assert vintage.startswith(
        "tidyfinance:10 Industry Portfolios [Daily]/source-date-complete-case-v1@"
    )


@pytest.mark.network
def test_load_ff_daily_momentum_live() -> None:
    frame = load_ff_momentum(freq="daily", start_date="2020-01-02", end_date="2020-01-10")

    assert frame.columns.tolist() == ["date", "mom"]
    assert frame["date"].tolist() == pd.date_range("2020-01-02", "2020-01-10", freq="B").tolist()
    assert np.isfinite(frame["mom"]).all()
    assert (frame["mom"].abs() < 0.2).all()
    provenance = frame_provenance(frame)
    assert provenance["download_url"] == KEN_FRENCH_DAILY_MOMENTUM_URL
    assert len(provenance["content_sha256"]) == 64
    assert "sha256:" in frame_data_vintage(frame)
