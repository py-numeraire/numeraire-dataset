"""tidyfinance-backed loader tests.

Offline by default: the pure ``to_timeseries_view`` and a monkeypatched ``load_gw_view`` (no
network). A live ``@pytest.mark.network`` check exercises the real tidyfinance pull and is
deselected by default (``-m 'not network'``); run it with ``pytest -m network``.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset import sources
from numeraire_dataset.sources import (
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


def test_load_gw_view_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch the tidyfinance fetch: the loader must build a view + a version-stamped vintage.
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_gw(80))
    view, vintage = load_gw_view(freq="monthly")
    assert view.feature_names == ["dp", "tbl"]
    assert vintage.startswith("tidyfinance:macro_predictors_monthly@")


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
    expected_dates = _synthetic_ff()["date"]
    if freq == "monthly":
        expected_dates = expected_dates.dt.to_period("M").dt.to_timestamp("M")
    pd.testing.assert_series_equal(frame["date"], expected_dates, check_names=False)
    assert np.isnan(frame.loc[0, "asset_b"])  # the frame loader preserves source missingness


def test_load_ff_portfolios_rejects_unknown_or_malformed_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unknown portfolio_set"):
        load_ff_portfolios(portfolio_set=cast(Any, "not-a-set"))
    with pytest.raises(ValueError, match="unknown freq"):
        load_ff_portfolios(freq=cast(Any, "weekly"))
    with pytest.raises(ValueError, match="does not support freq"):
        load_ff_portfolios(portfolio_set="momentum", freq="daily")

    monkeypatch.setattr(sources.tf, "download_data", lambda **_: pd.DataFrame())
    with pytest.raises(ValueError, match="no observations"):
        load_ff_portfolios()

    malformed = _synthetic_ff().drop(columns="date")
    monkeypatch.setattr(sources.tf, "download_data", lambda **_: malformed)
    with pytest.raises(ValueError, match="no date column"):
        load_ff_portfolios()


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
