"""tidyfinance-backed loader tests.

Offline by default: the pure ``to_timeseries_view`` and a monkeypatched ``load_gw_view`` (no
network). A live ``@pytest.mark.network`` check exercises the real tidyfinance pull and is
deselected by default (``-m 'not network'``); run it with ``pytest -m network``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset import sources
from numeraire_dataset.sources import load_gw_view, to_timeseries_view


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


def test_view_drives_walk_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    # The view is engine-ready: a trivial historical-mean estimator runs through walk_forward.
    from numeraire.core import capabilities
    from numeraire.core.data import TimeSeriesView
    from numeraire.core.engine import ForecastOutput, walk_forward_forecast

    class _HistoricalMean:
        def fit(self, view: TimeSeriesView) -> _HistoricalMean:
            return self

        def capabilities(self) -> set[str]:
            return {capabilities.TO_FORECAST}

        def forecast(self, view: TimeSeriesView) -> pd.Series:
            return view.returns_frame().mean()

    monkeypatch.setattr(sources.tf, "download_data", lambda **_: _synthetic_gw(80))
    view, _ = load_gw_view()
    out = walk_forward_forecast(_HistoricalMean(), view, min_train=20, method="hm")
    assert isinstance(out, ForecastOutput)
    # 80 rows - 1 NaN = 79; origins range(min_train-1, n-horizon) = range(19, 78) -> 59 forecasts.
    assert len(out.forecasts) == 59


@pytest.mark.network
def test_load_gw_view_live() -> None:
    view, vintage = load_gw_view(start_date="1970-01-01", end_date="2000-12-31")
    assert len(view.calendar) > 300
    assert "dp" in view.feature_names and "tbl" in view.feature_names
    assert vintage.startswith("tidyfinance:macro_predictors_monthly@")
