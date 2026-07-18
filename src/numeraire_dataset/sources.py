"""Loaders for standard public (non-vintage) sources.

tidyfinance (MIT) is the primary backend: Fama-French, Goyal-Welch, FRED, JKP, q-factors, OSAP.
The one explicit fallback is the U.S. daily momentum factor: tidyfinance currently exposes no
observations for that release, so :func:`load_ff_momentum` downloads the official Ken French CSV
zip directly and records a content digest.
These loaders return **tidy frames** (the package convention — see
:mod:`numeraire_dataset.builders` for the vintage-aware FRED-MD builder that tidyfinance does not
cover). Portfolio frames attach inspectable source provenance; their view helper returns its
``data_vintage`` explicitly. :func:`to_timeseries_view` and :func:`to_multiasset_view` optionally
turn frames into numeraire point-in-time views; they import ``numeraire`` lazily, so the frame
loaders stay numeraire-independent.

For an exact reference reproduction, pin a fixture instead of a live pull — tidyfinance fetches the
current release, which drifts, and the live predictor sets differ slightly from any one paper's
(e.g. Goyal-Welch has no ``dfr``). Pin the ``tidyfinance`` version so a pull is reproducible.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import tidyfinance as tf

from numeraire_dataset import _ken_french

if TYPE_CHECKING:
    from numeraire.core.data import TimeSeriesView

_TF_VERSION = version("tidyfinance")
KEN_FRENCH_DAILY_MOMENTUM_URL = _ken_french.KEN_FRENCH_DAILY_MOMENTUM_URL

_PROVENANCE_ATTR = "numeraire_dataset:provenance"

FFPortfolioSet = Literal["industry_10", "size_bm_25", "momentum"]
FFPortfolioFrequency = Literal["monthly", "daily"]

_FF_PORTFOLIO_DATASETS: dict[tuple[str, str], str] = {
    ("industry_10", "monthly"): "10 Industry Portfolios",
    ("industry_10", "daily"): "10 Industry Portfolios [Daily]",
    ("size_bm_25", "monthly"): "25 Portfolios Formed on Size and Book-to-Market (5 x 5)",
    ("size_bm_25", "daily"): "25 Portfolios Formed on Size and Book-to-Market (5 x 5) [Daily]",
    ("momentum", "monthly"): "Momentum Factor (Mom)",
    ("momentum", "daily"): "Momentum Factor (Mom) [Daily]",
}
_FF_FRAME_RECIPES = {
    "monthly": "availability-month-end-preserve-missing-v1",
    "daily": "source-date-preserve-missing-v1",
}
_FF_VIEW_RECIPES = {
    "monthly": "availability-month-end-complete-case-v1",
    "daily": "source-date-complete-case-v1",
}


def data_vintage(dataset: str) -> str:
    """Provenance stamp for a live tidyfinance pull (``tidyfinance:<dataset>@<version>``)."""
    return f"tidyfinance:{dataset}@{_TF_VERSION}"


def frame_provenance(frame: pd.DataFrame) -> dict[str, str]:
    """Return a copy of source provenance attached by a public frame loader.

    Pandas preserves ``DataFrame.attrs`` through many operations but does not make that a universal
    guarantee. Read the metadata before an unrelated transform if it must travel separately. The
    package's own preparation, filtering, and sorting paths stamp provenance only after the final
    frame has been assembled.
    """
    value = frame.attrs.get(_PROVENANCE_ATTR)
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ValueError("frame has no valid numeraire-dataset provenance")
    return cast(dict[str, str], value).copy()


def frame_data_vintage(frame: pd.DataFrame) -> str:
    """Return the non-secret ``data_vintage`` attached by a public frame loader."""
    provenance = frame_provenance(frame)
    try:
        return provenance["data_vintage"]
    except KeyError:
        raise ValueError("frame provenance has no data_vintage") from None


def _stamp_provenance(frame: pd.DataFrame, provenance: dict[str, str]) -> pd.DataFrame:
    if not provenance.get("data_vintage"):
        raise ValueError("source provenance requires a data_vintage")
    frame.attrs[_PROVENANCE_ATTR] = provenance.copy()
    return frame


def _stamp_tidyfinance_portfolio(
    frame: pd.DataFrame, *, dataset: str, freq: FFPortfolioFrequency
) -> pd.DataFrame:
    recipe = _FF_FRAME_RECIPES[freq]
    vintage = data_vintage(f"{dataset}/{recipe}")
    return _stamp_provenance(
        frame,
        {
            "backend": "tidyfinance",
            "dataset": dataset,
            "tidyfinance_version": _TF_VERSION,
            "recipe": recipe,
            "data_vintage": vintage,
        },
    )


def load_ff_factors(
    *, freq: str = "monthly", start_date: str = "1926-07-01", end_date: str = "2023-12-31"
) -> pd.DataFrame:
    """Fama-French 3-factor tidy frame (``date, mkt_excess, smb, hml, risk_free``), in decimals.

    ``mkt_excess`` is the excess market return, ``risk_free`` the 1-month T-bill — the canonical
    academic market/risk-free pair.
    """
    dataset = f"factors_ff_3_{freq}"
    return tf.download_data(  # pyright: ignore[reportAttributeAccessIssue]  # no stubs
        domain="factors_ff", dataset=dataset, start_date=start_date, end_date=end_date
    )


def _ff_portfolio_dataset(portfolio_set: str, freq: str) -> str:
    try:
        return _FF_PORTFOLIO_DATASETS[(portfolio_set, freq)]
    except KeyError:
        sets = ", ".join(sorted({key[0] for key in _FF_PORTFOLIO_DATASETS}))
        frequencies = ", ".join(sorted(_FF_FRAME_RECIPES))
        if portfolio_set not in {key[0] for key in _FF_PORTFOLIO_DATASETS}:
            raise ValueError(
                f"unknown portfolio_set {portfolio_set!r}; choose one of: {sets}"
            ) from None
        if freq not in _FF_FRAME_RECIPES:
            raise ValueError(f"unknown freq {freq!r}; choose one of: {frequencies}") from None
        supported = ", ".join(
            sorted(
                key_freq for key_set, key_freq in _FF_PORTFOLIO_DATASETS if key_set == portfolio_set
            )
        )
        raise ValueError(
            f"portfolio_set {portfolio_set!r} does not support freq {freq!r}; "
            f"supported: {supported}"
        ) from None


def _prepare_ff_portfolios(
    downloaded: object, *, dataset: str, freq: FFPortfolioFrequency
) -> pd.DataFrame:
    if not isinstance(downloaded, pd.DataFrame):
        raise TypeError(f"tidyfinance returned {type(downloaded).__name__}, not a DataFrame")
    if downloaded.empty:
        raise ValueError(f"tidyfinance returned no observations for {dataset!r}")
    if not downloaded.columns.is_unique:
        raise ValueError(f"tidyfinance dataset {dataset!r} has duplicate columns")
    if "date" not in downloaded.columns:
        raise ValueError(f"tidyfinance dataset {dataset!r} has no date column")

    frame = downloaded.copy()
    dates = pd.to_datetime(frame.pop("date"), errors="coerce")
    if dates.isna().any():
        raise ValueError(f"tidyfinance dataset {dataset!r} has invalid dates")
    if freq == "monthly":
        # French monthly observations are labelled at the start of their return month.  A return is
        # only realized at month-end, so expose that availability timestamp to numeraire.
        dates = dates.dt.to_period("M").dt.to_timestamp("M")
    date_index = pd.DatetimeIndex(dates)
    if date_index.has_duplicates:
        raise ValueError(f"tidyfinance dataset {dataset!r} has duplicate observation dates")
    if not len(frame.columns):
        raise ValueError(f"tidyfinance dataset {dataset!r} has no return columns")

    try:
        values = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"tidyfinance dataset {dataset!r} has non-numeric returns") from exc
    if np.isinf(values).any():
        raise ValueError(f"tidyfinance dataset {dataset!r} has infinite returns")

    out = pd.DataFrame(values, columns=frame.columns)
    out.insert(0, "date", date_index.to_numpy())
    return out.sort_values("date").reset_index(drop=True)


def _canonicalize_momentum(frame: pd.DataFrame, *, dataset: str) -> pd.DataFrame:
    columns = [column for column in frame.columns if column != "date"]
    if len(columns) != 1:
        raise ValueError(f"{dataset!r} must contain exactly one momentum return column")
    source_column = columns[0]
    if str(source_column).strip().casefold() not in {"mom", "wml"}:
        raise ValueError(f"{dataset!r} has unexpected momentum column {source_column!r}")
    return frame.rename(columns={source_column: "mom"})


def load_ff_momentum(
    *,
    freq: FFPortfolioFrequency = "monthly",
    start_date: str = "1926-07-01",
    end_date: str = "2023-12-31",
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Ken French U.S. momentum factor as ``date, mom`` decimal returns.

    Monthly data use the primary tidyfinance backend. Daily data fill a documented tidyfinance
    coverage gap by downloading the official Ken French Data Library CSV zip over HTTPS. The daily
    parser requires the published header and copyright footer, preserves trading-day timestamps,
    converts percentages to decimals, and rejects duplicate dates, missing sentinels, and non-finite
    values. ``start_date`` and ``end_date`` are inclusive.

    Both paths attach inspectable metadata readable through :func:`frame_provenance` and
    :func:`frame_data_vintage`. Daily provenance includes the exact download URL, the source's HTTP
    ``Last-Modified`` timestamp (or ``unreported``), the zip's SHA-256 digest, and the parsing
    recipe. No downloaded file is persisted by this loader.
    """
    dataset = _ff_portfolio_dataset("momentum", freq)
    if freq == "daily":
        frame, provenance = _ken_french.load_daily_momentum(
            start_date=start_date,
            end_date=end_date,
            timeout=timeout,
        )
        return _stamp_provenance(frame, provenance)

    downloaded = tf.download_data(  # pyright: ignore[reportAttributeAccessIssue]  # no stubs
        domain="Fama-French", dataset=dataset, start_date=start_date, end_date=end_date
    )
    frame = _prepare_ff_portfolios(downloaded, dataset=dataset, freq=freq)
    canonical = _canonicalize_momentum(frame, dataset=dataset)
    return _stamp_tidyfinance_portfolio(canonical, dataset=dataset, freq=freq)


def load_ff_portfolios(
    *,
    portfolio_set: FFPortfolioSet = "industry_10",
    freq: FFPortfolioFrequency = "monthly",
    start_date: str = "1926-07-01",
    end_date: str = "2023-12-31",
) -> pd.DataFrame:
    """A public Ken French portfolio frame in decimal returns.

    ``portfolio_set`` selects the ten industry portfolios, the 25 Size--Book-to-Market portfolios,
    or the momentum (Mom/WML) factor. All three support monthly and daily releases. Momentum is a
    factor rather than a portfolio; this compatibility surface delegates to the more precisely
    named :func:`load_ff_momentum`. The returned frame is wide and tidy: one ``date`` row per
    observation and one column per investable return series. Monthly source labels are moved from
    month-start to month-end because that is when the month's return is realized; daily dates are
    preserved.

    The loader validates source schema and dates and rejects infinite values, but preserves missing
    returns. Use :func:`to_multiasset_view` (or :func:`load_ff_portfolio_view`) to apply
    complete-case filtering and construct a returns-only numeraire view.
    """
    dataset = _ff_portfolio_dataset(portfolio_set, freq)
    if portfolio_set == "momentum":
        return load_ff_momentum(
            freq=freq,
            start_date=start_date,
            end_date=end_date,
        )
    downloaded = tf.download_data(  # pyright: ignore[reportAttributeAccessIssue]  # no stubs
        domain="Fama-French", dataset=dataset, start_date=start_date, end_date=end_date
    )
    frame = _prepare_ff_portfolios(downloaded, dataset=dataset, freq=freq)
    return _stamp_tidyfinance_portfolio(frame, dataset=dataset, freq=freq)


def load_goyal_welch(
    *, freq: str = "monthly", start_date: str = "1926-07-01", end_date: str = "2023-12-31"
) -> pd.DataFrame:
    """Goyal-Welch equity-premium frame: ``date, rp_div`` (excess market) + macro predictors."""
    dataset = f"macro_predictors_{freq}"
    return tf.download_data(  # pyright: ignore[reportAttributeAccessIssue]  # no stubs
        domain="macro_predictors", dataset=dataset, start_date=start_date, end_date=end_date
    )


def to_timeseries_view(
    df: pd.DataFrame,
    *,
    ret_col: str,
    feature_cols: list[str] | None = None,
    date_col: str = "date",
    asset: str = "mkt",
    horizon: int = 1,
) -> TimeSeriesView:
    """A tidy ``(date, ret, features…)`` frame → single-asset numeraire ``TimeSeriesView``.

    ``feature_cols=None`` uses every column except ``date_col`` and ``ret_col``. Rows with any NaN
    in the selected columns are dropped and the index is sorted. Requires the ``numeraire`` extra
    (imported lazily so the frame loaders above do not depend on numeraire).
    """
    from numeraire.core.data import TimeSeriesView  # lazy: keep frame loaders numeraire-free

    feats = feature_cols
    if feats is None:
        feats = [c for c in df.columns if c not in (date_col, ret_col)]
    clean = df.set_index(date_col)[[ret_col, *feats]].dropna().sort_index()
    idx = pd.DatetimeIndex(pd.to_datetime(clean.index), name="date")
    returns = pd.DataFrame({asset: clean[ret_col].to_numpy()}, index=idx)
    features = pd.DataFrame(clean[feats].to_numpy(), index=idx, columns=feats)
    return TimeSeriesView(returns, features, horizon=horizon)


def to_multiasset_view(
    df: pd.DataFrame,
    *,
    asset_cols: list[str] | None = None,
    date_col: str = "date",
    horizon: int = 1,
) -> TimeSeriesView:
    """A tidy wide ``(date, asset returns...)`` frame -> returns-only ``TimeSeriesView``.

    ``asset_cols=None`` uses every column except ``date_col``. Rows with a missing return in any
    selected asset are dropped (the dense multi-asset view has a common calendar); infinite values,
    invalid dates, duplicate dates, and an empty complete-case sample are rejected. Requires the
    optional ``numeraire`` extra, imported lazily.
    """
    from numeraire.core.data import TimeSeriesView  # lazy: keep frame loaders numeraire-free

    if date_col not in df.columns:
        raise ValueError(f"frame has no {date_col!r} column")
    if not df.columns.is_unique:
        raise ValueError("frame has duplicate columns")
    assets = asset_cols if asset_cols is not None else [c for c in df.columns if c != date_col]
    if not assets:
        raise ValueError("select at least one asset return column")
    if len(assets) != len(set(assets)):
        raise ValueError("asset_cols must be unique")
    missing = sorted(set(assets) - set(df.columns))
    if missing:
        raise ValueError(f"frame is missing asset columns: {missing}")

    dates = pd.to_datetime(df[date_col], errors="coerce")
    if dates.isna().any():
        raise ValueError("frame has invalid dates")
    index = pd.DatetimeIndex(dates, name="date")
    if index.tz is not None:
        raise ValueError("frame dates must be timezone-naive")
    if index.has_duplicates:
        raise ValueError("frame has duplicate dates")
    try:
        values = df.loc[:, assets].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("asset returns must be numeric") from exc
    if np.isinf(values).any():
        raise ValueError("asset returns contain infinite values")

    returns = pd.DataFrame(values, index=index, columns=assets).dropna().sort_index()
    if returns.empty:
        raise ValueError("no complete multi-asset observations remain")
    return TimeSeriesView(returns, horizon=horizon)


def load_gw_view(
    *,
    freq: str = "monthly",
    start_date: str = "1926-07-01",
    end_date: str = "2023-12-31",
    predictors: list[str] | None = None,
    horizon: int = 1,
) -> tuple[Any, str]:
    """Goyal-Welch view (excess ``rp_div`` + predictors) + ``data_vintage``, ready for VoC/1-A.

    Convenience over :func:`load_goyal_welch` + :func:`to_timeseries_view`; needs the ``numeraire``
    extra. Return type is the numeraire ``TimeSeriesView`` (typed ``Any`` to avoid a hard import).
    """
    df = load_goyal_welch(freq=freq, start_date=start_date, end_date=end_date)
    view = to_timeseries_view(df, ret_col="rp_div", feature_cols=predictors, horizon=horizon)
    return view, data_vintage(f"macro_predictors_{freq}")


def load_ff_portfolio_view(
    *,
    portfolio_set: FFPortfolioSet = "industry_10",
    freq: FFPortfolioFrequency = "monthly",
    start_date: str = "1926-07-01",
    end_date: str = "2023-12-31",
    asset_cols: list[str] | None = None,
    horizon: int = 1,
) -> tuple[Any, str]:
    """Ken French multi-asset view plus a non-secret ``data_vintage`` provenance stamp.

    This is the optional numeraire bridge over :func:`load_ff_portfolios`. Tidyfinance-backed
    vintages record its dataset/version and the calendar-normalization recipe. The direct daily
    momentum fallback instead records the official URL, HTTP source timestamp, content SHA-256,
    and parse recipe. Live releases can drift; reports that require fixed numbers should pin the
    returned digest or a public fixture.
    """
    frame = load_ff_portfolios(
        portfolio_set=portfolio_set,
        freq=freq,
        start_date=start_date,
        end_date=end_date,
    )
    provenance = frame_provenance(frame)
    source_vintage = frame_data_vintage(frame)
    view_recipe = _FF_VIEW_RECIPES[freq]
    if provenance["backend"] == "tidyfinance":
        vintage = data_vintage(f"{provenance['dataset']}/{view_recipe}")
    else:
        vintage = f"{source_vintage}/view:{view_recipe}"
    view = to_multiasset_view(frame, asset_cols=asset_cols, horizon=horizon)
    return view, vintage
