"""numeraire-dataset: open, reproducible builders + loaders that fetch and clean data for numeraire.

Ships code, not data. Two layers:

- :mod:`numeraire_dataset.sources` — tidyfinance-primary loaders for standard sources (Fama-French,
  Goyal-Welch, …), plus strict in-memory official-source adapters where coverage or exact author
  bytes matter, returning tidy frames (+ an optional point-in-time view helper).
- :mod:`numeraire_dataset.builders` — self-built ETL for what tidyfinance lacks: vintage-aware
  FRED-MD (reference period x vintage x series, tcodes at build time) and, with your own
  credentials, WRDS panels.
"""

from __future__ import annotations

from numeraire_dataset.sources import (
    AQR_BAB_ORIGINAL_PAGE,
    AQR_TERMS_URL,
    HXZ_Q4_FACTOR_COLUMNS,
    KEN_FRENCH_DAILY_MOMENTUM_URL,
    PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL,
    PASTOR_STAMBAUGH_LIQUIDITY_URL,
    FFFactorFrequency,
    FFPortfolioFrequency,
    FFPortfolioSet,
    data_vintage,
    frame_data_vintage,
    frame_provenance,
    load_aqr_bab_original,
    load_ff_factors,
    load_ff_momentum,
    load_ff_portfolio_view,
    load_ff_portfolios,
    load_goyal_welch,
    load_gw_view,
    load_hxz_q4_factors,
    load_hxz_q_factor_legs,
    load_pastor_stambaugh_historical_beta_portfolios,
    load_pastor_stambaugh_liquidity,
    to_multiasset_view,
    to_timeseries_view,
)

__all__ = [
    "AQR_BAB_ORIGINAL_PAGE",
    "AQR_TERMS_URL",
    "HXZ_Q4_FACTOR_COLUMNS",
    "KEN_FRENCH_DAILY_MOMENTUM_URL",
    "PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL",
    "PASTOR_STAMBAUGH_LIQUIDITY_URL",
    "FFFactorFrequency",
    "FFPortfolioFrequency",
    "FFPortfolioSet",
    "data_vintage",
    "frame_data_vintage",
    "frame_provenance",
    "load_aqr_bab_original",
    "load_ff_factors",
    "load_ff_momentum",
    "load_ff_portfolio_view",
    "load_ff_portfolios",
    "load_goyal_welch",
    "load_gw_view",
    "load_hxz_q4_factors",
    "load_hxz_q_factor_legs",
    "load_pastor_stambaugh_historical_beta_portfolios",
    "load_pastor_stambaugh_liquidity",
    "to_multiasset_view",
    "to_timeseries_view",
]
