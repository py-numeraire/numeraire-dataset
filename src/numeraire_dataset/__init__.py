"""numeraire-dataset: open, reproducible builders + loaders that fetch and clean data for numeraire.

Ships code, not data. Two layers:

- :mod:`numeraire_dataset.sources` — tidyfinance-backed loaders for standard sources (Fama-French,
  Goyal-Welch, …), returning tidy frames (+ an optional point-in-time view helper).
- :mod:`numeraire_dataset.builders` — self-built ETL for what tidyfinance lacks: vintage-aware
  FRED-MD (reference period x vintage x series, tcodes at build time) and, with your own
  credentials, WRDS panels.
"""

from __future__ import annotations

from numeraire_dataset.sources import (
    data_vintage,
    load_ff_factors,
    load_goyal_welch,
    load_gw_view,
    to_timeseries_view,
)

__all__ = [
    "data_vintage",
    "load_ff_factors",
    "load_goyal_welch",
    "load_gw_view",
    "to_timeseries_view",
]
