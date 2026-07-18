# API reference

The public surface: tidyfinance-backed **sources** loaders, the self-built **FRED-MD builder**, and
the complete raw/clean/lock step lifecycle for locally pulled WRDS panels.

## Sources

```{eval-rst}
.. currentmodule:: numeraire_dataset

.. autosummary::
   :toctree: generated
   :nosignatures:

   load_ff_factors
   load_ff_momentum
   load_ff_portfolios
   load_ff_portfolio_view
   load_pastor_stambaugh_liquidity
   load_pastor_stambaugh_historical_beta_portfolios
   load_goyal_welch
   load_gw_view
   to_multiasset_view
   to_timeseries_view
   data_vintage
   frame_data_vintage
   frame_provenance
   KEN_FRENCH_DAILY_MOMENTUM_URL
   PASTOR_STAMBAUGH_LIQUIDITY_URL
   PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL
```

## Builders — FRED-MD

```{eval-rst}
.. currentmodule:: numeraire_dataset.builders.fredmd

.. autosummary::
   :toctree: generated
   :nosignatures:

   download
   download_archive
   read_vintage
   apply_tcode
   build_table
   build_from_dir
```

## WRDS clean steps

These functions transform caller-supplied frames and do not connect to WRDS themselves.

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones.clean

.. autosummary::
   :toctree: generated
   :nosignatures:

   crsp_monthly_clean
   compustat_annual_clean
   compustat_annual_formation_clean
   compustat_quarterly_clean
   ccm_links_clean
```

## Data-zone provenance and step registry

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones

.. autosummary::
   :toctree: generated
   :nosignatures:

   Built
   DataLock
   RawMeta
   Step
   available_steps
   content_digest
   data_vintage_of
   get_step
   raw_dir
   read_meta
   recipe_hash
   register_step
   run_step
   write_meta
```

```{eval-rst}
.. autofunction:: numeraire_dataset.zones.steps.step
```

## WRDS connector and cache

These functions require the optional `wrds` dependency only when opening a live connection. Cached
reads and deterministic clean builds remain usable without live credentials.

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones.wrds

.. autosummary::
   :toctree: generated
   :nosignatures:

   connect
   default_vintage
   load_clean
   pull_raw
   pull_standard
   raw_cached
   read_raw
   wrds_available
```

## Numeraire view bridge

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones.view

.. autosummary::
   :toctree: generated
   :nosignatures:

   to_cross_section_view
```
