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
   load_hxz_q4_factors
   load_hxz_q_factor_legs
   load_pastor_stambaugh_liquidity
   load_pastor_stambaugh_historical_beta_portfolios
   load_aqr_bab_original
   load_daniel_moskowitz_momentum
   load_hkm_paper_data
   load_goyal_welch
   load_gw_view
   to_multiasset_view
   to_timeseries_view
   data_vintage
   frame_data_vintage
   frame_provenance
   HXZ_Q4_FACTOR_COLUMNS
   KEN_FRENCH_DAILY_MOMENTUM_URL
   PASTOR_STAMBAUGH_LIQUIDITY_URL
   PASTOR_STAMBAUGH_HISTORICAL_BETA_PORTFOLIOS_URL
   AQR_BAB_ORIGINAL_PAGE
   AQR_TERMS_URL
   DanielMoskowitzMemberContract
   DanielMoskowitzArchiveContract
   DanielMoskowitzMomentumData
   HKMPaperData
   HKMAssetClassData
   HKMFrequency
   HKMAssetClass
   HKM_ARCHIVE_URL
   HKM_ARCHIVE_SHA256
   HKM_ARCHIVE_MEMBERS
   HKM_ASSET_CLASSES
   HKM_DATA_PAGE
   DANIEL_MOSKOWITZ_ARCHIVE_FILENAME
   DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS
   DANIEL_MOSKOWITZ_DAILY_TOTAL_MEMBER
   DANIEL_MOSKOWITZ_MONTHLY_TOTAL_MEMBER
   DANIEL_MOSKOWITZ_DATA_PAGE
   DANIEL_MOSKOWITZ_DOCUMENTATION_URL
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
   crsp_daily_equity_clean
   daily_market_rf_clean
   daily_stock_excess_clean
   monthly_risk_free_clean
   monthly_stock_excess_clean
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

## Partitioned WRDS equity collections

Daily and monthly CRSP histories are intentionally exposed as iterator-backed collections rather
than one materialized frame. The default is 64 stable `permno` buckets. Daily SIZ and CIZ have
different SQL, cache labels, manifests, and `data_vintage` values. Licensed rows stay in the data
home; the collection manifest contains only query/content identities, row/date bounds, and unit
contracts. It also binds the registered clean pipeline's step names, versions, and explicit
parameters into `data_vintage`. Monthly targets are SIZ-only and keep stock, name-history, and
delist pulls independent; sensitivity transforms must use the raw iterator plus `run_step` so they
receive their own recipe identity.

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones.wrds_equity

.. autosummary::
   :toctree: generated
   :nosignatures:

   DailyEquityCollection
   DailyEquityManifestEntry
   MonthlyEquityTargetCollection
   MonthlyEquityManifestEntry
   MonthlyEquityRawPartition
   CRSP_RELEASE_MARKER_SQL
   crsp_daily_stock_sql
   crsp_daily_market_sql
   ff_daily_risk_free_sql
   crsp_monthly_stock_sql
   crsp_monthly_names_sql
   crsp_monthly_delist_sql
   ff_monthly_risk_free_sql
   siz_monthly_target_queries
   prepare_crsp_daily_equity
   load_crsp_daily_equity
   prepare_crsp_monthly_equity_targets
   load_crsp_monthly_equity_targets
```

## Numeraire view bridge

```{eval-rst}
.. currentmodule:: numeraire_dataset.zones.view

.. autosummary::
   :toctree: generated
   :nosignatures:

   to_cross_section_view
```
