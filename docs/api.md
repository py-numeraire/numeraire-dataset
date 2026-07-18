# API reference

The public surface: the tidyfinance-backed **sources** loaders, and the self-built **FRED-MD
builder**.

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
   load_goyal_welch
   load_gw_view
   to_multiasset_view
   to_timeseries_view
   data_vintage
   frame_data_vintage
   frame_provenance
   KEN_FRENCH_DAILY_MOMENTUM_URL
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
