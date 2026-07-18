# User guide

The package has two layers: **sources** (tidyfinance-primary loaders for standard data) and
**builders** (self-built ETL for what tidyfinance does not cover). Reference reproductions keep
their own pinned fixtures; the loaders here are for convenience, exploration, and building those
fixtures.

## Sources

The source loaders return tidy `pandas` frames.
[tidyfinance](https://github.com/tidy-finance/py-tidyfinance) is the primary backend; portfolio
frames carry inspectable source provenance, and the view helpers return their `data_vintage`
explicitly.

```python
from numeraire_dataset import (
    load_ff_factors,
    load_ff_momentum,
    load_ff_portfolios,
    load_goyal_welch,
)

ff = load_ff_factors()          # date, mkt_excess, smb, hml, risk_free  (decimals)
industry = load_ff_portfolios(portfolio_set="industry_10")  # date + ten decimal returns
daily_mom = load_ff_momentum(freq="daily")                  # date + canonical decimal `mom`
gw = load_goyal_welch()         # the Goyal–Welch predictor set
```

`load_ff_portfolios` also supports `portfolio_set="size_bm_25"` and `"momentum"` (the Ken French
Mom/WML factor) at monthly and daily frequencies. Because Mom is a factor, `load_ff_momentum` is its
clearer primary name; the portfolio-shaped compatibility path delegates to it. Monthly observations
are timestamped at month-end, when the return is realized, rather than at the source's month-start
period label.

Daily Mom is one documented exception to the tidyfinance backend: tidyfinance currently returns no
observations for that release, so the loader downloads the official Ken French CSV zip directly
into memory. It requires the published header/footer, preserves trading-day dates, converts percent
returns to decimals, and rejects duplicate dates, source missing sentinels, and non-finite values.
No raw file is written. `frame_provenance(daily_mom)` includes the official HTTPS URL, HTTP source
as-of timestamp, content SHA-256, and parsing recipe; `frame_data_vintage(daily_mom)` returns the
non-secret source-vintage prefix of the value returned by
`load_ff_portfolio_view(portfolio_set="momentum", freq="daily")`; the latter appends its
complete-case view recipe.

### Frame loaders vs. view helpers

The split is intentional. **Frame loaders** (`load_ff_factors`, `load_ff_momentum`,
`load_ff_portfolios`, `load_goyal_welch`) return plain tidy frames and carry **no numeraire
dependency**, so they are usable on their own. The **view helpers** (`load_ff_portfolio_view`,
`load_gw_view`, `to_multiasset_view`, `to_timeseries_view`) add the optional bridge into a numeraire
{class}`~numeraire.core.data.TimeSeriesView` plus a `data_vintage` stamp, importing numeraire lazily
(install the `[numeraire]` extra):

```python
from numeraire_dataset import load_ff_portfolio_view, load_gw_view

assets, assets_vintage = load_ff_portfolio_view(portfolio_set="industry_10")
view, vintage = load_gw_view(start_date="1926-07-01", end_date="2020-12-31")
# view -> feed straight into numeraire's backtest; vintage -> the provenance string
```

## Builders

Self-built ETL for what tidyfinance does not provide. The flagship is **vintage-aware FRED-MD**:
a real-time macro panel indexed by *reference period × vintage × series*, with the FRED-MD
stationarity transforms (tcodes) applied at build time, per vintage — so revisions are first-class
and an `asof` read is leak-safe.

```python
from numeraire_dataset.builders import fredmd

paths = fredmd.download(vintages=["2025-01", "2025-02", "2025-03"], dest="~/.numeraire_data")
table = fredmd.build_table(paths, transform=True)   # tidy [reference, vintage, series…]
```

`transform=False` keeps raw levels. The availability lag stays a read-time parameter in numeraire
(not baked into the table), so you can sweep it for robustness. See {doc}`api` for the full builder
surface (`download`, `download_archive`, `read_vintage`, `apply_tcode`, `build_table`,
`build_from_dir`).

## Data zones (WRDS-scale)

For subscription panels (CRSP / Compustat, via your own WRDS account), the package uses a three-zone
**raw → clean → view** lifecycle that pins preprocessing as tightly as the model, so a result's
`data_vintage` traces back to the exact normalized rows/schema/query and transform recipe. The
design is described in {doc}`data-zones-design`.

Annual Compustat exposes two intentionally different clean contracts. `compustat_annual_clean`
retains its configurable `datadate + report_lag_months` heuristic for compatibility.
`compustat_annual_formation_clean` instead preserves the raw `revt`, `cogs`, `at`, `gp`, `fyear`,
`fyr`, and `sic` fields and stamps every fiscal year ending in calendar year *t* with a June 30,
*t+1* `formation_date`. It does not fill missing cost of goods sold, filter on book equity, or
construct a method-specific profitability signal.

The CRSP clean table retains stock months and delist-only terminal months. `is_terminal`, `dlret`,
and `dlstcd` make the terminal-return convention visible; a delist-only row keeps missing market
capitalization instead of inventing a price or share count.

Raw WRDS vintages are immutable only after parquet and `_meta.json` have been atomically published
together. Every cache-reading API validates the stored query, row count, values, and semantic
schema. The schema-aware digest distinguishes nullable/extension dtypes, categorical order, and
timezone, plus object-scalar types and missing sentinels, even when displayed values or pandas'
default value hashes match. A cache created under an older digest contract must be rebuilt under a
new vintage label. Clean recipe hashes bind the raw source/vintage, query hash, semantic digest and
digest-contract version, and `snapshot`/`vintage` PIT status. Consequently, changing only a raw
source's methodological PIT label still moves the clean `data_vintage`; consult the matching lock
entry to audit the complete identity.
