# numeraire-dataset

[![PyPI](https://img.shields.io/pypi/v/numeraire-dataset.svg)](https://pypi.org/project/numeraire-dataset/)
[![Python versions](https://img.shields.io/pypi/pyversions/numeraire-dataset.svg)](https://pypi.org/project/numeraire-dataset/)
[![CI](https://github.com/py-numeraire/numeraire-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/py-numeraire/numeraire-dataset/actions/workflows/ci.yml)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

Open, reproducible **data loaders + builders** for
[`numeraire`](https://github.com/py-numeraire/numeraire). This package ships **code, not data**: it
fetches public (and, with your own WRDS credentials, licensed) sources and cleans them into tidy,
**point-in-time** tables that `numeraire` consumes. Part of the
[numeraire ecosystem](https://numeraire.py-numeraire.org/ecosystem.html).

## Install

```bash
pip install numeraire-dataset               # frame loaders + builders (tidyfinance backend)
pip install "numeraire-dataset[numeraire]"  # + the point-in-time view helpers (numeraire bridge)
pip install "numeraire-dataset[wrds]"       # + live CRSP/Compustat pulls (your own WRDS account)
pip install "numeraire-dataset[aqr]"        # + strict parsing of your local AQR BAB workbook
```

## Two layers

- **`sources`** — [**tidyfinance**](https://github.com/tidy-finance/py-tidyfinance) (MIT) is the
  primary backend for standard sources (Fama-French, Goyal-Welch, FRED, JKP, q-factors, OSAP).
  Thin loaders return tidy frames (+ an optional point-in-time view helper) with `data_vintage`
  provenance. Narrow direct-source adapters download the official Ken French daily Mom CSV, the
  frozen Global-q HXZ release, and the paired Pastor--Stambaugh author files when exact source bytes
  matter; their provenance includes content SHA-256 rather than pretending to be a tidyfinance
  vintage.
- **`builders`** — self-built ETL for what tidyfinance does *not* cover: **vintage-aware FRED-MD**
  (reference period × vintage × series, tcodes applied at build time) and, with your own
  credentials, WRDS panels. (The FRED-MD vintage/tcode design is a candidate to upstream into
  tidyfinance — once merged, its `sources` path could replace the local builder.)

## Why a separate project

`numeraire` (the framework) bundles only tiny public example slices. Anything that needs to be
**downloaded, merged across releases, or built from a subscription source** lives here, as
transparent open-source ETL — so the cleaning is auditable and re-runnable, and no licensed data is
ever redistributed inside a wheel. Build outputs land in a local cache (git-ignored), never the repo.

## Design: build once, read clean

```
raw vendor files  ──build (this package)──▶  tidy point-in-time table  ──read──▶  numeraire
   (download)            clean / tcode                [reference period × vintage × series]
```

- **The vintage axis is a column.** Each value carries the *reference period* it describes and the
  *vintage* (data release) it came from, so revisions are first-class and `asof` is leak-safe.
- **Stationarity transforms (FRED-MD tcodes) are applied at build time, per vintage** — never inside
  numeraire's main pipeline. `transform=False` keeps raw levels.
- **Availability lag (`L`) is NOT baked in.** It stays a read-time parameter in numeraire, so you can
  sweep it for robustness. The table stores only `(reference period, vintage, series…)`.

## Builders

| Builder | Source | License of output | Status |
|---|---|---|---|
| `fredmd` | FRED-MD monthly vintages (St. Louis Fed, McCracken-Ng) | public (cite McCracken-Ng 2016) | in progress |
| `famafrench` | Ken French Data Library | public (cite, carry copyright notice) | planned |
| `zones.wrds` | CRSP / Compustat panels (your WRDS account) | **not redistributable** — local only | implemented |
| `zones.wrds_equity` | Partitioned CRSP daily + monthly security inputs | **not redistributable** — local only | implemented |

## Usage

```python
# Standard public sources (frames; + view helpers with the `numeraire` extra):
from numeraire_dataset import (
    load_ff_factors,
    load_ff_momentum,
    load_ff_portfolio_view,
    load_gw_view,
    load_hxz_q4_factors,
    load_hxz_q_factor_legs,
    load_hkm_paper_data,
    load_aqr_bab_original,
    load_daniel_moskowitz_momentum,
    load_pastor_stambaugh_historical_beta_portfolios,
    load_pastor_stambaugh_liquidity,
)

ff = load_ff_factors()                       # decimal FF3/RF, monthly dates at month-end
assets, assets_vintage = load_ff_portfolio_view(portfolio_set="industry_10")
daily_mom = load_ff_momentum(freq="daily")  # official trading-day dates; percent -> decimal
liquidity = load_pastor_stambaugh_liquidity()
liq_deciles = load_pastor_stambaugh_historical_beta_portfolios()
q4 = load_hxz_q4_factors(start_date="1972-01-01", end_date="2012-12-31")
q4_legs = load_hxz_q_factor_legs(start_date="1972-01-01", end_date="2012-12-31")
# Caller-obtained AQR Original workbook: validated in memory, never copied or cached.
bab_original = load_aqr_bab_original("/path/to/Betting-Against-Beta-Equity-Factors-Monthly.xlsx")
# Caller-obtained Daniel--Moskowitz archive; `contract` explicitly pins its text layout + identity.
dm_momentum = load_daniel_moskowitz_momentum(
    "/path/to/DM_data_2014_02.tar.gz", contract=contract
)
# Fixed official HKM paper archive: downloads only to memory, or pass path="/local/archive.zip".
hkm = load_hkm_paper_data(frequency="quarterly")
hkm_bonds = hkm.complete_case("us_bonds")
# `assets` is a returns-only 10-industry TimeSeriesView; FF25 Size/B-M and Mom/WML are supported
# at monthly and daily frequencies.
view, vintage = load_gw_view(start_date="1926-07-01", end_date="2020-12-31")
# → feed `view` straight into numeraire's backtest_forecast; `vintage` is the provenance stamp.

# Vintage-aware FRED-MD (what tidyfinance lacks) via the local builder:
from numeraire_dataset.builders import fredmd

paths = fredmd.download(vintages=["2025-01", "2025-02", "2025-03"], dest="~/.numeraire_data")
table = fredmd.build_table(paths, transform=True)   # tidy [reference, vintage, series…]
```

### Frame loaders vs. `*_view` helpers

The split is intentional, not an oversight. **Frame loaders** (`load_ff_factors`,
`load_ff_momentum`, `load_ff_portfolios`, `load_goyal_welch`, the HXZ loaders, and the
Pastor--Stambaugh, Daniel--Moskowitz, and HKM loaders)
return plain tidy `pandas` frames and carry **no `numeraire` dependency**, so they are usable on
their own. HKM groups its three related frames in a frozen result object; it still has no view or
`numeraire` dependency. The **`*_view` helpers**
(`load_ff_portfolio_view`, `load_gw_view`, `zones.view`) add the
optional bridge into a `numeraire` view plus a `data_vintage` stamp, and only import `numeraire`
lazily (install the `[numeraire]` extra). A frame loader is therefore a strict subset of the
work a view helper does — the names differ because their return contracts and dependency footprints
differ, and both are kept rather than collapsed into one signature.

`load_ff_momentum(freq="daily")` is the documented backend exception: it downloads the official
[Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
zip directly into memory, validates its header/footer and values, and never writes the raw file.
Use `frame_provenance(frame)` or `frame_data_vintage(frame)` to retrieve the official URL, source
as-of timestamp, parse recipe, and SHA-256 digest. Source returns remain subject to the Data
Library's copyright and terms; this package distributes only loader code.

The HXZ loaders are fixed-release exceptions for
[Hou, Xue, and Zhang (2015)](https://doi.org/10.1093/rfs/hhu068). They fetch the two official
[Global-q factor files](https://global-q.org/factors.html) for the 2025-02-16 release directly into
memory, require their published byte counts, row counts, and SHA-256 digests, and validate the full
1967-01--2024-12 calendar before slicing. `load_hxz_q4_factors()` returns exactly
`date, risk_free, mkt_excess, me, ia, roe`: its q5 carrier's `R_EG` column is validated but excluded
from the original 2015 q4 model. `load_hxz_q_factor_legs()` returns the complete monthly 2x3x3
size/investment/profitability grid and preserves both total (`ret_vw`) and ex-dividend (`retx_vw`)
value-weighted returns. Official return columns are percent and both loaders convert them to
decimals. Redirects must remain on HTTPS `global-q.org`; no mirror, cache, or raw-file distribution
is used. Global-q states no explicit redistribution licence for these CSVs, so package distributions
contain loader code only and provenance marks the source bytes non-redistributable.
The 1967--1971 observations are the current Global-q release's backward extension; reproducing the
paper's reported sample still requires an explicit 1972-01--2012-12 slice, as in the example above.

The two Pastor--Stambaugh loaders likewise fetch only into memory from the year-stamped
[official author files](https://faculty.chicagobooth.edu/lubos-pastor/data). They validate the
author envelope, monthly continuity, units, missing sentinels, and the historical-beta deciles'
declared date range. `innov_liq` retains the downloaded scale, while `liquidity_innovation` exposes
the explicit `innov_liq / 100` contract used by the paper-reproduction integration; `traded_liq`
and all decile columns are decimal returns. Decile returns are total returns, so subtract the
same-month `risk_free` column from `load_ff_factors()` before using them as test-asset excess
returns. The author revises the full histories: provenance marks each pull as a latest/revised,
non-PIT snapshot and pins its URL, HTTP metadata, retrieval time, parser recipe, and raw-byte SHA.
The downloaded historical-beta deciles are not the predicted-beta portfolios used in paper Table 6.
No mirror fallback or raw-file redistribution is performed.

`load_aqr_bab_original(path)` is stricter still: it accepts only a caller-supplied local `.xlsx`
from the [AQR Original-paper dataset page](https://www.aqr.com/Insights/Datasets/Betting-Against-Beta-Original-Paper-Data),
never downloads, searches for, copies, or caches it, and records a path-free content SHA-256. The
Office envelope, exact sheets/header, formula-free cells, official paper hyperlink, `YYYYMM`
calendar, full 1929-04--2012-03 U.S. range, and exact `0.00%` display format are validated. The
underlying workbook values are already decimal returns—the percentage format is presentation—so
the loader preserves them without dividing by 100. The workbook remains subject to
[AQR's terms](https://www.aqr.com/terms-of-use) and is never included in package distributions.

`load_daniel_moskowitz_momentum(path, contract=...)` is the corresponding path-only surface for a
caller-obtained `DM_data_2014_02.tar.gz`. It never downloads, extracts, copies, or caches the
archive. Every tar member must be one of the twelve exact root-level regular text files listed in
the authors' [portfolio documentation](https://www.kentdaniel.net/data/momentum/mom_data.pdf);
paths, links, devices, duplicate names, incomplete member sets, and unsafe size/compression
or text-record/field envelopes are rejected. The public immutable
`DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS` tuple exposes that allowlist for an external specification.
Secure traversal of every local path component requires POSIX `dir_fd` and `O_NOFOLLOW` support;
the loader fails closed before reading on platforms without those primitives.

The documentation identifies member names and portfolio semantics, but not a reliable
machine-readable delimiter/header/column layout. The loader therefore has no guessed parser
default. A frozen `DanielMoskowitzArchiveContract` supplies separate daily and monthly
`DanielMoskowitzMemberContract` values with the delimiter, header/data records, exact date and ten
decile columns, date format, source unit, and optional expected SHA/date/row envelopes. The result's
`daily` and `monthly` frames are canonical decimal simple returns:
`date, decile_1, ..., decile_10, wml`, where `wml = decile_10 - decile_1`. Provenance records the
actual archive/member hashes and never the local path. Without caller-pinned expected hashes, it
explicitly does not establish a paper-exact identity.

That archive contains momentum portfolios, counts, and market-equity summaries—not the separate
market-state inputs used by the dynamic strategy. A paper reproduction must independently source
and version monthly market **total** returns for the bear-state signal, daily market **excess**
returns for market variance, and the relevant risk-free series. The loader does not relabel one as
another or imply that the archive alone supports the dynamic-strategy tables.

`load_hkm_paper_data(frequency="quarterly" | "monthly", path=None)` is the fixed-release loader for
the original 1970Q1--2012Q4 He--Kelly--Manela cross-sectional files. With no path it downloads the
one [official author ZIP](https://asaf.manela.org/data/) to memory; an explicit local path must have
the identical frozen SHA-256. All seven root-level members, five CSV schemas/calendars, ZIP sizes,
compression ratios, duplicate names, and paths are validated without extracting or executing the
bundled Julia file. The updated 2000--2018 daily and 1970--2018 monthly/quarterly factor-only files
are validated but intentionally not exposed, so they cannot silently extend the paper sample.

The result separates decimal `factors`, the unbalanced 124-column `excess_returns` panel, and
`asset_metadata`. Source `mkt_rf`/`rf` become `mkt_excess`/`risk_free`; each test asset is converted
from the author's total/net return to excess return by subtracting same-period RF. The redundant
`All_01`--`All_124` block must duplicate the seven named asset classes cell-for-cell and is omitted
after validation. `complete_case(asset_class)` aligns one class only; it never drops dates because
another class starts later.

The author's page permits the data and code to be used free of charge for non-commercial purposes
and provides them as-is, but gives no general redistribution grant. Several test assets come from
third-party sources cited in the paper. The archive, CSVs, README, and Julia code are never bundled,
cached, or rehosted; path-free provenance records their official identity and
`redistributable=false`.

### Large WRDS security panels

`zones.wrds_equity.prepare_crsp_daily_equity(...)` caches the CRSP daily stock history as 64 stable
`permno` buckets by default, plus separate CRSP DSI value-weighted market and Fama--French daily RF
inputs. A same-vintage immutable `max(crspm.msf_v2.mthcaldt)` release marker is checked against WRDS
before any new bucket and after all pulls, so an interrupted run cannot mix two CRSP releases; drift
fails with an instruction to choose a new vintage. The marker is part of the canonical manifest and
`data_vintage`. It publishes a path-free manifest only after every immutable input is complete
(`partitions + 3` caches including the marker). Consume
`DailyEquityCollection.iter_stock_partitions()` (or its clean counterpart) one bucket at a time;
there is intentionally no full-concatenation API. Legacy SIZ data are the default, while CIZ is an
explicit sensitivity convention with a distinct cache/manifest identity.

WRDS `ff.factors_daily.rf` is a decimal simple return (not percentage points) and currently begins
in July 1926. A January 1926 CRSP request therefore has an uncovered early RF calendar: cleaning
raises rather than forward-filling or assigning zero. Licensed parquet remains under
`$NUMERAIRE_DATA` (outside the repository by default) and is never packaged.
For a BAB reproduction, use 1926-07-01 as the effective daily start; it still provides more than
the paper's 750 required warm-up sessions before the Original factor begins in April 1929.

For monthly security targets, `prepare_crsp_monthly_equity_targets(...)` publishes a separate,
SIZ-only collection with `MSF`, date-overlapping `MSENAMES`, and `MSEDELIST` pulled independently
for every bucket, followed by one small monthly FF RF input (`3 * partitions + 2` immutable caches,
including the shared release marker). The same before/after marker gate protects monthly retries.
Keeping delists independent avoids dropping terminal-only months through an MSF inner join.
`iter_clean_partitions()` fixes the paper-facing choices `exchanges=None` and
`performance_delist_fill=None`, and returns `source_ret`, `dlret`, adjusted `ret`, month-end decimal
`risk_free`, and `excess_ret` side-by-side. The WRDS monthly RF source is first-of-month labeled;
the cleaner verifies decimal units and one row per month before relabeling it to target month-end.
The manifest and `data_vintage` bind every registered clean-step name/version and these explicit
parameters. Run a sensitivity from `iter_raw_partitions()` through `zones.run_step` under its own
recipe identity rather than changing the paper-facing iterator invisibly.

## Citation

`numeraire-dataset` is a companion to `numeraire`. If you use the ecosystem in your research, please
cite `numeraire` — see [How to cite](https://github.com/py-numeraire/numeraire#how-to-cite).

License: **BSD-3-Clause** (code). Source datasets keep their own terms — see each builder's docstring.
