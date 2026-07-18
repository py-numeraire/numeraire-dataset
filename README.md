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
```

## Two layers

- **`sources`** — [**tidyfinance**](https://github.com/tidy-finance/py-tidyfinance) (MIT) is the
  primary backend for standard sources (Fama-French, Goyal-Welch, FRED, JKP, q-factors, OSAP).
  Thin loaders return tidy frames (+ an optional point-in-time view helper) with `data_vintage`
  provenance. One explicit clean-room fallback downloads the official Ken French daily Mom CSV,
  which tidyfinance currently exposes without observations; its provenance includes a content
  SHA-256 rather than pretending to be a tidyfinance vintage.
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

## Usage

```python
# Standard public sources (frames; + view helpers with the `numeraire` extra):
from numeraire_dataset import (
    load_ff_factors,
    load_ff_momentum,
    load_ff_portfolio_view,
    load_gw_view,
)

ff = load_ff_factors()                       # date, mkt_excess, smb, hml, risk_free  (decimals)
assets, assets_vintage = load_ff_portfolio_view(portfolio_set="industry_10")
daily_mom = load_ff_momentum(freq="daily")  # official trading-day dates; percent -> decimal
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
`load_ff_momentum`, `load_ff_portfolios`, `load_goyal_welch`) return plain tidy `pandas` frames and
carry **no `numeraire` dependency**, so they are usable on their own. The **`*_view` helpers**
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

## Citation

`numeraire-dataset` is a companion to `numeraire`. If you use the ecosystem in your research, please
cite `numeraire` — see [How to cite](https://github.com/py-numeraire/numeraire#how-to-cite).

License: **BSD-3-Clause** (code). Source datasets keep their own terms — see each builder's docstring.
