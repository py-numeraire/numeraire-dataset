# numeraire-dataset

Open, reproducible **data builders** for [`numeraire`](https://github.com/py-numeraire/numeraire).
This package ships **code, not data**: it fetches public (and, with your own WRDS credentials,
licensed) sources and cleans them into tidy, **point-in-time** tables that `numeraire` consumes.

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
| `wrds.*` | CRSP / Compustat factor panels (your WRDS account) | **not redistributable** — local only | planned |

## Usage (target)

```python
from numeraire_dataset.builders import fredmd

paths = fredmd.download(vintages=["2025-01", "2025-02", "2025-03"], dest="~/.numeraire_data")
table = fredmd.build_table(paths, transform=True)   # tidy [reference, vintage, series…]
```

License: **BSD-3-Clause** (code). Source datasets keep their own terms — see each builder's docstring.
