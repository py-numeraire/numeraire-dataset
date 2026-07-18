# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Versions are tag-driven (`hatch-vcs`); the first tagged release will be `0.1.0`.

## [Unreleased]

### Added

- Public Ken French multi-asset loaders for the 10 Industry and 25 Size--Book-to-Market panels and
  the momentum (Mom/WML) factor, all monthly or daily. `load_ff_momentum` names the factor surface
  explicitly; the existing `portfolio_set="momentum"` path delegates to it. Monthly Mom remains on
  the primary tidyfinance backend. Because tidyfinance's daily Mom path currently returns no
  observations, daily Mom uses an in-memory, strict parser for the official Ken French CSV zip and
  records its URL, HTTP source timestamp, content SHA-256, and parse recipe. No raw download is
  persisted. `frame_provenance` / `frame_data_vintage` expose that metadata, and the view bridge
  preserves it.

### Fixed

- Annual Compustat investment growth now preserves missing total assets instead of implicitly
  forward-filling them. A missing observation leaves both adjacent growth rates missing, and the
  clean-step version is bumped so prior cached recipes cannot be mistaken for the corrected output.

## [0.1.1] - 2026-07-07

Documentation refresh only — no functional changes.

### Added

- A Sphinx documentation site at <https://dataset.py-numeraire.org/>, with an intersphinx bridge
  into numeraire so `{class}` references resolve onto the parent docs.

### Changed

- Refreshed the README with badges, an ecosystem cross-link, and a citation pointer; corrected
  stale "numeraire is not on PyPI yet" comments in packaging metadata.

## [0.1.0] - 2026-07-06

### Added

- **`sources` — tidyfinance-backed loaders.** Thin loaders over
  [tidyfinance](https://github.com/tidy-finance/py-tidyfinance) for standard public sources
  (Fama-French factors, Goyal-Welch predictors, and the FRED / JKP / q-factor / OSAP surface it
  covers). Frame loaders (`load_ff_factors`, `load_goyal_welch`) return tidy frames and stay
  `numeraire`-free; the `*_view` helpers (`load_gw_view`) add an optional `numeraire` bridge and a
  `data_vintage` provenance stamp. This frame-vs-view split is intentional — see the README note.
- **Raw → clean → view data zones.** A step registry with recipe-hash chaining
  (`register_step` / `run_step` / `recipe_hash`), deterministic clean builders for the standard
  WRDS-schema panels (`crsp_monthly_clean`, `compustat_annual_clean`,
  `compustat_quarterly_clean`, `ccm_links_clean`), a `DataLock` from which a numeraire result's
  `data_vintage` is derived, and a `zones.view` bridge (`to_cross_section_view`) that lifts a
  clean panel into a numeraire `CrossSectionView`. The clean builders are pure transforms and run
  without credentials; only `zones.wrds` performs live, credentialed pulls.
- **`builders/fredmd` — vintage-aware FRED-MD.** Self-built ETL for what tidyfinance does not
  cover: FRED-MD monthly vintages (reference period x vintage x series) with McCracken-Ng tcodes
  applied at build time (`transform=True`), plus vintage archive download/cache helpers.
- **WRDS zone (`zones.wrds`), optional `[wrds]` extra.** Live CRSP / Compustat pulls into the raw
  zone from environment-only credentials (nothing written to disk), each cached as parquet with a
  `_meta.json` query-hash sidecar in the outside-repo data home — licensed bytes never enter git.
  Deselected in CI (network + wrds markers); the module imports fine without the extra.
- **Packaging** — BSD-3 license, PEP 561 `py.typed`, per-version classifiers, and CI (lint,
  format, basedpyright, pytest, build) plus an inert Trusted-Publishing release workflow.

### Notes

- Ships **code, not data.** No licensed or redistributable data is bundled; build outputs land in
  a local, git-ignored cache. Public/synthetic fixtures and mocked pulls only in tests.
