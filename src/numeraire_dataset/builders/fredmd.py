"""Build a tidy, point-in-time table from FRED-MD monthly vintages (McCracken-Ng).

FRED-MD ships one CSV per monthly **vintage** (file ``YYYY-MM.csv``): row 1 is the header
(``sasdate`` + ~128 series), row 2 is the ``Transform:`` row of stationarity codes (tcodes), and
the body is monthly levels with ``sasdate`` (the reference period) as ``M/1/YYYY``.

This builder stacks vintages into one wide table ``[ref_date, vintage, <series...>]`` — the
**vintage axis becomes a column** (Croushore-Stark's term; the same word as numeraire's
``data_vintage``) so revisions are first-class. Naming: ``ref_date`` = the reference period (FRED-MD's
``sasdate``, anchored to month-end); ``vintage`` = the snapshot identity (the file month, as a
month-end date).

Two rules that keep downstream point-in-time use correct:

* **tcode transforms are applied per vintage, here at build time** — never across vintages and never
  in numeraire's main pipeline. ``transform=False`` keeps raw levels.
* **The availability lag ``L`` is NOT encoded here.** It stays a read-time parameter in numeraire
  (``asof`` uses ``vintage + L``), so it can be swept. This table stores only what was observed.

Different series carry different publication lags, so each vintage's latest reference periods are
missing for late-released series — the **ragged edge** (Wallis 1986). It is preserved as NaN.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FRED_MD_BASE = "https://files.stlouisfed.org/files/htdocs/fred-md/monthly"
_UA = "Mozilla/5.0 (numeraire-dataset; +https://github.com/py-numeraire/numeraire-dataset)"

REF_COL = "ref_date"
VINTAGE_COL = "vintage"
_DATE_COL = "sasdate"
_TRANSFORM_LABEL = "Transform:"


def download(
    vintages: list[str], dest: str | Path, *, base: str = FRED_MD_BASE, timeout: int = 60
) -> list[Path]:
    """Download FRED-MD vintage files ``<vintage>.csv`` into ``dest``; return the local paths.

    ``vintages`` are ``"YYYY-MM"`` labels (or ``"current"``). Public data (St. Louis Fed); cite
    McCracken & Ng (2016). Network egress to ``files.stlouisfed.org`` is required.
    """
    out_dir = Path(dest).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for v in vintages:
        out = out_dir / f"{v}.csv"
        req = urllib.request.Request(f"{base}/{v}.csv", headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out.write_bytes(resp.read())
        paths.append(out)
    return paths


def apply_tcode(x: np.ndarray, code: int) -> np.ndarray:
    """Apply a FRED-MD stationarity transform (codes 1-7) to a level series (NaN-padded at start).

    1 level, 2 diff, 3 diff^2, 4 log, 5 dlog, 6 dlog^2, 7 diff(x_t/x_{t-1} - 1). All are causal
    (use only past values), so applying them per vintage is point-in-time safe.
    """
    x = np.asarray(x, dtype=np.float64)
    if code == 1:
        return x
    if code == 2:
        return np.append([np.nan], np.diff(x))
    if code == 3:
        return np.append([np.nan, np.nan], np.diff(x, n=2))
    if code == 4:
        return np.log(x)
    if code == 5:
        return np.append([np.nan], np.diff(np.log(x)))
    if code == 6:
        return np.append([np.nan, np.nan], np.diff(np.log(x), n=2))
    if code == 7:
        g = np.append([np.nan], x[1:] / x[:-1] - 1.0)
        return np.append([np.nan], np.diff(g))
    raise ValueError(f"unknown FRED-MD tcode {code!r} (expected 1-7)")


def read_vintage(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read one FRED-MD vintage file → ``(levels, tcodes)``.

    ``levels`` is ``(ref_date x series)`` of raw monthly levels (``ref_date`` = ``sasdate`` at
    month-end); ``tcodes`` maps each series to its transform code from the ``Transform:`` row.
    """
    raw = pd.read_csv(path)
    if raw.columns[0] != _DATE_COL:
        raise ValueError(f"{path}: expected first column {_DATE_COL!r}, got {raw.columns[0]!r}")
    series_cols = list(raw.columns[1:])

    tcode_row = raw.iloc[0]
    if str(tcode_row[_DATE_COL]).strip() != _TRANSFORM_LABEL:
        raise ValueError(f"{path}: row 2 is not the {_TRANSFORM_LABEL!r} tcode row")
    tcodes = pd.Series(
        {c: int(float(tcode_row[c])) for c in series_cols}, name="tcode", dtype="int64"
    )

    body = raw.iloc[1:].copy()
    ref = pd.to_datetime(body[_DATE_COL], format="%m/%d/%Y", errors="coerce")
    body = body[ref.notna()]
    ref = ref[ref.notna()].dt.to_period("M").dt.to_timestamp("M")
    levels = body[series_cols].apply(pd.to_numeric, errors="coerce")
    levels.index = pd.DatetimeIndex(ref, name=REF_COL)
    return levels, tcodes


def _vintage_month_end(label: str) -> pd.Timestamp:
    """``"2025-02"`` → that month's end (the vintage's identity as a date)."""
    return pd.Period(label, freq="M").to_timestamp("M")


def build_table(
    paths: list[str | Path],
    *,
    transform: bool = True,
    series: list[str] | None = None,
) -> pd.DataFrame:
    """Stack FRED-MD vintage files into one wide point-in-time table ``[ref_date, vintage, series]``.

    Each file's name stem must be its ``YYYY-MM`` vintage label. ``transform`` applies each series'
    tcode **per vintage** (causal, PIT-safe); ``transform=False`` keeps raw levels. ``series``
    subsets the columns (e.g. a curated public-agency slice). Rows are the ragged edge as-is (NaN).
    """
    frames: list[pd.DataFrame] = []
    for p in paths:
        p = Path(p)
        label = p.stem
        levels, tcodes = read_vintage(p)
        if series is not None:
            levels = levels[series]
            tcodes = tcodes[series]
        if transform:
            levels = pd.DataFrame(
                {c: apply_tcode(levels[c].to_numpy(), int(tcodes[c])) for c in levels.columns},
                index=levels.index,
            )
        frame = levels.reset_index()
        frame.insert(1, VINTAGE_COL, _vintage_month_end(label))
        frames.append(frame)

    table = pd.concat(frames, ignore_index=True)
    return table.sort_values([VINTAGE_COL, REF_COL]).reset_index(drop=True)


def tcode_sidecar(path: str | Path, *, series: list[str] | None = None) -> pd.DataFrame:
    """``[series, tcode]`` metadata from one vintage (tcodes are stable across vintages)."""
    _, tcodes = read_vintage(path)
    if series is not None:
        tcodes = tcodes[series]
    return tcodes.rename_axis("series").reset_index()
