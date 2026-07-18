"""Clean-zone builders: CRSP monthly, Compustat annual, and CCM links — as registered steps.

Each builder is a pure ``frame(s) -> frame`` step following the tidy-finance / CIZ (CRSP-Compustat
merged, "Center for Research in Security Prices" conventions) recipe, with every filter/threshold an
**explicit parameter** so it participates in the recipe hash (preprocessing is pinned like the
method). These transform *already-pulled* raw frames, so they are testable on synthetic frames with
the WRDS schema — no live credentials needed. Live validation rides the ``WRDS-CRED`` golden tier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from numeraire_dataset.zones.steps import step

# CRSP delisting codes with a known performance-related delisting return convention (CIZ / Shumway):
# a missing delisting return for these codes is replaced by -30% (partial recovery assumption).
_PERF_DELIST = (500, *range(520, 585))
_PERF_DELIST_FILL = -0.30


@step(
    name="crsp_monthly_clean",
    version=1,
    inputs=["msf", "msenames", "msedelist"],
    output="crsp_monthly_clean",
)
def crsp_monthly_clean(
    msf: pd.DataFrame,
    msenames: pd.DataFrame,
    msedelist: pd.DataFrame,
    *,
    share_codes: tuple[int, ...] = (10, 11),
    exchanges: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """Tidy monthly CRSP: common-stock filter, delisting-adjusted returns, month-end mktcap.

    ``msf`` = monthly stock file (``permno, date, ret, prc, shrout``); ``msenames`` = the name
    history (``permno, namedt, nameendt, shrcd, exchcd``); ``msedelist`` = delisting returns
    (``permno, date, dlret, dlstcd``). Keeps ``shrcd in share_codes`` and ``exchcd in exchanges``
    (default common stock on NYSE/AMEX/NASDAQ), adjusts returns for delisting (missing perf-delist
    returns filled at -30%), and computes ``mktcap = |prc| * shrout`` (thousands -> $millions).

    Merge cardinality is validated so a duplicated name/delist record raises instead of silently
    duplicating a firm-month's return: the name-window join must resolve to at most one name record
    per firm-month (overlapping ``msenames`` windows raise), and the delisting join is many-to-one
    on ``(permno, date)``. A **genuinely missing** monthly ``ret`` (no delisting that month) is kept
    as ``NaN`` rather than fabricated as a flat ``0.0`` — only a delisting month treats a missing
    price return as ``0`` so the delisting return still compounds in (the standard CRSP convention).
    """
    df = msf.copy()
    df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
    names = msenames.copy()
    # join the name record in force at each date (namedt <= date <= nameendt)
    names["namedt"] = pd.to_datetime(names["namedt"])
    names["nameendt"] = pd.to_datetime(names["nameendt"]).fillna(pd.Timestamp("2100-12-31"))
    name_cols = ["permno", "namedt", "nameendt", "shrcd", "exchcd"]
    # a permno legitimately has multiple name records (successive windows), so the join is m:m by
    # construction; the window filter must then leave at most one row per firm-month. Overlapping
    # windows would duplicate a return, so we guard the post-filter (permno, date) uniqueness.
    df = df.merge(names[name_cols], on="permno", how="left")
    df = df[(df["date"] >= df["namedt"]) & (df["date"] <= df["nameendt"])]
    df = df[df["shrcd"].isin(share_codes) & df["exchcd"].isin(exchanges)]
    dup = df.duplicated(subset=["permno", "date"])
    if dup.any():
        n = int(dup.sum())
        raise ValueError(
            f"overlapping msenames windows produced {n} duplicate (permno, date) row(s); "
            "a firm-month resolved to more than one name record"
        )

    de = msedelist.copy()
    de["date"] = pd.to_datetime(de["date"]) + pd.offsets.MonthEnd(0)
    df = df.merge(
        de[["permno", "date", "dlret", "dlstcd"]],
        on=["permno", "date"],
        how="left",
        validate="m:1",  # at most one delisting record per firm-month
    )
    perf = df["dlstcd"].isin(_PERF_DELIST) & df["dlret"].isna()
    df.loc[perf, "dlret"] = _PERF_DELIST_FILL
    has_delist = df["dlret"].notna()  # a delisting return applies this firm-month
    dlret = df["dlret"].fillna(0.0)
    # keep a genuinely missing return NaN; only zero-fill the price return in a delisting month
    ret = df["ret"].where(~(df["ret"].isna() & has_delist), 0.0)
    df["ret"] = (1.0 + ret) * (1.0 + dlret) - 1.0

    df["mktcap"] = (df["prc"].abs() * df["shrout"]) / 1000.0  # shrout in thousands -> $millions
    out = df[["permno", "date", "ret", "mktcap", "exchcd", "shrcd"]].copy()
    out = out.sort_values(["permno", "date"], kind="stable").reset_index(drop=True)
    return out


@step(name="compustat_annual_clean", version=3, inputs=["funda"], output="compustat_annual_clean")
def compustat_annual_clean(
    funda: pd.DataFrame,
    *,
    min_book_equity: float = 0.0,
    report_lag_months: int = 6,
) -> pd.DataFrame:
    """Tidy annual Compustat: book equity, operating profitability, and asset-growth investment.

    ``be`` = stockholders' equity (``seq``, else ``ceq+pstk``, else ``at-lt``) + deferred taxes
    (``txditc``) - preferred stock (``pstkrv``, else ``pstkl``, else ``pstk``); rows with
    ``be <= min_book_equity`` are dropped. ``op`` = (``revt`` - ``cogs`` - ``xsga`` - ``xint``)/be.
    ``inv`` = year-over-year growth in total assets (``at``), by ``gvkey``. Growth is missing when
    either the current or immediately preceding row contains a missing asset value; the builder
    never carries an older asset value across that missing-value row.

    **Point-in-time availability.** Annual fundamentals are *not* public at the fiscal-period end
    (``datadate``); the 10-K is filed months later. Joining a return panel at ``datadate`` would
    look ahead. So this emits an **``avail_date`` = ``datadate`` + ``report_lag_months``** column
    (month-end stamped) and downstream view builders join point-in-time on ``avail_date``, never on
    ``datadate``. The default ``report_lag_months=6`` follows the Fama-French convention —
    accounting data for a fiscal year ending in calendar year *t-1* is used from June of year *t*, a
    conservative ~6-month minimum gap that holds even for a December fiscal-year end (the shortest
    FF gap). It is
    an explicit parameter so a study can widen the lag for robustness; because it participates in
    the recipe hash, changing it changes the table's ``data_vintage``. (The sibling
    ``compustat_quarterly_clean`` dates availability off the actual ``rdq`` announcement instead,
    which is finer-grained; the annual file carries no announcement date, so a fixed lag is used.)

    Output columns: ``gvkey, datadate, avail_date, be, op, inv, at``.
    """
    df = funda.copy()
    df["datadate"] = pd.to_datetime(df["datadate"]) + pd.offsets.MonthEnd(0)

    def _c(col: str) -> pd.Series:
        return df[col] if col in df else pd.Series(np.nan, index=df.index)

    equity = _c("seq").fillna(_c("ceq") + _c("pstk")).fillna(_c("at") - _c("lt"))
    pref = _c("pstkrv").fillna(_c("pstkl")).fillna(_c("pstk")).fillna(0.0)
    df["be"] = equity + _c("txditc").fillna(0.0) - pref
    df = df[df["be"] > min_book_equity]

    df["op"] = (
        _c("revt") - _c("cogs").fillna(0.0) - _c("xsga").fillna(0.0) - _c("xint").fillna(0.0)
    ) / df["be"]

    df = df.sort_values(["gvkey", "datadate"], kind="stable")
    # Missing assets mean the adjacent-year growth rate is unknown. Pandas' historical default
    # forward-filled within each group before calculating the percentage change, which fabricated
    # a 0% observation at the gap and a multi-period change after it. Explicitly preserve missing
    # values so investment is defined only from two adjacent, observed asset values.
    df["inv"] = df.groupby("gvkey")["at"].pct_change(fill_method=None)
    # public-availability date: fiscal-period end plus a conservative reporting lag (month-end).
    df["avail_date"] = df["datadate"] + pd.offsets.MonthEnd(report_lag_months)
    out = df[["gvkey", "datadate", "avail_date", "be", "op", "inv", "at"]].reset_index(drop=True)
    return out


@step(
    name="compustat_quarterly_clean",
    version=1,
    inputs=["fundq"],
    output="compustat_quarterly_clean",
)
def compustat_quarterly_clean(
    fundq: pd.DataFrame,
    *,
    min_book_equity: float = 0.0,
    rdq_fallback_months: int = 4,
) -> pd.DataFrame:
    """Tidy quarterly Compustat: fresh-earnings ROE with an announcement-dated availability month.

    Reproduces the Hou-Xue-Zhang ROE construction from the quarterly file: ``roe_q`` = income
    before extraordinary items (``ibq``) over **one-quarter-lagged** book equity, where quarterly
    book equity = shareholders' equity (``seqq``, else ``ceqq+pstkq``, else ``atq-ltq``) + deferred
    taxes (``txditcq``) - preferred stock (``pstkrq``, else ``pstkq``). Rows whose lagged book
    equity is ``<= min_book_equity`` yield a missing ROE and are dropped.

    The point-in-time part is the **availability month** ``avail_date``: HXZ time ROE off the most
    recent *public* quarterly earnings announcement, Compustat item ``rdq``. We use the announcement
    date where present; when ``rdq`` is missing we fall back to ``datadate + rdq_fallback_months``
    (default 4 months — conservative relative to the ~2-month typical filing gap, so a missing
    announcement date never manufactures look-ahead). ``avail_date`` is floored at ``datadate`` so
    a stray early ``rdq`` cannot predate the fiscal quarter it reports. Both are month-end stamped;
    the downstream monthly panel maps each firm-month to its most recently *available* ROE.

    Output columns: ``gvkey, datadate, rdq, roe_q, avail_date`` (one row per fiscal quarter).
    """
    df = fundq.copy()
    df["datadate"] = pd.to_datetime(df["datadate"]) + pd.offsets.MonthEnd(0)
    df = df.sort_values(["gvkey", "datadate"], kind="stable").reset_index(drop=True)

    def _c(col: str) -> pd.Series:
        return df[col] if col in df else pd.Series(np.nan, index=df.index)

    equity = _c("seqq").fillna(_c("ceqq") + _c("pstkq")).fillna(_c("atq") - _c("ltq"))
    pref = _c("pstkrq").fillna(_c("pstkq")).fillna(0.0)
    df["be_q"] = equity + _c("txditcq").fillna(0.0) - pref
    df["be_q_lag"] = df.groupby("gvkey")["be_q"].shift(1)
    df["roe_q"] = _c("ibq") / df["be_q_lag"].where(df["be_q_lag"] > min_book_equity)

    # availability = announcement month; fallback to a conservative reporting lag; never < datadate
    rdq = pd.to_datetime(_c("rdq"), errors="coerce") + pd.offsets.MonthEnd(0)
    fallback = df["datadate"] + pd.offsets.MonthEnd(rdq_fallback_months)
    df["avail_date"] = rdq.fillna(fallback).clip(lower=df["datadate"])

    out = df[["gvkey", "datadate", "rdq", "roe_q", "avail_date"]].dropna(subset=["roe_q"])
    return out.reset_index(drop=True)


# NOTE (CCM link table): we read the WRDS link-history view `crsp.ccmxpf_lnkhist`. tidyfinance's
# `list_supported_datasets()` advertises the CCM source as `crsp.ccmxpf_linktable`, but its code
# actually queries `crsp.ccmxpf_lnkhist` too, so the download is correct — the label is only a
# cosmetic metadata discrepancy (verified live: both views exist and resolve; `linktable` merely
# adds a `usedflag` column). NOT a functional bug; no upstream fix warranted.
# NOTE (WRDS schema choice): WRDS ships the same CRSP tables under three update cadences —
# `crsp` (annual), `crspq` (quarterly), `crspm` (monthly). Prefer `crspm.*` when pulling: fresher
# vintages, identical table layout. The schema belongs in the raw pull's `(source, vintage)`
# identity / query_hash, not in this step (which only sees the frame), so switching cadence never
# silently changes a recipe.
@step(name="ccm_links_clean", version=1, inputs=["ccmxpf_linkhist"], output="ccm_links_clean")
def ccm_links_clean(
    ccmxpf_linkhist: pd.DataFrame,
    *,
    link_types: tuple[str, ...] = ("LU", "LC"),
    link_prims: tuple[str, ...] = ("P", "C"),
) -> pd.DataFrame:
    """Tidy CRSP-Compustat links: primary, reliable gvkey<->permno links with valid date windows.

    Keeps ``linktype in link_types`` (LU/LC) and ``linkprim in link_prims`` (P/C), maps to
    ``gvkey, permno, linkdt, linkenddt`` with an open link end filled to a sentinel far-future date.
    """
    df = ccmxpf_linkhist.copy()
    df = df[df["linktype"].isin(link_types) & df["linkprim"].isin(link_prims)]
    df["linkdt"] = pd.to_datetime(df["linkdt"])
    df["linkenddt"] = pd.to_datetime(df["linkenddt"]).fillna(pd.Timestamp("2100-12-31"))
    out = df.rename(columns={"lpermno": "permno"})[["gvkey", "permno", "linkdt", "linkenddt"]]
    out = out.dropna(subset=["permno"]).astype({"permno": "int64"})
    return out.sort_values(["gvkey", "linkdt"], kind="stable").reset_index(drop=True)
