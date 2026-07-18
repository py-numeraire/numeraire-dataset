"""Clean-zone builders: CRSP monthly, Compustat annual/formation, and CCM links.

Each builder is a pure ``frame(s) -> frame`` step following the tidy-finance / CIZ (CRSP-Compustat
merged, "Center for Research in Security Prices" conventions) recipe, with every filter/threshold an
**explicit parameter** so it participates in the recipe hash (preprocessing is pinned like the
method). These transform *already-pulled* raw frames, so they are testable on synthetic frames with
the WRDS schema — no live credentials needed. Live validation uses credentialed reference checks.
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
    version=2,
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
    per firm-month (overlapping ``msenames`` windows raise), and the stock and delisting inputs must
    each contain at most one row per normalized ``(permno, month)``. Those two files are
    **outer-joined** so a terminal month present only in ``msedelist`` is retained. Such a row has
    ``is_terminal=True``; its market capitalization remains missing because no price or shares are
    fabricated.

    A **genuinely missing** monthly ``ret`` (no usable delisting return that month) is kept as
    ``NaN`` rather than fabricated as a flat ``0.0``. Only a terminal month with an observed (or
    performance-code-imputed) ``dlret`` treats a missing price return as zero so that the delisting
    return still enters the combined return. ``dlret`` and ``dlstcd`` are retained alongside the
    adjusted ``ret`` so the -30% convention remains inspectable. When present in the raw frames,
    ``permco`` and ``siccd`` are retained as method-neutral firm and industry identifiers.
    """
    df = msf.copy()
    df["_msf_asof_date"] = pd.to_datetime(df["date"])
    df["date"] = df["_msf_asof_date"] + pd.offsets.MonthEnd(0)

    de = msedelist.copy()
    de["_delist_asof_date"] = pd.to_datetime(de["date"])
    de["date"] = de["_delist_asof_date"] + pd.offsets.MonthEnd(0)
    # ``validate='1:1'`` bites after normalization: two daily delisting records in one calendar
    # month cannot silently duplicate the corresponding monthly stock observation.
    df = df.merge(
        de[["permno", "date", "_delist_asof_date", "dlret", "dlstcd"]],
        on=["permno", "date"],
        how="outer",
        validate="1:1",
        indicator="_delist_origin",
    )
    df["is_terminal"] = df["_delist_origin"] != "left_only"
    # Name histories end on the actual delisting day, which may precede month-end. Use that event
    # date for terminal rows; comparing the normalized month-end to ``nameendt`` would wrongly
    # discard exactly the delist-only row that the outer join is meant to preserve.
    df["_name_asof_date"] = df["_delist_asof_date"].fillna(df["_msf_asof_date"])

    names = msenames.copy()
    # join the name record in force at each date (namedt <= date <= nameendt)
    names["namedt"] = pd.to_datetime(names["namedt"])
    names["nameendt"] = pd.to_datetime(names["nameendt"]).fillna(pd.Timestamp("2100-12-31"))
    name_cols = ["permno", "namedt", "nameendt", "shrcd", "exchcd"]
    if "siccd" in names:
        names = names.rename(columns={"siccd": "_name_siccd"})
        name_cols.append("_name_siccd")
    if "permco" in names:
        # An msf-supplied permco (when a caller has one) wins; the name-history value fills the
        # delist-only rows that have no stock-file observation.
        names = names.rename(columns={"permco": "_name_permco"})
        name_cols.append("_name_permco")
    # a permno legitimately has multiple name records (successive windows), so the join is m:m by
    # construction; the window filter must then leave at most one row per firm-month. Overlapping
    # windows would duplicate a return, so we guard the post-filter (permno, date) uniqueness.
    df = df.merge(names[name_cols], on="permno", how="left")
    df = df[(df["_name_asof_date"] >= df["namedt"]) & (df["_name_asof_date"] <= df["nameendt"])]
    df = df[df["shrcd"].isin(share_codes) & df["exchcd"].isin(exchanges)]
    dup = df.duplicated(subset=["permno", "date"])
    if dup.any():
        n = int(dup.sum())
        raise ValueError(
            f"overlapping msenames windows produced {n} duplicate (permno, date) row(s); "
            "a firm-month resolved to more than one name record"
        )

    if "_name_permco" in df:
        name_permco = pd.to_numeric(df["_name_permco"], errors="raise")
        if "permco" in df:
            df["permco"] = pd.to_numeric(df["permco"], errors="raise").fillna(name_permco)
        else:
            df["permco"] = name_permco
    if "_name_siccd" in df:
        name_siccd = pd.to_numeric(df["_name_siccd"], errors="raise")
        if "siccd" in df:
            df["siccd"] = pd.to_numeric(df["siccd"], errors="raise").fillna(name_siccd)
        else:
            df["siccd"] = name_siccd

    # Empty WRDS results commonly arrive with object-typed numeric columns. Normalize explicitly
    # before fill/arithmetic so pandas cannot silently downcast objects today or change behavior in
    # a future release. ``errors='raise'`` keeps malformed non-numeric observations fail-closed.
    df["ret"] = pd.to_numeric(df["ret"], errors="raise").astype("float64")
    df["dlret"] = pd.to_numeric(df["dlret"], errors="raise").astype("float64")
    perf = df["is_terminal"] & df["dlstcd"].isin(_PERF_DELIST) & df["dlret"].isna()
    df.loc[perf, "dlret"] = _PERF_DELIST_FILL
    has_delist = df["dlret"].notna()  # an observed or imputed delisting return applies this month
    dlret = df["dlret"].fillna(0.0)
    # Keep a genuinely missing return NaN; only zero-fill when there is a usable delisting return.
    ret = df["ret"].where(~(df["ret"].isna() & has_delist), 0.0)
    df["ret"] = (1.0 + ret) * (1.0 + dlret) - 1.0

    df["mktcap"] = (df["prc"].abs() * df["shrout"]) / 1000.0  # shrout in thousands -> $millions
    out_cols = ["permno"]
    if "permco" in df:
        out_cols.append("permco")
    out_cols.extend(["date", "ret", "mktcap", "exchcd", "shrcd"])
    if "siccd" in df:
        out_cols.append("siccd")
    out_cols.extend(["dlret", "dlstcd", "is_terminal"])
    out = df[out_cols].copy()
    out = out.sort_values(["permno", "date"], kind="stable").reset_index(drop=True)
    return out


@step(name="compustat_annual_clean", version=4, inputs=["funda"], output="compustat_annual_clean")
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

    **Heuristic point-in-time availability.** Annual fundamentals are *not* public at the
    fiscal-period end (``datadate``); the 10-K is filed months later. Joining a return panel at
    ``datadate`` would look ahead. So this emits an **``avail_date`` = ``datadate`` +
    ``report_lag_months``** column (month-end stamped) and downstream view builders join
    point-in-time on ``avail_date``, never on ``datadate``. The default ``report_lag_months=6`` is
    a **per-record fixed-lag heuristic**, not the Fama--French calendar-year portfolio-formation
    rule. In particular, adding six months to a
    January or March fiscal-year end would make it eligible during that same calendar year, whereas
    the Fama--French rule waits until the following June. The lag remains an explicit parameter for
    backward compatibility and exploratory robustness; changing it changes the recipe hash. Use
    :func:`compustat_annual_formation_clean` when the study requires the calendar-year rule. (The
    sibling ``compustat_quarterly_clean`` dates availability off the actual ``rdq`` announcement,
    which is finer-grained; the annual file carries no announcement date, so a fixed lag is used.)

    Output columns: ``gvkey, datadate, avail_date, be, op, inv, at``.
    """
    df = funda.copy()
    df["datadate"] = pd.to_datetime(df["datadate"]) + pd.offsets.MonthEnd(0)
    if df.duplicated(["gvkey", "datadate"]).any():
        raise ValueError("annual Compustat input has duplicate gvkey/datadate rows")
    df = df.sort_values(["gvkey", "datadate"], kind="stable")

    # Calculate on the complete firm history before any book-equity filter. A row with missing
    # equity may disappear from the final table, but its missing asset observation must still break
    # both adjacent growth rates rather than connecting the next year to an older value.
    df["inv"] = df.groupby("gvkey")["at"].pct_change(fill_method=None)

    def _c(col: str) -> pd.Series:
        return df[col] if col in df else pd.Series(np.nan, index=df.index)

    equity = _c("seq").fillna(_c("ceq") + _c("pstk")).fillna(_c("at") - _c("lt"))
    pref = _c("pstkrv").fillna(_c("pstkl")).fillna(_c("pstk")).fillna(0.0)
    df["be"] = equity + _c("txditc").fillna(0.0) - pref
    df = df[df["be"] > min_book_equity]

    df["op"] = (
        _c("revt") - _c("cogs").fillna(0.0) - _c("xsga").fillna(0.0) - _c("xint").fillna(0.0)
    ) / df["be"]
    # public-availability date: fiscal-period end plus a conservative reporting lag (month-end).
    df["avail_date"] = df["datadate"] + pd.offsets.MonthEnd(report_lag_months)
    out = df[["gvkey", "datadate", "avail_date", "be", "op", "inv", "at"]].reset_index(drop=True)
    return out


_ANNUAL_FORMATION_FIELDS = ("revt", "cogs", "at", "gp", "fyear", "fyr", "sic")


@step(
    name="compustat_annual_formation_clean",
    version=1,
    inputs=["funda"],
    output="compustat_annual_formation_clean",
)
def compustat_annual_formation_clean(funda: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw annual accounting fields for calendar-year portfolio formation.

    A fiscal-year record ending in calendar year *t* receives ``formation_date = June 30, t+1``.
    This is a portfolio-formation eligibility convention, not a claim about the firm's actual
    filing date. It deliberately differs from :func:`compustat_annual_clean`, whose ``avail_date``
    is a configurable fixed offset from each individual ``datadate``.

    The step is method-neutral: it preserves ``revt, cogs, at, gp, fyear, fyr, sic`` exactly as
    supplied. It neither constructs nor filters book equity, does not replace a missing ``cogs``
    with zero, and does not precompute gross profitability. A downstream method can therefore make
    its own explicit choice, such as ``(revt - cogs) / at``.

    Compustat can contain more than one fiscal-year end for a firm in one calendar year. The latest
    exact source ``datadate`` is selected deterministically for each ``(gvkey, calendar year)``
    before the selected date is month-end stamped. Rows that are identical across the output fields
    at that selected date collapse to one; conflicting output rows at the same selected date raise
    rather than depend on input order. Output has exactly one row per firm/calendar year.

    Output columns: ``gvkey, datadate, formation_date, revt, cogs, at, gp, fyear, fyr, sic``.
    """
    required = {"gvkey", "datadate", *_ANNUAL_FORMATION_FIELDS}
    missing = sorted(required.difference(funda.columns))
    if missing:
        raise ValueError(f"annual formation input missing required column(s): {missing}")

    df = funda.copy()
    raw_datadate = pd.to_datetime(df["datadate"], errors="coerce")
    if df["gvkey"].isna().any() or raw_datadate.isna().any():
        raise ValueError("annual formation input contains missing gvkey or invalid datadate")

    # Select on the exact fiscal-period end before month-end stamping. Two distinct raw dates in
    # the same month must not collapse into a false conflict; the later date wins deterministically.
    df["datadate"] = raw_datadate
    df["_calendar_year"] = raw_datadate.dt.year
    latest = df.groupby(["gvkey", "_calendar_year"])["datadate"].transform("max")
    selected_cols = ["gvkey", "datadate", *_ANNUAL_FORMATION_FIELDS]
    selected = df.loc[df["datadate"].eq(latest), selected_cols].drop_duplicates()
    ambiguous = selected.duplicated(subset=["gvkey", "datadate"], keep=False)
    if ambiguous.any():
        keys = selected.loc[ambiguous, ["gvkey", "datadate"]].drop_duplicates()
        raise ValueError(
            "conflicting annual formation rows at the selected (gvkey, datadate): "
            f"{keys.to_dict(orient='records')}"
        )

    selected["datadate"] = selected["datadate"] + pd.offsets.MonthEnd(0)
    years = selected["datadate"].dt.year + 1
    selected.insert(
        2,
        "formation_date",
        pd.to_datetime({"year": years, "month": 6, "day": 30}),
    )
    return selected.sort_values(["gvkey", "datadate"], kind="stable").reset_index(drop=True)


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
