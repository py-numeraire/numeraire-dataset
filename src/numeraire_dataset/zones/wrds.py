"""Live WRDS pulls into the raw zone, then the clean builders + lock (the ``WRDS-CRED`` path).

This is the seam the ``WRDS-CRED`` reproductions ride on. It:

1. connects to WRDS with credentials taken from the **environment only** (never written to disk,
   never committed) — the connector's own ``.pgpass`` is neither required nor created here;
2. pulls each raw table with a ``SELECT`` and caches it as parquet under
   ``raw/<source>/<vintage>/`` with a ``_meta.json`` sidecar, so the *licensed bytes live only in
   the outside-repo data home* (``paths.data_home``), never in any git history;
3. runs the deterministic clean-zone builders (:mod:`numeraire_dataset.zones.clean`) over the raw
   frames and records every artifact — raw vintage and built clean table — in a
   :class:`~numeraire_dataset.zones.lock.DataLock`, from which a numeraire result's ``data_vintage``
   stamp is derived.

The WRDS schema (``crspm`` monthly-cadence tables, preferred over ``crsp``) is part of the raw
pull's identity: it appears in the ``SELECT`` and therefore in the ``query_hash`` recorded in each
raw ``_meta.json``. Heavy imports (``wrds``) are lazy so the module is importable without the
``[wrds]`` extra; only :func:`connect` / :func:`pull_raw` need it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from numeraire_dataset.zones.lock import DataLock
from numeraire_dataset.zones.raw import RawMeta, raw_dir, write_meta
from numeraire_dataset.zones.steps import content_digest, get_step, run_step

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Optional [wrds] extra — not installed in the default/dev env. The lazy runtime import in
    # connect() carries the same guard; this one only feeds the return/param annotations below.
    import wrds as _wrds  # pyright: ignore[reportMissingImports]

_PARQUET = "data.parquet"


def default_vintage() -> str:
    """The default raw-vintage stamp for a WRDS pull, resolved **at call time**.

    Uses the explicit ``WRDS_VINTAGE`` environment variable when set; otherwise the current
    year-month (UTC), e.g. ``"2026-07"``. Resolving live avoids a hard-coded, silently-stale label
    that would cache/lock a fresh pull under a wrong vintage. Pass an explicit ``vintage=`` to pin a
    pull to a specific release date (a dated point-in-time vintage).
    """
    return os.environ.get("WRDS_VINTAGE") or dt.datetime.now(dt.UTC).strftime("%Y-%m")


# Standard raw pulls, keyed by raw ``source`` name. crspm (monthly cadence) is preferred over crsp.
# The schema is baked into the SQL, so it participates in the pull's query_hash identity.
STANDARD_QUERIES: dict[str, str] = {
    "crspm_msf": (
        "select permno, date, ret, prc, shrout from crspm.msf where date >= '1955-01-01'"
    ),
    "crspm_msenames": (
        "select permno, namedt, nameendt, shrcd, exchcd, ticker from crspm.msenames"
    ),
    "crspm_msedelist": ("select permno, dlstdt as date, dlret, dlstcd from crspm.msedelist"),
    "comp_funda": (
        "select gvkey, datadate, seq, ceq, pstk, at, lt, txditc, pstkrv, pstkl, "
        "revt, cogs, xsga, xint, ib from comp.funda "
        "where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C' "
        "and datadate >= '1954-01-01'"
    ),
    "comp_fundq": (
        "select gvkey, datadate, rdq, ibq, seqq, ceqq, pstkq, atq, ltq, txditcq, pstkrq "
        "from comp.fundq "
        "where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C' "
        "and datadate >= '1954-01-01'"
    ),
    "crsp_ccmlink": (
        "select gvkey, lpermno, linktype, linkprim, linkdt, linkenddt from crsp.ccmxpf_lnkhist"
    ),
    "ff_factors_monthly": ("select date, mktrf, smb, hml, rf, umd from ff.factors_monthly"),
}

# Which raw sources feed each clean step (input-name -> raw source), so the lock chains correctly.
_CLEAN_INPUTS: dict[str, dict[str, str]] = {
    "crsp_monthly_clean": {
        "msf": "crspm_msf",
        "msenames": "crspm_msenames",
        "msedelist": "crspm_msedelist",
    },
    "compustat_annual_clean": {"funda": "comp_funda"},
    "compustat_quarterly_clean": {"fundq": "comp_fundq"},
    "ccm_links_clean": {"ccmxpf_linkhist": "crsp_ccmlink"},
}


def wrds_available() -> bool:
    """Whether WRDS credentials are reachable in the environment (no connection is attempted)."""
    return bool(os.environ.get("WRDS_USERNAME") or os.environ.get("WRDS_USER")) and bool(
        os.environ.get("WRDS_PASSWORD")
    )


def connect(
    *, username: str | None = None, password: str | None = None, **kwargs: Any
) -> _wrds.Connection:
    """Open a WRDS connection using credentials from the environment (or explicit arguments).

    Reads ``WRDS_USERNAME`` (or ``WRDS_USER``) and ``WRDS_PASSWORD``. Credentials are passed
    straight to the connector for this process only — nothing is written to disk and no ``.pgpass``
    is created. Extra ``kwargs`` pass through to :class:`wrds.Connection`.
    """
    import wrds  # pyright: ignore[reportMissingImports]  # lazy: only the [wrds] extra provides it

    user = username or os.environ.get("WRDS_USERNAME") or os.environ.get("WRDS_USER")
    if not user:
        raise RuntimeError("set WRDS_USERNAME (or WRDS_USER) in the environment for a WRDS pull")
    pw = password or os.environ.get("WRDS_PASSWORD")
    conn_kwargs: dict[str, Any] = {"wrds_username": user}
    if pw:
        conn_kwargs["wrds_password"] = pw
    conn_kwargs.update(kwargs)
    return wrds.Connection(**conn_kwargs)


def _query_hash(sql: str) -> str:
    """A stable hash of a SQL query (whitespace-normalized) — the raw pull's transform identity."""
    norm = " ".join(sql.split())
    return "sha256:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()


def raw_cached(source: str, vintage: str, *, home: str | Path | None = None) -> bool:
    """Whether a ``(source, vintage)`` raw pull is already cached as parquet."""
    return (raw_dir(source, vintage, home=home) / _PARQUET).exists()


def read_raw(source: str, vintage: str, *, home: str | Path | None = None) -> pd.DataFrame:
    """Read a cached raw pull's parquet frame."""
    p = raw_dir(source, vintage, home=home) / _PARQUET
    if not p.exists():
        raise FileNotFoundError(f"no cached raw pull at {p} — run pull_raw first")
    return pd.read_parquet(p)


def pull_raw(
    conn: _wrds.Connection,
    source: str,
    sql: str,
    vintage: str | None = None,
    *,
    home: str | Path | None = None,
    pit_status: str = "snapshot",
    refresh: bool = False,
) -> pd.DataFrame:
    """Pull ``sql`` into a frame and cache it as parquet + ``_meta.json`` under the raw zone.

    Returns the cached frame without hitting WRDS when it already exists (unless ``refresh``). The
    licensed bytes stay in the outside-repo data home. ``pit_status`` defaults to ``"snapshot"`` — a
    latest, revised WRDS pull is not itself point-in-time. ``vintage`` defaults to
    :func:`default_vintage` (``WRDS_VINTAGE`` or the current year-month).
    """
    vintage = vintage or default_vintage()
    d = raw_dir(source, vintage, home=home)
    parquet = d / _PARQUET
    if parquet.exists() and not refresh:
        return pd.read_parquet(parquet)
    frame = conn.raw_sql(sql)
    frame.to_parquet(parquet)
    meta = RawMeta(
        source=source,
        vintage=vintage,
        pulled_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        content_digest=content_digest(frame),
        row_count=len(frame),
        query_hash=_query_hash(sql),
        pit_status=pit_status,
    )
    write_meta(meta, home=home)
    return frame


def pull_standard(
    conn: _wrds.Connection,
    *,
    vintage: str | None = None,
    home: str | Path | None = None,
    sources: tuple[str, ...] | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Pull (and cache) the standard raw tables; returns ``{source: frame}``."""
    vintage = vintage or default_vintage()
    names = sources if sources is not None else tuple(STANDARD_QUERIES)
    out: dict[str, pd.DataFrame] = {}
    for source in names:
        out[source] = pull_raw(
            conn, source, STANDARD_QUERIES[source], vintage, home=home, refresh=refresh
        )
    return out


def load_clean(
    conn: _wrds.Connection | None = None,
    *,
    vintage: str | None = None,
    home: str | Path | None = None,
    lock: DataLock | None = None,
    write_lock: bool = True,
    refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], DataLock]:
    """Pull the standard raw tables, run the clean builders, and record the provenance lock.

    Returns ``(frames, lock)`` where ``frames`` maps a friendly name to a frame:
    ``crsp`` / ``compustat`` / ``compustat_q`` / ``ccm`` (built clean tables — ``compustat_q`` is
    the quarterly fresh-earnings ROE table), ``ff`` (raw Fama-French factors), plus the raw
    ``funda`` and ``msenames`` (needed for characteristics the clean tables drop, e.g. Compustat
    ``ib`` or the CRSP ``ticker`` map). The returned :class:`DataLock` carries a
    ``data_vintage`` stamp for each clean table; it is written to ``data.lock.json`` in the data
    home when ``write_lock`` (the numeraire-facing provenance record).

    A live ``conn`` is required unless every raw table is already cached (then pass ``conn=None``).
    """
    vintage = vintage or default_vintage()
    lock = lock if lock is not None else DataLock()
    raw: dict[str, pd.DataFrame] = {}
    raw_digests: dict[str, str] = {}
    for source, sql in STANDARD_QUERIES.items():
        if conn is None:
            if not raw_cached(source, vintage, home=home):
                raise RuntimeError(f"raw {source}@{vintage} not cached and no live conn given")
            raw[source] = read_raw(source, vintage, home=home)
        else:
            raw[source] = pull_raw(conn, source, sql, vintage, home=home, refresh=refresh)
        digest = content_digest(raw[source])
        raw_digests[source] = digest
        lock.add_raw(source, vintage, digest, pit_status="snapshot")

    frames: dict[str, pd.DataFrame] = {}
    friendly = {
        "crsp_monthly_clean": "crsp",
        "compustat_annual_clean": "compustat",
        "compustat_quarterly_clean": "compustat_q",
        "ccm_links_clean": "ccm",
    }
    for step_name, inputs in _CLEAN_INPUTS.items():
        step_frames = {input_name: raw[src] for input_name, src in inputs.items()}
        # Chain the raw CONTENT digest (not just the source@vintage label) into the clean recipe
        # hash: a re-pull with different bytes under the SAME vintage label must change the clean
        # table's data_vintage, so the provenance stamp can never silently collide. The human-
        # readable source@vintage keys are still recorded as the lock entry's `inputs` list.
        input_hashes = {
            input_name: f"{src}@{vintage}#{raw_digests[src]}" for input_name, src in inputs.items()
        }
        input_labels = [f"{src}@{vintage}" for src in inputs.values()]
        built = run_step(step_name, step_frames, input_hashes=input_hashes)
        lock.add_clean(built, inputs=input_labels, step_version=get_step(step_name).version)
        frames[friendly[step_name]] = built.frame

    frames["ff"] = raw["ff_factors_monthly"]
    frames["funda"] = raw["comp_funda"]
    frames["msenames"] = raw["crspm_msenames"]

    if write_lock:
        from numeraire_dataset.paths import data_home

        lock.write(data_home(home))
    return frames, lock
