"""The WRDS pull seam (:mod:`numeraire_dataset.zones.wrds`).

Two layers. The *mocked* tests run in CI with no credentials: a fake connection returns synthetic
WRDS-schema frames, and we assert the raw-zone caching + lock provenance contract (parquet + meta
written under an outside-repo home, ``data_vintage`` derivable from the lock, a second call served
from cache). The *live* smoke (``-m wrds``, deselected by default) pulls a tiny slice through the
real connector. No licensed bytes are ever committed; the live path never runs in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from numeraire_dataset.zones import wrds as wz

# --------------------------------------------------------------------------- synthetic WRDS frames


def _synth_raw() -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2018-01-31", periods=6, freq="ME")
    permnos = [10001, 10002]
    msf = pd.DataFrame(
        [
            {"permno": p, "date": d, "ret": 0.01, "prc": 20.0, "shrout": 1000.0}
            for p in permnos
            for d in dates
        ]
    )
    msenames = pd.DataFrame(
        {
            "permno": permnos,
            "namedt": ["2000-01-01", "2000-01-01"],
            "nameendt": ["2100-12-31", "2100-12-31"],
            "shrcd": [11, 11],
            "exchcd": [1, 3],
            "ticker": ["AAA", "BBB"],
        }
    )
    msedelist = pd.DataFrame(
        {"permno": [10002], "date": ["2018-06-30"], "dlret": [-0.1], "dlstcd": [500]}
    )
    funda = pd.DataFrame(
        {
            "gvkey": ["001", "001"],
            "datadate": ["2016-12-31", "2017-12-31"],
            "seq": [100.0, 120.0],
            "ceq": [90.0, 110.0],
            "pstk": [0.0, 0.0],
            "at": [200.0, 240.0],
            "lt": [80.0, 90.0],
            "txditc": [5.0, 6.0],
            "pstkrv": [0.0, 0.0],
            "pstkl": [0.0, 0.0],
            "revt": [50.0, 60.0],
            "cogs": [20.0, 24.0],
            "xsga": [5.0, 6.0],
            "xint": [1.0, 1.0],
            "ib": [10.0, 12.0],
        }
    )
    fundq = pd.DataFrame(
        {
            "gvkey": ["001", "001", "001"],
            "datadate": ["2016-06-30", "2016-09-30", "2016-12-31"],
            "rdq": ["2016-07-25", "2016-10-24", "2017-01-23"],
            "ibq": [3.0, 3.5, 4.0],
            "seqq": [100.0, 105.0, 110.0],
            "ceqq": [90.0, 95.0, 100.0],
            "pstkq": [0.0, 0.0, 0.0],
            "atq": [200.0, 210.0, 220.0],
            "ltq": [80.0, 85.0, 90.0],
            "txditcq": [5.0, 5.0, 6.0],
            "pstkrq": [0.0, 0.0, 0.0],
        }
    )
    ccm = pd.DataFrame(
        {
            "gvkey": ["001"],
            "lpermno": [10001],
            "linktype": ["LC"],
            "linkprim": ["P"],
            "linkdt": ["1990-01-01"],
            "linkenddt": [None],
        }
    )
    ff = pd.DataFrame(
        {"date": dates, "mktrf": 0.02, "smb": 0.0, "hml": 0.0, "rf": 0.002, "umd": 0.0}
    )
    return {
        "crspm_msf": msf,
        "crspm_msenames": msenames,
        "crspm_msedelist": msedelist,
        "comp_funda": funda,
        "comp_fundq": fundq,
        "crsp_ccmlink": ccm,
        "ff_factors_monthly": ff,
    }


class _FakeConn:
    """A stand-in for :class:`wrds.Connection` that dispatches ``raw_sql`` by table name."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self._frames = frames
        self.n_calls = 0

    def raw_sql(self, sql: str) -> pd.DataFrame:
        self.n_calls += 1
        for source, q in wz.STANDARD_QUERIES.items():
            table = q.split("from ", 1)[1].split()[0]  # e.g. crspm.msf
            if table in sql:
                return self._frames[source].copy()
        raise KeyError(f"no synthetic frame for query: {sql!r}")


# --------------------------------------------------------------------------- mocked pull-seam tests


def test_pull_raw_caches_with_meta_and_serves_from_cache(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    sql = wz.STANDARD_QUERIES["crspm_msf"]
    frame = wz.pull_raw(conn, "crspm_msf", sql, "test", home=tmp_path)
    assert not frame.empty and conn.n_calls == 1

    meta_path = tmp_path / "raw" / "crspm_msf" / "test" / "_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["source"] == "crspm_msf" and meta["pit_status"] == "snapshot"
    assert meta["row_count"] == len(frame) and meta["query_hash"].startswith("sha256:")

    again = wz.pull_raw(conn, "crspm_msf", sql, "test", home=tmp_path)
    assert conn.n_calls == 1  # served from cache, no second WRDS hit
    pd.testing.assert_frame_equal(frame, again)


def test_load_clean_builds_tables_and_records_lock(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    frames, lock = wz.load_clean(conn, vintage="test", home=tmp_path)

    # clean tables built and non-empty
    assert {"crsp", "compustat", "compustat_q", "ccm", "ff", "funda", "msenames"} <= set(frames)
    assert not frames["crsp"].empty
    assert {"permno", "date", "ret", "mktcap"} <= set(frames["crsp"].columns)
    assert {"gvkey", "roe_q", "avail_date"} <= set(frames["compustat_q"].columns)

    # lock carries a raw entry per source and a clean entry per builder, with a derivable stamp
    kinds = {k: v["kind"] for k, v in lock.artifacts.items()}
    assert kinds["crspm_msf@test"] == "raw"
    for clean in (
        "crsp_monthly_clean",
        "compustat_annual_clean",
        "compustat_quarterly_clean",
        "ccm_links_clean",
    ):
        assert kinds[clean] == "clean"
        stamp = lock.data_vintage(clean)
        assert stamp.startswith(f"{clean}@") and len(stamp.split("@")[1]) == 12

    # the lock was written to the data home
    assert (tmp_path / "data.lock.json").exists()


def test_clean_data_vintage_tracks_raw_content(tmp_path: Path) -> None:
    # Same vintage LABEL, different raw BYTES -> the clean data_vintage MUST differ, so a re-pull
    # with changed content can never silently reuse a stale provenance stamp (the recipe hash must
    # chain the raw content digest, not just the source@vintage label).
    base = _synth_raw()
    _, lock_a = wz.load_clean(_FakeConn(base), vintage="test", home=tmp_path / "a")

    mutated = _synth_raw()
    mutated["comp_funda"] = mutated["comp_funda"].copy()
    mutated["comp_funda"].loc[0, "seq"] = 999.0  # different bytes under the same source@vintage
    _, lock_b = wz.load_clean(_FakeConn(mutated), vintage="test", home=tmp_path / "b")

    dv_a = lock_a.data_vintage("compustat_annual_clean")
    dv_b = lock_b.data_vintage("compustat_annual_clean")
    assert dv_a != dv_b
    # a table whose raw inputs are byte-identical keeps a stable stamp: only content-changed
    # tables move, so the stamp is a faithful content fingerprint, not a blanket rebuild marker.
    assert lock_a.data_vintage("ccm_links_clean") == lock_b.data_vintage("ccm_links_clean")


def test_load_clean_from_cache_without_conn(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    wz.load_clean(conn, vintage="test", home=tmp_path)  # populate cache
    frames, _ = wz.load_clean(None, vintage="test", home=tmp_path)  # no live conn: cache only
    assert not frames["crsp"].empty


def test_wrds_available_reflects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    monkeypatch.delenv("WRDS_USER", raising=False)
    monkeypatch.delenv("WRDS_PASSWORD", raising=False)
    assert wz.wrds_available() is False
    monkeypatch.setenv("WRDS_USERNAME", "someone")
    monkeypatch.setenv("WRDS_PASSWORD", "secret")
    assert wz.wrds_available() is True


# --------------------------------------------------------------------------- live smoke (-m wrds)


@pytest.mark.wrds
def test_live_load_clean_smoke() -> None:
    if not wz.wrds_available():
        pytest.skip("no WRDS credentials in env — live smoke")
    conn = wz.connect()
    try:
        frames, lock = wz.load_clean(conn, write_lock=False)
    finally:
        conn.close()
    assert {"permno", "date", "ret", "mktcap"} <= set(frames["crsp"].columns)
    assert lock.data_vintage("crsp_monthly_clean").startswith("crsp_monthly_clean@")
