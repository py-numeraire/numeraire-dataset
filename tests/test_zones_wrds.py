"""The WRDS pull seam (:mod:`numeraire_dataset.zones.wrds`).

Two layers. The *mocked* tests run in CI with no credentials: a fake connection returns synthetic
WRDS-schema frames, and we assert the raw-zone caching + lock provenance contract (parquet + meta
written under an outside-repo home, ``data_vintage`` derivable from the lock, a second call served
from cache). The *live* smoke (``-m wrds``, deselected by default) pulls a tiny slice through the
real connector. No licensed bytes are ever committed; the live path never runs in CI.
"""

from __future__ import annotations

import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from numeraire_dataset.zones import RECIPE_HASH_VERSION
from numeraire_dataset.zones import wrds as wz

# --------------------------------------------------------------------------- synthetic WRDS frames


def _synth_raw() -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2018-01-31", periods=6, freq="ME")
    permnos = [10001, 10002]
    msf = pd.DataFrame(
        [
            {
                "permno": p,
                "permco": p + 10000,
                "date": d,
                "ret": 0.01,
                "prc": 20.0,
                "shrout": 1000.0,
            }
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
            "permco": [20001, 20002],
            "siccd": [2000, 3000],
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
            "fyear": [2016, 2017],
            "fyr": [12, 12],
            "sic": [2000, 2000],
            "gp": [30.0, 36.0],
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
    assert meta["content_digest_version"] == wz.CONTENT_DIGEST_VERSION

    again = wz.pull_raw(conn, "crspm_msf", sql, "test", home=tmp_path)
    assert conn.n_calls == 1  # served from cache, no second WRDS hit
    pd.testing.assert_frame_equal(frame, again)


def test_all_raw_read_paths_reject_mutated_cache(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    parquet = tmp_path / "raw" / source / "test" / "data.parquet"
    corrupted = pd.read_parquet(parquet)
    corrupted.loc[0, "at"] = 999999.0
    corrupted.to_parquet(parquet)

    with pytest.raises(RuntimeError, match="content metadata does not match"):
        wz.read_raw(source, "test", home=tmp_path)
    with pytest.raises(RuntimeError, match="content metadata does not match"):
        wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    assert conn.n_calls == 1


@pytest.mark.parametrize("artifact", ["data.parquet", "_meta.json"])
def test_all_raw_read_paths_reject_final_artifact_symlinks(tmp_path: Path, artifact: str) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    wz.pull_raw(conn, source, sql, artifact, home=tmp_path)
    target = tmp_path / "raw" / source / artifact / artifact
    outside = tmp_path / f"outside-{artifact}"
    target.replace(outside)
    target.symlink_to(outside)

    assert not wz.raw_cached(source, artifact, home=tmp_path)
    if artifact == "_meta.json":
        with pytest.raises(RuntimeError, match="symlink"):
            wz.read_meta(source, artifact, home=tmp_path)
    with pytest.raises(RuntimeError, match="symlink"):
        wz.read_raw(source, artifact, home=tmp_path)
    with pytest.raises(RuntimeError, match="symlink"):
        wz.pull_raw(conn, source, sql, artifact, home=tmp_path)
    assert conn.n_calls == 1


def test_pull_raw_atomically_recovers_after_staging_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    original = wz._write_meta_at

    def fail_meta(*_args: object, **_kwargs: object) -> Path:
        raise OSError("synthetic metadata failure")

    monkeypatch.setattr(wz, "_write_meta_at", fail_meta)
    with pytest.raises(OSError, match="synthetic metadata failure"):
        wz.pull_raw(conn, source, sql, "test", home=tmp_path)

    final = tmp_path / "raw" / source / "test"
    staging_parent = wz._staging_parent(final, source)
    assert not final.exists()
    assert not tuple(staging_parent.glob(f"{wz._staging_prefix('test')}*"))
    assert not wz.raw_cached(source, "test", home=tmp_path)

    monkeypatch.setattr(wz, "_write_meta_at", original)
    recovered = wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    assert not recovered.empty
    assert wz.raw_cached(source, "test", home=tmp_path)
    assert conn.n_calls == 2


def test_pull_raw_releases_connector_frame_before_parquet_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: weakref.ReferenceType[pd.DataFrame] | None = None

    class EphemeralConn:
        def raw_sql(self, _sql: str) -> pd.DataFrame:
            nonlocal held
            frame = pd.DataFrame({"x": [1.0, 2.0]})
            held = weakref.ref(frame)
            return frame

    original_read = pd.read_parquet

    def checked_read(*args: object, **kwargs: object) -> pd.DataFrame:
        assert held is not None and held() is None
        return original_read(*args, **kwargs)

    monkeypatch.setattr(wz.pd, "read_parquet", checked_read)
    out = wz.pull_raw(EphemeralConn(), "memory_probe", "select x", "test", home=tmp_path)
    assert list(out["x"]) == [1.0, 2.0]


def test_concurrent_pull_raw_executes_one_query_and_adopts_winner(tmp_path: Path) -> None:
    start = threading.Barrier(2)
    sql = wz.STANDARD_QUERIES["comp_funda"]
    connections = [_FakeConn(_synth_raw()), _FakeConn(_synth_raw())]

    def simultaneous_pull(conn: _FakeConn) -> pd.DataFrame:
        start.wait(timeout=5)
        return wz.pull_raw(conn, "comp_funda", sql, "test", home=tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(simultaneous_pull, conn) for conn in connections]
        left, right = (future.result(timeout=10) for future in futures)

    pd.testing.assert_frame_equal(left, right)
    assert wz.raw_cached("comp_funda", "test", home=tmp_path)
    assert sum(conn.n_calls for conn in connections) == 1
    final = tmp_path / "raw" / "comp_funda" / "test"
    staging_parent = wz._staging_parent(final, "comp_funda")
    assert not tuple(staging_parent.glob(f"{wz._staging_prefix('test')}*"))


def test_pull_raw_cleans_abandoned_staging_under_writer_lock(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    final = tmp_path / "raw" / source / "test"
    parent = wz._staging_parent(final, source)
    stale = parent / f"{wz._staging_prefix('test')}abandoned"
    stale.mkdir(parents=True)
    pd.DataFrame({"partial": [1]}).to_parquet(stale / "data.parquet")

    out = wz.pull_raw(
        conn,
        source,
        wz.STANDARD_QUERIES[source],
        "test",
        home=tmp_path,
    )
    assert not out.empty
    assert not stale.exists()
    assert wz._writer_lock_path(final, source, "test").is_file()


@pytest.mark.parametrize(("target", "other"), [("*", "safe"), ("a", "a.tmp-b")])
def test_staging_cleanup_is_unambiguous_across_vintages(
    tmp_path: Path, target: str, other: str
) -> None:
    parent = tmp_path / "raw" / "source"
    unrelated = parent / f"{wz._staging_prefix(other)}abandoned"
    unrelated.mkdir(parents=True)
    pd.DataFrame({"partial": [1]}).to_parquet(unrelated / "data.parquet")

    wz._cleanup_stale_staging(parent, target)
    assert unrelated.exists()


def test_internal_lock_namespace_never_collides_with_vintage_directory(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    for vintage in ("a", ".a.lock"):
        out = wz.pull_raw(conn, source, sql, vintage, home=tmp_path)
        assert not out.empty
        assert wz.raw_cached(source, vintage, home=tmp_path)

    first = tmp_path / "raw" / source / "a"
    second = tmp_path / "raw" / source / ".a.lock"
    assert first.is_dir() and second.is_dir()
    assert wz._writer_lock_path(first, source, "a") != wz._writer_lock_path(
        second, source, ".a.lock"
    )


def test_pull_raw_discards_known_incomplete_legacy_cache(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    incomplete = tmp_path / "raw" / source / "test"
    incomplete.mkdir(parents=True)
    pd.DataFrame({"poison": [1]}).to_parquet(incomplete / "data.parquet")

    assert not wz.raw_cached(source, "test", home=tmp_path)
    recovered = wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    assert set(recovered.columns) == set(_synth_raw()[source].columns)
    assert wz.raw_cached(source, "test", home=tmp_path)
    assert conn.n_calls == 1


def test_pull_raw_never_follows_cache_symlink_outside_data_home(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "data.parquet"
    sentinel.write_bytes(b"licensed-sentinel")
    link = tmp_path / "home" / "raw" / "comp_funda" / "test"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable on this platform")

    conn = _FakeConn(_synth_raw())
    with pytest.raises(RuntimeError, match="outside the configured data home"):
        wz.pull_raw(
            conn,
            "comp_funda",
            wz.STANDARD_QUERIES["comp_funda"],
            "test",
            home=tmp_path / "home",
        )
    assert sentinel.read_bytes() == b"licensed-sentinel"
    assert conn.n_calls == 0


@pytest.mark.parametrize("namespace", [".raw-staging", ".raw-locks"])
def test_pull_raw_never_follows_internal_namespace_symlink(tmp_path: Path, namespace: str) -> None:
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / f"outside-{namespace.removeprefix('.')}"
    outside.mkdir()
    sentinel = outside / "data.parquet"
    sentinel.write_bytes(b"outside-sentinel")
    link = home / namespace
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable on this platform")

    conn = _FakeConn(_synth_raw())
    with pytest.raises(RuntimeError, match=r"raw (staging|writer-lock) namespace.*symlink"):
        wz.pull_raw(
            conn,
            "comp_funda",
            wz.STANDARD_QUERIES["comp_funda"],
            "test",
            home=home,
        )

    assert sentinel.read_bytes() == b"outside-sentinel"
    assert conn.n_calls == 0
    assert not (home / "raw" / "comp_funda" / "test").exists()


def test_pull_raw_rejects_legacy_content_digest_contract(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    source = "comp_funda"
    sql = wz.STANDARD_QUERIES[source]
    wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    meta_path = tmp_path / "raw" / source / "test" / "_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["content_digest_version"] = 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(RuntimeError, match="unsupported content-digest contract v1"):
        wz.pull_raw(conn, source, sql, "test", home=tmp_path)
    assert conn.n_calls == 1


def test_pull_raw_rejects_same_label_cache_from_different_query(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    sql = wz.STANDARD_QUERIES["comp_funda"]
    wz.pull_raw(conn, "comp_funda", sql, "test", home=tmp_path)

    # Adding a field changes the query identity even though source+vintage labels are unchanged.
    # The cache must not silently serve the old parquet under the new schema contract.
    changed_sql = sql.replace(" from comp.funda", ", sale from comp.funda")
    with pytest.raises(RuntimeError, match="query hash mismatch") as exc_info:
        wz.pull_raw(conn, "comp_funda", changed_sql, "test", home=tmp_path)
    message = str(exc_info.value)
    assert "comp_funda@test" in message
    assert "expected sha256:" in message and "observed sha256:" in message
    assert "choose a new vintage" in message and "refresh=True" not in message
    assert changed_sql not in message
    assert conn.n_calls == 1

    meta_path = tmp_path / "raw" / "comp_funda" / "test" / "_meta.json"
    original_meta = meta_path.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"immutable.*choose a new vintage"):
        wz.pull_raw(
            conn,
            "comp_funda",
            changed_sql,
            "test",
            home=tmp_path,
            refresh=True,
        )
    assert conn.n_calls == 1
    assert meta_path.read_text(encoding="utf-8") == original_meta


def test_query_hash_preserves_whitespace_inside_sql_literals() -> None:
    one_space = "select * from table where label = 'A B'"
    two_spaces = "select * from table where label = 'A  B'"
    assert wz._query_hash(one_space) != wz._query_hash(two_spaces)
    assert wz._query_hash(one_space) != wz._query_hash("  " + one_space)


def test_standard_queries_include_formation_and_identifier_fields() -> None:
    msf_sql = " ".join(wz.STANDARD_QUERIES["crspm_msf"].lower().split())
    names_sql = " ".join(wz.STANDARD_QUERIES["crspm_msenames"].lower().split())
    delist_sql = " ".join(wz.STANDARD_QUERIES["crspm_msedelist"].lower().split())
    funda_sql = " ".join(wz.STANDARD_QUERIES["comp_funda"].lower().split())
    assert "permco" in msf_sql and "permco" in names_sql and "siccd" in names_sql
    assert "where dlstdt >= '1955-01-01'" in delist_sql
    assert "sich as sic" in funda_sql
    for field in ("fyear", "fyr", "gp"):
        assert field in funda_sql.split(" from ", 1)[0].replace(",", " ").split()


def test_load_clean_builds_tables_and_records_lock(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    frames, lock = wz.load_clean(conn, vintage="test", home=tmp_path)

    # clean tables built and non-empty
    assert {
        "crsp",
        "compustat",
        "compustat_formation",
        "compustat_q",
        "ccm",
        "ff",
        "funda",
        "msenames",
    } <= set(frames)
    assert not frames["crsp"].empty
    assert {"permno", "permco", "date", "ret", "mktcap", "siccd", "is_terminal"} <= set(
        frames["crsp"].columns
    )
    assert {"gvkey", "datadate", "formation_date", "revt", "cogs", "at", "gp"} <= set(
        frames["compustat_formation"].columns
    )
    assert {"gvkey", "roe_q", "avail_date"} <= set(frames["compustat_q"].columns)

    # lock carries a raw entry per source and a clean entry per builder, with a derivable stamp
    kinds = {k: v["kind"] for k, v in lock.artifacts.items()}
    assert kinds["crspm_msf@test"] == "raw"
    for clean in (
        "crsp_monthly_clean",
        "compustat_annual_clean",
        "compustat_annual_formation_clean",
        "compustat_quarterly_clean",
        "ccm_links_clean",
    ):
        assert kinds[clean] == "clean"
        stamp = lock.data_vintage(clean)
        assert stamp.startswith(f"{clean}@") and len(stamp.split("@")[1]) == 12
    assert lock.artifacts["crsp_monthly_clean"]["step_version"] == 3
    assert lock.artifacts["compustat_annual_clean"]["step_version"] == 5
    assert lock.artifacts["compustat_annual_formation_clean"]["step_version"] == 1
    assert lock.artifacts["crsp_monthly_clean"]["recipe_hash_version"] == RECIPE_HASH_VERSION
    crsp_inputs = lock.artifacts["crsp_monthly_clean"]["inputs"]
    assert crsp_inputs["msf"]["artifact"] == "crspm_msf@test"
    assert crsp_inputs["msf"]["hash"] == wz._raw_input_identity(
        wz.read_meta("crspm_msf", "test", home=tmp_path)
    )
    assert set(crsp_inputs) == {"msf", "msenames", "msedelist"}
    raw_entry = lock.artifacts["comp_funda@test"]
    assert raw_entry["query_hash"] == wz._query_hash(wz.STANDARD_QUERIES["comp_funda"])
    assert raw_entry["pit_status"] == "snapshot"
    assert raw_entry["content_digest_version"] == wz.CONTENT_DIGEST_VERSION

    meta = wz.read_meta("comp_funda", "test", home=tmp_path)
    expected = wz.run_step(
        "compustat_annual_formation_clean",
        {"funda": frames["funda"]},
        input_hashes={"funda": wz._raw_input_identity(meta)},
    )
    assert lock.artifacts["compustat_annual_formation_clean"]["recipe_hash"] == expected.recipe_hash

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
    assert lock_a.data_vintage("compustat_annual_formation_clean") != lock_b.data_vintage(
        "compustat_annual_formation_clean"
    )
    # a table whose raw inputs are byte-identical keeps a stable stamp: only content-changed
    # tables move, so the stamp is a faithful content fingerprint, not a blanket rebuild marker.
    assert lock_a.data_vintage("ccm_links_clean") == lock_b.data_vintage("ccm_links_clean")


def test_load_clean_from_cache_without_conn(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    wz.load_clean(conn, vintage="test", home=tmp_path)  # populate cache
    frames, _ = wz.load_clean(None, vintage="test", home=tmp_path)  # no live conn: cache only
    assert not frames["crsp"].empty


def test_load_clean_rejects_stale_standard_query_cache_without_conn(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    wz.load_clean(conn, vintage="test", home=tmp_path)
    meta_path = tmp_path / "raw" / "comp_funda" / "test" / "_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["query_hash"] = "sha256:stale-query"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(RuntimeError, match="observed <invalid>") as exc_info:
        wz.load_clean(None, vintage="test", home=tmp_path)
    assert "stale-query" not in str(exc_info.value)

    meta["query_hash"] = 12345
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="metadata query hash is invalid"):
        wz.read_raw("comp_funda", "test", home=tmp_path)
    with pytest.raises(RuntimeError, match="observed <invalid>") as exc_info:
        wz.load_clean(None, vintage="test", home=tmp_path)
    assert "12345" not in str(exc_info.value)


def test_load_clean_rejects_mislabeled_or_mutated_raw_cache(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    wz.load_clean(conn, vintage="test", home=tmp_path)
    meta_path = tmp_path / "raw" / "comp_funda" / "test" / "_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    meta["source"] = "different-source"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="metadata identity mismatch") as exc_info:
        wz.load_clean(None, vintage="test", home=tmp_path)
    assert "different-source" not in str(exc_info.value)

    meta["source"] = "comp_funda"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    parquet = tmp_path / "raw" / "comp_funda" / "test" / "data.parquet"
    corrupted = pd.read_parquet(parquet)
    corrupted.loc[0, "at"] = 999999.0
    corrupted.to_parquet(parquet)
    with pytest.raises(RuntimeError, match="content metadata does not match"):
        wz.load_clean(None, vintage="test", home=tmp_path)


def test_load_clean_preserves_cached_pit_status_in_lock(tmp_path: Path) -> None:
    conn = _FakeConn(_synth_raw())
    _, snapshot_lock = wz.load_clean(conn, vintage="test", home=tmp_path)
    snapshot_vintage = snapshot_lock.data_vintage("compustat_annual_clean")
    snapshot_hash = snapshot_lock.artifacts["compustat_annual_clean"]["inputs"]["funda"]["hash"]
    meta_path = tmp_path / "raw" / "comp_funda" / "test" / "_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["pit_status"] = "vintage"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    _, lock = wz.load_clean(None, vintage="test", home=tmp_path)
    assert lock.artifacts["comp_funda@test"]["pit_status"] == "vintage"
    vintage_hash = lock.artifacts["compustat_annual_clean"]["inputs"]["funda"]["hash"]
    assert vintage_hash != snapshot_hash
    assert '"pit_status":"vintage"' in vintage_hash
    assert f'"content_digest_version":{wz.CONTENT_DIGEST_VERSION}' in vintage_hash
    assert lock.data_vintage("compustat_annual_clean") != snapshot_vintage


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
