"""Synthetic tests for the partitioned daily WRDS equity collection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset.zones import wrds_equity as we


class _DailyConn:
    def __init__(
        self,
        *,
        stock_shift: float = 0.0,
        release_markers: tuple[str, ...] = ("2000-12-29",),
        fail_call: int | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.stock_shift = stock_shift
        self.release_markers = release_markers
        self.fail_call = fail_call
        self._marker_index = 0
        self.sessions = pd.bdate_range("2000-01-03", periods=4)

    def raw_sql(self, sql: str) -> pd.DataFrame:
        self.calls.append(sql)
        if self.fail_call is not None and len(self.calls) == self.fail_call:
            raise RuntimeError("synthetic interrupted pull")
        if sql == we.CRSP_RELEASE_MARKER_SQL:
            marker = self.release_markers[min(self._marker_index, len(self.release_markers) - 1)]
            self._marker_index += 1
            return pd.DataFrame({"date": [pd.Timestamp(marker)]})
        if "from crspm.dsf as d" in sql:
            match = re.search(r"mod\(d\.permno, ([0-9]+)\) = ([0-9]+)", sql)
            assert match is not None
            partitions, bucket = map(int, match.groups())
            rows: list[dict[str, object]] = []
            for permno in (10000, 10001, 10002, 10003):
                if permno % partitions != bucket:
                    continue
                for position, date in enumerate(self.sessions):
                    value = -1.0 if (permno == 10000 and position == 3) else 0.01 * (position + 1)
                    rows.append(
                        {
                            "permno": permno,
                            "date": date,
                            "ret": value + (self.stock_shift if value > -1.0 else 0.0),
                            "shrcd": 10 if permno % 2 == 0 else 11,
                            "exchcd": 1 if permno % 2 == 0 else 3,
                        }
                    )
            return pd.DataFrame(rows)
        if "from crspm.dsi" in sql:
            return pd.DataFrame({"date": self.sessions, "market_return": [0.01, -0.02, 0.0, 0.03]})
        if "from ff.factors_daily" in sql:
            return pd.DataFrame({"date": self.sessions, "risk_free": [0.0001] * 4})
        raise AssertionError(f"unexpected SQL: {sql}")


def _prepare(tmp_path: Path, *, conn: _DailyConn | None = None) -> we.DailyEquityCollection:
    return we.prepare_crsp_daily_equity(
        conn or _DailyConn(),
        start_date="2000-01-01",
        end_date="2000-01-31",
        vintage="test",
        partitions=2,
        home=tmp_path,
    )


def test_sql_builders_pin_paper_market_universe_and_every_partition_parameter() -> None:
    first = we.crsp_daily_stock_sql(
        start_date="1926-01-01",
        end_date="2012-03-31",
        bucket=0,
    )
    second = we.crsp_daily_stock_sql(
        start_date="1926-01-01",
        end_date="2012-03-31",
        bucket=1,
    )
    assert first != second
    normalized = " ".join(first.lower().split())
    assert "from crspm.dsf as d" in normalized
    assert "n.shrcd in (10, 11)" in normalized
    assert "mod(d.permno, 64) = 0" in normalized
    assert "order by d.permno, d.date" in normalized

    market = we.crsp_daily_market_sql(start_date="1926-01-01", end_date="2012-03-31")
    assert "crspm.dsi" in market and "vwretd" in market
    assert "dsp500" not in market.casefold() and "sprtrn" not in market.casefold()
    rf = we.ff_daily_risk_free_sql(start_date="1926-01-01", end_date="2012-03-31")
    assert "ff.factors_daily" in rf and "risk_free" in rf
    assert we.CRSP_RELEASE_MARKER_SQL == "select max(mthcaldt) as date from crspm.msf_v2"

    ciz = we.crsp_daily_stock_sql(
        start_date="1926-01-01",
        end_date="2012-03-31",
        bucket=0,
        convention="ciz",
    )
    for condition in (
        "sharetype = 'NS'",
        "securitytype = 'EQTY'",
        "securitysubtype = 'COM'",
        "usincflg = 'Y'",
        "issuertype in ('ACOR', 'CORP')",
    ):
        assert condition in ciz
    assert "tradingstatusflg = 'A'" not in ciz


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"bucket": -1}, ValueError),
        ({"bucket": 64}, ValueError),
        ({"partitions": 0}, ValueError),
        ({"partitions": True}, TypeError),
        ({"start_date": "2000-02-01", "end_date": "2000-01-01"}, ValueError),
        ({"start_date": "2000-01-01T12:00:00"}, ValueError),
        ({"convention": "mixed"}, ValueError),
    ],
)
def test_sql_builder_rejects_invalid_dates_partitions_and_conventions(
    kwargs: dict[str, object], error: type[Exception]
) -> None:
    params: dict[str, object] = {
        "start_date": "2000-01-01",
        "end_date": "2000-01-31",
        "bucket": 0,
        "partitions": 64,
        "convention": "siz",
    }
    params.update(kwargs)
    with pytest.raises(error):
        we.crsp_daily_stock_sql(**params)  # type: ignore[arg-type]


def test_monthly_target_query_family_is_long_sample_and_separate_from_standard_pull() -> None:
    queries = we.siz_monthly_target_queries(start_date="1926-01-01", end_date="2012-03-31")
    assert set(queries) == {"msf", "msenames", "msedelist"}
    assert "crspm.msf" in queries["msf"] and "1955" not in queries["msf"]
    assert "crspm.msenames" in queries["msenames"]
    assert "crspm.msedelist" in queries["msedelist"]


def test_collection_pulls_independent_immutable_buckets_and_never_concatenates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _DailyConn()

    def forbidden_concat(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a partitioned daily collection must never concatenate stock buckets")

    monkeypatch.setattr(pd, "concat", forbidden_concat)
    collection = _prepare(tmp_path, conn=conn)
    assert len(conn.calls) == 7  # marker cache/check + two buckets + market + RF + marker recheck
    assert collection.partitions == 2
    assert collection.data_vintage.startswith("crsp_daily_equity_siz@")
    assert collection.manifest_hash.startswith("sha256:")

    partitions = list(collection.iter_stock_partitions())
    assert len(partitions) == 2
    assert set(partitions[0]["permno"]) == {10000, 10002}
    assert set(partitions[1]["permno"]) == {10001, 10003}
    assert set(partitions[0]["permno"]).isdisjoint(partitions[1]["permno"])

    # The collection itself never concatenates buckets; restore pandas internals before cleaners,
    # whose ordinary keyed merges use pandas.concat internally.
    monkeypatch.undo()
    clean = list(collection.iter_clean_stock_partitions())
    terminal = (
        clean[0].loc[clean[0]["permno"].eq(10000) & clean[0]["date"].eq(conn.sessions[-1])].iloc[0]
    )
    assert terminal["ret"] == -1.0
    assert np.isnan(terminal["beta_log_return"])

    text = collection.manifest_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    manifest = collection.manifest()
    assert manifest["redistributable"] is False
    assert manifest["unit_contracts"] == {
        "release_marker": "crsp_msf_v2_max_mthcaldt_date",
        "stock": "crsp_daily_decimal_simple_return",
        "market": "crsp_dsi_vwretd_decimal_simple_return",
        "risk_free": "ff_factors_daily_rf_decimal_simple_return",
    }
    assert manifest["clean_pipeline"] == [
        {"name": "daily_market_rf_clean", "version": 1, "params": {}},
        {
            "name": "crsp_daily_equity_clean",
            "version": 1,
            "params": {"convention": "siz"},
        },
        {"name": "daily_stock_excess_clean", "version": 1, "params": {}},
    ]
    manifest_entries = manifest["entries"]
    assert isinstance(manifest_entries, list)
    assert len(manifest_entries) == 5
    marker_entry = manifest_entries[0]
    assert isinstance(marker_entry, dict)
    assert marker_entry["role"] == "release_marker"
    assert "sql" not in text.casefold()


def test_collection_resume_uses_cache_and_manifest_can_load_without_connection(
    tmp_path: Path,
) -> None:
    original = _prepare(tmp_path)
    cached_conn = _DailyConn(stock_shift=99.0)
    resumed = _prepare(tmp_path, conn=cached_conn)
    assert cached_conn.calls == [we.CRSP_RELEASE_MARKER_SQL, we.CRSP_RELEASE_MARKER_SQL]
    assert resumed.data_vintage == original.data_vintage

    loaded = we.load_crsp_daily_equity(
        start_date="2000-01-01",
        end_date="2000-01-31",
        vintage="test",
        partitions=2,
        home=tmp_path,
    )
    assert loaded.data_vintage == original.data_vintage
    assert [len(frame) for frame in loaded.iter_stock_partitions()] == [8, 8]


def test_load_missing_daily_manifest_is_file_not_found_and_path_safe(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="collection manifest is missing") as caught:
        we.load_crsp_daily_equity(
            start_date="2000-01-01",
            end_date="2000-01-31",
            vintage="test",
            partitions=2,
            home=tmp_path,
        )
    assert str(tmp_path) not in str(caught.value)


def test_collection_vintage_tracks_one_bucket_content(tmp_path: Path) -> None:
    base = _prepare(tmp_path / "base", conn=_DailyConn())
    changed = _prepare(tmp_path / "changed", conn=_DailyConn(stock_shift=0.001))
    assert base.manifest_hash != changed.manifest_hash
    assert base.data_vintage != changed.data_vintage


def test_collection_rejects_reordered_manifest_and_mutated_bucket(tmp_path: Path) -> None:
    collection = _prepare(tmp_path)
    canonical = collection.manifest()
    payload = collection.manifest()
    entries = payload["entries"]
    assert isinstance(entries, list)
    entries[1], entries[2] = entries[2], entries[1]
    collection.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    # A previously constructed handle exposes its frozen canonical identity, never a freshly
    # tampered disk payload. A new load still rejects the on-disk mutation below.
    assert collection.manifest() == canonical
    with pytest.raises(RuntimeError, match="misordered"):
        we.load_crsp_daily_equity(
            start_date="2000-01-01",
            end_date="2000-01-31",
            vintage="test",
            partitions=2,
            home=tmp_path,
        )

    # Restore the canonical manifest, then mutate a raw parquet. Lazy iteration must validate bytes.
    collection.manifest_path.unlink()
    rebuilt = _prepare(tmp_path)
    first = next(entry for entry in rebuilt.entries if entry.role == "stock")
    parquet = tmp_path / "raw" / first.source / "test" / "data.parquet"
    frame = pd.read_parquet(parquet)
    frame.loc[0, "ret"] = 42.0
    frame.to_parquet(parquet)
    with pytest.raises(RuntimeError, match="content metadata does not match"):
        next(rebuilt.iter_stock_partitions())


def test_collection_resume_rejects_changed_marker_before_any_new_bucket(tmp_path: Path) -> None:
    interrupted = _DailyConn(fail_call=4)
    with pytest.raises(RuntimeError, match="interrupted"):
        _prepare(tmp_path, conn=interrupted)
    assert not list((tmp_path / "collections").rglob("manifest.json"))

    changed = _DailyConn(release_markers=("2001-01-31",))
    with pytest.raises(RuntimeError, match="Choose a new vintage"):
        _prepare(tmp_path, conn=changed)
    assert changed.calls == [we.CRSP_RELEASE_MARKER_SQL]
    assert not list((tmp_path / "collections").rglob("manifest.json"))


def test_collection_rejects_marker_change_during_pull_without_manifest(tmp_path: Path) -> None:
    changed = _DailyConn(release_markers=("2000-12-29", "2000-12-29", "2001-01-31"))
    with pytest.raises(RuntimeError, match="during the partitioned pull"):
        _prepare(tmp_path, conn=changed)
    assert len(changed.calls) == 7
    assert not list((tmp_path / "collections").rglob("manifest.json"))


def test_load_revalidates_mutated_release_marker_cache(tmp_path: Path) -> None:
    collection = _prepare(tmp_path)
    marker = collection.entries[0]
    assert marker.role == "release_marker"
    parquet = tmp_path / "raw" / marker.source / "test" / "data.parquet"
    frame = pd.read_parquet(parquet)
    frame.loc[0, "date"] = pd.Timestamp("2001-01-31")
    frame.to_parquet(parquet)

    with pytest.raises(RuntimeError, match="content metadata does not match"):
        we.load_crsp_daily_equity(
            start_date="2000-01-01",
            end_date="2000-01-31",
            vintage="test",
            partitions=2,
            home=tmp_path,
        )


def test_collection_rejects_unsafe_vintage_and_manifest_symlink(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safe"):
        we.prepare_crsp_daily_equity(
            _DailyConn(),
            start_date="2000-01-01",
            end_date="2000-01-31",
            vintage="../escape",
            partitions=2,
            home=tmp_path,
        )

    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "collections").symlink_to(outside, target_is_directory=True)
    conn = _DailyConn()
    with pytest.raises(RuntimeError, match="symlink"):
        _prepare(tmp_path, conn=conn)
    assert not conn.calls
