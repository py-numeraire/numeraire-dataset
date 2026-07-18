"""Synthetic tests for the partitioned monthly SIZ target collection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset.zones import wrds_equity as we


class _MonthlyConn:
    def __init__(
        self,
        *,
        return_shift: float = 0.0,
        fail_call: int | None = None,
        release_markers: tuple[str, ...] = ("2000-12-29",),
    ) -> None:
        self.calls: list[str] = []
        self.return_shift = return_shift
        self.fail_call = fail_call
        self.release_markers = release_markers
        self._marker_index = 0

    @staticmethod
    def _bucket(sql: str) -> tuple[int, int]:
        match = re.search(r"mod\(permno, ([0-9]+)\) = ([0-9]+)", sql)
        assert match is not None
        partitions, bucket = map(int, match.groups())
        return partitions, bucket

    def raw_sql(self, sql: str) -> pd.DataFrame:
        self.calls.append(sql)
        if self.fail_call is not None and len(self.calls) == self.fail_call:
            raise RuntimeError("synthetic interrupted pull")
        if sql == we.CRSP_RELEASE_MARKER_SQL:
            marker = self.release_markers[min(self._marker_index, len(self.release_markers) - 1)]
            self._marker_index += 1
            return pd.DataFrame({"date": [pd.Timestamp(marker)]})
        if "from crspm.msf " in sql:
            partitions, bucket = self._bucket(sql)
            rows = [
                (10000, 20000, "2000-01-31", 0.10 + self.return_shift, 10.0, 1000.0),
                (10000, 20000, "2000-02-29", 0.20 + self.return_shift, 12.0, 1000.0),
                (10002, 20002, "2000-01-31", 0.03 + self.return_shift, 5.0, 2000.0),
            ]
            selected = [row for row in rows if row[0] % partitions == bucket]
            return pd.DataFrame(
                selected,
                columns=["permno", "permco", "date", "ret", "prc", "shrout"],
            )
        if "from crspm.msenames" in sql:
            partitions, bucket = self._bucket(sql)
            rows = [
                (10000, 20000, "1990-01-01", "2010-12-31", 10, 1, 2000, "A"),
                (10001, 20001, "1990-01-01", "2000-02-15", 11, 3, 3000, "B"),
                (10002, 20002, "1990-01-01", "2010-12-31", 10, 4, 4000, "C"),
            ]
            selected = [row for row in rows if row[0] % partitions == bucket]
            return pd.DataFrame(
                selected,
                columns=[
                    "permno",
                    "permco",
                    "namedt",
                    "nameendt",
                    "shrcd",
                    "exchcd",
                    "siccd",
                    "ticker",
                ],
            )
        if "from crspm.msedelist" in sql:
            partitions, bucket = self._bucket(sql)
            rows = [
                (10000, "2000-02-15", -0.50, 574),
                (10001, "2000-02-15", -0.80, 574),
            ]
            selected = [row for row in rows if row[0] % partitions == bucket]
            return pd.DataFrame(selected, columns=["permno", "date", "dlret", "dlstcd"])
        if "from ff.factors_monthly" in sql:
            return pd.DataFrame(
                {
                    "date": pd.to_datetime(["2000-01-01", "2000-02-01"]),
                    "risk_free": [0.001, 0.002],
                }
            )
        raise AssertionError(f"unexpected SQL: {sql}")


def _prepare(
    home: Path,
    *,
    conn: _MonthlyConn | None = None,
) -> we.MonthlyEquityTargetCollection:
    return we.prepare_crsp_monthly_equity_targets(
        conn or _MonthlyConn(),
        start_date="2000-01-15",
        end_date="2000-02-01",
        vintage="test",
        partitions=4,
        home=home,
    )


def test_monthly_sql_is_bucketed_independent_and_month_normalized() -> None:
    msf = we.crsp_monthly_stock_sql(
        start_date="2000-01-15",
        end_date="2000-02-01",
        bucket=3,
        partitions=64,
    )
    names = we.crsp_monthly_names_sql(
        start_date="2000-01-15",
        end_date="2000-02-01",
        bucket=3,
        partitions=64,
    )
    delist = we.crsp_monthly_delist_sql(
        start_date="2000-01-15",
        end_date="2000-02-01",
        bucket=3,
        partitions=64,
    )
    rf = we.ff_monthly_risk_free_sql(
        start_date="2000-01-15",
        end_date="2000-02-01",
    )
    for sql in (msf, names, delist):
        assert "mod(permno, 64) = 3" in sql
    assert "date '2000-01-01'" in msf and "date '2000-02-29'" in msf
    assert "namedt <= date '2000-02-29'" in names
    assert "coalesce(nameendt" in names
    assert "msf" not in names.casefold() and "msf" not in delist.casefold()
    assert "ff.factors_monthly" in rf and "risk_free" in rf
    assert "date '2000-01-01'" in rf and "date '2000-02-29'" in rf


def test_monthly_collection_is_complete_streamed_and_retains_terminal_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _MonthlyConn()

    def forbidden_concat(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("monthly target collection must not concatenate buckets")

    monkeypatch.setattr(pd, "concat", forbidden_concat)
    collection = _prepare(tmp_path, conn=conn)
    assert len(conn.calls) == 16  # marker cache/check + 12 bucket inputs + RF + marker recheck
    assert [(entry.bucket, entry.role) for entry in collection.entries] == [
        (None, "release_marker"),
    ] + [(bucket, role) for bucket in range(4) for role in ("msf", "msenames", "msedelist")] + [
        (None, "risk_free")
    ]
    raw = list(collection.iter_raw_partitions())
    assert [partition.bucket for partition in raw] == [0, 1, 2, 3]
    assert raw[-1].msf.empty and raw[-1].msenames.empty and raw[-1].msedelist.empty

    manifest = collection.manifest()
    assert manifest["clean_pipeline"] == [
        {"name": "monthly_risk_free_clean", "version": 1, "params": {}},
        {
            "name": "crsp_monthly_clean",
            "version": 3,
            "params": {"exchanges": None, "performance_delist_fill": None},
        },
        {"name": "monthly_stock_excess_clean", "version": 1, "params": {}},
    ]
    text = collection.manifest_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "select " not in text.casefold()

    monkeypatch.undo()
    assert collection.risk_free().to_dict("list") == {
        "date": [pd.Timestamp("2000-01-31"), pd.Timestamp("2000-02-29")],
        "risk_free": [0.001, 0.002],
    }
    clean = list(collection.iter_clean_partitions())
    observed = (
        clean[0]
        .loc[clean[0]["permno"].eq(10000) & clean[0]["date"].eq(pd.Timestamp("2000-02-29"))]
        .iloc[0]
    )
    assert observed["ret"] == pytest.approx(
        (1.0 + observed["source_ret"]) * (1.0 + observed["dlret"]) - 1.0
    )
    assert observed["excess_ret"] == pytest.approx(observed["ret"] - 0.002)

    terminal_only = clean[1].iloc[0]
    assert terminal_only["permno"] == 10001
    assert np.isnan(terminal_only["source_ret"])
    assert terminal_only["ret"] == pytest.approx(-0.80)
    # Exchange 4 is deliberately retained: the paper uses common shares without an exchange screen.
    assert clean[2]["permno"].tolist() == [10002]
    assert clean[2]["exchcd"].tolist() == [4]
    assert clean[3].empty
    with pytest.raises(TypeError):
        collection.iter_clean_partitions(performance_delist_fill=-0.30)  # type: ignore[call-arg]


def test_monthly_collection_resumes_and_loads_without_connection(tmp_path: Path) -> None:
    original = _prepare(tmp_path)
    changed = _MonthlyConn(return_shift=9.0)
    resumed = _prepare(tmp_path, conn=changed)
    assert changed.calls == [we.CRSP_RELEASE_MARKER_SQL, we.CRSP_RELEASE_MARKER_SQL]
    assert resumed.data_vintage == original.data_vintage

    loaded = we.load_crsp_monthly_equity_targets(
        start_date="2000-01-31",
        end_date="2000-02-29",
        vintage="test",
        partitions=4,
        home=tmp_path,
    )
    assert loaded.data_vintage == original.data_vintage
    assert len(list(loaded.iter_raw_partitions())) == 4


def test_load_missing_monthly_manifest_is_file_not_found_and_path_safe(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="collection manifest is missing") as caught:
        we.load_crsp_monthly_equity_targets(
            start_date="2000-01-01",
            end_date="2000-02-29",
            vintage="test",
            partitions=4,
            home=tmp_path,
        )
    assert str(tmp_path) not in str(caught.value)


def test_monthly_collection_manifest_identity_and_content_are_biting(tmp_path: Path) -> None:
    base = _prepare(tmp_path / "base")
    changed = _prepare(tmp_path / "changed", conn=_MonthlyConn(return_shift=0.001))
    assert base.manifest_hash != changed.manifest_hash
    assert base.data_vintage != changed.data_vintage

    canonical = base.manifest()
    payload = base.manifest()
    entries = payload["entries"]
    assert isinstance(entries, list)
    first = entries[1]
    assert isinstance(first, dict)
    first["query_hash"] = "sha256:" + "0" * 64
    base.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="query hash"):
        we.load_crsp_monthly_equity_targets(
            start_date="2000-01-01",
            end_date="2000-02-29",
            vintage="test",
            partitions=4,
            home=tmp_path / "base",
        )

    base.manifest_path.write_text(json.dumps(canonical), encoding="utf-8")
    payload = base.manifest()
    entries = payload["entries"]
    assert isinstance(entries, list)
    entries[1], entries[2] = entries[2], entries[1]
    base.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert base.manifest() == canonical
    with pytest.raises(RuntimeError, match=r"roles.*misordered"):
        we.load_crsp_monthly_equity_targets(
            start_date="2000-01-01",
            end_date="2000-02-29",
            vintage="test",
            partitions=4,
            home=tmp_path / "base",
        )


def test_monthly_load_revalidates_mutated_release_marker_cache(tmp_path: Path) -> None:
    collection = _prepare(tmp_path)
    marker = collection.entries[0]
    assert marker.role == "release_marker"
    parquet = tmp_path / "raw" / marker.source / "test" / "data.parquet"
    frame = pd.read_parquet(parquet)
    frame.loc[0, "date"] = pd.Timestamp("2001-01-31")
    frame.to_parquet(parquet)

    with pytest.raises(RuntimeError, match="content metadata does not match"):
        we.load_crsp_monthly_equity_targets(
            start_date="2000-01-01",
            end_date="2000-02-29",
            vintage="test",
            partitions=4,
            home=tmp_path,
        )


def test_monthly_collection_does_not_publish_partial_manifest(tmp_path: Path) -> None:
    interrupted = _MonthlyConn(fail_call=5)
    with pytest.raises(RuntimeError, match="interrupted"):
        _prepare(tmp_path, conn=interrupted)
    assert not list((tmp_path / "collections").rglob("manifest.json"))

    retry = _MonthlyConn()
    collection = _prepare(tmp_path, conn=retry)
    assert collection.manifest_path.is_file()
    assert len(retry.calls) == 13  # marker + two raw inputs were reused; live marker probes remain


def test_monthly_resume_rejects_changed_marker_before_new_bucket(tmp_path: Path) -> None:
    interrupted = _MonthlyConn(fail_call=5)
    with pytest.raises(RuntimeError, match="interrupted"):
        _prepare(tmp_path, conn=interrupted)
    assert not list((tmp_path / "collections").rglob("manifest.json"))

    changed = _MonthlyConn(release_markers=("2001-01-31",))
    with pytest.raises(RuntimeError, match="Choose a new vintage"):
        _prepare(tmp_path, conn=changed)
    assert changed.calls == [we.CRSP_RELEASE_MARKER_SQL]
    assert not list((tmp_path / "collections").rglob("manifest.json"))


def test_monthly_marker_change_during_pull_does_not_publish_manifest(tmp_path: Path) -> None:
    changed = _MonthlyConn(release_markers=("2000-12-29", "2000-12-29", "2001-01-31"))
    with pytest.raises(RuntimeError, match="during the partitioned pull"):
        _prepare(tmp_path, conn=changed)
    assert len(changed.calls) == 16
    assert not list((tmp_path / "collections").rglob("manifest.json"))


def test_monthly_collection_rejects_manifest_symlink_before_query(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "collections").symlink_to(outside, target_is_directory=True)
    conn = _MonthlyConn()
    with pytest.raises(RuntimeError, match="symlink"):
        _prepare(tmp_path, conn=conn)
    assert not conn.calls
