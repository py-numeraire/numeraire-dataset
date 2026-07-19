"""The raw/clean/view zones: step registry + recipe-hash chaining, clean builders, lock, raw meta.

All synthetic — the clean builders are pure transforms of WRDS-schema frames, so they run without
credentials (live validation uses credentialed reference checks). Asserts the invariants the design
doc promises: recipe hashes are deterministic, param/version-sensitive, and chain onto inputs; the
numeraire-facing ``data_vintage`` is derived directly from a lock entry.
"""

from __future__ import annotations

import datetime as dt
import json
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset.zones import (
    CONTENT_DIGEST_VERSION,
    RECIPE_HASH_VERSION,
    DataLock,
    RawMeta,
    available_steps,
    content_digest,
    data_vintage_of,
    get_step,
    raw_dir,
    read_meta,
    recipe_hash,
    register_step,
    run_step,
    step,
    write_meta,
)
from numeraire_dataset.zones.clean import (
    ccm_links_clean,
    compustat_annual_clean,
    compustat_annual_formation_clean,
    compustat_quarterly_clean,
    crsp_monthly_clean,
)
from numeraire_dataset.zones.steps import Step

# --------------------------------------------------------------------------------- step registry


def test_clean_builders_are_registered() -> None:
    names = available_steps()
    assert {
        "crsp_monthly_clean",
        "compustat_annual_clean",
        "compustat_annual_formation_clean",
        "compustat_quarterly_clean",
        "ccm_links_clean",
    } <= set(names)
    assert get_step("crsp_monthly_clean").inputs == ("msf", "msenames", "msedelist")
    assert get_step("crsp_monthly_clean").version == 3
    assert get_step("compustat_annual_clean").version == 5
    assert get_step("compustat_annual_formation_clean").version == 1
    assert get_step("compustat_quarterly_clean").inputs == ("fundq",)


def test_register_duplicate_and_decorator() -> None:
    @step(name="zz_double", version=1, inputs=["x"], output="zz_double")
    def _double(x: pd.DataFrame) -> pd.DataFrame:
        return x * 2

    with pytest.raises(KeyError, match="already registered"):
        register_step(Step("zz_double", 1, _double, ("x",), "zz_double"))
    register_step(Step("zz_double", 2, _double, ("x",), "zz_double"), overwrite=True)
    assert get_step("zz_double").version == 2


def test_register_step_rejects_implicit_keyword_parameters() -> None:
    def _implicit(x: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        return x.assign(first=next(iter(kwargs), "none"))

    with pytest.raises(TypeError, match=r"declare every parameter explicitly; \*\*kwargs"):
        register_step(Step("zz_implicit", 1, _implicit, ("x",), "zz_implicit"))


# --------------------------------------------------------------------------------- recipe hashing


def test_recipe_hash_deterministic_and_sensitive() -> None:
    inputs = {"left": "sha256:aa", "right": "sha256:bb"}
    h = recipe_hash("s", 1, {"a": 1, "b": 2}, inputs)
    assert h == recipe_hash(
        "s", 1, {"b": 2, "a": 1}, {"right": "sha256:bb", "left": "sha256:aa"}
    )  # mapping/param key order is irrelevant
    assert h != recipe_hash("s", 1, {"a": 1, "b": 3}, inputs)  # params matter
    assert h != recipe_hash("s", 2, {"a": 1, "b": 2}, inputs)  # version matters
    assert h != recipe_hash(
        "s", 1, {"a": 1, "b": 2}, {"left": "sha256:bb", "right": "sha256:aa"}
    )  # input roles cannot be exchanged
    assert h.startswith("sha256:")


def test_recipe_hash_preserves_parameter_types_and_rejects_opaque_state() -> None:
    inputs = {"source": "sha256:pinned"}
    assert recipe_hash("s", 1, {"p": [1, 2]}, inputs) != recipe_hash("s", 1, {"p": (1, 2)}, inputs)
    assert recipe_hash("s", 1, {"p": pd.Timestamp("2020-01-01")}, inputs) != recipe_hash(
        "s", 1, {"p": "2020-01-01 00:00:00"}, inputs
    )
    assert recipe_hash("s", 1, {"p": 0.0}, inputs) != recipe_hash("s", 1, {"p": -0.0}, inputs)
    assert recipe_hash("s", 1, {"p": {"a": 1, "b": 2}}, inputs) != recipe_hash(
        "s", 1, {"p": {"b": 2, "a": 1}}, inputs
    )  # nested dict iteration order is executable state

    class _StatefulDict(dict[str, int]):
        pass

    with pytest.raises(TypeError, match="unsupported recipe parameter type"):
        recipe_hash("s", 1, {"p": object()}, inputs)
    with pytest.raises(TypeError, match="unsupported recipe parameter type"):
        recipe_hash("s", 1, {"p": _StatefulDict(a=1)}, inputs)
    structured = np.array((1,), dtype=[("alpha", "i4")])[()]
    with pytest.raises(TypeError, match="structured NumPy dtype"):
        recipe_hash("s", 1, {"p": structured}, inputs)

    class _CustomTimedelta(pd.Timedelta):
        pass

    class _CustomMonthEnd(pd.offsets.MonthEnd):
        pass

    with pytest.raises(TypeError, match="unsupported recipe parameter type"):
        recipe_hash("s", 1, {"p": _CustomTimedelta(86_400_000_000_000, unit="ns")}, inputs)
    with pytest.raises(TypeError, match="custom pandas offsets"):
        recipe_hash("s", 1, {"p": _CustomMonthEnd()}, inputs)

    class _CustomFloat(np.float64):
        pass

    class _OpaqueTimezone(dt.tzinfo):
        def utcoffset(self, value: dt.datetime | None) -> dt.timedelta:
            return dt.timedelta(0)

        def tzname(self, value: dt.datetime | None) -> str:
            return "opaque"

        def dst(self, value: dt.datetime | None) -> dt.timedelta:
            return dt.timedelta(0)

    with pytest.raises(TypeError, match="custom NumPy scalar"):
        recipe_hash("s", 1, {"p": _CustomFloat(1.0)}, inputs)
    with pytest.raises(TypeError, match="unsupported timezone type"):
        recipe_hash("s", 1, {"p": dt.datetime(2020, 1, 1, tzinfo=_OpaqueTimezone())}, inputs)
    with pytest.raises(TypeError, match="role-to-hash mapping"):
        recipe_hash("s", 1, {}, ["sha256:legacy"])  # type: ignore[arg-type]


def test_content_digest_tracks_content() -> None:
    a = pd.DataFrame({"x": [1, 2, 3]})
    assert content_digest(a) == content_digest(pd.DataFrame({"x": [1, 2, 3]}))
    assert content_digest(a) != content_digest(pd.DataFrame({"x": [1, 2, 4]}))


def test_content_digest_tracks_semantic_schema() -> None:
    values = ["low", "high"]
    as_object = pd.DataFrame({"x": pd.Series(values, dtype=object)})
    as_category = pd.DataFrame(
        {"x": pd.Series(pd.Categorical(values, categories=values, ordered=True))}
    )
    reversed_category = pd.DataFrame(
        {"x": pd.Series(pd.Categorical(values, categories=values[::-1], ordered=True))}
    )
    assert content_digest(as_object) != content_digest(as_category)
    assert content_digest(as_category) != content_digest(reversed_category)

    numpy_int = pd.DataFrame({"x": pd.Series([1, 2], dtype="int64")})
    nullable_int = pd.DataFrame({"x": pd.Series([1, 2], dtype="Int64")})
    assert content_digest(numpy_int) != content_digest(nullable_int)

    utc = pd.DataFrame({"x": pd.date_range("2020-01-01", periods=2, tz="UTC")})
    eastern = utc.assign(x=utc["x"].dt.tz_convert("America/New_York"))
    assert content_digest(utc) != content_digest(eastern)

    named_index = numpy_int.rename_axis("observation")
    assert content_digest(numpy_int) != content_digest(named_index)


def test_content_digest_preserves_object_scalar_types_and_missing_sentinels() -> None:
    as_int = pd.DataFrame({"x": pd.Series([1], dtype=object)})
    as_text = pd.DataFrame({"x": pd.Series(["1"], dtype=object)})
    assert content_digest(as_int) != content_digest(as_text)

    missing = [
        pd.DataFrame({"x": pd.Series([value], dtype=object)}) for value in (None, np.nan, pd.NA)
    ]
    assert len({content_digest(frame) for frame in missing}) == 3

    int_index = pd.DataFrame({"x": [1]}, index=pd.Index([1], dtype=object))
    text_index = pd.DataFrame({"x": [1]}, index=pd.Index(["1"], dtype=object))
    assert content_digest(int_index) != content_digest(text_index)

    int_category = pd.DataFrame({"x": pd.Series(pd.Categorical([1], categories=[1], ordered=True))})
    text_category = pd.DataFrame(
        {"x": pd.Series(pd.Categorical(["1"], categories=["1"], ordered=True))}
    )
    assert content_digest(int_category) != content_digest(text_category)


def test_content_digest_tracks_extension_storage_and_unused_multiindex_levels() -> None:
    python_string = pd.DataFrame({"x": pd.Series(["a", "b"], dtype="string[python]")})
    arrow_string = pd.DataFrame({"x": pd.Series(["a", "b"], dtype="string[pyarrow]")})
    assert content_digest(python_string) != content_digest(arrow_string)

    compact = pd.MultiIndex(
        levels=[["used"], [1]],
        codes=[[0], [0]],
        names=["label", "number"],
    )
    with_unused = pd.MultiIndex(
        levels=[["used", "unused"], [1]],
        codes=[[0], [0]],
        names=["label", "number"],
    )
    compact_frame = pd.DataFrame({"x": [1.0]}, index=compact)
    unused_frame = pd.DataFrame({"x": [1.0]}, index=with_unused)
    assert list(compact_frame.index) == list(unused_frame.index)
    assert content_digest(compact_frame) != content_digest(unused_frame)


def test_run_step_chains_and_guards() -> None:
    @step(name="zz_scale", version=3, inputs=["r"], output="zz_scaled")
    def _scale(r: pd.DataFrame, *, k: float = 1.0) -> pd.DataFrame:
        return r * k

    built = run_step(
        "zz_scale",
        {"r": pd.DataFrame({"v": [1.0, 2.0]})},
        params={"k": 10.0},
        input_hashes={"r": "sha256:raw1"},
    )
    assert built.name == "zz_scaled"
    assert built.recipe_hash == recipe_hash("zz_scale", 3, {"k": 10.0}, {"r": "sha256:raw1"})
    assert list(built.frame["v"]) == [10.0, 20.0]
    with pytest.raises(ValueError, match="missing input frame"):
        run_step("zz_scale", {}, params={"k": 1.0})
    with pytest.raises(ValueError, match="unexpected input frame role"):
        run_step(
            "zz_scale",
            {"r": pd.DataFrame({"v": [1.0]}), "typo": pd.DataFrame({"v": [2.0]})},
        )
    with pytest.raises(ValueError, match="unexpected input-hash role"):
        run_step(
            "zz_scale",
            {"r": pd.DataFrame({"v": [1.0]})},
            input_hashes={"typo": "raw-input-v1:important"},
        )


def test_run_step_binds_input_roles_and_hashes_unpinned_frames() -> None:
    @step(name="zz_subtract", version=1, inputs=["left", "right"], output="zz_difference")
    def _subtract(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        return left - right

    x = pd.DataFrame({"v": [2.0]})
    y = pd.DataFrame({"v": [1.0]})
    forward = run_step(
        "zz_subtract",
        {"left": x, "right": y},
        input_hashes={"left": "sha256:x", "right": "sha256:y"},
    )
    reverse = run_step(
        "zz_subtract",
        {"left": y, "right": x},
        input_hashes={"left": "sha256:y", "right": "sha256:x"},
    )
    assert forward.frame.loc[0, "v"] == 1.0
    assert reverse.frame.loc[0, "v"] == -1.0
    assert forward.recipe_hash != reverse.recipe_hash

    # Missing hashes fall back to the corresponding frame's semantic content digest. This makes
    # the default and partial-mapping APIs provenance-sensitive instead of hashing the role name.
    default_x = run_step("zz_subtract", {"left": x, "right": y})
    default_y = run_step("zz_subtract", {"left": y, "right": y})
    partial_x = run_step(
        "zz_subtract", {"left": x, "right": y}, input_hashes={"right": "sha256:pinned"}
    )
    partial_y = run_step(
        "zz_subtract", {"left": y, "right": y}, input_hashes={"right": "sha256:pinned"}
    )
    assert default_x.recipe_hash != default_y.recipe_hash
    assert partial_x.recipe_hash != partial_y.recipe_hash


def test_run_step_fallback_hashes_call_entry_state() -> None:
    @step(name="zz_mutating_probe", version=1, inputs=["source"], output="zz_mutated")
    def _mutate(source: pd.DataFrame) -> pd.DataFrame:
        source.loc[0, "v"] = 99.0
        return source

    source = pd.DataFrame({"v": [1.0]})
    entry_digest = content_digest(source)
    built = run_step("zz_mutating_probe", {"source": source})

    assert source.loc[0, "v"] == 99.0  # the adversarial probe really mutated its input
    assert built.recipe_hash == recipe_hash("zz_mutating_probe", 1, {}, {"source": entry_digest})


def test_run_step_does_not_rehash_explicit_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    @step(name="zz_explicit_hash_probe", version=1, inputs=["source"], output="zz_explicit")
    def _copy(source: pd.DataFrame) -> pd.DataFrame:
        return source.copy()

    calls: list[pd.DataFrame] = []

    def _counted_digest(frame: pd.DataFrame) -> str:
        calls.append(frame)
        return content_digest(frame)

    monkeypatch.setattr("numeraire_dataset.zones.steps.content_digest", _counted_digest)
    run_step(
        "zz_explicit_hash_probe",
        {"source": pd.DataFrame({"v": [1.0]})},
        input_hashes={"source": "sha256:pinned"},
    )

    assert len(calls) == 1  # output only; a supplied large input is not hashed again


def test_run_step_freezes_typed_params_at_call_entry() -> None:
    @step(name="zz_param_type_probe", version=1, inputs=["source"], output="zz_param_type")
    def _type_and_mutate(
        source: pd.DataFrame, *, options: list[int] | tuple[int, ...]
    ) -> pd.DataFrame:
        kind = type(options).__name__
        if isinstance(options, list):
            options.append(99)
        return source.assign(kind=kind)

    source = pd.DataFrame({"v": [1.0]})
    input_hashes = {"source": "sha256:pinned"}
    options = [1, 2]
    as_list = run_step(
        "zz_param_type_probe",
        {"source": source},
        params={"options": options},
        input_hashes=input_hashes,
    )
    as_tuple = run_step(
        "zz_param_type_probe",
        {"source": source},
        params={"options": (1, 2)},
        input_hashes=input_hashes,
    )

    assert options == [1, 2, 99]  # the adversarial step really mutated the caller's list
    assert as_list.frame.loc[0, "kind"] == "list"
    assert as_tuple.frame.loc[0, "kind"] == "tuple"
    assert as_list.recipe_hash != as_tuple.recipe_hash
    assert as_list.recipe_hash == recipe_hash(
        "zz_param_type_probe", 1, {"options": [1, 2]}, input_hashes
    )


# --------------------------------------------------------------------------------- clean builders


def _crsp_raw():
    dates = pd.to_datetime(["2000-01-31", "2000-02-29"])
    msf = pd.DataFrame(
        {
            "permno": [1, 1, 2, 2, 3, 3],
            "permco": [101, 101, 102, 102, 103, 103],
            "date": list(dates) * 3,
            "ret": [0.05, 0.03, 0.02, np.nan, 0.10, -0.20],
            "prc": [10.0, 10.3, -5.0, 5.1, 20.0, 16.0],  # permno 2 has a neg (bid/ask-avg) price
            "shrout": [1000, 1000, 2000, 2000, 500, 500],
        }
    )
    names = pd.DataFrame(
        {
            "permno": [1, 2, 3],
            "namedt": pd.to_datetime(["1990-01-01"] * 3),
            "nameendt": pd.to_datetime(["2010-12-31"] * 3),
            "shrcd": [11, 11, 73],  # permno 3 is shrcd 73 (ADR) -> filtered out
            "exchcd": [1, 3, 1],
            "permco": [101, 102, 103],
            "siccd": [2000, 3000, 4000],
        }
    )
    # permno 1 perf-delists (code 500) with a missing delisting return
    delist = pd.DataFrame({"permno": [1], "date": [dates[1]], "dlret": [np.nan], "dlstcd": [500]})
    return msf, names, delist


def test_crsp_monthly_clean_filters_and_adjusts() -> None:
    msf, names, delist = _crsp_raw()
    out = crsp_monthly_clean(msf, names, delist)
    assert set(out["permno"]) == {1, 2}  # shrcd-73 permno 3 dropped
    # permno 1 Feb: perf-delist code 500 with missing dlret -> filled -30%, compounded with 0.03
    feb1 = out[(out["permno"] == 1) & (out["date"] == pd.Timestamp("2000-02-29"))]["ret"].iloc[0]
    assert feb1 == pytest.approx((1.03) * (1 - 0.30) - 1.0)
    feb1_row = out[(out["permno"] == 1) & (out["date"] == pd.Timestamp("2000-02-29"))].iloc[0]
    assert bool(feb1_row["is_terminal"])
    assert feb1_row["source_ret"] == pytest.approx(0.03)
    assert feb1_row["dlret"] == pytest.approx(-0.30)
    assert feb1_row["ret"] == pytest.approx(
        (1.0 + feb1_row["source_ret"]) * (1.0 + feb1_row["dlret"]) - 1.0
    )
    assert feb1_row["permco"] == 101
    assert feb1_row["siccd"] == 2000
    # mktcap uses |prc| (permno 2's negative bid/ask price) * shrout / 1000
    jan2 = out[(out["permno"] == 2) & (out["date"] == pd.Timestamp("2000-01-31"))]["mktcap"].iloc[0]
    assert jan2 == pytest.approx(5.0 * 2000 / 1000.0)


def test_crsp_monthly_clean_missing_return_stays_nan() -> None:
    # permno 2 Feb has a genuinely missing ret and NO delisting that month -> must stay NaN,
    # not be fabricated as a flat 0.0 return.
    msf, names, delist = _crsp_raw()
    out = crsp_monthly_clean(msf, names, delist)
    feb2 = out[(out["permno"] == 2) & (out["date"] == pd.Timestamp("2000-02-29"))]["ret"].iloc[0]
    assert np.isnan(feb2)


def test_crsp_monthly_clean_preserves_minus_one_and_rejects_invalid_simple_returns() -> None:
    msf, names, delist = _crsp_raw()
    msf.loc[msf["permno"].eq(1) & msf["date"].eq(pd.Timestamp("2000-02-29")), "ret"] = -1.0
    exact = crsp_monthly_clean(msf, names, delist)
    terminal = exact.loc[exact["permno"].eq(1) & exact["date"].eq(pd.Timestamp("2000-02-29"))].iloc[
        0
    ]
    assert terminal["source_ret"] == -1.0
    assert terminal["ret"] == -1.0

    below = msf.copy()
    below.loc[0, "ret"] = -1.0001
    with pytest.raises(ValueError, match="return below -1"):
        crsp_monthly_clean(below, names, delist)

    bad_delist = delist.copy()
    bad_delist.loc[0, "dlret"] = -1.0001
    with pytest.raises(ValueError, match="return below -1"):
        crsp_monthly_clean(msf, names, bad_delist)

    infinite = msf.copy()
    infinite.loc[0, "ret"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        crsp_monthly_clean(infinite, names, delist)

    infinite_delist = delist.copy()
    infinite_delist.loc[0, "dlret"] = -np.inf
    with pytest.raises(ValueError, match="infinite"):
        crsp_monthly_clean(msf, names, infinite_delist)


def test_crsp_monthly_clean_can_preserve_unreported_performance_delist_return() -> None:
    msf, names, delist = _crsp_raw()
    default = crsp_monthly_clean(msf, names, delist)
    preserved = crsp_monthly_clean(
        msf,
        names,
        delist,
        performance_delist_fill=None,
    )
    default_terminal = default.loc[
        default["permno"].eq(1) & default["date"].eq(pd.Timestamp("2000-02-29"))
    ].iloc[0]
    preserved_terminal = preserved.loc[
        preserved["permno"].eq(1) & preserved["date"].eq(pd.Timestamp("2000-02-29"))
    ].iloc[0]
    assert default_terminal["dlret"] == pytest.approx(-0.30)
    assert np.isnan(preserved_terminal["dlret"])
    assert preserved_terminal["ret"] == pytest.approx(0.03)

    built = run_step(
        "crsp_monthly_clean",
        {"msf": msf, "msenames": names, "msedelist": delist},
        params={"performance_delist_fill": None},
    )
    assert built.canonical_params["performance_delist_fill"] == {"type": "none"}


def test_crsp_monthly_clean_allows_explicit_no_exchange_screen() -> None:
    msf, names, delist = _crsp_raw()
    names.loc[names["permno"].eq(2), "exchcd"] = 4
    screened = crsp_monthly_clean(msf, names, delist)
    unscreened = crsp_monthly_clean(msf, names, delist, exchanges=None)
    assert set(screened["permno"]) == {1}
    assert set(unscreened["permno"]) == {1, 2}

    built = run_step(
        "crsp_monthly_clean",
        {"msf": msf, "msenames": names, "msedelist": delist},
        params={"exchanges": None, "performance_delist_fill": None},
    )
    assert built.canonical_params["exchanges"] == {"type": "none"}


def test_crsp_monthly_clean_preserves_delist_only_terminal_row() -> None:
    # The terminal event has no corresponding MSF row and its name window ends on the actual
    # mid-month delisting day. Both facts bite: an MSF-left join or a month-end name comparison
    # would drop the event.
    msf = pd.DataFrame(
        {
            "permno": [1],
            "date": ["2000-01-31"],
            "ret": [0.02],
            "prc": [10.0],
            "shrout": [1000.0],
        }
    )
    names = pd.DataFrame(
        {
            "permno": [1],
            "permco": [101],
            "namedt": ["1990-01-01"],
            "nameendt": ["2000-02-15"],
            "shrcd": [11],
            "exchcd": [1],
            "siccd": [2834],
        }
    )
    delist = pd.DataFrame(
        {"permno": [1], "date": ["2000-02-15"], "dlret": [-0.50], "dlstcd": [574]}
    )

    out = crsp_monthly_clean(msf, names, delist)
    terminal = out.loc[out["date"].eq(pd.Timestamp("2000-02-29"))].iloc[0]
    assert len(out) == 2
    assert bool(terminal["is_terminal"])
    assert terminal["ret"] == pytest.approx(-0.50)
    assert terminal["dlret"] == pytest.approx(-0.50)
    assert np.isnan(terminal["mktcap"])
    assert terminal["permco"] == 101
    assert terminal["siccd"] == 2834


def test_crsp_monthly_clean_raises_on_overlapping_name_windows() -> None:
    msf, _names, delist = _crsp_raw()
    # two OVERLAPPING name windows for permno 1 -> a firm-month resolves to two name records
    names = pd.DataFrame(
        {
            "permno": [1, 1, 2, 3],
            "namedt": pd.to_datetime(["1990-01-01", "1995-01-01", "1990-01-01", "1990-01-01"]),
            "nameendt": pd.to_datetime(["2010-12-31", "2010-12-31", "2010-12-31", "2010-12-31"]),
            "shrcd": [11, 11, 11, 73],
            "exchcd": [1, 1, 3, 1],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        crsp_monthly_clean(msf, names, delist)


def test_crsp_monthly_clean_raises_on_duplicate_delist() -> None:
    msf, names, _delist = _crsp_raw()
    # two delisting records land in the SAME firm-month -> the m:1 merge guard must raise
    delist = pd.DataFrame(
        {
            "permno": [1, 1],
            "date": pd.to_datetime(["2000-02-15", "2000-02-28"]),
            "dlret": [-0.1, -0.2],
            "dlstcd": [500, 500],
        }
    )
    with pytest.raises(pd.errors.MergeError):
        crsp_monthly_clean(msf, names, delist)


def test_crsp_monthly_clean_is_order_invariant_and_rejects_duplicate_msf_month() -> None:
    msf, names, delist = _crsp_raw()
    expected = crsp_monthly_clean(msf, names, delist)
    shuffled = crsp_monthly_clean(
        msf.sample(frac=1.0, random_state=1),
        names.sample(frac=1.0, random_state=2),
        delist.sample(frac=1.0, random_state=3),
    )
    pd.testing.assert_frame_equal(expected, shuffled)

    duplicated = pd.concat([msf, msf.iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        crsp_monthly_clean(duplicated, names, delist)


def test_crsp_monthly_clean_accepts_empty_object_delist_without_future_warning() -> None:
    msf, names, _ = _crsp_raw()
    empty_delist = pd.DataFrame(columns=["permno", "date", "dlret", "dlstcd"])

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = crsp_monthly_clean(msf, names, empty_delist)

    assert len(out) == 4  # permno 3 is excluded by the existing common-share filter
    assert out["dlret"].isna().all()
    assert not out["is_terminal"].any()


def test_crsp_monthly_clean_normalizes_object_identifiers_without_future_warning() -> None:
    msf, names, delist = _crsp_raw()
    msf["permco"] = msf["permco"].astype("object")
    msf.loc[0, "permco"] = None  # filled from the active name-history record
    msf["siccd"] = pd.Series([None, "2000", "3000", "3000", "4000", "4000"], dtype="object")
    names["permco"] = names["permco"].astype("object")
    names["siccd"] = names["siccd"].astype("object")

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = crsp_monthly_clean(msf, names, delist)

    first = out.loc[(out["permno"] == 1) & (out["date"] == pd.Timestamp("2000-01-31"))].iloc[0]
    assert first["permco"] == 101
    assert first["siccd"] == 2000
    assert out["permco"].dtype.kind in "fi"
    assert out["siccd"].dtype.kind in "fi"


def test_compustat_annual_clean_be_op_inv() -> None:
    funda = pd.DataFrame(
        {
            "gvkey": ["A", "A", "B"],
            "datadate": pd.to_datetime(["2000-12-31", "2001-12-31", "2000-12-31"]),
            "seq": [100.0, 120.0, -5.0],  # B has negative equity -> dropped by be>0
            "txditc": [10.0, 10.0, 0.0],
            "pstk": [0.0, 0.0, 0.0],
            "revt": [200.0, 240.0, 50.0],
            "cogs": [120.0, 140.0, 30.0],
            "xsga": [20.0, 25.0, 10.0],
            "xint": [5.0, 5.0, 2.0],
            "at": [500.0, 550.0, 100.0],
            "lt": [400.0, 430.0, 105.0],
        }
    )
    out = compustat_annual_clean(funda)
    assert set(out["gvkey"]) == {"A"}  # B (be<=0) dropped
    assert "avail_date" in out.columns
    a2000 = out[out["datadate"] == pd.Timestamp("2000-12-31")].iloc[0]
    assert a2000["be"] == pytest.approx(100.0 + 10.0 - 0.0)  # seq + txditc - pref
    assert a2000["op"] == pytest.approx((200 - 120 - 20 - 5) / 110.0)
    assert np.isnan(a2000["inv"])  # first year: no prior assets
    a2001 = out[out["datadate"] == pd.Timestamp("2001-12-31")].iloc[0]
    assert a2001["inv"] == pytest.approx(550.0 / 500.0 - 1.0)  # asset growth
    # Backward-compatible fixed-lag contract: avail_date sits six month-ends after datadate. This
    # deliberately does not claim the separate Fama--French following-June formation convention.
    assert a2000["avail_date"] == pd.Timestamp("2001-06-30")  # 2000-12-31 + 6 month-ends
    assert (out["avail_date"] >= out["datadate"] + pd.offsets.MonthEnd(6)).all()
    assert (out["avail_date"] > out["datadate"]).all()


def test_compustat_annual_clean_inv_does_not_bridge_missing_assets() -> None:
    funda = pd.DataFrame(
        {
            # Interleave firms to exercise the group boundary as well as A's missing observation.
            "gvkey": ["A", "B", "A", "B", "A", "A"],
            "datadate": pd.to_datetime(
                [
                    "2000-12-31",
                    "2000-12-31",
                    "2001-12-31",
                    "2001-12-31",
                    "2002-12-31",
                    "2003-12-31",
                ]
            ),
            "seq": [100.0, 50.0, 100.0, 50.0, 100.0, 100.0],
            "revt": [20.0] * 6,
            "at": [100.0, 50.0, np.nan, 55.0, 121.0, 133.1],
        }
    )

    out = compustat_annual_clean(funda).set_index(["gvkey", "datadate"])

    # A's missing 2001 assets make both adjacent growth rates unknown. In particular, 2002 must
    # not become a spurious 21% change from the last observed 2000 value.
    assert np.isnan(out.loc[("A", pd.Timestamp("2001-12-31")), "inv"])
    assert np.isnan(out.loc[("A", pd.Timestamp("2002-12-31")), "inv"])
    assert out.loc[("A", pd.Timestamp("2003-12-31")), "inv"] == pytest.approx(0.10)
    # The independent, fully observed B history still computes normally.
    assert out.loc[("B", pd.Timestamp("2001-12-31")), "inv"] == pytest.approx(0.10)


def test_compustat_annual_clean_inv_gap_survives_book_equity_filter() -> None:
    funda = pd.DataFrame(
        {
            "gvkey": ["A", "A", "A"],
            "datadate": pd.to_datetime(["2000-12-31", "2001-12-31", "2002-12-31"]),
            "seq": [100.0, np.nan, 100.0],
            "revt": [20.0, 20.0, 20.0],
            "at": [100.0, np.nan, 121.0],
        }
    )

    out = compustat_annual_clean(funda).set_index("datadate")
    assert pd.Timestamp("2001-12-31") not in out.index  # missing BE row is filtered from output
    assert np.isnan(out.loc[pd.Timestamp("2002-12-31"), "inv"])  # but still breaks the history


def test_compustat_annual_clean_inv_requires_consecutive_fiscal_years() -> None:
    # A skips 2001 entirely (no row at all), so 2002 is row-adjacent to 2000 but two fiscal years
    # away. Row-adjacency is not year-adjacency: the two-year jump must not be reported as a single
    # year of asset growth, so 2002's ``inv`` is missing while the truly consecutive 2003 is filled.
    funda = pd.DataFrame(
        {
            "gvkey": ["A", "A", "A"],
            "datadate": pd.to_datetime(["2000-12-31", "2002-12-31", "2003-12-31"]),
            "seq": [100.0, 100.0, 100.0],
            "revt": [20.0, 20.0, 20.0],
            "at": [100.0, 200.0, 220.0],
        }
    )
    out = compustat_annual_clean(funda).set_index("datadate")
    assert np.isnan(out.loc[pd.Timestamp("2000-12-31"), "inv"])  # first observation
    assert np.isnan(out.loc[pd.Timestamp("2002-12-31"), "inv"])  # +2 years: not a one-year change
    assert out.loc[pd.Timestamp("2003-12-31"), "inv"] == pytest.approx(0.10)  # consecutive year


def test_compustat_annual_clean_inv_skips_fiscal_year_end_change() -> None:
    # A mid-history fiscal-year-end change makes consecutive rows six months apart, not twelve. That
    # is not a comparable year-over-year window, so the growth across it is left missing.
    funda = pd.DataFrame(
        {
            "gvkey": ["A", "A", "A"],
            "datadate": pd.to_datetime(["2000-12-31", "2001-06-30", "2002-06-30"]),
            "seq": [100.0, 100.0, 100.0],
            "revt": [20.0, 20.0, 20.0],
            "at": [100.0, 110.0, 121.0],
        }
    )
    out = compustat_annual_clean(funda).set_index("datadate")
    assert np.isnan(out.loc[pd.Timestamp("2001-06-30"), "inv"])  # only 6 months after the prior row
    assert out.loc[pd.Timestamp("2002-06-30"), "inv"] == pytest.approx(0.10)  # back to 12 months


def test_compustat_annual_clean_rejects_duplicate_firm_dates() -> None:
    funda = pd.DataFrame(
        {
            "gvkey": ["A", "A"],
            "datadate": pd.to_datetime(["2000-12-31", "2000-12-31"]),
            "seq": [100.0, 100.0],
            "revt": [20.0, 20.0],
            "at": [100.0, 100.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate gvkey/datadate"):
        compustat_annual_clean(funda)


def test_compustat_annual_clean_report_lag_is_a_recipe_param() -> None:
    funda = pd.DataFrame(
        {
            "gvkey": ["A"],
            "datadate": pd.to_datetime(["2000-12-31"]),
            "seq": [100.0],
            "txditc": [0.0],
            "pstk": [0.0],
            "revt": [50.0],
            "cogs": [20.0],
            "xsga": [5.0],
            "xint": [1.0],
            "at": [200.0],
            "lt": [80.0],
        }
    )
    # a wider lag pushes availability further out (12 months instead of the default 6)
    wide = compustat_annual_clean(funda, report_lag_months=12)
    assert wide["avail_date"].iloc[0] == pd.Timestamp("2001-12-31")
    # the lag participates in the recipe hash, so it changes the table's data_vintage
    h6 = run_step("compustat_annual_clean", {"funda": funda}, input_hashes={"funda": "sha256:r"})
    h12 = run_step(
        "compustat_annual_clean",
        {"funda": funda},
        params={"report_lag_months": 12},
        input_hashes={"funda": "sha256:r"},
    )
    assert h6.recipe_hash != h12.recipe_hash


def _annual_formation_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gvkey": ["JAN", "MAR", "DEC", "NEG"],
            "datadate": pd.to_datetime(["2000-01-31", "2000-03-31", "2000-12-31", "2001-12-31"]),
            "revt": [100.0, 120.0, 200.0, 80.0],
            "cogs": [60.0, np.nan, 110.0, 40.0],
            "at": [200.0, 250.0, 300.0, 90.0],
            "gp": [40.0, np.nan, 90.0, 40.0],
            "fyear": [1999, 2000, 2000, 2001],
            "fyr": [1, 3, 12, 12],
            "sic": [2000, 2100, 2200, 2300],
            # Deliberately irrelevant to this method-neutral step: negative equity must not filter.
            "seq": [50.0, 60.0, 70.0, -10.0],
        }
    )


def test_compustat_annual_formation_uses_following_june_without_imputation() -> None:
    out = compustat_annual_formation_clean(_annual_formation_raw()).set_index("gvkey")

    # January/March fiscal ends must not become eligible in July/September of the SAME year. All
    # records ending in calendar 2000 form at the common June 2001 date; December 2001 at June 2002.
    assert out.loc["JAN", "formation_date"] == pd.Timestamp("2001-06-30")
    assert out.loc["MAR", "formation_date"] == pd.Timestamp("2001-06-30")
    assert out.loc["DEC", "formation_date"] == pd.Timestamp("2001-06-30")
    assert out.loc["NEG", "formation_date"] == pd.Timestamp("2002-06-30")
    assert pd.isna(out.loc["MAR", "cogs"])  # never converted to zero
    assert "NEG" in out.index  # negative book-equity input is irrelevant and is not filtered
    assert list(out.columns) == [
        "datadate",
        "formation_date",
        "revt",
        "cogs",
        "at",
        "gp",
        "fyear",
        "fyr",
        "sic",
    ]


def test_compustat_annual_formation_selection_is_order_invariant_and_guarded() -> None:
    earlier = _annual_formation_raw().iloc[[0]].assign(datadate=pd.Timestamp("2000-01-31"))
    later = earlier.assign(datadate=pd.Timestamp("2000-09-30"), revt=140.0, fyear=2000, fyr=9)
    exact_duplicate = later.copy()
    raw = pd.concat([later, earlier, exact_duplicate], ignore_index=True)

    expected = compustat_annual_formation_clean(raw)
    shuffled = compustat_annual_formation_clean(raw.sample(frac=1.0, random_state=7))
    pd.testing.assert_frame_equal(expected, shuffled)
    assert len(expected) == 1
    assert expected.loc[0, "datadate"] == pd.Timestamp("2000-09-30")
    assert expected.loc[0, "revt"] == pytest.approx(140.0)

    conflicting = pd.concat([raw, later.assign(revt=141.0)], ignore_index=True)
    with pytest.raises(ValueError, match="conflicting annual formation rows"):
        compustat_annual_formation_clean(conflicting)


def test_compustat_annual_formation_selects_latest_raw_date_before_month_end_stamp() -> None:
    earlier = (
        _annual_formation_raw().iloc[[0]].assign(datadate=pd.Timestamp("2000-01-15"), revt=100.0)
    )
    later = earlier.assign(datadate=pd.Timestamp("2000-01-31"), revt=120.0)
    out = compustat_annual_formation_clean(pd.concat([later, earlier], ignore_index=True))

    assert len(out) == 1
    assert out.loc[0, "datadate"] == pd.Timestamp("2000-01-31")
    assert out.loc[0, "revt"] == pytest.approx(120.0)
    assert out.loc[0, "formation_date"] == pd.Timestamp("2001-06-30")


def test_compustat_annual_formation_recipe_chains_raw_content() -> None:
    raw = _annual_formation_raw()
    built = run_step(
        "compustat_annual_formation_clean",
        {"funda": raw},
        input_hashes={"funda": "sha256:raw-a"},
    )
    changed_input = run_step(
        "compustat_annual_formation_clean",
        {"funda": raw},
        input_hashes={"funda": "sha256:raw-b"},
    )
    assert built.name == "compustat_annual_formation_clean"
    assert built.recipe_hash != changed_input.recipe_hash
    assert built.content_digest == changed_input.content_digest


def test_compustat_quarterly_clean_roe_and_availability() -> None:
    fundq = pd.DataFrame(
        {
            "gvkey": ["A", "A", "A", "B"],
            "datadate": pd.to_datetime(["2000-03-31", "2000-06-30", "2000-09-30", "2000-06-30"]),
            "rdq": pd.to_datetime(["2000-04-20", "2000-07-18", pd.NaT, "2000-07-25"]),
            "ibq": [3.0, 4.0, 5.0, 2.0],
            "seqq": [100.0, 110.0, 120.0, 50.0],
            "ceqq": [90.0, 100.0, 110.0, 45.0],
            "pstkq": [0.0, 0.0, 0.0, 0.0],
            "atq": [200.0, 220.0, 240.0, 100.0],
            "ltq": [80.0, 90.0, 100.0, 40.0],
            "txditcq": [5.0, 5.0, 6.0, 0.0],
            "pstkrq": [0.0, 0.0, 0.0, 0.0],
        }
    )
    out = compustat_quarterly_clean(fundq)
    # A's first quarter has no lagged BE -> dropped; second quarter uses Q1 BE = seqq+txditc-pref
    a2 = out[(out["gvkey"] == "A") & (out["datadate"] == pd.Timestamp("2000-06-30"))].iloc[0]
    assert a2["roe_q"] == pytest.approx(4.0 / (100.0 + 5.0 - 0.0))
    assert a2["avail_date"] == pd.Timestamp("2000-07-31")  # rdq month-end
    # A's third quarter has a missing rdq -> conservative fallback datadate + 4 months
    a3 = out[(out["gvkey"] == "A") & (out["datadate"] == pd.Timestamp("2000-09-30"))].iloc[0]
    assert a3["avail_date"] == pd.Timestamp("2001-01-31")


def test_ccm_links_clean_filters_and_renames() -> None:
    links = pd.DataFrame(
        {
            "gvkey": ["A", "A", "B"],
            "lpermno": [10, 11, 20],
            "linktype": ["LC", "NR", "LU"],  # NR filtered out
            "linkprim": ["P", "P", "C"],
            "linkdt": pd.to_datetime(["1990-01-01", "1990-01-01", "1995-06-01"]),
            "linkenddt": [pd.Timestamp("2000-01-01"), pd.NaT, pd.NaT],
        }
    )
    out = ccm_links_clean(links)
    assert list(out["permno"]) == [10, 20]  # NR link dropped, permno renamed from lpermno
    assert out[out["gvkey"] == "B"]["linkenddt"].iloc[0] == pd.Timestamp("2100-12-31")  # open end


# --------------------------------------------------------------------------------- lock + raw


def test_lock_data_vintage_contract(tmp_path) -> None:
    msf, names, delist = _crsp_raw()
    built = run_step(
        "crsp_monthly_clean",
        {"msf": msf, "msenames": names, "msedelist": delist},
        input_hashes={"msf": "sha256:m", "msenames": "sha256:n", "msedelist": "sha256:d"},
    )
    lock = DataLock()
    lock.add_raw(
        "crsp_msf",
        "2000-12",
        "sha256:m",
        query_hash="sha256:q",
    )
    lock.add_clean(
        built,
        inputs={"msf": "crsp_msf@2000-12", "msenames": "names@test", "msedelist": "delist@test"},
        step_version=get_step("crsp_monthly_clean").version,
    )

    # the numeraire-facing data_vintage is derived DIRECTLY from the lock entry's recipe hash
    dv = lock.data_vintage("crsp_monthly_clean")
    assert dv == data_vintage_of("crsp_monthly_clean", built.recipe_hash)
    assert dv.startswith("crsp_monthly_clean@")

    # round-trips through data.lock.json unchanged
    lock.write(tmp_path)
    reloaded = DataLock.read(tmp_path)
    assert reloaded.data_vintage("crsp_monthly_clean") == dv
    assert reloaded.artifacts["crsp_monthly_clean"]["step_version"] == 3
    assert reloaded.artifacts["crsp_monthly_clean"]["recipe_hash_version"] == RECIPE_HASH_VERSION
    assert reloaded.artifacts["crsp_monthly_clean"]["params"] == {}
    assert reloaded.artifacts["crsp_monthly_clean"]["inputs"]["msf"] == {
        "artifact": "crsp_msf@2000-12",
        "hash": "sha256:m",
    }
    assert (
        reloaded.artifacts["crsp_monthly_clean"]["content_digest_version"] == CONTENT_DIGEST_VERSION
    )
    assert reloaded.artifacts["crsp_msf@2000-12"]["kind"] == "raw"
    assert reloaded.artifacts["crsp_msf@2000-12"]["query_hash"] == "sha256:q"


def test_lock_validates_built_recipe_and_registered_step_identity(tmp_path) -> None:
    @step(name="zz_lock_step", version=7, inputs=["source"], output="zz_lock_artifact")
    def _scale(source: pd.DataFrame, *, scale: int = 1) -> pd.DataFrame:
        return source * scale

    built = run_step(
        "zz_lock_step",
        {"source": pd.DataFrame({"v": [1.0]})},
        params={"scale": 2},
        input_hashes={"source": "sha256:source"},
    )
    lock = DataLock()
    lock.add_clean(built, inputs={"source": "source@v1"})
    entry = lock.artifacts["zz_lock_artifact"]
    assert entry["step"] == "zz_lock_step"  # registered name, not the output artifact name
    assert entry["step_version"] == 7

    tampered_params = replace(
        built,
        canonical_params={"scale": {"type": "int", "value": "3"}},
    )
    tampered_inputs = replace(built, input_hashes={"source": "sha256:changed"})
    tampered_digest = replace(built, content_digest="sha256:tampered")
    mutable_frame = built.frame.copy()
    mutable_built = replace(built, frame=mutable_frame)
    mutable_frame.loc[0, "v"] = 999.0
    with pytest.raises(ValueError, match="metadata does not match"):
        DataLock().add_clean(tampered_params, inputs={"source": "source@v1"})
    with pytest.raises(ValueError, match="metadata does not match"):
        DataLock().add_clean(tampered_inputs, inputs={"source": "source@v1"})
    with pytest.raises(ValueError, match="recorded content digest"):
        DataLock().add_clean(tampered_digest, inputs={"source": "source@v1"})
    with pytest.raises(ValueError, match="recorded content digest"):
        DataLock().add_clean(mutable_built, inputs={"source": "source@v1"})
    with pytest.raises(ValueError, match="step version mismatch"):
        DataLock().add_clean(built, inputs={"source": "source@v1"}, step_version=8)
    with pytest.raises(TypeError, match="role-to-artifact mapping"):
        DataLock().add_clean(built, inputs=["source@v1"])  # type: ignore[arg-type]

    legacy = tmp_path / "data.lock.json"
    legacy.write_text('{"version": 1, "artifacts": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"unsupported data\.lock\.json version 1"):
        DataLock.read(legacy)


def test_lock_data_vintage_errors() -> None:
    lock = DataLock()
    lock.add_raw("s", "v", "sha256:x")
    assert lock.artifacts["s@v"]["content_digest_version"] == CONTENT_DIGEST_VERSION
    with pytest.raises(KeyError, match="no artifact"):
        lock.data_vintage("nope")
    with pytest.raises(ValueError, match="not a clean table"):
        lock.data_vintage("s@v")
    with pytest.raises(ValueError, match="pit_status must be one of"):
        lock.add_raw("bad", "v", "sha256:x", pit_status="bogus")


def test_raw_meta_round_trip_and_validation(tmp_path) -> None:
    meta = RawMeta(
        source="crsp_msf",
        vintage="2024-12",
        pulled_at="2026-07-05T00:00:00",
        content_digest="sha256:abc",
        row_count=42,
        pit_status="vintage",
    )
    meta_path = write_meta(meta, home=tmp_path)
    assert read_meta("crsp_msf", "2024-12", home=tmp_path) == meta
    original = meta_path.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="immutable or incomplete"):
        write_meta(replace(meta, pit_status="snapshot"), home=tmp_path)
    assert meta_path.read_text(encoding="utf-8") == original
    legacy_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    legacy_payload.pop("content_digest_version")
    meta_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    assert read_meta("crsp_msf", "2024-12", home=tmp_path).content_digest_version == 1
    with pytest.raises(ValueError, match="pit_status must be one of"):
        RawMeta("s", "v", "t", "sha256:x", 1, pit_status="bogus")
    with pytest.raises(ValueError, match="content_digest_version must be a positive integer"):
        RawMeta("s", "v", "t", "sha256:x", 1, content_digest_version=0)


@pytest.mark.parametrize(
    "unsafe", ["", ".", "..", "../escape", "nested/name", "nested\\name", "a@b", "a#b"]
)
def test_raw_dir_rejects_non_component_source_or_vintage(tmp_path, unsafe: str) -> None:
    with pytest.raises(ValueError, match="path component"):
        raw_dir(unsafe, "v", home=tmp_path)
    with pytest.raises(ValueError, match="path component"):
        raw_dir("source", unsafe, home=tmp_path)
    assert not (tmp_path / "raw").exists()


def test_lock_rejects_ambiguous_raw_identity_separators() -> None:
    lock = DataLock()
    with pytest.raises(ValueError, match="reserved"):
        lock.add_raw("a@b", "c", "sha256:x")
    with pytest.raises(ValueError, match="reserved"):
        lock.add_raw("a", "b#c", "sha256:x")
    assert not lock.artifacts
