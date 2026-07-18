"""The raw/clean/view zones: step registry + recipe-hash chaining, clean builders, lock, raw meta.

All synthetic — the clean builders are pure transforms of WRDS-schema frames, so they run without
credentials (live validation rides the WRDS-CRED golden tier). Asserts the invariants the design
doc promises: recipe hashes are deterministic, param/version-sensitive, and chain onto inputs; the
numeraire-facing ``data_vintage`` is derived directly from a lock entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset.zones import (
    DataLock,
    RawMeta,
    available_steps,
    content_digest,
    data_vintage_of,
    get_step,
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
        "compustat_quarterly_clean",
        "ccm_links_clean",
    } <= set(names)
    assert get_step("crsp_monthly_clean").inputs == ("msf", "msenames", "msedelist")
    assert get_step("compustat_annual_clean").version == 3
    assert get_step("compustat_quarterly_clean").inputs == ("fundq",)


def test_register_duplicate_and_decorator() -> None:
    @step(name="zz_double", version=1, inputs=["x"], output="zz_double")
    def _double(x: pd.DataFrame) -> pd.DataFrame:
        return x * 2

    with pytest.raises(KeyError, match="already registered"):
        register_step(Step("zz_double", 1, _double, ("x",), "zz_double"))
    register_step(Step("zz_double", 2, _double, ("x",), "zz_double"), overwrite=True)
    assert get_step("zz_double").version == 2


# --------------------------------------------------------------------------------- recipe hashing


def test_recipe_hash_deterministic_and_sensitive() -> None:
    h = recipe_hash("s", 1, {"a": 1, "b": 2}, ["sha256:aa"])
    assert h == recipe_hash("s", 1, {"b": 2, "a": 1}, ["sha256:aa"])  # key order irrelevant
    assert h != recipe_hash("s", 1, {"a": 1, "b": 3}, ["sha256:aa"])  # params matter
    assert h != recipe_hash("s", 2, {"a": 1, "b": 2}, ["sha256:aa"])  # version matters
    assert h != recipe_hash("s", 1, {"a": 1, "b": 2}, ["sha256:bb"])  # input hash chains in
    assert h.startswith("sha256:")


def test_content_digest_tracks_content() -> None:
    a = pd.DataFrame({"x": [1, 2, 3]})
    assert content_digest(a) == content_digest(pd.DataFrame({"x": [1, 2, 3]}))
    assert content_digest(a) != content_digest(pd.DataFrame({"x": [1, 2, 4]}))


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
    assert built.recipe_hash == recipe_hash("zz_scale", 3, {"k": 10.0}, ["sha256:raw1"])
    assert list(built.frame["v"]) == [10.0, 20.0]
    with pytest.raises(ValueError, match="missing input frame"):
        run_step("zz_scale", {}, params={"k": 1.0})


# --------------------------------------------------------------------------------- clean builders


def _crsp_raw():
    dates = pd.to_datetime(["2000-01-31", "2000-02-29"])
    msf = pd.DataFrame(
        {
            "permno": [1, 1, 2, 2, 3, 3],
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
    # no-look-ahead: annual fundamentals are only public after a reporting lag (default 6 months),
    # so avail_date must sit a full lag after the fiscal-period end and never at datadate.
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
    lock.add_raw("crsp_msf", "2000-12", "sha256:m")
    lock.add_clean(built, inputs=["crsp_msf@2000-12"], step_version=1)

    # the numeraire-facing data_vintage is derived DIRECTLY from the lock entry's recipe hash
    dv = lock.data_vintage("crsp_monthly_clean")
    assert dv == data_vintage_of("crsp_monthly_clean", built.recipe_hash)
    assert dv.startswith("crsp_monthly_clean@")

    # round-trips through data.lock.json unchanged
    lock.write(tmp_path)
    reloaded = DataLock.read(tmp_path)
    assert reloaded.data_vintage("crsp_monthly_clean") == dv
    assert reloaded.artifacts["crsp_msf@2000-12"]["kind"] == "raw"


def test_lock_data_vintage_errors() -> None:
    lock = DataLock()
    lock.add_raw("s", "v", "sha256:x")
    with pytest.raises(KeyError, match="no artifact"):
        lock.data_vintage("nope")
    with pytest.raises(ValueError, match="not a clean table"):
        lock.data_vintage("s@v")


def test_raw_meta_round_trip_and_validation(tmp_path) -> None:
    meta = RawMeta(
        source="crsp_msf",
        vintage="2024-12",
        pulled_at="2026-07-05T00:00:00",
        content_digest="sha256:abc",
        row_count=42,
        pit_status="vintage",
    )
    write_meta(meta, home=tmp_path)
    assert read_meta("crsp_msf", "2024-12", home=tmp_path) == meta
    with pytest.raises(ValueError, match="pit_status must be one of"):
        RawMeta("s", "v", "t", "sha256:x", 1, pit_status="bogus")
