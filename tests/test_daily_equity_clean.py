"""Biting synthetic tests for daily CRSP/RF clean-zone helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from numeraire_dataset.zones.clean import (
    crsp_daily_equity_clean,
    daily_market_rf_clean,
    daily_stock_excess_clean,
    monthly_risk_free_clean,
    monthly_stock_excess_clean,
)
from numeraire_dataset.zones.steps import available_steps, get_step, run_step


def _siz_daily() -> pd.DataFrame:
    dates = pd.bdate_range("2000-01-03", periods=4)
    return pd.DataFrame(
        {
            "permno": [1, 1, 1, 1, 2, 2, 2, 2],
            "date": list(dates) * 2,
            "ret": [0.01, -1.0, np.nan, 0.02, -0.01, 0.0, 0.03, 0.01],
            "shrcd": [10] * 4 + [11] * 4,
            "exchcd": [1] * 4 + [3] * 4,
        }
    )


def _market_rf() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2000-01-03", periods=4)
    market = pd.DataFrame({"date": dates, "market_return": [0.01, -0.02, 0.0, 0.03]})
    risk_free = pd.DataFrame({"date": dates, "risk_free": [0.0001, 0.0001, 0.0002, 0.0002]})
    return market, risk_free


def test_daily_clean_steps_are_registered_with_pinned_versions() -> None:
    assert {
        "crsp_daily_equity_clean",
        "daily_market_rf_clean",
        "daily_stock_excess_clean",
        "monthly_risk_free_clean",
        "monthly_stock_excess_clean",
    } <= set(available_steps())
    assert get_step("crsp_daily_equity_clean").version == 1
    assert get_step("daily_market_rf_clean").inputs == ("market", "risk_free")
    assert get_step("monthly_risk_free_clean").version == 1


def test_daily_stock_preserves_missing_and_minus_one_but_log_is_missing() -> None:
    clean = crsp_daily_equity_clean(_siz_daily())
    terminal = clean.loc[(clean["permno"] == 1) & clean["ret"].eq(-1.0)].iloc[0]
    assert terminal["ret"] == -1.0
    assert np.isnan(terminal["source_log_return"])
    missing = clean.loc[(clean["permno"] == 1) & clean["ret"].isna()].iloc[0]
    assert np.isnan(missing["source_log_return"])
    assert clean.loc[(clean["permno"] == 2) & clean["ret"].eq(0.03), "source_log_return"].iloc[
        0
    ] == pytest.approx(np.log1p(0.03))


def test_daily_stock_rejects_duplicates_bad_returns_and_wrong_universe() -> None:
    duplicate = pd.concat([_siz_daily(), _siz_daily().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        crsp_daily_equity_clean(duplicate)

    below_minus_one = _siz_daily()
    below_minus_one.loc[0, "ret"] = -1.0001
    with pytest.raises(ValueError, match="below -1"):
        crsp_daily_equity_clean(below_minus_one)

    wrong_share = _siz_daily()
    wrong_share.loc[0, "shrcd"] = 73
    with pytest.raises(ValueError, match="10/11"):
        crsp_daily_equity_clean(wrong_share)

    infinite = _siz_daily()
    infinite.loc[0, "ret"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        crsp_daily_equity_clean(infinite)


def test_ciz_clean_seam_requires_diagnostic_flags_and_never_joins_delist_again() -> None:
    dates = pd.bdate_range("2000-01-03", periods=2)
    ciz = pd.DataFrame(
        {
            "permno": [1, 1],
            "date": dates,
            "ret": [0.01, -1.0],
            "dlydelflg": ["N", "Y"],
            "dlyretmissflg": ["N", "N"],
            "dlyretdurflg": ["D", "D"],
            "primaryexch": ["N", "N"],
            "conditionaltype": ["RW", "RW"],
            "tradingstatusflg": ["A", "A"],
        }
    )
    clean = crsp_daily_equity_clean(ciz, convention="ciz")
    assert clean["ret"].tolist() == [0.01, -1.0]
    assert clean["dlydelflg"].tolist() == ["N", "Y"]

    with pytest.raises(ValueError, match="dlydelflg"):
        crsp_daily_equity_clean(ciz.drop(columns="dlydelflg"), convention="ciz")


def test_market_rf_requires_exact_calendar_and_decimal_units() -> None:
    market, rf = _market_rf()
    rf.loc[0, "risk_free"] = 0.0006  # observed WRDS maximum through the paper sample
    clean = daily_market_rf_clean(market, rf)
    assert clean["market_excess"].iloc[0] == pytest.approx(0.01 - 0.0006)
    assert clean["market_log_excess"].iloc[0] == pytest.approx(np.log1p(0.01 - 0.0006))

    with pytest.raises(ValueError, match="calendars differ"):
        daily_market_rf_clean(market, rf.iloc[:-1])
    bad_rf = rf.copy()
    bad_rf.loc[0, "risk_free"] = 0.06  # percent-form 6 bp; must not be read as six percent
    with pytest.raises(ValueError, match="decimal-unit"):
        daily_market_rf_clean(market, bad_rf)
    bad_market = market.copy()
    bad_market.loc[0, "market_return"] = 2.0
    with pytest.raises(ValueError, match="decimal-unit"):
        daily_market_rf_clean(bad_market, rf)
    with pytest.raises(ValueError, match="duplicate"):
        daily_market_rf_clean(pd.concat([market, market.iloc[[0]]]), rf)


def test_stock_excess_uses_same_date_rf_without_filling_and_preserves_raw_terminal_return() -> None:
    market, rf = _market_rf()
    calendar = daily_market_rf_clean(market, rf)
    stock = crsp_daily_equity_clean(_siz_daily())
    excess = daily_stock_excess_clean(stock, calendar)
    first = excess.loc[(excess["permno"] == 1) & excess["date"].eq(calendar["date"].iloc[0])].iloc[
        0
    ]
    assert first["excess_ret"] == pytest.approx(0.01 - 0.0001)
    assert first["beta_log_return"] == pytest.approx(np.log1p(0.01 - 0.0001))
    terminal = excess.loc[(excess["permno"] == 1) & excess["ret"].eq(-1.0)].iloc[0]
    assert terminal["ret"] == -1.0
    assert terminal["excess_ret"] < -1.0
    assert np.isnan(terminal["beta_log_return"])

    missing_day = calendar.iloc[1:].copy()
    with pytest.raises(ValueError, match="absent"):
        daily_stock_excess_clean(stock, missing_day)


def test_daily_recipe_hash_bites_convention_and_rf_content() -> None:
    daily = _siz_daily()
    siz = run_step(
        "crsp_daily_equity_clean",
        {"daily": daily},
        params={"convention": "siz"},
    )
    assert siz.canonical_params == {"convention": {"type": "str", "value": "siz"}}

    market, rf = _market_rf()
    first = run_step("daily_market_rf_clean", {"market": market, "risk_free": rf})
    changed_rf = rf.copy()
    changed_rf.loc[0, "risk_free"] += 0.00001
    second = run_step("daily_market_rf_clean", {"market": market, "risk_free": changed_rf})
    assert first.recipe_hash != second.recipe_hash


def test_monthly_rf_normalizes_first_of_month_and_enforces_decimal_units() -> None:
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["1981-01-01", "1981-02-01"]),
            "risk_free": [0.0135, 0.0006],
        }
    )
    clean = monthly_risk_free_clean(raw)
    assert clean["date"].tolist() == [
        pd.Timestamp("1981-01-31"),
        pd.Timestamp("1981-02-28"),
    ]
    assert clean["risk_free"].tolist() == [0.0135, 0.0006]

    percent_form = raw.copy()
    percent_form.loc[0, "risk_free"] = 1.35
    with pytest.raises(ValueError, match="decimal-unit"):
        monthly_risk_free_clean(percent_form)
    duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate months"):
        monthly_risk_free_clean(duplicate)
    wrong_label = raw.copy()
    wrong_label.loc[0, "date"] = pd.Timestamp("1981-01-31")
    with pytest.raises(ValueError, match="first day"):
        monthly_risk_free_clean(wrong_label)


def test_monthly_stock_excess_requires_same_month_rf() -> None:
    stock = pd.DataFrame(
        {
            "permno": [1, 1],
            "date": pd.to_datetime(["2000-01-31", "2000-02-29"]),
            "source_ret": [0.10, 0.20],
            "ret": [0.10, -0.40],
            "dlret": [np.nan, -0.50],
        }
    )
    rf = pd.DataFrame(
        {
            "date": pd.to_datetime(["2000-01-31", "2000-02-29"]),
            "risk_free": [0.001, 0.002],
        }
    )
    clean = monthly_stock_excess_clean(stock, rf)
    assert clean["excess_ret"].tolist() == pytest.approx([0.099, -0.402])
    with pytest.raises(ValueError, match="absent"):
        monthly_stock_excess_clean(stock, rf.iloc[:1])
