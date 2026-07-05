"""Live WRDS smoke for the clean zone — deselected by default (``-m wrds``, needs credentials).

Runs only where the user has WRDS credentials configured (env / tidyfinance's WRDS config). It
pulls a tiny CRSP slice through tidyfinance and runs it through ``crsp_monthly_clean``, asserting
the tidy output schema. No licensed bytes are committed; this test never runs in CI.
"""

from __future__ import annotations

import os

import pytest

from numeraire_dataset.zones.clean import crsp_monthly_clean

pytestmark = pytest.mark.wrds


def _wrds_available() -> bool:
    return bool(os.environ.get("WRDS_USER") or os.environ.get("WRDS_USERNAME"))


def test_crsp_monthly_clean_on_live_slice() -> None:
    if not _wrds_available():
        pytest.skip("no WRDS credentials (set WRDS_USER) — live smoke")
    import tidyfinance as tf

    msf = tf.download_data(
        "wrds_crsp", "crsp_monthly", start_date="2020-01-01", end_date="2020-03-31"
    )
    # tidyfinance returns an already-cleaned monthly frame; feed the raw-shaped subset through the
    # builder to confirm it runs end-to-end on the live schema (columns present, output non-empty).
    needed = {"permno", "date", "ret", "prc", "shrout"}
    assert needed <= set(msf.columns)
    names = msf[["permno"]].drop_duplicates().assign(
        namedt="1990-01-01", nameendt="2100-12-31", shrcd=11, exchcd=1
    )
    delist = msf.iloc[:0][["permno", "date"]].assign(dlret=0.0, dlstcd=0)
    out = crsp_monthly_clean(msf[list(needed)], names, delist)
    assert not out.empty
    assert {"permno", "date", "ret", "mktcap"} <= set(out.columns)
