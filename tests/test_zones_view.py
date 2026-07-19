"""The view zone: the thin clean-panel -> numeraire CrossSectionView bridge.

Fully synthetic, no network and no credentials. Exercises ``zones.view.to_cross_section_view`` so
the optional numeraire bridge (previously 0%-covered) is actually built and its output inspected.
``numeraire`` is present via the dev extra; skip cleanly if someone runs without it.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("numeraire", reason="the view bridge needs the optional [numeraire] extra")

from numeraire_dataset.zones.view import to_cross_section_view


def _synthetic_clean() -> pd.DataFrame:
    """A tiny tidy clean panel: two assets over three months with two characteristics."""
    rows = []
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])
    for d in dates:
        for permno, size, value in ((10001, 1.0, 0.2), (10002, 2.0, 0.5)):
            rows.append({"date": d, "permno": permno, "size": size, "value": value, "ret": 0.01})
    return pd.DataFrame(rows)


def test_to_cross_section_view_builds_and_aligns() -> None:
    clean = _synthetic_clean()
    view = to_cross_section_view(clean, chars=["size", "value"])

    # the bridge produced a real numeraire CrossSectionView
    assert type(view).__name__ == "CrossSectionView"
    assert view.char_names == ["size", "value"]
    assert len(view.calendar) == 3
    assert view.assets == ["10001", "10002"]

    # the cross-section observed at the last date carries both assets and both chars
    ids, x = view.features_asof("2020-03-31")
    assert sorted(int(a) for a in ids) == [10001, 10002]
    assert x.shape == (2, 2)


def test_to_cross_section_view_custom_columns() -> None:
    clean = _synthetic_clean().rename(columns={"permno": "id", "ret": "excess"})
    view = to_cross_section_view(clean, chars=["size"], asset_col="id", ret="excess", horizon=1)
    assert view.char_names == ["size"]
    assert view.universe("2020-02-29") == ["10001", "10002"]


def _numeraire_supports_return_type() -> bool:
    """True when the installed numeraire CrossSectionView accepts ``return_type`` (>= 0.3)."""
    import inspect

    from numeraire.core.data import CrossSectionView

    return "return_type" in inspect.signature(CrossSectionView).parameters


def test_to_cross_section_view_forwards_return_type() -> None:
    if not _numeraire_supports_return_type():
        pytest.skip("installed numeraire has no return_type parameter (< 0.3)")
    view = to_cross_section_view(_synthetic_clean(), chars=["size", "value"], return_type="log")
    assert view.char_names == ["size", "value"]  # constructor accepted the declaration


def test_to_cross_section_view_return_type_requires_new_numeraire() -> None:
    if _numeraire_supports_return_type():
        pytest.skip("installed numeraire supports return_type; nothing to gate")
    with pytest.raises(ValueError, match="requires numeraire"):
        to_cross_section_view(_synthetic_clean(), chars=["size"], return_type="log")
