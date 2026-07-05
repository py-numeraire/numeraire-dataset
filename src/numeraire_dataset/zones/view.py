"""View zone: turn a clean table into a numeraire point-in-time view (lazy numeraire import).

Adds no persisted state — it is the thin bridge from a tidy ``clean`` table to a numeraire
``CrossSectionView`` / ``TimeSeriesView``. ``numeraire`` is imported lazily so the raw + clean
zones stay installable without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from numeraire.core.data import CrossSectionView


def to_cross_section_view(
    clean: pd.DataFrame,
    *,
    chars: list[str],
    date_col: str = "date",
    asset_col: str = "permno",
    ret: str = "ret",
    horizon: int = 1,
) -> CrossSectionView:
    """Build a numeraire :class:`CrossSectionView` from a tidy clean panel (lazy numeraire import).

    Pass the ``DataLock.data_vintage(name)`` string to the engine (``backtest_weights(...,
    data_vintage=...)``) so a downstream result carries the provenance stamp — the view itself holds
    no provenance state.
    """
    from numeraire.core.data import CrossSectionView

    kwargs: dict[str, Any] = {
        "chars": chars,
        "date_col": date_col,
        "asset_col": asset_col,
        "ret": ret,
        "horizon": horizon,
    }
    return CrossSectionView(clean, **kwargs)
