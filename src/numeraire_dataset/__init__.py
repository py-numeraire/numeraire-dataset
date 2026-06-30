"""numeraire-dataset: open, reproducible builders that fetch and clean data for numeraire.

Ships code, not data. Each builder downloads a source and produces a tidy, point-in-time
table (reference period x vintage x series) that numeraire consumes. See
:mod:`numeraire_dataset.builders`.
"""

from __future__ import annotations

__all__: list[str] = []
