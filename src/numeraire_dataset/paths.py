"""The shared data-home cache: where builders write and numeraire reads (à la get_data_home)."""

from __future__ import annotations

import os
from pathlib import Path


def data_home(path: str | Path | None = None) -> Path:
    """Resolve (and create) the numeraire data cache directory.

    Precedence: explicit ``path`` → ``NUMERAIRE_DATA`` env var → ``~/.numeraire_data``. This is the
    single location numeraire-dataset builds into and numeraire reads from, so no data ships in
    either wheel.
    """
    if path is None:
        path = os.environ.get("NUMERAIRE_DATA", "~/.numeraire_data")
    home = Path(path).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    return home
