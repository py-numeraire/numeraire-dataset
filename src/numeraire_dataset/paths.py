"""The runtime data cache: where builders write and loaders read.

XDG-correct via ``platformdirs`` (like R's ``R_user_dir(pkg, "cache")``), not a home-dir dump.
Built tables are a *cache* — rebuildable from public sources — so they live in the platform cache
dir and can be wiped with :func:`clear_data_home`.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from platformdirs import user_cache_dir

_ENV = "NUMERAIRE_DATA"
_APP = "numeraire"
_log = logging.getLogger(__name__)


def data_home(path: str | Path | None = None) -> Path:
    """Resolve (and create) the numeraire data cache directory.

    Precedence: explicit ``path`` → ``$NUMERAIRE_DATA`` → ``platformdirs.user_cache_dir``
    (macOS ``~/Library/Caches/numeraire``, Linux ``~/.cache/numeraire``, Windows LocalAppData).
    Logs once when it first creates the directory; raises a pointed error if the path is unwritable
    (rather than silently degrading) so the user can set ``$NUMERAIRE_DATA``.
    """
    if path is None:
        path = os.environ.get(_ENV) or user_cache_dir(_APP)
    home = Path(path).expanduser()
    existed = home.exists()
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise OSError(
            f"cannot create numeraire cache at {home!s}; set ${_ENV} to a writable directory"
        ) from e
    if not existed:
        _log.info("numeraire: caching data under %s (override with $%s)", home, _ENV)
    return home


def clear_data_home(path: str | Path | None = None) -> None:
    """Delete the cache directory (contents are rebuildable from public sources)."""
    shutil.rmtree(data_home(path), ignore_errors=True)
