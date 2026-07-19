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

# Top-level entries a numeraire data home may legitimately contain. ``clear_data_home`` refuses to
# delete a directory holding anything else, so a mistyped or misconfigured path cannot make it
# ``rmtree`` an unrelated location. ``raw``/``clean`` are the zone caches, ``fredmd`` the builder
# cache, and ``data.lock.json`` the provenance ledger.
_DATA_HOME_MEMBERS = frozenset({"raw", "clean", "fredmd", "data.lock.json"})


def _resolve_home(path: str | Path | None) -> Path:
    """Apply the ``data_home`` precedence without creating anything.

    Precedence: explicit ``path`` → ``$NUMERAIRE_DATA`` → ``platformdirs.user_cache_dir``.
    """
    if path is None:
        path = os.environ.get(_ENV) or user_cache_dir(_APP)
    return Path(path).expanduser()


def data_home(path: str | Path | None = None) -> Path:
    """Resolve (and create) the numeraire data cache directory.

    Precedence: explicit ``path`` → ``$NUMERAIRE_DATA`` → ``platformdirs.user_cache_dir``
    (macOS ``~/Library/Caches/numeraire``, Linux ``~/.cache/numeraire``, Windows LocalAppData).
    Logs once when it first creates the directory; raises a pointed error if the path is unwritable
    (rather than silently degrading) so the user can set ``$NUMERAIRE_DATA``.
    """
    home = _resolve_home(path)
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
    """Delete the numeraire cache directory (contents are rebuildable from public sources).

    Contained by construction: the target is resolved (following any symlink), and deletion proceeds
    only when it is a real directory that *looks like a numeraire data home* — i.e. it contains
    nothing but the expected zone/builder members (:data:`_DATA_HOME_MEMBERS`). A non-existent path
    is a no-op; a filesystem root, the user's home directory, a symlink, or any directory holding
    unrelated entries is refused rather than recursively removed. This mirrors the traversal
    hardening applied to the raw-zone cache paths so a mistyped or misconfigured
    ``$NUMERAIRE_DATA`` cannot destroy an arbitrary caller-supplied location.
    """
    resolved = _resolve_home(path)
    if resolved.is_symlink():
        raise ValueError(f"refusing to clear {resolved!s}: the data home must not be a symlink")
    home = resolved.resolve()
    if not home.exists():
        return  # nothing built yet
    if not home.is_dir():
        raise ValueError(f"refusing to clear {home!s}: not a directory")
    if home.parent == home or home == Path.home().resolve():
        raise ValueError(
            f"refusing to clear {home!s}: a filesystem root or home directory is never a data home"
        )
    unexpected = sorted(
        child.name for child in home.iterdir() if child.name not in _DATA_HOME_MEMBERS
    )
    if unexpected:
        raise ValueError(
            f"refusing to clear {home!s}: not a numeraire data home "
            f"(unexpected entries: {unexpected}); set $NUMERAIRE_DATA to the cache directory"
        )
    shutil.rmtree(home, ignore_errors=True)
