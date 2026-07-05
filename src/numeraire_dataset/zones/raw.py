"""Raw zone: the immutable download cache, one directory per ``(source, vintage)`` with a sidecar.

Bytes land exactly as pulled and are never edited in place — a re-pull with different content is a
new ``vintage`` directory, not an overwrite. Each pull writes a ``_meta.json`` recording what it is
and whether it is itself point-in-time. The cache root is user-configurable and defaults outside
the repo (``paths.data_home``); **licensed data lives only here, never in git**.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from numeraire_dataset.paths import data_home

# A pull is either a dated point-in-time vintage, or a latest-snapshot convenience pull (revised).
PIT_STATUSES = ("vintage", "snapshot")


@dataclass(frozen=True)
class RawMeta:
    """The ``_meta.json`` sidecar for one raw pull."""

    source: str
    vintage: str
    pulled_at: str
    content_digest: str
    row_count: int
    query_hash: str = ""
    pit_status: str = "vintage"

    def __post_init__(self) -> None:
        if self.pit_status not in PIT_STATUSES:
            raise ValueError(f"pit_status must be one of {PIT_STATUSES}; got {self.pit_status!r}")


def raw_dir(source: str, vintage: str, *, home: str | Path | None = None) -> Path:
    """The cache directory for a ``(source, vintage)`` pull (created under the data home)."""
    d = data_home(home) / "raw" / source / vintage
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_meta(meta: RawMeta, *, home: str | Path | None = None) -> Path:
    """Write the ``_meta.json`` sidecar for a pull; returns its path."""
    path = raw_dir(meta.source, meta.vintage, home=home) / "_meta.json"
    path.write_text(json.dumps(asdict(meta), sort_keys=True, indent=2), encoding="utf-8")
    return path


def read_meta(source: str, vintage: str, *, home: str | Path | None = None) -> RawMeta:
    """Read the ``_meta.json`` for a ``(source, vintage)`` pull."""
    path = raw_dir(source, vintage, home=home) / "_meta.json"
    return RawMeta(**json.loads(path.read_text(encoding="utf-8")))
