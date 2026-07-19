"""The raw/clean/view data lifecycle (see ``docs/data-zones-design.md``).

- ``raw`` — immutable pull cache keyed by ``(source, vintage)`` with a ``_meta.json`` sidecar.
- ``steps`` — pure ``frame(s) -> frame`` transforms in an open, recipe-hashed registry.
- ``clean`` — the CRSP / Compustat / CCM builders (registered steps).
- ``lock`` — ``data.lock.json`` provenance ledger + ``data_vintage`` derivation.
- ``view`` — lazy numeraire-view builders.
"""

from __future__ import annotations

# Importing clean registers its builder steps in the open registry.
from numeraire_dataset.zones import clean as _clean  # noqa: F401
from numeraire_dataset.zones import wrds, wrds_equity
from numeraire_dataset.zones.lock import DataLock, data_vintage_of
from numeraire_dataset.zones.raw import RawMeta, raw_dir, read_meta, write_meta
from numeraire_dataset.zones.steps import (
    CONTENT_DIGEST_VERSION,
    RECIPE_HASH_VERSION,
    Built,
    Step,
    available_steps,
    content_digest,
    get_step,
    recipe_hash,
    register_step,
    run_step,
    step,
)

__all__ = [
    "CONTENT_DIGEST_VERSION",
    "RECIPE_HASH_VERSION",
    "Built",
    "DataLock",
    "RawMeta",
    "Step",
    "available_steps",
    "content_digest",
    "data_vintage_of",
    "get_step",
    "raw_dir",
    "read_meta",
    "recipe_hash",
    "register_step",
    "run_step",
    "step",
    "wrds",
    "wrds_equity",
    "write_meta",
]
