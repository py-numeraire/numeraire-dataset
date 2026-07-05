"""``data.lock.json`` — the provenance ledger tying built tables to their recipe + raw vintages.

Each artifact (a pinned ``raw`` vintage or a built ``clean`` table) gets one lock entry. The entry
records its recipe hash (the transform) and content digest (the actual bytes), so a partial or
corrupted build is detectable independently of the recipe.

The **contract with numeraire**: a result's ``data_vintage`` string is derived *directly* from a
clean artifact's lock entry — ``f"{name}@{recipe_hash-prefix}"`` — so provenance lives in exactly
one place and a result traces back to the full recipe + raw vintages by name and hash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from numeraire_dataset.zones.steps import Built

LOCK_VERSION = 1
_VINTAGE_HASH_LEN = 12  # chars of the recipe-hash hex kept in the data_vintage string


def _hash_prefix(recipe_hash: str) -> str:
    """The hex-digest prefix used in a data_vintage string (drops the ``sha256:`` label)."""
    digest = recipe_hash.split(":", 1)[-1]
    return digest[:_VINTAGE_HASH_LEN]


def data_vintage_of(name: str, recipe_hash: str) -> str:
    """The numeraire ``data_vintage`` for a clean artifact: ``<name>@<recipe-hash-prefix>``."""
    return f"{name}@{_hash_prefix(recipe_hash)}"


@dataclass
class DataLock:
    """An in-memory ``data.lock.json`` with typed add/read helpers."""

    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add_raw(
        self, source: str, vintage: str, content_digest: str, *, pit_status: str = "vintage"
    ) -> str:
        """Record a pinned raw vintage; returns its artifact key ``<source>@<vintage>``."""
        key = f"{source}@{vintage}"
        self.artifacts[key] = {
            "kind": "raw",
            "source": source,
            "vintage": vintage,
            "content_digest": content_digest,
            "pit_status": pit_status,
        }
        return key

    def add_clean(self, built: Built, *, inputs: list[str], step_version: int) -> str:
        """Record a built clean table from a :class:`~numeraire_dataset.zones.steps.Built`."""
        self.artifacts[built.name] = {
            "kind": "clean",
            "step": built.name,
            "step_version": step_version,
            "recipe_hash": built.recipe_hash,
            "content_digest": built.content_digest,
            "inputs": sorted(inputs),
            "rows": len(built.frame),
            "data_vintage": data_vintage_of(built.name, built.recipe_hash),
        }
        return built.name

    def data_vintage(self, name: str) -> str:
        """The ``data_vintage`` string of a recorded clean artifact (the numeraire-facing stamp)."""
        entry = self.artifacts.get(name)
        if entry is None:
            raise KeyError(f"no artifact {name!r} in the lock")
        if entry["kind"] != "clean":
            raise ValueError(f"artifact {name!r} is {entry['kind']!r}, not a clean table")
        return str(entry["data_vintage"])

    def to_json(self) -> str:
        """Serialize to canonical (sorted-key) JSON."""
        return json.dumps(
            {"version": LOCK_VERSION, "artifacts": self.artifacts},
            sort_keys=True,
            indent=2,
        )

    def write(self, path: str | Path) -> Path:
        """Write ``data.lock.json`` (or the given path) and return it."""
        p = Path(path)
        if p.is_dir():
            p = p / "data.lock.json"
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def read(cls, path: str | Path) -> DataLock:
        """Load a lock file (accepts a directory containing ``data.lock.json``)."""
        p = Path(path)
        if p.is_dir():
            p = p / "data.lock.json"
        payload = json.loads(p.read_text(encoding="utf-8"))
        if payload.get("version") != LOCK_VERSION:
            raise ValueError(f"unsupported data.lock.json version {payload.get('version')!r}")
        return cls(artifacts=dict(payload.get("artifacts", {})))
