"""Deterministic ``frame(s) -> frame`` steps + an open, recipe-hashed step registry.

A **step** is a pure function of its inputs and its explicitly-declared parameters: same inputs +
same params => same output, bit-for-bit. Its identity is ``(name, version, params)``, and its
**recipe hash** is the SHA-256 of the canonical JSON of ``{name, version, params, inputs:[<input
recipe hashes>]}`` — so the hash *chains*: a clean table's recipe hash transitively pins every
upstream transform and raw vintage. Preprocessing is part of the method, so it is pinned like one.

Steps register in an **open registry** — the same pattern as numeraire's evaluator registry
(``register_step`` / ``get_step`` / ``available_steps``, a module-global dict, ``KeyError`` on a
duplicate unless ``overwrite``). ``@step(...)`` is sugar over :func:`register_step`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

StepFn = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class Step:
    """A registered transform: a pure function plus its identity and input/output artifact names."""

    name: str
    version: int
    fn: StepFn
    inputs: tuple[str, ...]
    output: str


_STEPS: dict[str, Step] = {}


def register_step(step_obj: Step, *, overwrite: bool = False) -> Step:
    """Register ``step_obj`` under its ``name``. Raises on a duplicate unless ``overwrite``."""
    if not overwrite and step_obj.name in _STEPS:
        raise KeyError(f"step {step_obj.name!r} already registered")
    _STEPS[step_obj.name] = step_obj
    return step_obj


def get_step(name: str) -> Step:
    """Return the step registered under ``name``."""
    try:
        return _STEPS[name]
    except KeyError:
        raise KeyError(f"no step registered as {name!r}") from None


def available_steps() -> tuple[str, ...]:
    """Return the names of all registered steps, sorted."""
    return tuple(sorted(_STEPS))


def step(
    *, name: str, version: int, inputs: list[str], output: str, overwrite: bool = False
) -> Callable[[StepFn], StepFn]:
    """Decorator: register ``fn`` as a step and return it unchanged (still directly callable)."""

    def decorate(fn: StepFn) -> StepFn:
        register_step(
            Step(name=name, version=version, fn=fn, inputs=tuple(inputs), output=output),
            overwrite=overwrite,
        )
        return fn

    return decorate


def recipe_hash(
    name: str, version: int, params: dict[str, Any], input_hashes: list[str]
) -> str:
    """SHA-256 of canonical ``{name, version, params, inputs}`` JSON (chains via input hashes)."""
    payload = {
        "name": name,
        "version": version,
        "params": params,
        "inputs": sorted(input_hashes),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def content_digest(frame: pd.DataFrame) -> str:
    """A deterministic digest of a frame's columns + row content (order-sensitive)."""
    h = hashlib.sha256()
    h.update("\x1f".join(str(c) for c in frame.columns).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return "sha256:" + h.hexdigest()


@dataclass(frozen=True)
class Built:
    """The result of running a step: the output frame plus its recipe hash and content digest."""

    name: str
    frame: pd.DataFrame
    recipe_hash: str
    content_digest: str


def run_step(
    name: str,
    frames: dict[str, pd.DataFrame],
    *,
    params: dict[str, Any] | None = None,
    input_hashes: dict[str, str] | None = None,
) -> Built:
    """Run a registered step on named input frames, returning the output + its provenance hashes.

    ``frames`` maps each declared input name to its frame; ``input_hashes`` maps them to the recipe
    (or raw-content) hash that identifies them, so the output's :func:`recipe_hash` chains onto its
    inputs. ``params`` are the step's explicit parameters (they participate in the recipe hash).
    """
    step_obj = get_step(name)
    params = dict(params or {})
    input_hashes = dict(input_hashes or {})
    missing = [i for i in step_obj.inputs if i not in frames]
    if missing:
        raise ValueError(f"step {name!r} missing input frame(s) {missing}")
    ordered = [frames[i] for i in step_obj.inputs]
    out = step_obj.fn(*ordered, **params)
    rhash = recipe_hash(
        step_obj.name,
        step_obj.version,
        params,
        [input_hashes.get(i, i) for i in step_obj.inputs],
    )
    return Built(step_obj.output, out, rhash, content_digest(out))
