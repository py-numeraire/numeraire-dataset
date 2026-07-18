"""Distribution audit must reject the frozen non-redistributable Global-q carriers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _audit_module() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "audit_dist.py"
    spec = importlib.util.spec_from_file_location("numeraire_dataset_audit_dist", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "q5_factors_monthly_2024.csv",
        "benportf_me_ia_roe_monthly_2024.csv",
        "nested/Q5_FACTORS_MONTHLY_2024.CSV",
    ],
)
def test_audit_rejects_nonredistributable_global_q_basenames(name: str) -> None:
    audit = _audit_module()
    assert audit._is_forbidden(name) is True


def test_audit_does_not_reject_unrelated_csv_source_artifacts() -> None:
    audit = _audit_module()
    assert audit._is_forbidden("tests/fixtures/synthetic.csv") is False
