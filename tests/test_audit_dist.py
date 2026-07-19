"""Distribution audit must reject named non-redistributable source carriers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from numeraire_dataset import DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS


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


@pytest.mark.parametrize(
    "name",
    [
        "DM_data_2014_02.tar.gz",
        "nested/renamed-source.tar.gz",
        "d_m_pt_tot.txt",
        "m_m_pt_tot.txt",
        "nested/D_M_PT_NYSE_RES.TXT",
    ],
)
def test_audit_rejects_daniel_moskowitz_archives_and_member_basenames(name: str) -> None:
    audit = _audit_module()
    assert audit._is_forbidden(name) is True


def test_audit_rejects_every_documented_daniel_moskowitz_member() -> None:
    audit = _audit_module()
    assert all(audit._is_forbidden(name) for name in DANIEL_MOSKOWITZ_ARCHIVE_MEMBERS)


@pytest.mark.parametrize(
    "name",
    [
        "He_Kelly_Manela_Factors.zip",
        "nested/renamed-official-carrier.ZIP",
        "He_Kelly_Manela_Factors_And_Test_Assets.csv",
        "nested/HE_KELLY_MANELA_FACTORS_AND_TEST_ASSETS_MONTHLY.CSV",
        "He_Kelly_Manela_Factors_daily.csv",
        "He_Kelly_Manela_Factors_monthly.csv",
        "He_Kelly_Manela_Factors_quarterly.csv",
        "He_Kelly_Manela_XS_Tests.jl",
        "readme.txt",
        "nested/README.TXT",
    ],
)
def test_audit_rejects_hkm_archive_data_and_code_carriers(name: str) -> None:
    audit = _audit_module()
    assert audit._is_forbidden(name) is True
