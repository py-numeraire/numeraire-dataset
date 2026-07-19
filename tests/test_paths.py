"""Containment tests for the data-home cache helpers.

Fully synthetic and confined to ``tmp_path`` — no real cache directory is ever created or removed.
Exercises :func:`clear_data_home`'s guard so it can only delete a directory that looks like a
numeraire data home, never an arbitrary caller-supplied path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from numeraire_dataset.paths import clear_data_home, data_home


def test_clear_data_home_removes_a_real_cache(tmp_path: Path) -> None:
    home = tmp_path / "cache"
    data_home(home)  # creates it
    (home / "raw").mkdir()
    (home / "fredmd").mkdir()
    (home / "data.lock.json").write_text("{}", encoding="utf-8")
    clear_data_home(home)
    assert not home.exists()


def test_clear_data_home_removes_an_empty_cache(tmp_path: Path) -> None:
    home = data_home(tmp_path / "empty")  # freshly created, nothing built yet
    clear_data_home(home)
    assert not home.exists()


def test_clear_data_home_noop_on_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "never-built"
    clear_data_home(missing)  # must not raise
    assert not missing.exists()


def test_clear_data_home_refuses_unrelated_directory(tmp_path: Path) -> None:
    victim = tmp_path / "important"
    victim.mkdir()
    (victim / "thesis.tex").write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="not a numeraire data home"):
        clear_data_home(victim)
    assert victim.exists()
    assert (victim / "thesis.tex").exists()


def test_clear_data_home_refuses_a_file(tmp_path: Path) -> None:
    target = tmp_path / "afile"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        clear_data_home(target)
    assert target.exists()


def test_clear_data_home_refuses_home_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="filesystem root or home directory"):
        clear_data_home(Path.home())


def test_clear_data_home_refuses_symlinked_home(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "secret.txt").write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        clear_data_home(link)
    assert real.exists()
    assert (real / "secret.txt").exists()
