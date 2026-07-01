"""Download-content guard: a 200-OK non-CSV (HTML placeholder) must not be accepted as a vintage."""

from __future__ import annotations

from pathlib import Path

from numeraire_dataset.builders import fredmd


def test_is_fredmd_csv_accepts_header_rejects_html(tmp_path: Path) -> None:
    good = tmp_path / "good.csv"
    good.write_text("sasdate,INDPRO,UNRATE\nTransform:,5,2\n1/1/2000,100,4.0\n")
    html = tmp_path / "placeholder.csv"
    html.write_text("<!DOCTYPE html>\n<html><body>Page not found</body></html>\n")
    assert fredmd._is_fredmd_csv(good) is True
    assert fredmd._is_fredmd_csv(html) is False
