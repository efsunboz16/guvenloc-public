"""Faz 6 / Faz 8 – dondurma ve tek seferlik kilit: değişen dosya ve ikinci koşu reddedilir; sürümler bağımsız."""
from __future__ import annotations

import pytest

from guvenloc import final_guard as G


@pytest.fixture
def tmp_versions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(G.VERSIONS, "v1", (tmp_path / "manifest.json", tmp_path / "locks"))
    monkeypatch.setitem(G.VERSIONS, "v2", (tmp_path / "manifest_v2.json", tmp_path / "locks_v2"))
    return tmp_path


def test_freeze_check_done(tmp_versions):
    a = tmp_versions / "a.txt"
    a.write_text("bir")
    with pytest.raises(SystemExit, match="önce dondurma"):
        G.check("x")
    G.freeze(["a.txt"])
    G.check("x")                                  # değişmemiş, kilit yok → geçer
    G.done("x")
    with pytest.raises(SystemExit, match="zaten koşuldu"):
        G.check("x")
    G.check("y")                                  # başka değerlendirmenin kilidi ayrı
    a.write_text("iki")
    with pytest.raises(SystemExit, match="değişmiş"):
        G.check("y")


def test_freeze_missing_file(tmp_versions):
    with pytest.raises(SystemExit, match="eksik"):
        G.freeze(["yok.txt"])


def test_versions_independent(tmp_versions):
    (tmp_versions / "a.txt").write_text("bir")
    G.freeze(["a.txt"])                           # yalnız v1
    assert G.frozen("v1") and not G.frozen("v2")
    with pytest.raises(SystemExit, match="önce dondurma"):
        G.check("x", "v2")
    G.done("x")                                   # v1 kilidi v2'yi kilitlemez
    G.freeze(["a.txt"], "v2")
    G.check("x", "v2")
    G.done("x", "v2")
    with pytest.raises(SystemExit, match="zaten koşuldu"):
        G.check("x", "v2")
