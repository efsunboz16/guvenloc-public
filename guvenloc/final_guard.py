"""Faz 6 – test bölgeleri için dondurma ve tek seferlik kilit (MIMARI 6A: "tek sefer, dondurulmuş config ile").

  freeze(paths)  → configs/final_manifest.json: her dosyanın sha256'sı + git commit'i (test koşmadan ÖNCE commit edilir)
  check(name)    → manifestteki her dosya aynı mı (değilse durur); results/faz6/final/locks/<name>.done varsa durur
  done(name)     → kilidi yazar; aynı değerlendirme ikinci kez koşulamaz

Sürümler: v1 = Faz 6 (configs/final_manifest.json, results/faz6/final/locks); v2 = Faz 8 ikinci değerlendirmesi
(configs/final_manifest_v2.json, results/faz8/final/locks; F8-6). Her sürümün manifesti ve kilitleri ayrıdır.

Kilit, "testi görüp ayarı değiştir, yeniden koş" yolunu kapatır. Bir hata yüzünden yeniden koşmak gerekirse kilit
elle silinir ve bu, docs/faz6_test.md'ye gerekçesiyle karar olarak yazılır.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

MANIFEST = Path("configs/final_manifest.json")
LOCKS = Path("results/faz6/final/locks")
VERSIONS = {"v1": (MANIFEST, LOCKS),
            "v2": (Path("configs/final_manifest_v2.json"), Path("results/faz8/final/locks"))}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def freeze(paths: list[str], version: str = "v1") -> dict:
    manifest, _ = VERSIONS[version]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"dondurulamaz, eksik: {missing}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    man = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit,
           "files": {p: sha256(Path(p)) for p in sorted(paths)}}
    manifest.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return man


def check(name: str, version: str = "v1") -> dict:
    manifest, locks = VERSIONS[version]
    if not manifest.exists():
        sys.exit(f"test bölgeleri kapalı: önce dondurma (scripts/81_freeze.py, {version})")
    man = json.loads(manifest.read_text(encoding="utf-8"))
    bad = [p for p, h in man["files"].items() if not Path(p).exists() or sha256(Path(p)) != h]
    if bad:
        sys.exit(f"dondurulmuş dosyalar değişmiş, test koşulamaz: {bad}")
    if (locks / f"{name}.done").exists():
        sys.exit(f"{name} test değerlendirmesi zaten koşuldu ({locks / f'{name}.done'}); tek sefer")
    return man


def done(name: str, version: str = "v1") -> None:
    _, locks = VERSIONS[version]
    locks.mkdir(parents=True, exist_ok=True)
    (locks / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")


def frozen(version: str) -> bool:
    """Sürümün manifesti yazıldı mı (hazırlık adımları dondurmadan SONRA koşamaz)."""
    return VERSIONS[version][0].exists()
