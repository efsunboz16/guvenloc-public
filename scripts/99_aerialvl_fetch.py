"""Yayın revizyonu (madde 3) — AerialVL'in yalnız gereken dosyalarını indirir. Eşleştirici ÇALIŞTIRMAZ.

  python scripts/99_aerialvl_fetch.py --out data/AerialVL            # --list: yalnız seçim ve boyut

Hugging Face'teki VAL arşivi (57,8 GB) düz parçalara bölünmüş tek bir zip'tir; içindekiler listesi ve seçilen dosyalar
HTTP aralık istekleriyle okunur. Seçim: iki georeferanslı harita + her uçuşta ilk kareden başlayarak, son tutulan
kareye yer uzaklığı ≥ 60 m olan ilk kare (configs/aerialvl_prereg.yaml seyreltme kuralı; konum dosya adından).
Her dosya CRC-32 ile denetlenir; var olan ve boyutu tutan dosya yeniden indirilmez. Seçim → <out>/selection.csv.
"""
from __future__ import annotations

import argparse
import io
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi

REPO, REV = "hmf21/AerialVL", "806342aecda0ba3112a364d7d5288f3dfd1fcfe5"
MIN_STEP_M = 60.0


class SplitFile(io.RawIOBase):
    """Uzak, parçalara bölünmüş dosyayı tek dosya gibi okur."""

    def __init__(self, prefix: str):
        info = HfApi(token=False).dataset_info(REPO, revision=REV, files_metadata=True)
        self.parts = sorted((f.rfilename, f.size) for f in info.siblings if f.rfilename.startswith(prefix))
        self.size, self.pos = sum(s for _, s in self.parts), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = self.fetch(self.pos, n)
        self.pos += n
        return out

    def fetch(self, start: int, n: int) -> bytes:
        out, base = [], 0
        for name, size in self.parts:
            a, b = max(start, base), min(start + n, base + size)
            if a < b:
                out.append(self._range(name, a - base, b - a))
            base += size
        return b"".join(out)

    @staticmethod
    def _range(name: str, off: int, n: int, tries: int = 6) -> bytes:
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}"
        for k in range(tries):
            try:
                r = requests.get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, timeout=120)
                r.raise_for_status()
                if r.status_code == 206 and len(r.content) == n:
                    return r.content
                raise OSError(f"beklenmeyen yanıt {r.status_code}, {len(r.content)} bayt")
            except (requests.RequestException, OSError):
                if k == tries - 1:
                    raise
                time.sleep(2 ** (k + 1))
        raise AssertionError


def frames(entries: list[zipfile.ZipInfo]) -> pd.DataFrame:
    """Arşivdeki bütün uçuş kareleri (uçuş, zaman, konum, dosya), zaman sırasıyla."""
    rows = []
    for i in entries:
        p = PurePosixPath(i.filename)
        if p.suffix == ".png" and "trajtr" in p.parts[0]:
            _, t, lon, lat, _ = p.name.split("@")
            rows.append((p.parts[1], int(t), float(lon), float(lat), i.filename))
    return pd.DataFrame(rows, columns=["seq", "t_ms", "lon", "lat", "file"]).sort_values(["seq", "t_ms"])


def select(entries: list[zipfile.ZipInfo]) -> pd.DataFrame:
    d = frames(entries)
    keep = []
    for _, g in d.groupby("seq"):
        last = None
        for r in g.itertuples():
            if last is None or np.hypot((r.lon - last.lon) * 111320 * np.cos(np.radians(last.lat)),
                                        (r.lat - last.lat) * 110950) >= MIN_STEP_M:
                keep.append(r.Index)
                last = r
    return d.loc[keep].reset_index(drop=True)


def extract(src: SplitFile, i: zipfile.ZipInfo, out: Path) -> int:
    dst = (out / i.filename).resolve()
    if not dst.is_relative_to(out.resolve()):
        raise ValueError(f"klasör dışına çıkan yol: {i.filename}")
    if dst.exists() and dst.stat().st_size == i.file_size:
        return 0
    raw = src.fetch(i.header_offset, 30 + 2048 + len(i.filename.encode()) + i.compress_size) \
        if i.header_offset + 30 + 2048 + len(i.filename.encode()) + i.compress_size <= src.size \
        else src.fetch(i.header_offset, src.size - i.header_offset)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"yerel başlık bulunamadı: {i.filename}")
    n_name, n_extra = struct.unpack("<HH", raw[26:30])
    a = 30 + n_name + n_extra
    body = raw[a:a + i.compress_size]
    data = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
    if len(data) != i.file_size or zlib.crc32(data) != i.CRC:
        raise ValueError(f"CRC/boyut tutmadı: {i.filename}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return len(raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/AerialVL"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    src = SplitFile("images/VAL/")
    z = zipfile.ZipFile(src)
    info = {i.filename: i for i in z.infolist()}
    sel = select(list(info.values()))
    maps = [n for n in info if n.startswith("geo_referenced_map/") and n.endswith(".tif")]
    todo = [info[n] for n in maps + sel.file.tolist()]
    print(f"{len(sel)} kare ({sel.seq.nunique()} uçuş), {len(maps)} harita, "
          f"{sum(i.compress_size for i in todo) / 1e9:.2f} GB", flush=True)
    if a.list:
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out / "selection.csv", index=False)
    got, t0 = 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, n in enumerate(ex.map(lambda i: extract(src, i, a.out), todo), 1):
            got += n
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {got / 1e9:.2f} GB  {time.time() - t0:.0f} s", flush=True)
    print("tamam: bütün dosyalar CRC-32 ile doğrulandı")
    return 0


if __name__ == "__main__":
    sys.exit(main())
