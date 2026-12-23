"""Pack a dataset's per-clip files into a few large memory-mapped arrays (faster training data loading).

Training used to open 2-3 small files per clip (latents/<id>.npy, repa/<id>.npy) every step: ~650k files,
and opening small files is slow on Windows. This writes, per dataset dir:
  shards/latents.npy  (sum of frames, 64) fp16      + shards/latents_index.json {id: [start, frames]}
  shards/repa.npy     (sum of frames, 256) fp16     + shards/repa_index.json    (if repa/ exists)
CodesDataset reads from shards/ when present (per-clip files are then only a fallback).

  python pack_shards.py data/kvae_norm data/kvae_ja ...      (--delete_files to remove the originals after)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def pack(d: Path, kind: str, dim: int, ids):
    src = d / kind
    if not src.exists():
        return None
    out = d / "shards"
    out.mkdir(exist_ok=True)
    lens = {}
    for i in ids:
        f = src / f"{i}.npy"
        if f.exists():
            lens[i] = np.load(f, mmap_mode="r").shape[0]
    total = sum(lens.values())
    arr = np.lib.format.open_memmap(out / f"{kind}.tmp.npy", mode="w+", dtype=np.float16, shape=(total, dim))
    index, pos = {}, 0
    for i, n in lens.items():
        arr[pos:pos + n] = np.load(src / f"{i}.npy").astype(np.float16)
        index[i] = [pos, n]
        pos += n
    arr.flush()
    del arr
    (out / f"{kind}.tmp.npy").replace(out / f"{kind}.npy")
    (out / f"{kind}_index.json").write_text(json.dumps(index), encoding="utf-8")
    return len(index), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--delete_files", action="store_true", help="remove latents/ and repa/ after a verified pack")
    a = ap.parse_args()
    for d in map(Path, a.dirs):
        ids = [json.loads(l)["id"] for l in open(d / "manifest.jsonl", encoding="utf-8")]
        for kind, dim in (("latents", 64), ("repa", 256)):
            if (d / "shards" / f"{kind}.npy").exists():
                print(f"{d.name}/{kind}: already packed", flush=True)
                continue
            r = pack(d, kind, dim, ids)
            if r:
                print(f"{d.name}/{kind}: {r[0]} clips, {r[1]} frames -> shards/{kind}.npy", flush=True)
        if a.delete_files:  # verify a sample before deleting
            for kind in ("latents", "repa"):
                if (d / kind).exists() and (d / "shards" / f"{kind}.npy").exists():
                    idx = json.loads((d / "shards" / f"{kind}_index.json").read_text(encoding="utf-8"))
                    big = np.load(d / "shards" / f"{kind}.npy", mmap_mode="r")
                    for i in list(idx)[:: max(1, len(idx) // 50)]:
                        s, n = idx[i]
                        assert np.array_equal(big[s:s + n], np.load(d / kind / f"{i}.npy").astype(np.float16)), (d, kind, i)
                    shutil.rmtree(d / kind)
                    print(f"{d.name}/{kind}: verified, per-clip files removed", flush=True)


if __name__ == "__main__":
    main()
