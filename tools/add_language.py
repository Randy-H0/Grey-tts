"""Grow a Grey model with a new language (dacts/add_lang.py) -- then fine-tune it on that language's speech.

    .venv/Scripts/python.exe tools/add_language.py --base models/v18.6.pt --out models/v18.6-pt.pt --code pt --name Portuguese
        [--like es] [--clips data/clips_pt.txt ...]   (clip lists path|text|...: the letters are read from their texts)
        [--letters ãõ]                                (or name the new letters yourself)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dacts import add_lang  # noqa: E402


def texts_of(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                out.append(parts[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--like", default=None)
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--letters", default=None)
    ap.add_argument("--json", default=None, help="also write the extra_langs table here (for GREY_EXTRA_LANGS)")
    a = ap.parse_args()
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    ent = add_lang.grow(ck, a.code, a.name, a.like, texts_of(a.clips), list(a.letters) if a.letters else None)
    ck["grown_from"] = str(a.base)
    tmp = Path(a.out).with_suffix(".pt.tmp")
    torch.save(ck, tmp)
    tmp.replace(a.out)
    if a.json:
        Path(a.json).write_text(json.dumps(ck["extra_langs"], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ADD_LANGUAGE_DONE {a.code}: slot {ent['id']} (from {ent['like']}), new letters {''.join(ent['letters']) or 'none'} -> {a.out}")


if __name__ == "__main__":
    main()
