"""Independent check of the band labels: decode the EXACT latents training uses (shards) with the KVAE decoder and
measure the result, instead of trusting the measurement on the source file.

Per set, a random sample of clips (+ its low-pass and AudioSR copies): measured bandwidth (highest frequency within
55 dB of the 300-3000 Hz level) and the strict top-band level (12-19 kHz energy vs 300-3000 Hz, speech frames).
A label is WRONG when it says full band (band >= 0.95) but the decoded audio stops below 17 kHz, or says
band-limited (band <= 0.2, i.e. <= 12.8 kHz) but the audio reaches above 17 kHz. CPU only (training GPU stays free).

  python verify_band.py [--n 24] kvae_cven kvae_globe ...      (default: every set with shards)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def measure(a, sr):
    n = 4096
    if len(a) < 2 * n:
        return None, None
    fr = torch.from_numpy(a).unfold(0, n, n // 2) * torch.hann_window(n, periodic=False)
    S = torch.fft.rfft(fr, dim=1).abs() ** 2
    f = torch.fft.rfftfreq(n, 1 / sr)
    speech = S[:, (f > 300) & (f < 3000)].sum(1)
    act = speech > speech.max() * 10 ** (-30 / 10)  # speech frames only
    P = 10 * torch.log10(S[act].mean(0) + 1e-12)
    ref = P[(f > 300) & (f < 3000)].median()
    above = f[(P > ref - 55) & (f < 19500)]
    khz = float(above.max()) / 1000 if len(above) else 0.0
    top = 10 * np.log10(float(S[act][:, (f > 12000) & (f < 19000)].sum()) / float(S[act][:, (f > 300) & (f < 3000)].sum()) + 1e-12)
    return khz, top


def read(d, kind, ids):
    f = d / "shards" / f"{kind}_index.json"
    if not f.exists():
        return {}
    idx = json.load(open(f))
    arr = np.load(d / "shards" / f"{kind}.npy", mmap_mode="r")
    return {i: (np.asarray(arr[idx[i][0]: idx[i][0] + idx[i][1]], dtype=np.float32), idx[i]) for i in ids if i in idx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(8)
    from dacts.codec import load_kvae, kvae_to_audio, SAMPLE_RATE
    kv = load_kvae("cpu")
    names = a.sets or sorted(p.parent.parent.name for p in (ROOT / "data").glob("kvae_*/shards/latents_index.json"))
    bad_total = 0
    for name in names:
        d = ROOT / "data" / name
        items = {json.loads(l)["id"]: json.loads(l) for l in open(d / "manifest.jsonl", encoding="utf-8")}
        rnd = random.Random(0)
        lim = [i for i, it in items.items() if (it.get("band") if it.get("band") is not None else 1) <= 0.2]
        full = [i for i, it in items.items() if (it.get("band") if it.get("band") is not None else 1) >= 0.95]
        mid = [i for i in items if i not in set(lim) | set(full)]
        pick = rnd.sample(lim, min(a.n // 3, len(lim))) + rnd.sample(full, min(a.n // 3, len(full))) + rnd.sample(mid, min(a.n // 3, len(mid)))
        rows, wrong = [], []
        for kind, ids in (("latents", pick), ("latents_lowpass", list(items)), ("latents_upsampled", list(items))):
            got = read(d, kind, ids if kind == "latents" else rnd.sample(ids, len(ids)))
            for i, (z, loc) in list(got.items())[: a.n // 2 if kind != "latents" else len(got)]:
                z = z[:1500]  # <= 30 s
                aud = kvae_to_audio(kv, torch.from_numpy(z)[None])[0].numpy()
                khz, top = measure(aud, SAMPLE_RATE)
                if khz is None:
                    continue
                it = items[i]
                if kind == "latents":
                    lab = it.get("band") if it.get("band") is not None else 1.0
                elif kind == "latents_lowpass":
                    lab = float(np.clip(((loc[2] if len(loc) > 2 else 12.0) - 11.0) / 9.0, 0, 1))
                else:
                    lab = 0.9
                rows.append((kind, lab, khz, top))
                if (lab >= 0.95 and khz < 17.0) or (lab <= 0.2 and khz > 17.0):
                    wrong.append((kind, i, lab, round(khz, 1), round(top, 1)))
        bad_total += len(wrong)
        def summ(kind, cond):
            r = [x for x in rows if x[0] == kind and cond(x[1])]
            return f"{len(r)}: {np.median([x[2] for x in r]):.1f} kHz / top {np.median([x[3] for x in r]):.0f} dB" if r else "-"
        print(f"{name:16} full-labelled {summ('latents', lambda b: b >= 0.95):30} limited-labelled {summ('latents', lambda b: b <= 0.2):30} "
              f"between {summ('latents', lambda b: 0.2 < b < 0.95):30} lowpass {summ('latents_lowpass', lambda b: True):30} "
              f"upsampled {summ('latents_upsampled', lambda b: True):30} {'OK' if not wrong else 'WRONG ' + str(wrong[:4])}", flush=True)
    print(f"VERIFY_DONE: {bad_total} wrong labels")


if __name__ == "__main__":
    main()
