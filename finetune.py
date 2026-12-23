"""Train new voices into a Grey model (what Grey Studio's Train tab does), then save the result as a small model file.

    python finetune.py my_voice --data data/my_set --base models/v18.6.pt      train; snapshots in runs/my_voice/
    python finetune.py my_voice --list                                         the snapshots, with sample recordings
    python finetune.py my_voice --finish 2000                                  step 2000 -> models/my_voice.pt
    python grey.py speak "Hello there." --model models/my_voice.pt --voice anna

--data: datasets made by prepare_dataset.py (several are fine: one per language).
A new language: first  python tools/add_language.py --base models/v18.6.pt --out models/v18.6-pt.pt --code pt --name Portuguese
                              --clips data/my_set/clips.txt --json data/pt.json      then use that file as --base.
By default a LoRA is trained: small, light on memory, and the base model stays as it is (keep it in the same folder as
the finished model). --full trains the whole model instead (16 GB or more; for hours of speech).
Listen to several snapshots: with little audio, the last one is often not the best one.
Settings are picked by the amount of audio (configs/finetune_presets.json); --set key=value changes any of them.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FPS = 50  # codec frames per second


def rows_of(dirs):
    for d in dirs:
        for x in (Path(d) / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if x.strip():
                yield Path(d), json.loads(x)


def frames_of(dirs) -> dict:
    """{speaker: codec frames}"""
    import numpy as np
    out = {}
    for d in dirs:
        idx = d / "shards" / "latents_index.json"
        idx = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else {}
        for _, r in rows_of([d]):
            n = idx[r["id"]][1] if r["id"] in idx else np.load(d / "latents" / f"{r['id']}.npy", mmap_mode="r").shape[0]
            out[r["spk_name"]] = out.get(r["spk_name"], 0) + n
    return out


def train(a, run: Path):
    import torch
    from grow_v13xl import grow_voices
    dirs = [Path(x) for x in a.data]
    for d in dirs:
        if not (d / "manifest.jsonl").exists():
            raise SystemExit(f"{d}: not a dataset (make it with prepare_dataset.py)")
    run.mkdir(parents=True, exist_ok=True)
    fr = frames_of(dirs)
    hours = sum(fr.values()) / FPS / 3600
    presets = {k: v for k, v in json.loads((ROOT / "configs/finetune_presets.json").read_text(encoding="utf-8")).items()
               if not k.startswith("_") and not v.get("mix")}
    pick = next((k for k in presets if hours <= presets[k]["max_hours"]), list(presets)[-1])
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    if not gb:
        raise SystemExit("training needs an NVIDIA GPU")
    s = dict(presets[pick]["set"])
    if not a.full:
        s.update(lora_rank=16, lora_alpha=16.0, lora_lr_mult=20.0, grad_ckpt=gb < 10)
        cap = max(800, int((gb - 4.1) / 0.0004)) if s["grad_ckpt"] else max(800, int((gb - 5.4) / 0.0016))
    else:
        cap = max(500, int((gb - 8) / 0.0017))
    s["batch_patches"] = min(int(s["batch_patches"]), cap)
    s["max_vram_gb"] = round(max(4.0, gb - 1.5), 1)
    top = max(fr.values())
    s.update({
        "only_speakers": ",".join(sorted(fr)), "oversample": ",".join(f"{k}:{min(100, max(1, round(top / n)))}" for k, n in fr.items()),
        "lr_restart": 0, "lr_restart_peak": 1.0, "keep_ckpts": True, "keep_every": 0, "log_every": 10,
        "zs_sample_refs": "", "zs_sample_texts": "", "sample_random": 0, "sample_val": False, "sample_set": str(run / "sample_set.json"),
        "fast_data": False, "num_workers": 2, "compile": False,
        # parts of the base model's own training that a fine-tune has no use for (they need extra models and data)
        "critic_weight": 0, "critic_asr_weight": 0, "critic_sv2_weight": 0, "critic_agree": 0, "use_vtv": False, "vtv_share": 0,
        "dialogue_every": 0, "dialogue_timing": False, "row_adam_table": False, "lap_resume": False, "exclude_speakers": ""})

    # the lines each snapshot says, in every new voice: sentences from its own recordings (easy to compare by ear)
    lines, seen = [], {}
    for _, r in rows_of(dirs):
        k = seen.get(r["spk_name"], 0)
        if k < 2 and 5 <= len(r["text"].split()) <= 25:
            seen[r["spk_name"]] = k + 1
            lines.append({"file": f"voice-{r['spk_name']}.{k}.wav", "lang": r.get("lang", "en"), "mode": "talk", "text": r["text"],
                          "speaker": r["spk_name"]})
    (run / "sample_set.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding="utf-8")

    # every new voice starts from its own voice fingerprint, not from a blank voice
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    w = ck["ema"] if ck.get("ema") is not None else ck["model"]
    if ck.get("extra_langs"):
        from dacts import text as T
        T.register_langs(ck["extra_langs"])
    speakers, n = grow_voices(w, ck, [str(d) for d in dirs])
    ck["model"]["global_cond.spk.weight"] = w["global_cond.spk.weight"]
    ck["speakers"], ck["cfg"] = speakers, {**ck["cfg"], "n_speakers": n}
    torch.save(ck, run / "init.pt")
    (run / "job.json").write_text(json.dumps({"base": Path(a.base).name, "data": [str(d.resolve()) for d in dirs],
                                              "voices": sorted(fr)}, indent=1), encoding="utf-8")
    del ck, w
    over = dict(x.split("=", 1) for x in a.set)
    final = {k: over.get(k, s[k]) for k in ("max_steps", "ckpt_every", "batch_patches")}
    print(f"{hours * 60:.0f} min of speech, {len(fr)} voice(s): '{pick}' settings, "
          f"{'whole model' if a.full else 'LoRA'}, " + ", ".join(f"{k} {v}" for k, v in final.items()), flush=True)
    start(a, run, [f"{k}={v}" for k, v in s.items()] + a.set)


def start(a, run, sets, resume=False):
    job = json.loads((run / "job.json").read_text(encoding="utf-8"))
    sets_f = run / "settings.json"
    if not resume:
        sets_f.write_text(json.dumps(sets, indent=1), encoding="utf-8")
    sets = json.loads(sets_f.read_text(encoding="utf-8")) + (a.set if resume else [])
    cmd = [sys.executable, "train.py", "--data", *job["data"], "--out", str(run), "--init", str(run / "init.pt"),
           "--base_speakers", *(["--resume"] if resume else []), "--set", *sets]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if subprocess.run(cmd, cwd=ROOT, env=env).returncode:
        raise SystemExit("training stopped with an error (see above); --resume continues from the last saved point")
    print(f"done. Listen to {run / 'samples'}, then: python finetune.py {a.name} --finish STEP")


def voice_clips(dirs, voices, max_frames=750) -> dict:
    """Up to 15 s of each voice's own recordings: kept in the model file and used as the voice's reference."""
    import numpy as np
    import torch
    rows, out = {}, {}
    for d, r in rows_of(dirs):
        if r["spk_name"] in voices and r.get("text"):
            rows.setdefault(r["spk_name"], []).append((d, r))
    for spk, rs in rows.items():
        parts, texts, n, lang = [], [], 0, "en"
        for d, r in sorted(rs, key=lambda x: -int(x[1].get("frames") or 0)):
            f = d / "latents" / f"{r['id']}.npy"
            z = np.load(f).astype(np.float32) if f.exists() else None
            if z is None or (n and n + len(z) > max_frames):
                continue
            parts.append(torch.from_numpy(z))
            texts.append(r["text"].strip())
            n, lang = n + len(z), r.get("lang") or lang
            if n >= max_frames:
                break
        if parts:
            out[spk] = {"latents": torch.cat(parts)[:max_frames].half(), "text": " ".join(texts), "lang": lang}
    return out


def finish(a, run: Path):
    import torch
    src = run / f"step_{a.finish:06d}.pt"
    if not src.exists():
        raise SystemExit(f"no snapshot at step {a.finish}; python finetune.py {a.name} --list")
    job = json.loads((run / "job.json").read_text(encoding="utf-8"))
    ck = torch.load(src, map_location="cpu", weights_only=False)
    w = ck.get("ema") or ck["model"]
    cfg = ck["cfg"]
    if int(cfg.get("lora_rank") or 0):  # only what was trained: the adapters and the new voices
        own = [v for v in job["voices"] if v in ck["speakers"]]
        new = {"adapter_of": job["base"], "lora_rank": int(cfg["lora_rank"]), "lora_alpha": float(cfg.get("lora_alpha", 16.0)),
               "lora": {k: v.half() for k, v in w.items() if ".lora_" in k},
               "voices": {v: w["global_cond.spk.weight"][ck["speakers"][v]].clone() for v in own},
               "speaker_langs": {v: (ck.get("speaker_langs") or {}).get(v, "en") for v in own},
               "cfg": {"only_speakers": ",".join(own)}, "speakers": {v: i for i, v in enumerate(own)}, "step": ck["step"]}
        if ck.get("extra_langs"):
            new.update(extra_langs=ck["extra_langs"], n_langs=int(cfg.get("n_langs", 8)),
                       grown={k: w[k].half() for k in ("global_cond.lang.weight", "global_cond.lang_mean.weight", "encoder.emb.weight") if k in w})
        ck = new
    ck["name"] = a.name
    ck["voice_clips"] = voice_clips([Path(d) for d in job["data"]], set(job["voices"]))
    dst = ROOT / "models" / f"{a.name}.pt"
    dst.parent.mkdir(exist_ok=True)
    torch.save(ck, dst.with_suffix(".tmp"))
    dst.with_suffix(".tmp").replace(dst)
    print(f"{dst} ({dst.stat().st_size / 1e6:.0f} MB), voices: {', '.join(job['voices'])}"
          + (f"; needs {job['base']} next to it" if "adapter_of" in ck else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--base", help="the model to start from, e.g. models/v18.6.pt")
    ap.add_argument("--full", action="store_true", help="train the whole model instead of a LoRA")
    ap.add_argument("--set", nargs="*", default=[], help="settings of dacts/config.py, key=value")
    ap.add_argument("--resume", action="store_true", help="continue a stopped training")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--finish", type=int, metavar="STEP")
    a = ap.parse_args()
    run = ROOT / "runs" / a.name
    if a.list:
        for f in sorted(run.glob("step_*.pt")):
            k = int(f.stem.split("_")[1])
            print(f"step {k}: samples in {run / 'samples' / f'{k:07d}'}")
    elif a.finish is not None:
        finish(a, run)
    elif a.resume:
        start(a, run, None, resume=True)
    elif a.data and a.base:
        train(a, run)
    else:
        ap.error("give --data and --base to train, or --list / --finish STEP / --resume")


if __name__ == "__main__":
    main()
