"""Recordings in, a labelled training set out: every data step of this repo in the right order.

    python prepare_dataset.py data/my_set --recordings my_recordings --lang en
    python prepare_dataset.py data/my_set --clips my_clips.txt --lang en        (you already have the text)

--recordings: a folder with one subfolder per speaker (my_recordings/anna/*.wav ...). Audio files directly in the folder
              are one speaker, named after the folder. Long recordings are fine: they are cut at pauses and written
              down by Whisper.
--clips:      a text file with one clip per line: path|text|speaker  or  path|text|speaker|start|end  (seconds).

Steps, each written into the dataset folder (manifest.jsonl holds the labels, one line per clip):
  transcribe   recordings -> sentences + text                                 clips.txt
  labels       pitch, loudness, speed, emotion                                manifest.jsonl
  encode       audio -> codec latents (what the model learns from)            latents/
  mood         mood, dominance, whispering (relative to each speaker)
  clean        how free of noise and room sound each clip is
  voice        a voice fingerprint per clip                                   spkemb.npy
  whisper      detected whispers -> "unknown" (the detector also fires on quiet, creaky speech). If your set has real
               whispers and you want to keep the detector's labels: --keep_whispers
  band         how high the audio really reaches (an upsampled 16 kHz file is found out here)
  pack         one file per set instead of thousands (faster training)        shards/

A step that finished is skipped when you run the command again; --redo STEP does that step and all later ones again.
Next: python clean_dataset.py data/my_set  finds clips whose text or speaker is wrong.
Needs an NVIDIA GPU. Only use recordings of people who agreed to it.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".opus"}
STEPS = ["transcribe", "labels", "encode", "mood", "clean", "voice", "whisper", "band", "pack"]
# each step runs with a hard cap on GPU memory: past it, an out-of-memory error instead of a PC that crawls
WRAP = ("import sys, runpy, torch\n"
        "cap = float(sys.argv[1])\n"
        "if torch.cuda.is_available() and cap > 0:\n"
        "    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / torch.cuda.get_device_properties(0).total_memory))\n"
        "sys.argv = sys.argv[2:]\n"
        "sys.path.insert(0, '.')\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n")


def speakers_of(folder: Path) -> dict:
    """{speaker: [audio files]}"""
    out = {}
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in AUDIO)
        if files:
            out[d.name] = files
    loose = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in AUDIO)
    if loose:
        out.setdefault(folder.resolve().name, []).extend(loose)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="the dataset folder to make, e.g. data/my_set")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--recordings", help="folder of recordings (one subfolder per speaker)")
    src.add_argument("--clips", help="clip list you already have: path|text|speaker[|start|end]")
    ap.add_argument("--lang", required=True, help="language of the set: en ja es nl pl zh de fr ko uk, or one you added (varieties: pt-br, pt-pt)")
    ap.add_argument("--extra_langs", help="the --json file of tools/add_language.py, for a language you added")
    ap.add_argument("--whisper", default="large-v3-turbo", help="Whisper model for the text (large-v3: slower, a bit better)")
    ap.add_argument("--vram_gb", type=float, default=12.0, help="GPU memory cap per step (0 = no cap; Whisper is not capped)")
    ap.add_argument("--no_emotion", action="store_true", help="skip the emotion models (faster; no mood / acting labels)")
    ap.add_argument("--keep_whispers", action="store_true", help="keep the detector's whisper labels")
    ap.add_argument("--redo", choices=STEPS, help="do this step and every later one again")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    marks = out / "steps_done"
    marks.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    if a.extra_langs:
        env["GREY_EXTRA_LANGS"] = str(Path(a.extra_langs).resolve())
    if a.redo:
        for s in STEPS[STEPS.index(a.redo):]:
            (marks / s).unlink(missing_ok=True)
    clips = out / "clips.txt"

    def run(script, *args, cap=a.vram_gb):
        cmd = [sys.executable, "-c", WRAP, str(cap), script, *map(str, args)]
        if subprocess.run(cmd, cwd=ROOT, env=env).returncode:
            raise SystemExit(f"\n{script} failed (see above). Fix it and run the same command again: finished steps are kept.")

    def transcribe():
        if a.clips:
            rows = []
            for n, line in enumerate(Path(a.clips).read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                cols = line.split("|")
                if len(cols) < 3 or not cols[1].strip() or not cols[2].strip():
                    raise SystemExit(f"{a.clips} line {n}: expected path|text|speaker")
                p = Path(cols[0])
                p = p if p.is_absolute() else (Path(a.clips).resolve().parent / p)
                if not p.is_file():
                    raise SystemExit(f"{a.clips} line {n}: no such file: {p}")
                rows.append("|".join([str(p), *cols[1:]]))
        elif a.recordings:
            rows, spk = [], speakers_of(Path(a.recordings))
            if not spk:
                raise SystemExit(f"no audio ({', '.join(sorted(AUDIO))}) in {a.recordings}")
            for name, files in spk.items():
                part = out / "clips_part.txt"
                run("transcribe.py", "--speaker", name.replace("|", "_"), "--lang", a.lang.split("-")[0], "--model", a.whisper,
                    "--out", part, "--", *files, cap=0)
                rows += [r for r in part.read_text(encoding="utf-8").splitlines() if r.strip()]
                part.unlink()
        else:
            raise SystemExit("give --recordings or --clips")
        if not rows:
            raise SystemExit("no speech found")
        clips.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def labels():
        run("preprocess.py", "--metadata", clips, "--out", out, "--lang", a.lang, "--no_codes",
            *(["--no_emotion"] if a.no_emotion else []))

    pair = f"{out}={clips}"
    do = {"transcribe": transcribe, "labels": labels,
          "encode": lambda: run("encode_kvae.py", pair),
          "mood": lambda: run("add_labels.py", out),
          "clean": lambda: run("label_clean_gpu.py", pair),
          "voice": lambda: run("extract_spkemb.py", pair),
          "whisper": lambda: None if a.keep_whispers else run("fix_whisper_labels.py", out),
          "band": lambda: run("relabel_band.py", pair),
          "pack": lambda: run("pack_shards.py", out)}
    for k, s in enumerate(STEPS, 1):
        if (marks / s).exists():
            print(f"[{k}/{len(STEPS)}] {s}: done before", flush=True)
            continue
        print(f"[{k}/{len(STEPS)}] {s}", flush=True)
        t0 = time.time()
        do[s]()
        (marks / s).write_text(f"{time.time() - t0:.0f} s\n", encoding="utf-8")
    n = sum(1 for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())
    print(f"\nReady: {n} clips in {out}\nCheck them: python clean_dataset.py \"{a.out}\"", flush=True)


if __name__ == "__main__":
    main()
