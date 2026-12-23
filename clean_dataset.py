"""Find (and drop) bad clips in a dataset made by prepare_dataset.py.

    python clean_dataset.py data/my_set              only a report: nothing changes
    python clean_dataset.py data/my_set --apply      drops the bad clips from the training list

Checks:
  text      Whisper listens to every clip and its words are compared with the clip's text, both read the way the model
            reads them ("7" and "seven" are the same). More than half different, nothing heard, or a single word (too
            short to check) = bad. Worth it for text that came with a dataset or from subtitles. For text that Whisper
            wrote itself (--recordings) it mostly finds clips with no speech: skip it with --no_text.
  speaker   the clip's voice fingerprint against the other clips of its own speaker (3 or more needed) and against every
            other speaker in the set. Clearly closer to another speaker (by --voice_margin), or below --min_voice with
            its own = wrong speaker. Different people easily score 0.85 on this fingerprint, so a set with ONE speaker
            can only be checked for very different voices. A speaker whose clips mostly fail is probably several people.
  noise     speech level minus the noise in the pauses, in dB. Studio speech is about 40-60, clear background noise is
            below 25. Only reported, unless you give --min_snr.

Nothing is deleted: --apply only shortens manifest.jsonl (the original stays as manifest.jsonl.bak_clean; copy it back
to undo). Every clip's result is in checks.jsonl. Whisper's results are kept, so a second run is quick.
"""
import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

SR, GAP, WINDOW = 16000, 0.8, 28.0  # Whisper always works on 30 s: short clips share a window, with silence between them


def words_heard(model, items, lang):
    """[(id, 16 kHz audio)] -> {id: text}. Each word goes to the clip whose time it falls in."""
    out, i = {k: [] for k, _ in items}, 0
    while i < len(items):
        parts, spans, t = [], [], 0.0
        while i < len(items):
            k, w = items[i]
            d = len(w) / SR
            if parts and t + d > WINDOW:
                break
            spans.append((k, t, t + d))
            parts += [w, np.zeros(int(GAP * SR), np.float32)]
            t += d + GAP
            i += 1
        segs, _ = model.transcribe(np.concatenate(parts), language=lang.split("-")[0], beam_size=1, condition_on_previous_text=False,
                                   vad_filter=False, word_timestamps=True)
        for s in segs:
            for wd in s.words or []:
                mid = (wd.start + wd.end) / 2
                for k, a, b in spans:
                    if a - GAP / 2 <= mid < b + GAP / 2:
                        out[k].append(wd.word)
                        break
    return {k: "".join(v).strip() for k, v in out.items()}


def error_rate(ref, hyp):
    if not ref:
        return 1.0 if hyp else 0.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def single_word(text, lang):
    return len(text.strip("。！？，、 ")) <= 2 if lang in ("zh", "ja") else len(text.split()) <= 1


def check_text(d, items, audio, a):
    from dacts import text as T
    from dacts.cuda_dlls import expose_torch_dlls
    store = d / "heard.jsonl"
    heard = {}
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            heard[o["id"]] = o["heard"]
    by_lang = defaultdict(list)
    for it in items:
        if it["id"] not in heard and it["id"] in audio and not single_word(it["text"], it["lang"]):
            by_lang[it["lang"]].append(it)
    if by_lang:
        expose_torch_dlls()
        from faster_whisper import WhisperModel
        model = WhisperModel(a.whisper, device=a.device, compute_type="float32" if a.device == "cuda" else "int8")
        with open(store, "a", encoding="utf-8") as f:
            for lang, its in by_lang.items():
                for c in range(0, len(its), 60):
                    got = words_heard(model, [(it["id"], audio[it["id"]]()) for it in its[c:c + 60]], lang)
                    f.writelines(json.dumps({"id": k, "heard": v}, ensure_ascii=False) + "\n" for k, v in got.items())
                    f.flush()
                    heard.update(got)
                    print(f"  text ({lang}): {min(c + 60, len(its))}/{len(its)}", flush=True)

    def letters(t, lang):
        try:
            t = T.to_symbols(t, lang)
        except Exception:  # noqa: BLE001  (text the front-end can't read)
            t = t.lower()
        return [c for c in t if c.isalnum()]
    out = {}
    for it in items:
        if single_word(it["text"], it["lang"]):
            out[it["id"]] = {"text_error": None, "why": "single word"}
        elif it["id"] in heard:
            h = heard[it["id"]]
            e = error_rate(letters(it["text"], it["lang"]), letters(h, it["lang"]))
            out[it["id"]] = {"text_error": round(e, 3), "heard": h,
                             **({"why": "nothing heard" if not h else "other words"} if e > a.max_error or not h else {})}
    return out


def check_speaker(d, items, a):
    f = d / "spkemb.npy"
    if not f.exists():
        print("  speaker: no voice fingerprints (extract_spkemb.py): skipped")
        return {}
    row = {u: i for i, u in enumerate(json.loads((d / "spkemb_ids.json").read_text(encoding="utf-8")))}
    E = np.load(f).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    by = defaultdict(list)
    for it in items:
        if it["id"] in row:
            by[it["spk_name"]].append(it["id"])
    names = [s for s, ids in by.items() if len(ids) >= 3]
    if not names:
        return {}
    M = np.stack([E[[row[u] for u in by[s]]].mean(0) for s in names])
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    out = {}
    for j, spk in enumerate(names):
        ids = by[spk]
        X = E[[row[u] for u in ids]]
        own = (X.sum(0)[None] - X) / (len(ids) - 1)  # (the speaker's other clips, not the clip itself)
        own /= np.linalg.norm(own, axis=1, keepdims=True) + 1e-9
        c = (X * own).sum(1)
        S = X @ M.T
        S[:, j] = -1.0
        near = S.argmax(1)
        bad = 0
        for k, u in enumerate(ids):
            other = float(S[k, near[k]])
            r = {"same_voice": round(float(c[k]), 3)}
            if other - c[k] > a.voice_margin:
                r.update(why="other voice", sounds_like=names[near[k]], other_voice=round(other, 3))
            elif c[k] < a.min_voice:
                r["why"] = "other voice"
            bad += "why" in r
            out[u] = r
        if bad >= 0.5 * len(ids):
            print(f"  speaker: '{spk}' is probably several people ({bad} of {len(ids)} clips disagree)")
    return out


def snr_db(w):
    from dacts.infer import speech_level_db
    n = 2205  # 50 ms at 44.1 kHz
    if len(w) < 4 * n:
        return None
    db = 10 * np.log10((w[: len(w) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    return round(float(speech_level_db(w) - np.percentile(db, 10)), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--clips", help="the clip list the set was made from (default: <dataset>/clips.txt)")
    ap.add_argument("--apply", action="store_true", help="drop the bad clips from manifest.jsonl")
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--no_speaker", action="store_true")
    ap.add_argument("--no_noise", action="store_true")
    ap.add_argument("--max_error", type=float, default=0.5, help="text: share of letters that may differ")
    ap.add_argument("--min_voice", type=float, default=0.5, help="speaker: lowest similarity to the speaker's other clips")
    ap.add_argument("--voice_margin", type=float, default=0.05, help="speaker: how much closer to another speaker is wrong")
    ap.add_argument("--min_snr", type=float, default=None, help="noise: also drop clips below this many dB")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--extra_langs", help="the --json file of tools/add_language.py, for a language you added")
    a = ap.parse_args()
    if a.extra_langs:
        os.environ["GREY_EXTRA_LANGS"] = str(Path(a.extra_langs).resolve())
    import torch
    import torchaudio.functional as AF
    from preprocess import load_audio, read_metadata

    d = Path(a.dataset)
    mf, bak = d / "manifest.jsonl", d / "manifest.jsonl.bak_clean"
    items = [json.loads(x) for x in mf.read_text(encoding="utf-8").splitlines() if x.strip()]
    for it in items:
        it.setdefault("lang", "en")
    rows = {r[0]: r for r in read_metadata(str(a.clips or d / "clips.txt"), "list", "")}
    full = {it["id"]: (lambda r=rows[it["id"]]: load_audio(r[1], r[4], r[5], r[6])) for it in items if it["id"] in rows}
    if len(full) < len(items):
        print(f"  {len(items) - len(full)} clips are not in the clip list: their audio can't be checked")

    def at16k(load):
        return AF.resample(torch.as_tensor(load()), 44100, SR).numpy().astype(np.float32)
    res = {it["id"]: {"id": it["id"], "speaker": it["spk_name"], "text": it["text"], "bad": []} for it in items}

    def add(found):
        for u, r in found.items():
            why = r.pop("why", None)
            res[u].update(r)
            if why:
                res[u]["bad"].append(why)
    if not a.no_text:
        add(check_text(d, items, {u: (lambda f=f: at16k(f)) for u, f in full.items()}, a))
    if not a.no_speaker:
        add(check_speaker(d, items, a))
    if not a.no_noise:
        by = defaultdict(list)
        for it in items:
            v = snr_db(full[it["id"]]().numpy()) if it["id"] in full else None
            if v is not None:
                by[it["spk_name"]].append(v)
                add({it["id"]: {"snr_db": v, **({"why": "noisy"} if a.min_snr is not None and v < a.min_snr else {})}})
        med = sorted((float(np.median(v)), s) for s, v in by.items())
        print("  noise, noisiest speakers first: " + ", ".join(f"{s} {v:.0f} dB" for v, s in med[:10]))

    (d / "checks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res.values()), encoding="utf-8")
    bad = [r for r in res.values() if r["bad"]]
    count = defaultdict(int)
    for r in bad:
        for w in r["bad"]:
            count[w] += 1
    print(f"\n{len(items)} clips, {len(bad)} bad" + (": " + ", ".join(f"{n} {w}" for w, n in count.items()) if bad else ""))
    for r in bad[:8]:
        print(f"  {', '.join(r['bad']):14} {r['speaker']}: {r['text'][:60]}" + (f"  | heard: {r['heard'][:60]}" if r.get("heard") else "")
              + (f"  | sounds like {r['sounds_like']}" if r.get("sounds_like") else ""))
    print(f"every clip's result: {d / 'checks.jsonl'}")
    if not bad:
        return
    if not a.apply:
        print("nothing changed; add --apply to drop them")
        return
    drop = {r["id"] for r in bad}
    if len(drop) == len(items):
        raise SystemExit("every clip looks bad: wrong --lang or clip list? Nothing changed.")
    if not bak.exists():
        shutil.copy(mf, bak)
    lines = [x for x in mf.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x)["id"] not in drop]
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"dropped {len(drop)}, {len(lines)} left (undo: copy {bak.name} back over manifest.jsonl)")


if __name__ == "__main__":
    main()
