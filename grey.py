"""Grey, the voice model, from the command line: text to speech, voice cloning from a recording, voice to voice,
conversations.
Everything it writes is marked as AI-generated (a label in the WAV file + an inaudible watermark: dacts/marking.py).

    python grey.py download v18-5                                    # a model -> models/ (python grey.py download --list)
    python grey.py speak "Hello there." -o hello.wav                 # Grey's own voice
    python grey.py speak "Hallo!" --voice lib_lena -o hallo.wav      # a built-in voice (python grey.py voices)
    python grey.py speak "Hi, it's me." --ref me.wav -o me_hi.wav    # your own voice from a recording (10-30 s)
    python grey.py vtv input.wav --voice vctk_p225 -o heron.wav      # the same words and timing, another voice
    python grey.py edit talk.wav "I said twelve, not seven." -o fixed.wav  # change words in a real recording (English)
    python grey.py dialogue script.txt --voice-a expresso_ex01 --voice-b expresso_ex02 -o talk.wav  # a conversation (v18.5, English)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"


def pick_model(arg):
    if arg:
        p = Path(arg)
        return p if p.exists() else MODELS / (arg if arg.endswith(".pt") else f"{arg}.pt")
    for name in ("v18.5", "v18", "v16plus", "v15plus", "v15xl-343k", "v14xl-beta", "v13xl-v", "smol-v145"):
        if (MODELS / f"{name}.pt").exists():
            return MODELS / f"{name}.pt"
    sys.exit("No model in models/. Get one first:  python grey.py download v18-5")


def load(args):
    import torch
    from dacts.infer import Synthesizer
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = pick_model(args.model)
    print(f"loading {path.name} on {dev}...", flush=True)
    s = Synthesizer.from_checkpoint(path, device=dev)
    try:  # (trained voices carry a clip of their own audio: served as trained voice + clip, like the website does)
        s.voice_clips = torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("voice_clips") or {}
    except Exception:  # noqa: BLE001
        s.voice_clips = {}
    lib = MODELS / "library_voices.pt"  # (the made-up voices: Lena, Jonas, Daan -- rows made for each model file)
    if lib.exists():
        d = torch.load(lib, map_location="cpu", weights_only=True)
        for vid, vec in (d["vectors"].get(path.name) or {}).items():
            s.set_voice(vid, vec)
    return s, dev


def reference(s, dev, ref, ref_text=None, lang=None):
    """A recording -> a voice (its table row) + the stretch Grey continues from (the prompt)."""
    import torch
    from dacts.spkemb import load_reference
    wav = load_reference(str(ref), 44100)
    s.add_voice("ref", wav)
    if ref_text:
        return s.make_prompt(wav[: int(20 * 44100)], ref_text, lang=lang)
    try:
        from dacts.auto_prompt import auto_prompt
        p = auto_prompt(s, wav if torch.is_tensor(wav) else torch.as_tensor(wav), dev)
        if p is None:
            print("(no clear speech found in the reference for a prompt: using the voice only)")
        return p
    except Exception as e:  # noqa: BLE001 (no speech recognizer installed: the voice alone still works)
        print(f"(couldn't transcribe the reference: {e}; pass --ref-text for a closer match)")
        return None


def cmd_speak(a):
    import torch
    from dacts.marking import write_ai_wav
    s, dev = load(a)
    prompt = reference(s, dev, a.ref, a.ref_text, None if a.lang == "auto" else a.lang) if a.ref else None
    speaker = "ref" if a.ref else (a.voice if a.voice else None)
    clip = getattr(s, "voice_clips", {}).get(speaker) if speaker and not a.ref else None
    if clip is not None:  # a voice trained into this model: its own row + its clip (closer than either alone)
        prompt = {"latents": clip["latents"].float(), "text": clip["text"], "lang": clip.get("lang") or "en"}
    if a.seed is not None:
        torch.manual_seed(a.seed)
    trained = clip is not None  # (a voice from finetune.py already is that voice: the pushes for quick clones overshoot it;
    # voice match on 3 voices 0.59 -> 0.74 without them)
    kw = dict(lang=a.lang, steps=a.steps, guidance=a.guidance or (2.0 if trained else 3.0), temperature=a.temperature, prompt=prompt)
    if getattr(s, "voice_lang", None) is not None and speaker:
        kw["lang_fix"] = "steer"  # (a voice speaking another language gets that language's accent)
    if a.speed is not None:
        kw["speed"] = a.speed
    if prompt is not None and not a.no_experimental:  # Experimental cloning: no guidance on the noisiest steps + anti-voice
        kw.update(cfg_from=0.2, **({} if trained else {"anti_voice": 1.0}))
    w = s(a.text, speaker=speaker, **kw)[0]
    if prompt is not None and a.ref and not a.no_enhance and getattr(s.model, "vtv_in", None) is not None:
        # Enhance voice: the take through voice to voice once more, toward the recording (Seed-TTS EN voice match 0.65 -> 0.68)
        import dacts.text as T
        lang = a.lang if a.lang != "auto" else T.detect_lang(a.text)
        print("enhancing the voice (second pass)...", flush=True)
        w = s.convert(torch.as_tensor(w), speaker="ref", prompt=prompt, lang=lang, steps=8, guidance=2.0,
                      max_seconds=len(w) / 44100 + 1.0)
    write_ai_wav(a.out, w, 44100)
    print(f"wrote {a.out} ({len(w) / 44100:.1f} s, marked as AI-generated)")


def cmd_vtv(a):
    import soundfile as sf
    import torch
    from dacts.marking import write_ai_wav
    s, dev = load(a)
    if getattr(s.model, "vtv_in", None) is None:
        sys.exit("This model has no voice to voice: use Grey v14.5 or newer")
    prompt = reference(s, dev, a.ref, None) if a.ref else None
    w, sr = sf.read(a.input, dtype="float32", always_2d=True)
    import torchaudio.functional as AF
    src = AF.resample(torch.as_tensor(w.mean(1)), sr, 44100) if sr != 44100 else torch.as_tensor(w.mean(1))
    if a.seed is not None:
        torch.manual_seed(a.seed)
    target = "ref" if a.ref else a.voice
    lang = a.lang if a.lang != "auto" else ((getattr(s, "speaker_langs", None) or {}).get(target) or "en")  # (the target voice's own)
    out = s.convert(src, speaker=target, prompt=prompt, lang=lang, steps=a.steps)
    write_ai_wav(a.out, out, 44100)
    print(f"wrote {a.out} (marked as AI-generated)")


def cmd_edit(a):
    """Speech editing (dacts/edit.py): the recording's words become `text`; only a short phrase around each change is
    made again, in the recording's own voice, the rest stays the recording."""
    from dacts.edit import edit_speech
    from dacts.marking import write_ai_wav
    s, dev = load(a)
    out, info = edit_speech(s, a.input, a.text, old_text=a.old_text, seed=a.seed or 0, device=dev)
    for e in info["edits"]:
        print(f"  {e['old'] or '(inserted)'} -> {e['new']}")
    if not info["edits"]:
        print(f"nothing to change: the recording already says \"{info['old_text']}\"")
    write_ai_wav(a.out, out, 44100)
    print(f"wrote {a.out} (marked as AI-edited)")


def cmd_dialogue(a):
    """Grey Dialogue (Grey v18.5 and newer, dacts/dialogue_gen.py): a script of turns -- lines like "A: Hi there." /
    "B: Hello." (C for a third talker) -- said as one conversation in a single pass: the model plans who speaks when,
    each talker hears the others (their own row, on one shared clock), the mix pans them apart."""
    import re
    import torch
    from dacts import dialogue_gen as DG
    from dacts.marking import write_ai_wav
    src = Path(a.script)
    text = src.read_text(encoding="utf-8") if src.is_file() else a.script.replace("\\n", "\n")
    lines = [(m.group(1).upper(), " ".join(m.group(2).split())) for m in
             (re.match(r"\s*([ABCabc])\s*[:\-]\s*(.+)", ln) for ln in text.splitlines()) if m]
    who = sorted({w for w, _ in lines})
    if len(lines) < 2 or len(who) < 2:
        sys.exit('A conversation needs at least two lines for two talkers, written like:  A: Hi there.  /  B: Hello.')
    s, dev = load(a)
    if getattr(s.model, "dialogue_rm", None) is None:
        sys.exit("This model can't make conversations: use Grey v18.5 or newer (python grey.py download v18-5)")
    voices = {}
    rf = ROOT / "configs" / "dialogue_refs.pt"  # (built-in voices' own clips: tools/make_dialogue_refs.py)
    refs = torch.load(rf, map_location="cpu", weights_only=True) if rf.exists() else {}
    for w in who:
        ref, vid = getattr(a, f"ref_{w.lower()}"), getattr(a, f"voice_{w.lower()}")
        if ref:  # a recording: its voice + its own words as the lead-in each talker continues from
            p = reference(s, dev, ref, None, "en")
            d = {"vector": s.model.global_cond.spk.weight[s.speakers["ref"]].detach().float().clone()}
            if p is not None:
                d.update(ref=p["latents"].float(), prompt=(p["latents"].float(), p["text"], p.get("lang") or "en"))
            voices[w] = d
        elif vid:
            if vid not in s.speakers:
                sys.exit(f"No built-in voice {vid!r}: python grey.py voices")
            voices[w] = {"speaker": s.speakers[vid]}
            r_ = refs.get(vid)  # (a built-in voice's own clip, as a recording brings one: closer voices)
            if r_ is not None:
                lat = r_["latents"].float()
                voices[w].update(ref=lat, prompt=(lat, r_["text"], r_.get("lang") or "en"))
        else:
            sys.exit(f"Pick a voice for talker {w}: --voice-{w.lower()} ID (python grey.py voices) or --ref-{w.lower()} recording.wav")
    r = DG.generate(s, lines, voices, pace=a.pace, seed=1 if a.seed is None else a.seed, steps=a.steps,
                    max_seconds=a.max_seconds, log=print)
    write_ai_wav(a.out, r["mix"], 44100)
    for t in r["turns"]:
        print(f"  {t['start']:6.2f}-{t['end']:6.2f} s  {t['who']}: {t['text']}")
    if a.stems:
        stem = Path(a.out)
        for w, x in r["stems"].items():
            write_ai_wav(stem.with_name(f"{stem.stem}_{w}{stem.suffix or '.wav'}"), x, 44100)
    print(f"wrote {a.out} ({r['seconds']:.1f} s, made in {r['gen_seconds']:.0f} s, marked as AI-generated)")


def cmd_voices(a):
    s, _ = load(a)
    names = sorted(k for k in s.speakers if not str(k).startswith(("spare", "_")))
    print(f"{len(names)} voices:", ", ".join(names))


def cmd_download(a):
    import download_model
    download_model.main(a.name, a.list)


def main():
    ap = argparse.ArgumentParser(description="Grey voice model: text to speech, voice cloning, voice to voice")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", help="a model file or name in models/ (default: the newest you have)")
    common.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
    common.add_argument("--voice", help="a built-in voice id (see: grey.py voices)")
    common.add_argument("--ref", help="a recording of the voice to use (10-30 s of one person; only voices you may use)")
    common.add_argument("--lang", default="auto", help="en, de, nl, fr, es, pl, uk, ja, zh, ko or auto")
    common.add_argument("--steps", type=int, default=8)
    common.add_argument("--seed", type=int)
    common.add_argument("-o", "--out", default="grey.wav")
    p = sub.add_parser("speak", parents=[common], help="text to speech")
    p.add_argument("text")
    p.add_argument("--ref-text", help="what the reference recording says (else transcribed automatically)")
    p.add_argument("--guidance", type=float, default=None, help="default 3 (2 for a voice trained with finetune.py)")
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--speed", type=float, help="0 slow .. 1 fast")
    p.add_argument("--no-enhance", action="store_true", help="with --ref: skip Enhance voice (the second pass: about half the time)")
    p.add_argument("--no-experimental", action="store_true", help="with --ref: skip Experimental cloning (steadier, a bit less close)")
    p.set_defaults(fn=cmd_speak)
    p = sub.add_parser("vtv", parents=[common], help="voice to voice: a recording said again in another voice")
    p.add_argument("input")
    p.set_defaults(fn=cmd_vtv)
    p = sub.add_parser("edit", parents=[common], help="speech editing: change words in a real recording (English)")
    p.add_argument("input", help="the recording (only your own, or with the speaker's permission)")
    p.add_argument("text", help="what it should say: the whole new sentence")
    p.add_argument("--old-text", help="what it says now (else transcribed with Whisper)")
    p.set_defaults(fn=cmd_edit)
    p = sub.add_parser("dialogue", parents=[common], help="a conversation between two or three voices (Grey v18.5, English)")
    p.add_argument("script", help='a text file (or the text itself) with lines like "A: Hi there." / "B: Hello."')
    for w in "abc":
        p.add_argument(f"--voice-{w}", help=f"talker {w.upper()}: a built-in voice id")
        p.add_argument(f"--ref-{w}", help=f"talker {w.upper()}: a recording of the voice (10-30 s; only voices you may use)")
    p.add_argument("--pace", choices=["snappy", "natural"], default="snappy",
                   help="snappy: short pauses between turns (default); natural: as Grey learned them")
    p.add_argument("--stems", action="store_true", help="also write one file per talker (<out>_A.wav ...)")
    p.add_argument("--max-seconds", type=float, default=120.0, help="refuse scripts that would run longer")
    p.set_defaults(fn=cmd_dialogue)
    p = sub.add_parser("voices", parents=[common], help="list a model's built-in voices")
    p.set_defaults(fn=cmd_voices)
    p = sub.add_parser("download", help="download a model from thisvoiceisai.com")
    p.add_argument("name", nargs="?", default="v18-5")
    p.add_argument("--list", action="store_true")
    p.set_defaults(fn=cmd_download)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
