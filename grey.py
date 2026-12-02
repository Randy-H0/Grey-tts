"""Grey, the voice model, from the command line: text to speech, voice cloning from a recording, voice to voice.
Everything it writes is marked as AI-generated (a label in the WAV file + an inaudible watermark: dacts/marking.py).

    python grey.py download v16plus                                  # a model -> models/ (python grey.py download --list)
    python grey.py speak "Hello there." -o hello.wav                 # Grey's own voice
    python grey.py speak "Hallo!" --voice lib_lena -o hallo.wav      # a built-in voice (python grey.py voices)
    python grey.py speak "Hi, it's me." --ref me.wav -o me_hi.wav    # your own voice from a recording (10-30 s)
    python grey.py vtv input.wav --voice vctk_p225 -o heron.wav      # the same words and timing, another voice
    python grey.py edit talk.wav "I said twelve, not seven." -o fixed.wav  # change words in a real recording (English)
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
    for name in ("v16plus", "v15plus", "v15xl-343k", "v14xl-beta", "v13xl-v", "smol-v145"):
        if (MODELS / f"{name}.pt").exists():
            return MODELS / f"{name}.pt"
    sys.exit("No model in models/. Get one first:  python grey.py download v16plus")


def load(args):
    import torch
    from dacts.infer import Synthesizer
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = pick_model(args.model)
    print(f"loading {path.name} on {dev}...", flush=True)
    s = Synthesizer.from_checkpoint(path, device=dev)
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
    if a.seed is not None:
        torch.manual_seed(a.seed)
    kw = dict(lang=a.lang, steps=a.steps, guidance=a.guidance, temperature=a.temperature, prompt=prompt)
    if getattr(s, "voice_lang", None) is not None and speaker:
        kw["lang_fix"] = "steer"  # (a voice speaking another language gets that language's accent)
    if a.speed is not None:
        kw["speed"] = a.speed
    if prompt is not None and not a.no_experimental:  # Experimental cloning: no guidance on the noisiest steps + anti-voice
        kw.update(cfg_from=0.2, anti_voice=1.0)
    w = s(a.text, speaker=speaker, **kw)[0]
    if prompt is not None and not a.no_enhance and getattr(s.model, "vtv_in", None) is not None:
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
    p.add_argument("--guidance", type=float, default=3.0)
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
    p = sub.add_parser("voices", parents=[common], help="list a model's built-in voices")
    p.set_defaults(fn=cmd_voices)
    p = sub.add_parser("download", help="download a model from thisvoiceisai.com")
    p.add_argument("name", nargs="?", default="v16plus")
    p.add_argument("--list", action="store_true")
    p.set_defaults(fn=cmd_download)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
