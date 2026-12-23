"""Live voice (Grey Studio, 2026-11-30, you: "can you make a realtime voice changer with grey for studio?"): voice to voice
as a stream -- speak into a microphone and hear yourself in a library voice or one of your own voices, ~0.3 s later.

How (measured in tools/live_vtv_bench.py, notes: evals/live_vtv/): Grey's own voice to voice (Synthesizer.convert) run as a
CONTINUATION. Every tick, the newest stretch of the microphone (history + hop + lookahead + a little extra) goes through
the fast encoder -> fast codec -> ContentVec (content) + ContourNet (pitch / voicing / loudness), as convert reads a clip;
the decoder then makes `hop + look` new frames with [the voice's reference + the frames already sent out] as its prompt,
exactly as cloning continues a reference. Only the first `hop` frames are kept; the lookahead ones are made again next
tick, with more of the future heard (without lookahead: 24 % word errors). So the chunks join up by themselves.
- Library voices / Grey's own voice get a reference of their own first: one short take in that voice (anchor). Without
  it they drifted while streaming (voice match 0.30-0.50 -> 0.65-0.68 with it, convert on a whole clip: 0.64).
- The sampling loop is one CUDA graph per size (no torch.compile: Grey Studio has no Triton), the decoder's weights in
  bf16: ~290 -> ~50-100 ms per tick on an RTX 4090.
- Every chunk sent out carries the inaudible AudioSeal watermark, as every Grey file does (AI Act art. 50; you
  2026-11-30: "just send watermarked chunks").

    eng = LiveEngine(synth, prompt=voice_latents or None, speaker="vctk_p225" or None, preset="balanced")
    eng.push(mic_44k)            # any amount of float32 audio at 44.1 kHz
    out = eng.step()             # -> one hop of converted audio (float32, 44.1 kHz) or None when more input is needed
"""
import copy
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SR = 44100
FR = 882  # samples per 50 Hz latent frame at 44.1 kHz (the fast codec's hop x 2)
ROOT = Path(__file__).resolve().parents[1]

# hop / lookahead in frames (20 ms each), sampler, how much of the reference stays in front (seconds)
PRESETS = {
    "fast": dict(hop=5, look=5, steps=4, solver="euler", prefix_s=3.0),         # ~0.3 s  (RTX 4090: ~70 ms per 100 ms hop)
    "balanced": dict(hop=7, look=5, steps=4, solver="midpoint", prefix_s=3.0),  # ~0.4 s  (~110 ms per 140 ms hop)
    "quality": dict(hop=10, look=5, steps=4, solver="midpoint", prefix_s=8.0),  # ~0.45 s (~115 ms per 200 ms), closest voice
}
HIST = 50       # frames already sent out that stay in the prompt (1 s)
EXTRA = 25      # extra input frames on the left for the encoders' context
LEFT_CTX = 25   # frames of left context for the codec
XFADE = 64      # samples of crossfade between chunks (only the codec's join)
ANCHOR_LINES = {
    "en": "I was thinking we could take the long way home tonight, if you want to. There's a little place by the river that stays open late.",
    "nl": "Ik dacht dat we vanavond de lange weg naar huis konden nemen, als je wilt. Er is een klein plekje bij de rivier dat laat open is.",
    "de": "Ich dachte, wir könnten heute Abend den langen Weg nach Hause nehmen, wenn du willst. Am Fluss gibt es ein kleines Lokal, das lange offen hat.",
    "es": "Estaba pensando que esta noche podríamos volver a casa por el camino largo, si quieres. Hay un sitio junto al río que abre hasta tarde.",
    "fr": "Je me disais qu'on pourrait rentrer par le long chemin ce soir, si tu veux. Il y a un petit endroit près de la rivière qui ferme tard.",
    "pl": "Pomyślałem, że moglibyśmy dziś wieczorem wrócić do domu dłuższą drogą, jeśli chcesz. Przy rzece jest małe miejsce otwarte do późna.",
}


def fast_encoder_path() -> Path:
    for n in ("kvae-encoder.pt", "kvae-encoder-v1.pt"):  # (Grey Studio ships it as kvae-encoder.pt; the same file)
        if (ROOT / "models" / n).exists():
            return ROOT / "models" / n
    raise FileNotFoundError("Live voice needs models/kvae-encoder.pt (the fast encoder)")


_ENC = {}


def fast_encoder(device):
    k = str(device)
    if k not in _ENC:
        from .fast_encoder import FastEncoder
        _ENC[k] = FastEncoder.load(fast_encoder_path(), device)
    return _ENC[k]


def level_db(w):
    """active speech level (dB) of a short stretch: the loudest 512-sample frames' power mean (infer.speech_level_db)."""
    from .infer import speech_level_db
    return speech_level_db(np.asarray(w, np.float32))


class LiveMarker:
    """AudioSeal's watermark (dacts.marking: the 16-bit generator, at 16 kHz) on a stream: each chunk is marked with the
    last ~0.5 s before it as context and only its own part is added, so the mark runs on across the joins."""

    CTX = int(0.5 * SR)

    def __init__(self, device):
        from . import marking
        marking.watermark(np.zeros(1600, np.float32))  # (loads the generator once; None if AudioSeal can't load)
        gen = marking._WM["gen"]
        self.gen = None if gen is None else copy.deepcopy(gen).to(device).eval()
        self.dev = device
        self.prev = np.zeros(0, np.float32)
        import torchaudio.transforms as AT
        self.down = AT.Resample(SR, 16000).to(device)
        self.up = AT.Resample(16000, SR).to(device)

    @property
    def ok(self):
        return self.gen is not None

    @torch.no_grad()
    def __call__(self, chunk):
        if self.gen is None:
            return chunk
        x = np.concatenate([self.prev, chunk])
        self.prev = x[-self.CTX:]
        t = torch.from_numpy(x).to(self.dev)[None, None]
        wm = self.up(self.gen.get_watermark(self.down(t), 16000))[0, 0]
        n = len(chunk)
        wm = wm[: len(x)]
        if wm.shape[0] < len(x):
            wm = F.pad(wm, (0, len(x) - wm.shape[0]))
        return np.clip(chunk + wm[-n:].float().cpu().numpy(), -1.0, 1.0).astype(np.float32)


class LiveEngine:
    def __init__(self, synth, prompt=None, speaker=None, lang="en", preset="balanced", pitch="auto", mark=True,
                 guidance=2.0, temperature=0.85, anchor_seed=0, voice_lang=None):
        """lang: the language you speak (the model's language input); voice_lang: a learned voice's own (its anchor take)."""
        from .contour import load_contour
        from .model import patch_contour
        from .vtv import ContentFeatures, precast_
        self.s, self.m, self.dev = synth, synth.model, synth.device
        if not str(self.dev).startswith("cuda") or not next(self.m.parameters()).is_cuda:
            raise ValueError("Live voice needs an NVIDIA graphics card")
        if getattr(self.m, "vtv_in", None) is None:
            raise ValueError("this model can't do voice to voice")
        if getattr(self.m.cfg, "patch", 1) != 1:
            raise ValueError("Live voice needs a v14.5 or newer model")
        if getattr(synth, "_vtv", None) is None:
            synth._vtv = ContentFeatures(self.dev)
        if getattr(synth, "_contour", None) is None:
            synth._contour = load_contour(self.m.cfg.contour_path, self.dev)
        self.cf, self.cn, self.pcont = synth._vtv, synth._contour, patch_contour
        self.enc = fast_encoder(self.dev)
        p = dict(PRESETS[preset] if isinstance(preset, str) else preset)
        self.hop, self.look, self.steps, self.solver = p["hop"], p["look"], p["steps"], p["solver"]
        self.prefix = int(p["prefix_s"] * 50)
        self.guidance, self.temp = guidance, temperature
        self.pitch = pitch
        self.lock = threading.Lock()
        self.times = []  # seconds per tick (the page shows the delay)
        # the decoder + vtv_in as bf16 copies when the model is in fp32 (autocast would cast every weight every call)
        dt = next(self.m.decoder.parameters()).dtype
        if dt == torch.float32:
            self.dec = precast_(copy.deepcopy(self.m.decoder), torch.bfloat16).eval()
            self.vin = precast_(copy.deepcopy(self.m.vtv_in), torch.bfloat16).eval()
        else:
            self.dec, self.vin = self.m.decoder, self.m.vtv_in
        # the voice: a learned voice's row and / or a reference (a voice file's prompt, else a take in that voice)
        spk = None
        if speaker is not None:
            sid = synth.speakers[speaker] if isinstance(speaker, str) else int(speaker)
            spk = torch.full((1,), sid, device=self.dev)
        lng = None
        if getattr(self.m.cfg, "use_lang", False) and lang:
            lng = torch.tensor([synth._lang_id(lang)], device=self.dev)
        lab = {}
        if getattr(self.m.cfg, "use_clean", False):
            lab["clean"] = torch.ones(1, device=self.dev)
        if getattr(self.m.global_cond, "guid", None) is not None:  # (Smol-style models: guidance baked in, one pass)
            lab["guid"] = torch.full((1,), float(guidance), device=self.dev)
            self.guidance = 1.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.g = self.m.global_cond(spk, None, None, None, lng, **lab)
        if prompt is None:
            prompt = self._anchor(speaker, voice_lang or lang, anchor_seed)
        zp = (prompt["latents"] if isinstance(prompt, dict) else prompt).float().to(self.dev)
        self.zp0 = zp.clone()  # (the reference as given: Pitch re-pitches a copy of it)
        self.rmem = None
        self._set_reference(zp)
        k = self.pr[2] if len(self.pr[2]) == len(zp) else self._features_lat(zp)[1]
        voiced = torch.sigmoid(k[:, 1]) > 0.5
        self.tgt_st = float(k[voiced, 0].median()) if int(voiced.sum()) >= 10 else None  # the voice's own pitch (st re 100 Hz)
        self.offset = 0.0 if pitch in (None, "auto") else float(pitch)  # semitones from the voice's own pitch (Pitch)
        self.ref_offset = 0.0     # what the reference is re-pitched by right now
        self._repitch = None      # (a re-pitch running in the background)
        if self.offset:
            self._apply_offset(self.offset)
        # accent (you 2026-11-30: "an optional accent thing where it gets rid of the accent"): convert's accent blend, live --
        # the conditional velocity moves from the recording's (your pronunciation) toward a text-to-speech pass of your words
        # in the target voice, on frames whose words are known (set_text: AccentTrack, dacts/live.py). 0 = off.
        self.accent = 0.0
        self.cdim = self.m.cfg.token_dim + self.m.cfg.enc_dim
        R = self.TTS_RING = 3000
        self.tts_ring = torch.zeros(R, self.cdim, device=self.dev)
        self.tts_stamp = np.full(R, -1, np.int64)
        self.g_tts = None if self.g is None else self.g.clone()  # (the text pass's global condition; set_text may update it)
        self.acc_t = torch.zeros(1, device=self.dev)  # (the strength inside the graphs: changed without a new capture)
        self.on1 = torch.ones(1, device=self.dev)
        self.on2 = torch.tensor([1.0, 0.0], device=self.dev)
        self.on3 = torch.tensor([1.0, 1.0, 0.0], device=self.dev)
        self.mark = LiveMarker(self.dev) if mark else None
        self._graphs, self._pool = {}, None
        self.track = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.qlock = getattr(self, "qlock", None) or threading.Lock()
        with self.qlock:
            self.queue, self.queued = [], 0
        with self.lock:
            self.buf = np.zeros(0, np.float32)  # input audio; buf[0] is absolute sample self.base
            self.base = 0
            self.start = 0          # first frame of the current stream (after a reset / a skip)
            self.done = 0           # frames sent out so far (absolute)
            self.out_lat = None     # the last frames sent out (normalized latents), out_lat[-1] = frame done - 1
            self.tail = None
            self.gain = None        # input gain (speech to -20 dB, as the encoder's training data)
            self.out_gain = 1.0
            self.lim = 1.0
            self.gate = 0.0
            self.src_st = []        # the speaker's voiced pitch (st re 100 Hz), for auto pitch
            self.auto_shift = 0.0   # your range moved into the voice's (always on)
            self.shift = self.offset
            self.skipped = 0

    def push(self, x):
        """microphone audio in: queued without waiting for a tick (a busy engine used to starve the socket's reader, so
        falling behind went unnoticed); taken into the buffer by the next tick / check."""
        x = np.asarray(x, np.float32)
        with self.qlock:
            self.queue.append(x)
            self.queued += len(x)

    def _drain(self):
        with self.qlock:
            q, self.queue, n = self.queue, [], self.queued
            self.queued = 0
        if q:
            self.buf = np.concatenate([self.buf] + q)
            keep = 8 * SR  # (8 s for the input level; the window needs ~1.8 s)
            if len(self.buf) > keep:
                cut = len(self.buf) - keep
                self.buf, self.base = self.buf[cut:], self.base + cut

    def available(self):
        return (self.base + len(self.buf) + self.queued) // FR  # whole frames heard so far (absolute)

    def lag_frames(self):
        return self.available() - (self.done + self.hop + self.look)

    ACC_WAIT = 75  # frames (1.5 s): with accent on, how long a hop may wait for its words before it goes without them

    def ready(self):
        """a hop can be made now: its audio is in, and (accent on) its words are transcribed -- or have waited long enough."""
        lag = self.lag_frames()
        if lag < 0:
            return False
        t = self.track
        if self.accent > 0 and t is not None and t.is_alive() and t.loaded and lag < self.ACC_WAIT:
            return t.committed >= self.done + self.hop
        return True

    # ------------------------------------------------------------------ one hop
    @torch.no_grad()
    def step(self):
        """one hop of output (float32 at 44.1 kHz), or None while more input is needed. Falls behind by more than ~3 hops
        (a slow card, a take made meanwhile): the stream jumps to the present and starts a new history."""
        with self.lock:
            if not self.ready():
                return None
            if self.lag_frames() > 3 * self.hop + 25 + (self.ACC_WAIT if self.accent > 0 and self.track is not None else 0):
                self.skipped += 1
                self.start = self.done = self.available() - self.hop - self.look
                self.out_lat, self.tail = None, None
            self._drain()
            t0 = time.perf_counter()
            out = self._tick()
            self.times = (self.times + [time.perf_counter() - t0])[-50:]
            return out

    def _tick(self):
        H, L = self.hop, self.look
        end = self.done + H + L
        h0 = max(self.start, self.done - HIST)
        w0 = max(self.start, h0 - EXTRA, self.base // FR + (1 if self.base % FR else 0))
        w = self.buf[w0 * FR - self.base: end * FR - self.base]
        self._level(w[-(H + L) * FR:])
        x = w * self.gain
        z = self._encode(x)[: end - w0]
        content = self.cf.from_latents(self.s.latent.denormalize(z[None])[0].T, end - w0)
        contour = self.pcont(self.cn, z[None], 1)[0].clone()
        new = slice(self.done - w0, None)
        self._auto_pitch(contour[new])
        contour[:, 0] += self.shift
        a = h0 - w0
        hist = slice(a, self.done - w0)
        pl, pc, pk = [self.pr[0]], [self.pr[1]], [self.pr[2]]
        if self.done > h0 and self.out_lat is not None:
            pl.append(self.out_lat[-(self.done - h0):]); pc.append(content[hist]); pk.append(contour[hist])
        prompt = (torch.cat(pl), torch.cat(pc), torch.cat(pk))
        acc = None
        if self.accent > 0 and self.g_tts is not None:
            nh = len(pl[1]) if len(pl) > 1 else 0
            frames = np.arange(self.done - nh, end)
            acc = self._tts_for(frames, len(self.pr[0]))
        znew = self._generate(content[new], contour[new], prompt, acc)  # (H + L, 64)
        self.out_lat = (znew[:H] if self.out_lat is None else torch.cat([self.out_lat, znew[:H]]))[-(HIST + LEFT_CTX):]
        # audio: [left context | the hop | lookahead] through the fast codec, the hop's samples kept
        lc = min(len(self.out_lat) - H, LEFT_CTX, self.done - self.start)
        zz = torch.cat([self.out_lat[len(self.out_lat) - H - lc:], znew[H:]])
        aud = self.cf.codec(self.s.latent.denormalize(zz[None].float()).transpose(1, 2))[0].float().cpu().numpy()
        seg = aud[lc * FR: (lc + H) * FR + XFADE].copy()
        if len(seg) < H * FR + XFADE:
            seg = np.pad(seg, (0, H * FR + XFADE - len(seg)))
        if self.tail is not None:
            r = np.linspace(0, 1, XFADE, dtype=np.float32)
            seg[:XFADE] = self.tail * (1 - r) + seg[:XFADE] * r
        self.tail = seg[-XFADE:].copy()
        y = seg[: H * FR]
        y = self._output_level(y, x[-(H + L) * FR: -L * FR if L else None])
        self.done += H
        return self.mark(y) if self.mark is not None else y

    # ------------------------------------------------------------------ pieces
    def _level(self, w_new):
        """input gain: speech at -20 dB (the encoders' training level), from the last 8 s of speech; it only moves
        while you speak (silence would be blown up to noise), and slowly."""
        if np.abs(w_new).max() < 1e-3 or level_db(w_new) < -55:
            if self.gain is None:
                self.gain = 1.0
            return
        tgt = float(np.clip(10 ** ((-20.0 - level_db(self.buf[-8 * SR:])) / 20), 0.1, 30.0))
        self.gain = tgt if self.gain in (None, 1.0) and not self.src_st else self.gain * 0.85 + tgt * 0.15

    def _encode(self, x):
        import torchaudio.functional as AF
        from .infer import limit
        x48 = AF.resample(torch.from_numpy(limit(x)).to(self.dev), SR, 48000)
        return self.s.latent.encode(self.enc(x48[None]).float())[0]

    @torch.no_grad()
    def _features_lat(self, z):
        raw = self.s.latent.denormalize(z[None])[0].T
        return self.cf.from_latents(raw, z.shape[0]), self.pcont(self.cn, z[None], 1)[0]

    def _auto_pitch(self, k_new):
        """your pitch line moved by the Pitch offset. The output keeps the reference's own pitch (that is what the model
        follows: measured 11-30, the pitch line alone moved it +-0.5 st for +-6), so Pitch re-pitches the reference
        (set_pitch); moving the line by your range vs the voice's as convert(transpose="auto") does made voices come out
        ~5 st too low here, so it isn't done."""
        v = torch.sigmoid(k_new[: self.hop, 1]) > 0.5
        if int(v.sum()):
            self.src_st = (self.src_st + k_new[: self.hop][v, 0].tolist())[-1000:]
        self.shift = self.offset

    # ------------------------------------------------------------------ the reference (and Pitch)
    def _set_reference(self, zp):
        """the in-context prefix (latents + content + contour) and the reference memory from reference latents zp. Later
        calls write into the same tensors (the CUDA graphs read them where they are); zp is cut / padded to the first's length."""
        if hasattr(self, "_ref_len"):
            n = self._ref_len
            zp = zp[:n] if len(zp) >= n else torch.cat([zp, zp[-1:].expand(n - len(zp), -1)])
        else:
            self._ref_len = len(zp)
        c, k = self._features_lat(zp)
        q = min(self.prefix, len(zp))
        pr = (zp[-q:].clone(), c[-q:].clone(), k[-q:].clone())  # (own memory: later re-pitches are written into these)
        rm = None
        if getattr(self.m, "ref_enc", None) is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                rm = self.m.ref_memory(zp[None], torch.ones(1, len(zp), dtype=torch.bool, device=self.dev))[:2]
        with self.lock:
            if getattr(self, "pr", None) is None:
                self.pr = pr
                if rm is not None:
                    self.rmem, self.rmask = rm
            else:
                for a, b in zip(self.pr, pr):
                    a.copy_(b)
                if rm is not None:
                    self.rmem.copy_(rm[0])

    @torch.no_grad()
    def _apply_offset(self, st):
        """the reference re-pitched by `st` semitones (WORLD, formants kept: dacts.sing.impose) and read again."""
        from . import sing
        if abs(st) < 0.25:
            zp = self.zp0
        else:
            a = self.cf.codec(self.s.latent.denormalize(self.zp0[None]).transpose(1, 2))[0].float().cpu().numpy()
            f0 = sing.f0_of(a, SR, self.dev, refine=False)
            a2 = sing.impose(a, SR, f0 * 2 ** (st / 12), self.dev, strength=1.0).astype(np.float32)
            zp = self.s.make_prompt(torch.from_numpy(a2), "", max_seconds=len(a2) / SR + 1.0)["latents"].float().to(self.dev)
        self._set_reference(zp)
        self.ref_offset = st

    def set_pitch(self, st):
        """Pitch: semitones from the voice's own pitch. The reference is re-pitched in the background (~1-2 s); the stream
        keeps going meanwhile and moves over when it's ready."""
        st = 0.0 if st in (None, "auto") else float(np.clip(float(st), -12, 12))
        self.offset = st
        if self._repitch is not None and self._repitch.is_alive():
            return  # (the running one picks up the newest value when it finishes)

        def work():
            while abs(self.ref_offset - self.offset) >= 0.25:
                try:
                    self._apply_offset(self.offset)
                except Exception as ex:  # noqa: BLE001
                    print(f"live: re-pitch failed ({ex!r})", flush=True)
                    break
        self._repitch = threading.Thread(target=work, daemon=True, name="live-repitch")
        self._repitch.start()

    def _output_level(self, y, x_in):
        """the voice at a steady level (speech ~-20 dB, the gain moves slowly) and a gate: when you're quiet, it is too."""
        quiet = np.abs(x_in).max() < 1e-3 or level_db(x_in) < -45  # (x_in: the input at the encoders' level, -20 dB speech)
        g_to = 0.0 if quiet else 1.0
        if not quiet and np.abs(y).max() > 1e-4:
            want = float(np.clip(10 ** ((-20.0 - level_db(y)) / 20), 0.3, 30.0))
            self.out_gain = self.out_gain * 0.8 + want * 0.2
        ramp = np.linspace(self.gate, g_to * 0.7 + self.gate * 0.3 if g_to < self.gate else g_to, len(y), dtype=np.float32)
        self.gate = float(ramp[-1])
        y = y * ramp * self.out_gain
        # a limiter: the gain glides down within the chunk when it would peak over 0.89, and back up slowly
        pk = float(np.abs(y).max())
        lim = min(1.0, 0.89 / pk) if pk > 0 else 1.0
        new = lim if lim < self.lim else self.lim + 0.15 * (1.0 - self.lim)
        y = y * np.linspace(self.lim, new, len(y), dtype=np.float32)
        self.lim = new
        return np.clip(y, -0.99, 0.99)

    # ------------------------------------------------------------------ the model: one CUDA graph per size
    def warm_up(self, progress=None, accent=True):
        """build every graph the stream will need (the history grows by a hop per tick up to HIST frames)."""
        # (accent's graphs too, now: captured later they collided with the transcriber's GPU work -- a capture allows no
        # other work on the card meanwhile)
        sizes = sorted({min(HIST, k * self.hop) for k in range(0, HIST // self.hop + 2)})
        todo = [(h, acc) for acc in ((False, True) if accent and self.g_tts is not None else (False,)) for h in sizes]
        with self.lock:
            for i, (h, acc) in enumerate(todo):
                tp = len(self.pr[0]) + h
                self._graph(tp + self.hop + self.look, tp, acc)
                if progress:
                    progress(i + 1, len(todo))

    def set_text(self, f0, cond, g=None):
        """aligned text conditioning (frames, cdim) for absolute frames f0.. (AccentTrack), + the text pass's g."""
        R = self.TTS_RING
        idx = np.arange(f0, f0 + len(cond))
        with self.lock:
            self.tts_ring[torch.as_tensor(idx % R, device=self.dev)] = cond.to(self.tts_ring.dtype)
            self.tts_stamp[idx % R] = idx
            if g is not None and self.g_tts is not None:
                self.g_tts.copy_(g.to(self.g_tts.dtype).view_as(self.g_tts))

    def text_until(self):
        """the first frame from `done` on without text conditioning (how far the transcript has got)."""
        R, f = self.TTS_RING, self.done
        while f < self.done + R and self.tts_stamp[f % R] == f:
            f += 1
        return f

    def _tts_for(self, frames, n_prefix):
        """(n_prefix + len(frames), cdim) text conditioning + (n, 1) mask (1 where it's known)."""
        R = self.TTS_RING
        ok = self.tts_stamp[frames % R] == frames
        c = torch.zeros(n_prefix + len(frames), self.cdim, device=self.dev)
        m = torch.zeros(n_prefix + len(frames), 1, device=self.dev)
        if ok.any():
            sel = torch.as_tensor(np.nonzero(ok)[0], device=self.dev)
            c[n_prefix + sel] = self.tts_ring[torch.as_tensor(frames[ok] % R, device=self.dev)]
            m[n_prefix + sel] = 1.0
        return c, m

    def _generate(self, content, contour, prompt, acc=None):
        tp = prompt[0].shape[0]
        n = tp + content.shape[0]
        g, si, so = self._graph(n, tp, acc is not None)
        if acc is not None:
            si["tts"][0].copy_(acc[0]); si["am"][0].copy_(acc[1])
            self.acc_t.fill_(float(self.accent))
        si["content"][0, :tp].copy_(prompt[1]); si["content"][0, tp:].copy_(content)
        si["contour"][0, :tp].copy_(prompt[2]); si["contour"][0, tp:].copy_(contour)
        si["plat"][0].copy_(prompt[0])
        si["x0"].normal_()
        g.replay()
        return so[0, tp:].float().clone()

    def _graph(self, n, tp, acc=False):
        key = (n, tp, acc)
        if key in self._graphs:
            return self._graphs[key]
        d = self.m.cfg.token_dim
        si = {"content": torch.zeros(1, n, 768, device=self.dev), "contour": torch.zeros(1, n, 3, device=self.dev),
              "plat": torch.zeros(1, tp, d, device=self.dev), "x0": torch.randn(1, n, d, device=self.dev)}
        if acc:
            si["tts"], si["am"] = torch.zeros(1, n, self.cdim, device=self.dev), torch.zeros(1, n, 1, device=self.dev)
        run = lambda: self._sample(si, tp)  # noqa: E731
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # (12-22, you: "starting up the voice clone takes a while": two full runs per size were 2/3 of the start) one sampling
        # step touches every layer and per-size cache the capture must not create itself; twice the first time only
        steps = self.steps
        with torch.cuda.stream(side):
            try:
                self.steps = 1
                for _ in range(1 if self._graphs else 2):
                    run()
            finally:
                self.steps = steps
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):  # (one memory pool for all sizes: they never run at once)
            so = run()
        if self._pool is None:
            self._pool = g.pool()
        self._graphs[key] = (g, si, so)
        return self._graphs[key]

    def _sample(self, si, tp):
        """DacTTS.convert's sampling loop (batched guidance, the reference as ref_seg) on [prompt + new frames]."""
        from .model import CLAB_DIM
        from .vtv import contour_feats
        m, dec = self.m, self.dec
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            cond = self.vin(torch.cat([si["content"], contour_feats(si["contour"])], -1))
            b, n = cond.shape[:2]
            y_mask = torch.ones(b, n, dtype=torch.bool, device=cond.device)
            extra = CLAB_DIM if getattr(m.decoder, "clab_in", None) is not None else 0
            ctx = torch.zeros(b, n, m.cfg.token_dim + 1 + extra, device=cond.device)
            ctx[:, :tp, :m.cfg.token_dim] = si["plat"]
            ctx[:, :tp, m.cfg.token_dim] = 1.0
            ref1 = ref2 = None
            if self.rmem is not None:
                ref1 = (self.rmem, self.rmask, self.on1)
                ref2 = (self.rmem.expand(2, -1, -1), self.rmask.expand(2, -1), self.on2)
            cfg = self.guidance != 1.0
            if cfg:
                c2, m2 = torch.cat([cond, torch.zeros_like(cond)]), torch.cat([y_mask, y_mask])
                g2 = None if self.g is None else torch.cat([self.g, self.g])
                x2 = torch.cat([ctx, torch.zeros_like(ctx)])
            acc = "tts" in si
            if acc:  # rows: [recording, your words as text (where known; elsewhere the recording again), (unconditional)]
                am = si["am"]
                ct = torch.where(am > 0, si["tts"].to(cond.dtype), cond)
                rows = [cond, ct] + ([torch.zeros_like(cond)] if cfg else [])
                k = len(rows)
                c3, m3 = torch.cat(rows), torch.cat([y_mask] * k)
                g3 = torch.cat([self.g, self.g_tts] + ([self.g] if cfg else []))
                x3 = torch.cat([ctx, ctx] + ([torch.zeros_like(ctx)] if cfg else []))
                ref3 = None if self.rmem is None else (self.rmem.expand(k, -1, -1), self.rmask.expand(k, -1),
                                                       self.on3[:k] if cfg else self.on3[:2])
                w = am.float() * self.acc_t

            def vel(x, t):
                if acc:
                    vs = dec(torch.cat([x] * k), t.expand(k), c3, m3, g3, ctx=x3, ref=ref3).float().chunk(k)
                    vc = vs[0] + w * (vs[1] - vs[0])  # (convert's accent blend, frame by frame)
                    return vc if not cfg else vs[2] + self.guidance * (vc - vs[2])
                if not cfg:
                    return dec(x, t.expand(1), cond, y_mask, self.g, ctx=ctx, ref=ref1).float()
                vc, vu = dec(torch.cat([x, x]), t.expand(2), c2, m2, g2, ctx=x2, ref=ref2).float().chunk(2)
                return vu + self.guidance * (vc - vu)

            x = si["x0"] * self.temp
            ts = torch.linspace(0, 1, self.steps + 1, device=x.device)
            for i in range(self.steps):
                dt = ts[i + 1] - ts[i]
                if self.solver == "euler":
                    x = x + dt * vel(x, ts[i])
                else:
                    xm = x + 0.5 * dt * vel(x, ts[i])
                    x = x + dt * vel(xm, ts[i] + 0.5 * dt)
        return x

    def _anchor(self, speaker, lang, seed):
        """a reference for a learned voice (or Grey's own): one take of a fixed line in that voice."""
        from . import model as M
        line = ANCHOR_LINES.get(lang) or ANCHOR_LINES["en"]
        hook, M.PASS_HOOK = M.PASS_HOOK, None
        try:
            with torch.random.fork_rng(devices=[self.dev]):
                torch.manual_seed(seed)
                w = self.s(line, speaker=speaker, lang=lang if lang in ANCHOR_LINES else "en",
                           mastering=False, whisper=0.0, clean=1.0, steps=8)[0]
        finally:
            M.PASS_HOOK = hook
        return self.s.make_prompt(torch.as_tensor(np.asarray(w, np.float32)), "", max_seconds=12.0)

    def stats(self):
        t = sorted(self.times)
        p95 = t[int(0.95 * (len(t) - 1))] if t else 0.0
        return {"hop_ms": self.hop * 20, "look_ms": self.look * 20, "compute_ms": round(1000 * (t[len(t) // 2] if t else 0), 1),
                "compute_p95_ms": round(1000 * p95, 1), "realtime": p95 < self.hop * 0.02,
                "delay_ms": round((self.hop + self.look) * 20 + 1000 * p95), "shift": round(self.shift, 1), "pitch": round(self.offset, 1), "repitching": bool(self._repitch and self._repitch.is_alive()),
                "skipped": self.skipped, "marked": bool(self.mark and self.mark.ok),
                "accent": self.accent, "words": (self.track.last_text if self.track is not None else ""),
                "delay_ms_total": round((self.hop + self.look) * 20 + 1000 * p95 + (self.track.wait_ms if self.track is not None and self.accent > 0 else 0))}


class AccentTrack(threading.Thread):
    """Live accent removal (you 2026-11-30): Whisper on the newest few seconds of the microphone about twice a second;
    words count once they've ended a little before the newest audio (Whisper still changes the last ones). The stretch
    from the last committed frame to the end of the last settled word is encoded, the words are aligned to it by the text
    side (synthesize(align_to=...), monotonic, as convert's accent blend), and that conditioning goes to the engine
    (LiveEngine.set_text). A stretch with no words in it (silence) is committed with none (no blend there). The engine
    waits for a hop's words up to LiveEngine.ACC_WAIT: the price of the accent is that wait."""

    SETTLE = 0.45   # s: a word must have ended this long before the newest audio
    CTX = 1.0       # s of audio before the committed point Whisper also hears (the word in progress there)
    MAXWIN = 4.0    # s (it only needs the words since the committed point; less audio = less GPU taken from the voice)

    def __init__(self, eng, speaker=None, lang="en", device="cuda"):
        super().__init__(daemon=True, name="live-accent")
        self.e, self.speaker, self.lang, self.device = eng, speaker, lang, device
        self.run_ = True
        self.committed = eng.done
        self.last_text, self.wait_ms, self.err = "", 0.0, None
        self.loaded = False  # (Whisper loads first, ~8 s: until then the voice doesn't wait for words)
        self._lag = []

    def stop(self):
        self.run_ = False

    def reset(self):
        self.committed = self.e.done

    def _words(self, x16):
        """[(start s, end s, word)] of 16 kHz audio."""
        from . import auto_prompt as AP
        lang = self.lang if self.lang in ("en", "nl", "de", "es", "fr", "pl", "ja", "zh", "ko", "uk") else None
        if AP.USE_FW:
            segs, _ = AP._fw(self.device).transcribe(x16, language=(lang or "").split("-")[0] or None, beam_size=1, word_timestamps=True,
                                                    condition_on_previous_text=False, vad_filter=False)
            return [(w.start, w.end, w.word.strip()) for sg in segs for w in (sg.words or [])]
        pipe = AP._pipe(self.device)
        out = pipe({"raw": x16, "sampling_rate": 16000}, return_timestamps="word",
                   generate_kwargs={"task": "transcribe", **({"language": lang} if lang else {})})
        return [(c["timestamp"][0], c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0] + 0.3,
                 c["text"].strip()) for c in out.get("chunks", []) if c.get("timestamp") and c["timestamp"][0] is not None]

    def run(self):
        import torchaudio.functional as AF
        try:  # (load the transcriber before the engine starts waiting for it)
            from . import auto_prompt as AP
            AP._fw(self.device) if AP.USE_FW else AP._pipe(self.device)
        except Exception as ex:  # noqa: BLE001
            self.err = repr(ex)
        self.committed = max(self.committed, self.e.done)
        self.loaded = True
        while self.run_:
            t_loop = time.perf_counter()
            try:
                self._once(AF)
            except Exception as ex:  # noqa: BLE001
                self.err = repr(ex)
                print(f"live accent: {ex!r}", flush=True)
                time.sleep(0.5)
            time.sleep(max(0.1, 0.5 - (time.perf_counter() - t_loop)))

    @torch.no_grad()
    def _once(self, AF):
        e = self.e
        with e.lock:
            e._drain()
            buf, base, gain, start, done = e.buf.copy(), e.base, e.gain or 1.0, e.start, e.done
        self.committed = max(self.committed, start)
        now_f = (base + len(buf)) // FR
        if self.committed < done:  # (fell behind: the engine went on without the words)
            self.committed = done
        f_from = max(self.committed - int(self.CTX * 50), base // FR + 1, start)
        if now_f - self.committed < 10:
            return
        f_from = max(f_from, now_f - int(self.MAXWIN * 50))
        x = buf[f_from * FR - base: now_f * FR - base] * gain
        t_end = (now_f - f_from) / 50.0
        words = self._words(AF.resample(torch.from_numpy(np.ascontiguousarray(x)), SR, 16000).numpy())
        c_s = (self.committed - f_from) / 50.0
        new = [w for w in words if w[0] >= c_s - 0.05 and w[2]]
        settled = [w for w in new if w[1] <= t_end - self.SETTLE]
        if settled:
            # up to the end of the last settled word (or the next word's start, whichever is first: the gap after it)
            last = settled[-1]
            nxt = [w for w in new if w[0] >= last[1]]
            e_s = min(nxt[0][0], last[1] + 0.15) if nxt else min(last[1] + 0.15, t_end - self.SETTLE)
            f_to = f_from + int(round(e_s * 50))
            text = " ".join(w[2] for w in settled)
            if f_to - self.committed >= 4 and any(ch.isalnum() for ch in text):  # (only punctuation: nothing to say)
                self._align(text, x[(self.committed - f_from) * FR: (f_to - f_from) * FR], self.committed, f_to - self.committed)
                self.last_text = text
            self.committed = max(self.committed, f_to)
        elif not new or new[0][0] > t_end - self.SETTLE:
            # nothing said in the settled part: committed without words (no blend there)
            self.committed = max(self.committed, f_from + int((t_end - self.SETTLE) * 50) if not new
                                 else f_from + int(new[0][0] * 50) - 2)
        self._lag = (self._lag + [max(0, now_f - self.committed) * 20])[-20:]
        self.wait_ms = float(np.median(self._lag)) if self._lag else 0.0

    def _align(self, text, x, f0, n):
        """the words aligned to n frames of (levelled) audio from absolute frame f0 -> LiveEngine.set_text."""
        from . import model as M
        e = self.e
        z = e._encode(x)[:n]
        if len(z) < n:
            n = len(z)
        rec = {}
        hook, M.PASS_HOOK = M.PASS_HOOK, None
        try:  # (durations only: the text side up to the alignment -- no decoder pass, no audio; the conditioning is
            # built from it as synthesize does: [aligned mu_x, aligned encoder states])
            with torch.random.fork_rng(devices=[e.dev]):
                e.s(text, speaker=self.speaker, lang=self.lang if self.lang else "auto", mastering=False, whisper=0.0,
                    clean=1.0, align_to=z[None], record=rec, durations_only=True, keep_prompt_across_languages=True)
        finally:
            M.PASS_HOOK = hook
        if rec.get("mu_x") is None:
            return
        d = rec["durations"][0].round().long().clamp(min=0)
        c = torch.cat([rec["mu_x"][0], rec["h"][0]], -1)[: len(d)]
        c = torch.repeat_interleave(c, d[: len(c)], dim=0)
        if c.shape[0] != n:
            return
        e.set_text(f0, c.float(), rec.get("g"))
