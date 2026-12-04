"""Grey Dialogue as a function (12-04, you: "time to upload this model and the conversation generator to the site",
"and to the gui", "and github"): a script + one voice per talker -> the conversation, both (or three) talkers generated
together on a shared clock (dacts/dialogue.py), Swift-RM's DialogueRM planning every word and turn onset.
The same recipe as tools/dialogue_script.py (its default path: Swift-RM timing, listener not muted, the snappy pace),
as a library call for the website (dashboard/playground.py dialogue()), Grey Studio and the GitHub release.

Voices, per talker (a dict):
  {"speaker": int}                          a row of the model's voice table (library / training voice)
  {"vector": tensor (D,), "ref": (T, 64) normalized latents, "prompt": ((T, 64) latents, text, lang)}
                                            a zero-shot clone, as the site clones: voice vector from the x-vector, the
                                            prompt clip as the reference segment and as a lead-in (its text aligned to
                                            it, known audio hidden from the partners, cut off afterwards)
    generate(syn, [("A", "Hi!"), ("B", "Hey.")], {"A": {...}, "B": {...}}, pace="snappy") -> dict"""
import math
import threading
import time
import types

import numpy as np
import torch

_OWN = {}


def _own_decoder(dev_s):
    """A fp32 fast decoder of our own (20M weights), for when the shared one was turned to half precision."""
    if dev_s not in _OWN:
        from dacts.fast_codec import FastDecoder
        from dacts.infer import FAST_CODEC
        _OWN[dev_s] = FastDecoder.load(FAST_CODEC, dev_s).float().eval()
    return _OWN[dev_s]


STRETCH = "weighted"  # "uniform" = every token scaled alike (the first version: you 12-04 "it doesnt say words when you stretch")
_VOWEL = set("aeiouyàáâäèéêëìíîïòóôöùúûü")


def _restretch(d, ids, want, T):
    """A line's token frames d -> sum `want`, the way people speed up and slow down: pauses (word gaps, punctuation)
    change most, vowels some, consonants little; nothing shorter than 40 % of its planned length. BLANK tokens follow
    the symbol before them (in this tokenisation a symbol is [sym, BLANK])."""
    n, have = len(d), sum(d)
    if STRETCH == "uniform" or have <= 0:
        new = [int(x * want / max(1, have)) for x in d]
        new[-1] += want - sum(new)
        return new
    inv = getattr(T, "_INV_VOCAB", None)
    if inv is None:
        inv = T._INV_VOCAB = {v: k for k, v in T._VOCAB.items()}
    wt, last = [], 1.0
    for i in ids:
        if i == T.BLANK:
            wt.append(last)
            continue
        c = str(inv.get(i, "")).lower()
        last = 4.0 if (c == " " or (c and not c.isalnum())) else 1.6 if c in _VOWEL else 0.5
        wt.append(last)
    new = [float(x) for x in d]
    delta = float(want - have)
    floor = [0.4 * x for x in d]
    for _ in range(4):  # (squashing: tokens at their floor drop out, the rest share what's left)
        free = [k for k in range(n) if delta > 0 or new[k] > floor[k] + 1e-6]
        tot = sum(d[k] * wt[k] for k in free)
        if not free or tot <= 0 or abs(delta) < 0.5:
            break
        step = delta
        for k in free:
            add = step * d[k] * wt[k] / tot
            if new[k] + add < floor[k]:
                add = floor[k] - new[k]
            new[k] += add
            delta -= add
    out = [int(round(x)) for x in new]
    out[-1] = max(0, out[-1] + want - sum(out))
    return out


PACES = {"snappy": (0.5, 0.6), "natural": (1.0, 99.0)}  # (turn-gap scale, longest gap s): you 12-03 liked shorter pauses


def _plan(syn, DLG, T, script, who, spk_rows, dev, seed, gap_scale, max_gap, timing=None):
    """Swift-RM's conversation plan -> rows {talker: (token ids, frames)}, listen spans, total frames, starts, ends.
    timing (12-04, you: "edit the time of each dialogue by stretching or squashing it or moving it (after swift rm
    already ran)"): [(start s, end s)] per line, from the page's timeline editor. The plan is made as always (same seed =
    the same words' rhythm), then each line is moved to its start and its words' frames scaled to its new length:
    0.5x to 2x the planned length, at least 0.3 s; a talker's own lines keep their order, 0.05 s apart."""
    from dacts.dialogue_rm import FIRST, decode, plan_script, symexp
    model = syn.model
    if getattr(model, "dialogue_rm", None) is None:
        raise ValueError("this model has no conversation timing (Grey Dialogue needs v18.5 or newer)")
    who_i = {w: i for i, w in enumerate(who)}
    N = len(who)
    words = [[w for w in text.split() if DLG._sym_ids(w)] for _, text in script]
    if any(not ws for ws in words):
        raise ValueError("every line needs at least one word")
    plan = plan_script([(who_i[w], len(ws), False) for (w, _), ws in zip(script, words)])
    rows = {w: {"ids": [T.BLANK], "wmap": [None], "lines": []} for w in who}
    for n, ((w0, _), ws) in enumerate(zip(script, words)):
        r = rows[w0]
        lp = None
        if n > 0:
            lp = len(r["ids"])
            r["ids"] += [DLG.LISTEN, T.BLANK]
            r["wmap"] += [None, None]
        t0 = len(r["ids"])
        for j, w in enumerate(ws):
            tw = (plan[n].turn, j)
            if j:
                r["ids"] += [T._VOCAB[" "], T.BLANK]
                r["wmap"] += [tw, tw]
            for c in DLG._sym_ids(w):
                r["ids"] += [c, T.BLANK]
                r["wmap"] += [tw, tw]
        r["lines"].append((n, lp, t0, len(r["ids"])))
    for w in who:
        rows[w]["end"] = len(rows[w]["ids"])
        rows[w]["ids"] += [DLG.LISTEN, T.BLANK]
        rows[w]["wmap"] += [None, None]
    Tx = max(len(rows[w]["ids"]) for w in who)
    virt = torch.zeros(N, Tx, dtype=torch.long)
    for i, w in enumerate(who):
        virt[i, : len(rows[w]["ids"])] = torch.tensor(rows[w]["ids"])
    x_len = torch.tensor([len(rows[w]["ids"]) for w in who])
    texts = [" ".join(t for w0, t in script if w0 == w) for w in who]
    cap = {}

    def grab_rm(w1, h, mask, g=None):
        cap["h"], cap["g"] = h.float(), g.float()
        return w1.sum() * 0

    def no_flow(self, x1, cond, mask, g, **_):
        return {"fm": x1.sum() * 0}

    db = {"tokens_virtual": virt, "tokens": DLG.encoder_tokens(virt), "band": torch.ones(N, Tx, Tx, dtype=torch.bool),
          "known": torch.zeros(N, Tx, dtype=torch.bool), "G": N}
    nan = torch.full((N,), float("nan"), device=dev)
    xm = (torch.arange(Tx)[None] < x_len[:, None]).long()
    flow = model.flow_loss
    with torch.no_grad():
        lmf = syn.text_lm(texts, [""] * N) if syn.text_lm is not None else None
        with DLG.dialogue_step(model, db):
            model.flow_loss = types.MethodType(no_flow, model)
            model.rhythm.loss = grab_rm
            try:
                model(db["tokens"].to(dev), x_len.to(dev), torch.zeros(N, Tx, model.cfg.token_dim, device=dev), x_len.to(dev),
                      torch.tensor(spk_rows, device=dev), nan, nan, nan,
                      torch.full((N,), T.LANGS["en"], dtype=torch.long, device=dev), lm=lmf,
                      hints={"labels_ok": {"style": False, "volume": False, "speed": False}, "text_any": True,
                             "forced_dur": xm.to(dev)})
            finally:
                del model.rhythm.loss
                model.flow_loss = flow
        seq = DLG.conversation_sequence(plan, [rows[w]["wmap"] for w in who], None, cap["h"], cap["g"], list(range(N)))
        b = DLG.pad_sequences([seq])
        torch.manual_seed(seed)
        w_ = model.dialogue_rm.sample(b["h"], b["mask"], b["g"], b["spk"], b["kind"], steps=10, temperature=0.8)[0].cpu()
    is_turn = (seq["tok"] < 0).cpu()
    frames = torch.expm1(w_.clamp(min=0)).round().long()
    dur = {w: [0] * len(rows[w]["ids"]) for w in who}
    seg_frames = [0] * len(plan)
    for p_ in range(len(seq["seg"])):
        k = seq["seg"][p_]
        if is_turn[p_]:
            plan[k].onset = float(symexp(w_[p_])) if plan[k].kind != FIRST else None
            if plan[k].onset is not None and plan[k].onset > 0:
                plan[k].onset = min(plan[k].onset * gap_scale, max_gap * 50)
        else:
            w = who[int(seq["row"][p_])]
            dur[w][int(seq["tok"][p_])] = int(frames[p_])
            seg_frames[k] += int(frames[p_])
    starts, ends = decode(plan, seg_frames, first_start=1)
    own_gap = 0
    if timing is not None:
        if len(timing) != len(script):
            raise ValueError("timing needs one start and end per line")
        own_gap = 3  # (0.06 s between a talker's own lines)
        for w in who:
            for n, lp, t0, t1 in rows[w]["lines"]:
                s_, e_ = (float(x) for x in timing[n])
                if not (s_ == s_ and e_ == e_):  # NaN
                    raise ValueError("bad timing")
                planned = max(1, sum(dur[w][t0:t1]))
                want = int(round(min(2.0 * planned, max(0.5 * planned, 15, (e_ - s_) * 50))))
                ts_ = list(range(t0, t1))
                new = _restretch([dur[w][t] for t in ts_], [rows[w]["ids"][t] for t in ts_], want, T)
                for t, v in zip(ts_, new):
                    dur[w][t] = v
                starts[n] = max(1, int(round(s_ * 50)))
    out, listen, cursor = {}, {w: [] for w in who}, {w: 1 for w in who}
    fd = {w: [0] * len(rows[w]["ids"]) for w in who}
    real = [None] * len(script)  # (each line's start / end as placed on its talker's row)
    for w in who:
        fd[w][0] = 1
        for n, lp, t0, t1 in rows[w]["lines"]:
            st = max(starts[n], cursor[w] + (own_gap if lp is not None else 0))
            gap = st - cursor[w]
            if lp is not None:
                fd[w][lp], fd[w][lp + 1] = max(0, gap - 1), min(1, gap)
                listen[w].append((cursor[w], st))
            else:
                fd[w][0] += gap
            for t in range(t0, t1):
                fd[w][t] = dur[w][t]
            cursor[w] = st + sum(fd[w][t0:t1])
            real[n] = (st, cursor[w])
    L = max(cursor.values()) + 15
    for w in who:
        e, gap = rows[w]["end"], L - cursor[w]
        fd[w][e], fd[w][e + 1] = max(0, gap - 1), min(1, gap)
        listen[w].append((cursor[w], L))
        out[w] = (rows[w]["ids"], fd[w])
        assert sum(fd[w]) == L, (w, sum(fd[w]), L)
    return out, listen, L, real


def generate(syn, script, voices, pace="snappy", seed=1, steps=8, guidance=3.0, temperature=0.85, lead_gap=1.5, timing=None,
             max_seconds=120.0, log=None, plan_only=False, anti_voice=1.0, guide_to=1.0):
    """script: [(talker "A"/"B"/"C", English line), ...]; voices: {talker: voice dict, see the top}.
    -> {"mix": (S, 2) float32 at 44.1 kHz (A left, B right; C centre), "stems": {talker: (S,) float32},
        "turns": [{"who", "text", "start", "end"} seconds], "seconds", "gen_seconds"}"""
    from dacts import dialogue as DLG
    from dacts import text as T
    from dacts.infer import fast_decoder, speech_level_db
    from dacts.model import CLAB_DIM, unpatchify
    log = log or (lambda *_: None)
    t0 = time.time()
    script = [(str(w), str(t).strip()) for w, t in script]
    who = "".join(sorted({w for w, _ in script}))
    N = len(who)
    if not 2 <= N <= 3 or any(w not in "ABC" for w in who):
        raise ValueError("a conversation needs two or three talkers (A, B, C)")
    if any(w not in voices for w in who):
        raise ValueError("every talker needs a voice")
    gap_scale, max_gap = PACES.get(pace, PACES["snappy"])
    model, latent, cfg = syn.model, syn.latent, syn.model.cfg
    dev = next(model.parameters()).device
    dev_s = "cuda" if dev.type == "cuda" else "cpu"
    assert cfg.patch == 1, cfg.patch
    spk, refs, prompts = {}, {}, {}
    enc = model.global_cond.spk_enc
    for w in who:
        v = voices[w]
        if v.get("vector") is not None:
            if enc is None:
                raise ValueError("this model can't use cloned voices")
            syn.set_voice(f"dialogue:{w}", v["vector"].to(dev).float())
            spk[w] = syn.speakers[f"dialogue:{w}"]
        else:
            spk[w] = int(v["speaker"])
        # (12-04, you: "the voices need better conditioning in dialogue mode": built-in voices get a real clip of
        # themselves too -- configs/dialogue_refs.pt -- as the reference segment and the lead-in, like clones)
        if v.get("ref") is not None:
            refs[w] = v["ref"].float()[:1000]
        if v.get("prompt") is not None:
            prompts[w] = v["prompt"]
    model.eval()
    rows, listen, L, real = _plan(syn, DLG, T, script, who, [spk[w] for w in who], dev, seed, gap_scale, max_gap, timing)
    if L / 50 > max_seconds:
        raise ValueError(f"that conversation would run {L / 50:.0f} s: at most {max_seconds:.0f} s, shorten the script")
    if plan_only:  # (12-04 the timeline editor: Swift-RM's plan only -- no flow, no decoder; the same clock as the turns below)
        return {"turns": [{"who": w0, "text": t, "start": round(s0 / 50, 2), "end": round(e0 / 50, 2)}
                          for (w0, t), (s0, e0) in zip(script, real)], "seconds": round(L / 50, 2),
                "gen_seconds": round(time.time() - t0, 2)}
    log(f"planned {L / 50:.1f} s ({time.time() - t0:.1f} s)")
    P, Pl, lead = 0, 0, {}
    if prompts:  # the clones' prompt clips as lead-ins (known audio, hidden from the partners, cut off afterwards)
        cap = {}
        orig = model.synthesize

        def grab_al(tokens, x_len, **k):
            r = orig(tokens, x_len, **k)
            cap["tok"], cap["dur"] = tokens[0, : int(x_len[0])].tolist(), r[0, : int(x_len[0])].round().long().tolist()
            return r

        model.synthesize = grab_al
        from . import model as M_
        hook, M_.PASS_HOOK = M_.PASS_HOOK, None  # (the lead-in alignment isn't one of the conversation's passes)
        try:
            with torch.no_grad():
                for w, (lat_, txt, lg) in prompts.items():
                    lat_ = lat_.float()[:750]  # (at most 15 s, as the site's prompts)
                    syn([txt], speaker=spk[w], lang=lg or "en", durations_only=True, align_to=lat_[None].to(dev))
                    if sum(cap["dur"]) != len(lat_):
                        continue  # (no clean alignment: this voice goes without its lead-in)
                    lead[w] = (cap["tok"], cap["dur"], lat_)
        finally:
            M_.PASS_HOOK = hook
            model.synthesize = orig
        if lead:
            Pl = max(len(v[2]) for v in lead.values()) + 2
            P = Pl + int(lead_gap * 50)
            for w in who:
                tok, d, lat_ = lead.get(w, ([], [], torch.zeros(0, cfg.token_dim)))
                pad = Pl - len(lat_)
                rows[w] = ([DLG.LISTEN, T.BLANK] + tok + [DLG.LISTEN, T.BLANK] + list(rows[w][0]),
                           [pad - 1, 1] + d + [P - Pl - 1, 1] + list(rows[w][1]))
                listen[w] = [(s0 + P, e0 + P) for s0, e0 in listen[w]]
            L += P
    Tx = max(len(rows[w][0]) for w in who)
    virt = torch.zeros(N, Tx, dtype=torch.long)
    fdur = torch.zeros(N, Tx, dtype=torch.long)
    for i, w in enumerate(who):
        virt[i, : len(rows[w][0])] = torch.tensor(rows[w][0])
        fdur[i, : len(rows[w][1])] = torch.tensor(rows[w][1])
    x_len = torch.tensor([len(rows[w][0]) for w in who])
    texts = [" ".join(t for w0, t in script if w0 == w) for w in who]
    db = {"tokens_virtual": virt, "tokens": DLG.encoder_tokens(virt), "band": torch.ones(N, Tx, L, dtype=torch.bool),
          "known": torch.zeros(N, L, dtype=torch.bool), "G": N}
    y_lead = torch.zeros(N, L, cfg.token_dim)
    for i, w in enumerate(who):
        if w in lead:
            db["known"][i, Pl - len(lead[w][2]): Pl] = True
            y_lead[i, Pl - len(lead[w][2]): Pl] = lead[w][2]
    hide = torch.zeros(N, L, dtype=torch.bool)
    hide[:, :P] = True
    u = torch.linspace(0, 1, steps + 1)
    ts = (u - (torch.cos(math.pi / 2 * u) - 1 + u)).tolist()
    res = {}

    def sampler(self, x1, cond, mask, g, **_):
        b = x1.shape[0]
        known = self._dialogue["known"][:, : x1.shape[1]] & mask
        x1 = x1 * known[..., None]
        ctx = torch.cat([x1, known[..., None].to(x1.dtype)], dim=-1)
        if self.decoder.clab_in is not None:
            ctx = torch.cat([ctx, torch.zeros(*x1.shape[:2], CLAB_DIM, device=x1.device, dtype=x1.dtype)], dim=-1)
        cond0 = torch.zeros_like(cond)
        gen = torch.Generator(device=x1.device).manual_seed(int(seed))
        x0 = torch.randn(x1.shape, generator=gen, device=x1.device, dtype=x1.dtype) * temperature
        refc = refu = None
        hide_ = hide.to(x1.device)
        if refs:  # the reference segment: heard on the conditional pass, off on the unconditional one
            tr = max(len(r) for r in refs.values())
            rl = torch.zeros(b, tr, cfg.token_dim, device=x1.device)
            rm = torch.zeros(b, tr, dtype=torch.bool, device=x1.device)
            for i, w in enumerate(who):
                if w in refs:
                    rl[i, : len(refs[w])], rm[i, : len(refs[w])] = refs[w].to(x1.device), True
            mem, mm, on = self.ref_memory(rl, rm)
            refc, refu = (mem, mm, on), (mem, mm, on * 0)
        gate = torch.ones(b, device=x1.device)
        ctx_av = None  # anti-voice (as a clone take on the site): each lead-in with its own voice colour removed (its
        if anti_voice and lead:  # per-dimension mean over the lead-in subtracted), and steer away from that pass
            x1_av = x1.clone()
            for i, w in enumerate(who):
                if w in lead:
                    a_ = Pl - len(lead[w][2])
                    x1_av[i, a_:Pl] = x1_av[i, a_:Pl] - x1_av[i, a_:Pl].mean(0, keepdim=True)
            ctx_av = torch.cat([x1_av, ctx[..., x1.shape[-1]:]], dim=-1)

        def vel(x, t):
            tt = torch.full((b,), t, device=x.device)
            f = lambda c, r, cx=ctx: DLG.dialogue_forward(self.decoder, x, tt, c, mask, N, g=g, ctx=cx, gate=gate, ref=r,  # noqa: E731
                                                          known=hide_[:, : x.shape[1]] if P else None).float()
            vc = f(cond, refc)
            if not 0.1 <= t < guide_to:  # (12-04: guidance to the end, as takes -- it stopped at 0.7)
                return vc
            vu = f(cond0, refu)
            v = vu + guidance * (vc - vu)
            if ctx_av is not None:
                v = v + anti_voice * (vc - f(cond, refc, ctx_av))
            return v

        x = x0.clone()
        for i in range(steps):
            dt = ts[i + 1] - ts[i]
            xm = x + 0.5 * dt * vel(x, ts[i])
            x = x + dt * vel(xm, ts[i] + 0.5 * dt)
            from . import model as M_  # (12-04 Designer: one loading-bar section per step, like a take's passes)
            h_ = M_.PASS_HOOK
            if h_ is not None and getattr(h_, "thread", threading.get_ident()) == threading.get_ident():
                h_(i + 1, steps)
        res["z"] = torch.where(known[..., None], x1, x)
        return {"fm": x1.sum() * 0}

    flow = model.flow_loss
    with torch.no_grad():
        lmf = syn.text_lm(texts, [""] * N) if syn.text_lm is not None else None
        nan = torch.full((N,), float("nan"), device=dev)
        with torch.autocast(dev_s, dtype=torch.bfloat16, enabled=dev_s == "cuda"), DLG.dialogue_step(model, db):
            model.flow_loss = types.MethodType(sampler, model)
            try:
                model(db["tokens"].to(dev), x_len.to(dev), y_lead.to(dev), torch.full((N,), L, device=dev),
                      torch.tensor([spk[w] for w in who], device=dev), nan, nan, nan,
                      torch.full((N,), T.LANGS["en"], dtype=torch.long, device=dev), lm=lmf,
                      hints={"labels_ok": {"style": False, "volume": False, "speed": False}, "text_any": True,
                             "forced_dur": fdur.to(dev)})
            finally:
                model.flow_loss = flow
        raw = latent.denormalize(unpatchify(res["z"].float(), cfg.patch))
        spf = 44100 / 50
        fd_ = _own_decoder(dev_s)  # (12-04: our own fp32 copy -- the site's shared one may be mid-warm-up or fp16)
        ws = list(fd_(raw.transpose(1, 2).float()).float().cpu().numpy()[:, int(P * spf): int(L * spf)])
    gain = 10 ** ((-20.0 - max(speech_level_db(w) for w in ws)) / 20)
    pan = [0.3, 0.7] if N == 2 else [0.2, 0.5, 0.8]
    mix = np.stack([sum((1 - q) * w for q, w in zip(pan, ws)), sum(q * w for q, w in zip(pan, ws))], 1) * gain
    peak = max(1.0, float(np.abs(mix).max()) / 0.98)
    mix = (mix / peak).astype(np.float32)
    stems = {w: np.clip(x * gain / peak, -1, 1).astype(np.float32) for w, x in zip(who, ws)}
    # (each line's place on the conversation's own clock: the lead-ins came after planning and are cut off again)
    turns = [{"who": w0, "text": t, "start": round(s0 / 50, 2), "end": round(e0 / 50, 2)} for (w0, t), (s0, e0) in zip(script, real)]
    return {"mix": mix, "stems": stems, "turns": turns, "seconds": round((L - P) / 50, 2),
            "gen_seconds": round(time.time() - t0, 2), "lead_in": bool(lead)}
