"""Voice critic in the loop (owner 2026-10-30: "a similarity model that directly is able to communicate and connect with
the tts to tell it how to steer closer to our voice, for training").

Why the old speaker-similarity loss (dacts/sim_loss.py, v8b 2026-10-13) never moved: it judged the ONE-JUMP clean
estimate of a single noisy step against the same clip. The identity-vs-t probe (evals/identity_t_probe.py, 2026-10-30)
showed the voice is decided across the noisy half of the path (t < 0.5), where a one-jump estimate is a blur that
sounds like no one -- the verifier's gradient there is noise -- and comparing against the same clip only rewards
copying that recording, which the flow loss already does.

Here, for a few prompted rows, the model really clones: a short sway-scheduled Euler run from pure noise (as the site
samples, conditional pass only) over a window of the row (the end of its prompt + the start of what it generates),
with gradient through every step (each decoder call checkpointed: memory is one step's activations). A crop of the
finished take is decoded (frozen KVAE) and fingerprinted (frozen WavLM-SV); the target is the fingerprint of the
window's KNOWN frames -- the prompt: another recording of the speaker on cross rows, another stretch of the clip on
same-clip rows. loss = 1 - cosine. Only the decoder learns from it: its inputs come detached from the main step, which
train.py has already backpropagated (and freed) before the critic runs. Rows are batched and it runs every few steps:
training is bound by kernel launches, so a 4-step rollout costs about what a whole training step does, whatever its size.

Judge with a DIFFERENT verifier (Seed-TTS-eval's WavLM-large ECAPA) and by ear: a gain on WavLM-SV alone is the model
learning to please its critic.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .codec import KVAE_SR, load_kvae


def critic_windows(x1, cond, mask, ctx, g, ref, gen, known, ok, rows: int, win: int, k_min: int, g_min: int):
    """Pick up to `rows` rows (ok & room for a window of `win` steps holding >= k_min known and >= g_min generated
    steps) and cut that window out of each. -> the critic's batch (detached), or None. All lengths in decoder steps."""
    T = mask.shape[1]
    if T < win:
        return None
    ck = F.pad(known.float().cumsum(1), (1, 0))
    cg = F.pad(gen.float().cumsum(1), (1, 0))
    K, G = ck[:, win:] - ck[:, :-win], cg[:, win:] - cg[:, :-win]  # (B, T - win + 1) per window start
    valid = (K >= k_min) & (G >= g_min) & ok[:, None]
    pick = valid.any(1).nonzero().flatten()
    if not len(pick):
        return None
    pick = pick[torch.randperm(len(pick), device=pick.device)[:rows]]
    n_real = len(pick)
    if n_real < rows:  # (2026-11-07) always `rows` rows: the compiled rollout is built for one fixed shape, and each new
        # row count (1..rows) cost another ~4 min compile at every start. The filler rows repeat real ones; the critic
        # scores only the first n_real, so they get no gradient and the loss is the same.
        pick = pick[torch.arange(rows, device=pick.device) % n_real]
    start = (valid[pick].float() * torch.rand(valid[pick].shape, device=valid.device)).argmax(1)  # a random valid start
    fr = start[:, None] + torch.arange(win, device=start.device)[None]  # (n, win)

    def cut(a):
        if a is None:
            return None
        a = a[pick]
        i = fr if a.dim() == 2 else fr[..., None].expand(-1, -1, a.shape[-1])
        return torch.gather(a, 1, i).detach()
    sub = lambda a: None if a is None else a[pick].detach()  # noqa: E731  (per-row, not per-step)
    return {"x1": cut(x1.float()), "cond": cut(cond), "mask": cut(mask), "ctx": cut(ctx), "g": sub(g),
            "ref": None if ref is None else tuple(sub(r) for r in ref), "gen": cut(gen), "known": cut(known),
            "n_real": n_real}


def critic_edit_windows(x1, cond, mask, ctx, g, ref, gen, known, ok, rows: int, win: int, gap_min: int, gap_max: int):
    """(11-22, you: "add the possibility to perform voice match on the filled in words as loss") Word-gap rows
    (cfg.edit_span_prob): the generated frames are ONE short span with known (real) frames on both sides. A window of
    `win` steps centred on that gap; VoiceCritic then puts only the gap of its own take into the real recording and
    fingerprints that against the real recording of the same stretch -- the filled-in words must sound like this person
    in this room. Same shapes / keys as critic_windows (+ "edit": True), so the compiled rollout is reused."""
    B, T = mask.shape
    if T < win:
        return None
    m = mask.bool()
    gn, kn = gen & m, known & m
    n_gen = gn.sum(1)
    idx = torch.arange(T, device=mask.device)[None]
    first = torch.where(gn, idx, T).min(1).values
    last = torch.where(gn, idx, -1).max(1).values
    rb = torch.arange(B, device=mask.device)
    inner = (first > 0) & (last < m.sum(1) - 1) & kn[rb, (first - 1).clamp(min=0)] & kn[rb, (last + 1).clamp(max=T - 1)]
    cand = ok & inner & ((last - first + 1) == n_gen) & (n_gen >= gap_min) & (n_gen <= gap_max) & (m.sum(1) >= win)
    pick = cand.nonzero().flatten()
    if not len(pick):
        return None
    pick = pick[torch.randperm(len(pick), device=pick.device)[:rows]]
    n_real = len(pick)
    if n_real < rows:  # (fixed row count: the compiled rollout's shape, as critic_windows)
        pick = pick[torch.arange(rows, device=pick.device) % n_real]
    centre = (first[pick] + last[pick]) // 2
    start = torch.minimum((centre - win // 2).clamp(min=0), (m[pick].sum(1) - win).clamp(min=0))
    fr = start[:, None] + torch.arange(win, device=start.device)[None]

    def cut(a):
        if a is None:
            return None
        a = a[pick]
        i = fr if a.dim() == 2 else fr[..., None].expand(-1, -1, a.shape[-1])
        return torch.gather(a, 1, i).detach()
    sub = lambda a: None if a is None else a[pick].detach()  # noqa: E731
    return {"x1": cut(x1.float()), "cond": cut(cond), "mask": cut(mask), "ctx": cut(ctx), "g": sub(g),
            "ref": None if ref is None else tuple(sub(r) for r in ref), "gen": cut(gen), "known": cut(known),
            "n_real": n_real, "edit": True}


def contrast_loss(eh, er, bank, m: float = 0.2, tau: float = 0.05, same_thr: float = 0.55):
    """(Solver's reference, notes_solver/contrast_ref.py) eh (G, D) take fingerprints (unit, with grad); er (G, D) their
    prompts' (unit, no grad); bank (N, D) earlier prompts (unit, no grad). loss = -log(e^((own-m)/tau) / (that + sum
    e^(neg/tau))), bank entries with cos(prompt, entry) > same_thr (same voice) are not negatives. fp32.
    -> loss (G,), wrong (G,) weight on wrong prompts (detached), margin (G,) own minus hardest other (detached)."""
    eh, er, bank = eh.float(), er.float().detach(), bank.float().detach()
    own = (eh * er).sum(-1)
    neg = (eh @ bank.T).masked_fill((er @ bank.T) > same_thr, float("-inf"))
    zo = (own - m) / tau
    lse = torch.logsumexp(torch.cat([zo[:, None], neg / tau], 1), 1)
    loss = lse - zo
    with torch.no_grad():
        wrong = 1 - (zo - lse).exp()
        hard = neg.max(1).values
        margin = torch.where(torch.isfinite(hard), own - hard, torch.full_like(own, float("nan")))
    return loss, wrong, margin


class PromptBank:
    """FIFO of the last `size` prompt fingerprints (detached, fp32); pushed AFTER the step's loss. Not in the checkpoint."""

    def __init__(self, size: int = 256):
        self.size, self.e = size, None

    def __len__(self):
        return 0 if self.e is None else len(self.e)

    def push(self, er):
        er = er.detach().float()
        self.e = er if self.e is None else torch.cat([self.e, er])[-self.size:]


class VoiceCritic(nn.Module):
    def __init__(self, latent, device="cuda", crop: int = 150, steps: int = 4, sway: float = -1.0, compile_mode: str = "",
                 sv_model: str = "microsoft/wavlm-base-plus-sv", asr_model: str = "", asr_weight: float = 0.0,
                 contrast_weight: float = 0.0, contrast_m: float = 0.2, contrast_tau: float = 0.05, contrast_bank: int = 256,
                 sv2_model: str = "", sv_weight: float = 1.0, sv2_weight: float = 0.0, agree_w: float = 0.0):
        """compile_mode (2026-11-01, "only 35% of gpu is used"): "" eager; "default": the rollout's checkpointed decoder
        step and the KVAE decode compiled (fixed shapes: the window, the crop and the 32 voice tokens never change, only
        the row count); "graphs": the rollout step also as CUDA graphs (one replay instead of thousands of launches)."""
        super().__init__()
        import torchaudio.transforms as AT
        from transformers import AutoModelForAudioXVector

        self.latent = latent
        self.kvae = load_kvae(device).requires_grad_(False)
        self.campp = sv_model == "campp"  # cfg.critic_sv (11-14): "campp" = CAM++ VoxCeleb (dacts/campp.py), else a HF x-vector model
        if self.campp:
            from .campp import CamppVerifier
            self.sv = CamppVerifier().to(device)
        else:
            self.sv = AutoModelForAudioXVector.from_pretrained(sv_model).to(device).eval().requires_grad_(False)
        # word critic (11-14, you "we can add another critic"): a frozen CTC recognizer (NOT the gate's Whisper) hears the
        # take's crop and the REAL clip's same frames (the take is generated on the real clip's frame-aligned text, so the
        # sounds line up); loss = KL(real's letter posteriors || take's), per frame. No transcripts needed.
        self.asr, self.asr_weight, self.last_word = None, float(asr_weight), None
        if asr_model and asr_weight > 0:
            from transformers import AutoModelForCTC
            self.asr = AutoModelForCTC.from_pretrained(asr_model).to(device).eval().requires_grad_(False)
        # contrast term (11-14, you "do sound not like other voices", Solver notes_solver/contrast_ref.py): InfoNCE of the
        # take vs its own prompt against a FIFO bank of earlier critic steps' prompt fingerprints (other voices)
        self.contrast_w, self.contrast_m, self.contrast_tau = float(contrast_weight), float(contrast_m), float(contrast_tau)
        self.bank, self.last_contrast = PromptBank(int(contrast_bank)), None
        # second verifier (11-14, cfg.critic_sv2): only in the grouped path; the voice term becomes
        # w1 * cos(sv) + w2 * cos(sv2) (the seed carries -critic_weight / n), last_cos2 logged as critic2
        self.sv2, self.sv_w, self.sv2_w, self.last_cos2 = None, float(sv_weight), float(sv2_weight), None
        if sv2_model and sv2_weight > 0:
            assert sv2_model == "eres2", sv2_model
            from .eres2 import Eres2Verifier
            self.sv2 = Eres2Verifier().to(device)
        # seed agreement (12-08, you: "Let's fix this wandering then"; Solver notes_solver/EN_IDENTITY.md section 4): each
        # critic row rolled out twice from different starting noise, the two takes' fingerprints pulled together.
        # 0 = the old path exactly. last_agree is logged as crit_agree (CAM++ take-vs-take of the same row).
        self.agree_w, self.last_agree, self._paired = float(agree_w), None, False
        # (12-10 Solver, step teacher) step_teacher N > 0: every Nth paired call both copies of a row get the SAME noise; copy B
        # is rolled out without gradient as Ultra (midpoint, teacher_steps, same guidance) and copy A is pulled to B's voice
        # vectors (agreement term with B detached). 0 = the old path exactly. last_step = CAM++ A vs B, logged as crit_step.
        self.step_teacher, self.teacher_steps, self._teach, self._pcalls, self.last_step = 0, 16, False, 0, None
        # (12-11 Solver, v18sd) step_distill N > 0: every Nth pairable call is a step-distillation call (see _distill); last_kind
        # "distill" marks it for train.py (its own gradient sizing and log keys). step_err = its loss (logged).
        self.step_distill, self._dcalls, self.last_kind, self.full_steps = 0, 0, "voice", 8
        self.solver = "euler"  # (12-17 v18cf) "midpoint_reuse" = the site's Full: midpoint, guidance passes once per step, delta reused at the midpoint
        self.rs = AT.Resample(KVAE_SR, 16000).to(device)  # (AF.resample rebuilt this filter every call: ~13% of the critic's CPU)
        self.crop, self.steps, self.sway = crop, steps, sway
        self.guidance, self.pg, self.cfg_from, self.cfg_until = 1.0, 1.0, 0.0, 1.0  # (12-01) guided rollout (cfg.critic_*)
        # (12-06 V20b, Solver spec) clean_prompt models: known frames pinned clean in the conditional (and anti-voice) pass,
        # noised to the step level in the u / np passes, clean in the output; anti_voice > 0 adds the site's (c - av) pass
        self.clean_prompt, self.sigma_min, self.anti_voice = False, 0.0, 0.0
        self.cfg_text_only = False  # (12-09, cfg.critic_cfg_text_only) the "u" pass keeps prompt + reference (as dacts.model.CFG_TEXT_ONLY)
        self.group = 1  # rows fingerprinted per call (cfg.critic_group; 1 = one at a time, the least memory)
        self.bf16 = False  # (2026-11-09, cfg.critic_bf16) decode + fingerprint under bf16 autocast instead of fp32
        assert compile_mode in ("", "default", "graphs"), compile_mode
        self.compile_mode = compile_mode
        self._step, self._decode = None, self.kvae.decode
        self._edit_gen = None  # (word-gap critic windows: which frames of the take are generated)
        if compile_mode and str(device).startswith("cuda"):
            self._decode = torch.compile(self.kvae.decode, dynamic=False)

    def _compiled_step(self, decoder):
        """One rollout step, checkpointed INSIDE the compiled region (a compiled module inside an eager checkpoint
        recompiled during the recomputation, 2026-10-30): one decoder call, recomputed in the backward."""
        if self._step is None:
            def step(x, t, cond, mask, g, ctx, ref):
                def run(x_):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return decoder.forward(x_, t, cond, mask, g, ctx=ctx, ref=ref).float()
                return checkpoint(run, x, use_reentrant=False)
            self._step = torch.compile(step, dynamic=False, mode="reduce-overhead" if self.compile_mode == "graphs" else None)
        return self._step

    def _prec(self):
        """the decode + fingerprint precision: fp32 (autocast off, as before) or bf16 autocast (cfg.critic_bf16)."""
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.bf16 else torch.autocast(device_type="cuda", enabled=False)

    def wav44(self, z):
        """normalized latents (B, T, 64) -> the codec's own 44.1 kHz waves (B, N), differentiable."""
        return self._decode(self.latent.denormalize(z.float()).transpose(1, 2))[:, 0]

    def wav16(self, z):
        """normalized latents (B, T, 64) -> 16 kHz waves (B, S), differentiable."""
        return self.rs(self.wav44(z))

    def letters(self, a):
        """16 kHz waves -> the word critic's per-frame letter log-probabilities (B, F, V), fp32."""
        self.asr.eval()  # (dropout / layer drop off even if a parent .train() reached it)
        a = (a - a.mean(-1, keepdim=True)) / (a.var(-1, keepdim=True) + 1e-7).sqrt()
        return F.log_softmax(self.asr(input_values=a).logits.float(), -1)

    def _word_ctc(self, lr_, lh):
        """CTC loss per letter of the take's letter log-probs lh (B, F, V) against the greedy letters of the real crop's
        lr_ (repeats collapsed, blanks dropped). -> (B,) losses, (B,) bool: rows with >= 3 letters (else weight 0)."""
        blank = int(self.asr.config.pad_token_id)
        labs = []
        for ids in lr_.argmax(-1):
            ids = torch.unique_consecutive(ids)
            labs.append(ids[ids != blank])
        n = torch.tensor([len(x) for x in labs], device=lh.device)
        tgt = torch.nn.utils.rnn.pad_sequence(labs, batch_first=True, padding_value=blank) if int(n.max()) else lh.new_zeros(len(labs), 1, dtype=torch.long)
        il = torch.full((lh.shape[0],), lh.shape[1], dtype=torch.long, device=lh.device)
        loss = F.ctc_loss(lh.transpose(0, 1), tgt, il, n.clamp(min=1), blank=blank, reduction="none", zero_infinity=True)
        return loss / n.clamp(min=1), n >= 3

    def embed(self, z, a=None):
        """normalized latents (B, T, 64) -> unit x-vectors (B, 512), differentiable. a: the crop's 16 kHz wave if made."""
        a = self.wav16(z) if a is None else a
        if self.campp:  # raw 16 kHz wave in; fbank + per-clip mean removal inside, unit vectors out
            return self.sv(a)
        a = (a - a.mean(-1, keepdim=True)) / (a.var(-1, keepdim=True) + 1e-7).sqrt()  # the feature extractor's normalisation
        return F.normalize(self.sv(input_values=a).embeddings.float(), dim=-1)

    def rollout(self, decoder, ci, fast: bool = False, x=None):
        """The model's own clone of the windows in ci (patched, normalized latents), gradient through every step.
        fast: the compiled decoder, every step's activations kept (no checkpoint recomputation): it runs after the
        main step's graph is freed, and 4 steps x a few 6 s windows weigh less than one training batch."""
        n = self.steps
        u = torch.linspace(0, 1, n + 1)
        ts_f = (u + self.sway * (torch.cos(math.pi / 2 * u) - 1 + u)).tolist()  # (as synthesize: steps crowd the start)
        if x is None and self._teach:
            return self._teach_rollout(decoder, ci, fast)
        x = torch.randn_like(ci["x1"]) if x is None else x
        b = x.shape[0]
        pin = self._pin_parts(ci, x)
        if self.guidance != 1.0 or self.pg != 1.0 or self.anti_voice > 0 or self.solver == "midpoint_reuse":
            return self._rollout_guided(decoder, ci, x, ts_f, pin)
        pc = (lambda x_: x_) if pin is None else (lambda x_: torch.where(pin[0], pin[1].to(x_.dtype), x_))  # noqa: E731
        if self.compile_mode and x.is_cuda and not fast:
            f = self._compiled_step(decoder)
            if self.compile_mode == "graphs":
                torch.compiler.cudagraph_mark_step_begin()
            for k in range(n):
                tk = torch.full((b,), ts_f[k], device=x.device)
                x = x + (ts_f[k + 1] - ts_f[k]) * f(pc(x), tk, ci["cond"], ci["mask"], ci["g"], ci["ctx"], ci["ref"])
            return pc(x)
        for k in range(n):
            tk = torch.full((b,), ts_f[k], device=x.device)

            def step(x_, tk_=tk):  # (.forward: the plain decoder -- train.py's compiled one recompiles inside the
                # checkpoint's recomputation and no longer matches what the forward pass saved, 2026-10-30)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x_.is_cuda):
                    return decoder.forward(x_, tk_, ci["cond"], ci["mask"], ci["g"], ctx=ci["ctx"], ref=ci["ref"]).float()
            if fast:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                    v = decoder(pc(x), tk, ci["cond"], ci["mask"], ci["g"], ctx=ci["ctx"], ref=ci["ref"]).float()
                x = x + (ts_f[k + 1] - ts_f[k]) * v
            else:
                x = x + (ts_f[k + 1] - ts_f[k]) * checkpoint(step, pc(x), use_reentrant=False)
        return pc(x)

    def _teach_rollout(self, decoder, ci, fast):
        """(12-10 step teacher) pairs [0, 0, 1, 1, ...] get one noise per pair; the student rollout runs on every row as
        today (fixed shapes), then each pair's copy B (odd rows) is replaced by the no-gradient Ultra take from the same noise."""
        x = torch.randn_like(ci["x1"])
        B = x.shape[0]
        h2 = min(int(ci.get("n_real", B)), B) // 2 * 2
        x[1:h2:2] = x[0:h2:2]
        xs = self.rollout(decoder, ci, fast, x=x)
        if h2 == 0:
            return xs
        odd = torch.arange(1, h2, 2, device=x.device)
        sub = {}
        for k, v in ci.items():
            if k == "ref" and v is not None:
                sub[k] = tuple(r[odd] for r in v)
            else:
                sub[k] = v[odd] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v
        with torch.no_grad():
            xb = self._teacher(decoder, sub, x[odd].clone())
        xs = xs.clone()
        xs[odd] = xb.to(xs.dtype)
        return xs

    @torch.no_grad()
    def _teacher(self, decoder, ci, x):
        """(12-10) the Ultra sampler as the site runs it: midpoint, teacher_steps, the same sway / guidance as the rollout."""
        n = int(self.teacher_steps)
        u = torch.linspace(0, 1, n + 1)
        ts = (u + self.sway * (torch.cos(math.pi / 2 * u) - 1 + u)).tolist()
        pin = self._pin_parts(ci, x)
        pc = (lambda x_: x_) if pin is None else (lambda x_: torch.where(pin[0], pin[1].to(x_.dtype), x_))  # noqa: E731
        for k in range(n):
            dt = ts[k + 1] - ts[k]
            xm = x + 0.5 * dt * self._gvel(decoder, ci, x, ts[k], pin)
            x = x + dt * self._gvel(decoder, ci, xm, ts[k] + 0.5 * dt, pin)
        return pc(x)

    @torch.no_grad()
    def _gvel(self, decoder, ci, x, t, pin):
        """one guided velocity, no gradient, the passes of _rollout_guided at time t (plain decoder: any batch size)"""
        b = x.shape[0]
        cond, mask, g, ctx, ref = ci["cond"], ci["mask"], ci["g"], ci["ctx"], ci["ref"]
        zc = None if ctx is None else torch.zeros_like(ctx)
        ref_off = None if ref is None else (ref[0], ref[1], torch.zeros_like(ref[2]))
        pc = (lambda x_: x_) if pin is None else (lambda x_: torch.where(pin[0], pin[1].to(x_.dtype), x_))  # noqa: E731
        ctx_av = None
        kn_ = ci.get("known")
        kn_ = pin[0] if pin is not None else (None if kn_ is None or not bool(kn_.any()) else kn_[..., None].bool())
        if self.anti_voice > 0 and ctx is not None and kn_ is not None:
            kf = kn_.to(ctx.dtype)
            D_ = x.shape[-1]
            pm = (ctx[..., :D_] * kf).sum(1, keepdim=True) / kf.sum(1, keepdim=True).clamp(min=1)
            ctx_av = ctx.clone()
            ctx_av[..., :D_] = (ctx[..., :D_] - pm) * kf
        tk = torch.full((b,), float(t), device=x.device)
        xc = pc(x)
        xn = x if pin is None else torch.where(pin[0], ((1 - (1 - self.sigma_min) * t) * pin[2] + t * pin[1]).to(x.dtype), x)
        P = [("c", cond, xc, ctx, ref)]
        if self.guidance != 1.0 and self.cfg_from <= t < self.cfg_until:
            P.append(("u", torch.zeros_like(cond), xn, ctx if self.cfg_text_only else zc, ref if self.cfg_text_only else ref_off))
        if self.pg != 1.0 and ctx is not None:
            P.append(("np", cond, xn, zc, ref_off))
        if ctx_av is not None:
            P.append(("av", cond, x if pin is None else torch.where(pin[0], ctx_av[..., : x.shape[-1]].to(x.dtype), x), ctx_av, ref))
        cat2 = lambda a, k: None if a is None else torch.cat([a] * k)  # noqa: E731
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = decoder.forward(torch.cat([p[2] for p in P]), torch.cat([tk] * len(P)), torch.cat([p[1] for p in P]),
                                  cat2(mask, len(P)), cat2(g, len(P)),
                                  ctx=None if ctx is None else torch.cat([p[3] for p in P]),
                                  ref=None if ref is None else tuple(torch.cat([p[4][i] for p in P]) for i in range(3))).float()
        V = {p[0]: out[i * b:(i + 1) * b] for i, p in enumerate(P)}
        v = V["c"]
        if "u" in V:
            v = v + (self.guidance - 1.0) * (V["c"] - V["u"])
        if "np" in V:
            v = v + (self.pg - 1.0) * (V["c"] - V["np"])
        if "av" in V:
            v = v + self.anti_voice * (V["c"] - V["av"])
        return v

    def _pin_parts(self, ci, x0):
        """(12-06) (known mask (B,T,1), clean prompt frames, starting noise) for clean_prompt models, else None."""
        kn, ctx = ci.get("known"), ci.get("ctx")
        if not self.clean_prompt or kn is None or ctx is None or not bool(kn.any()):
            return None
        return kn[..., None].bool(), ctx[..., : x0.shape[-1]], x0.detach().clone()

    def _rollout_guided(self, decoder, ci, x, ts_f, pin=None):
        """(12-01) The rollout as the site clones: per step the conditional pass (gradient, checkpointed) plus, without
        gradient, the unconditional pass (no text, no prompt, no reference; voice / style labels kept, as synthesize)
        from t >= cfg_from, and the no-prompt pass (text kept, no prompt, no reference) for prompt guidance.
        v = vc + (w - 1)(vc - vu) + (pg - 1)(vc - vnp): the gradient reaches the model through vc only."""
        b = x.shape[0]
        cond, mask, g, ctx, ref = ci["cond"], ci["mask"], ci["g"], ci["ctx"], ci["ref"]
        zc = None if ctx is None else torch.zeros_like(ctx)
        ref_off = None if ref is None else (ref[0], ref[1], torch.zeros_like(ref[2]))

        def cat2(a, k):  # the extra passes stacked on the batch (one decoder call)
            return None if a is None else torch.cat([a] * k)
        ctx_av = None
        kn_ = ci.get("known")  # (12-07 v18av) the prompt frames: pin's mask for clean_prompt models, ci["known"] otherwise (v18.5)
        kn_ = pin[0] if pin is not None else (None if kn_ is None or not bool(kn_.any()) else kn_[..., None].bool())
        if self.anti_voice > 0 and ctx is not None and kn_ is not None:  # the same prompt, its voice colour removed (as synthesize)
            kf = kn_.to(ctx.dtype)
            D_ = x.shape[-1]
            pm = (ctx[..., :D_] * kf).sum(1, keepdim=True) / kf.sum(1, keepdim=True).clamp(min=1)
            ctx_av = ctx.clone()
            ctx_av[..., :D_] = (ctx[..., :D_] - pm) * kf
        pc = (lambda x_: x_) if pin is None else (lambda x_: torch.where(pin[0], pin[1].to(x_.dtype), x_))  # noqa: E731

        for k in range(len(ts_f) - 1):
            tk = torch.full((b,), ts_f[k], device=x.device)

            def step(x_, tk_=tk):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x_.is_cuda):
                    return decoder.forward(x_, tk_, cond, mask, g, ctx=ctx, ref=ref).float()
            xc = pc(x)
            if self.compile_mode and x.is_cuda:  # (the old rollout's compiled, checkpointed step for the gradient pass)
                vc = self._compiled_step(decoder)(xc, tk, cond, mask, g, ctx, ref)
            else:
                vc = checkpoint(step, xc, use_reentrant=False)
            xd = x.detach()
            xn = xd if pin is None else torch.where(pin[0], ((1 - (1 - self.sigma_min) * ts_f[k]) * pin[2] + ts_f[k] * pin[1]).to(xd.dtype), xd)
            P = []  # (name, cond, x in, ctx, ref): u / np as the site's no-flag rows, av with its own (voice-less) prompt pinned
            if self.guidance != 1.0 and self.cfg_from <= ts_f[k] < self.cfg_until:  # (the site: 0.1 <= t < 0.7, cfg_until default)
                P.append(("u", torch.zeros_like(cond), xn, ctx if self.cfg_text_only else zc, ref if self.cfg_text_only else ref_off))
            if self.pg != 1.0 and ctx is not None:
                P.append(("np", cond, xn, zc, ref_off))
            if ctx_av is not None:
                P.append(("av", cond, xd if pin is None else torch.where(pin[0], ctx_av[..., : xd.shape[-1]].to(xd.dtype), xd),
                          ctx_av, ref))  # (v18.5: the same x as the conditional pass, as synthesize)
            if P:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                    out = decoder.forward(torch.cat([p[2] for p in P]), torch.cat([tk] * len(P)), torch.cat([p[1] for p in P]),
                                          cat2(mask, len(P)), cat2(g, len(P)),
                                          ctx=None if ctx is None else torch.cat([p[3] for p in P]),
                                          ref=None if ref is None else tuple(torch.cat([p[4][i] for p in P]) for i in range(3))).float()
                V = {p[0]: out[i * b:(i + 1) * b] for i, p in enumerate(P)}
                # (Solver 12-01) straight-through: the guidance delta is a constant in the backward. Same forward values;
                # backward = the old rollout's chain (I + dt Jc) along the guided path. Through vc it would be
                # I + 4 dt Jc: sign-flipped and up to 3x too large over the last steps.
                gd = 0.0
                if "u" in V:
                    gd = gd + (self.guidance - 1.0) * (vc - V["u"])
                if "np" in V:
                    gd = gd + (self.pg - 1.0) * (vc - V["np"])
                if "av" in V:
                    gd = gd + self.anti_voice * (vc - V["av"])
                v = vc + gd.detach()
            else:
                gd = None
                v = vc
            dt = ts_f[k + 1] - ts_f[k]
            if self.solver == "midpoint_reuse":
                # (12-17 v18cf) the site's Full (dacts/model.py synthesize, guide_reuse): half a step with the full guided
                # velocity, then the CONDITIONAL pass alone at the midpoint (gradient, checkpointed) + this step's guidance
                # delta reused (constant in the backward, as above).
                tm = torch.full((b,), ts_f[k] + 0.5 * dt, device=x.device)
                xm = pc(x + 0.5 * dt * v)

                def step_m(x_, tk_=tm):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x_.is_cuda):
                        return decoder.forward(x_, tk_, cond, mask, g, ctx=ctx, ref=ref).float()
                if self.compile_mode and x.is_cuda:
                    vcm = self._compiled_step(decoder)(xm, tm, cond, mask, g, ctx, ref)
                else:
                    vcm = checkpoint(step_m, xm, use_reentrant=False)
                v = vcm if gd is None else vcm + gd.detach()
            x = x + dt * v
        return pc(x)

    def peek_distill(self, ci) -> bool:
        """(12-11) will the next forward(ci) be a step-distillation call? (train.py sizes its gradient apart)"""
        if self.step_distill <= 0 or self.agree_w <= 0 or ci.get("edit") or self.group % 2:
            return False
        B = ci["x1"].shape[0]
        h = min(int(ci.get("n_real", B)), B) if ci.get("pair_all") else min(int(ci.get("n_real", B)), B) // 2
        return h > 0 and (self._dcalls + 1) % self.step_distill == 0

    def _gvel_rows(self, decoder, ci, x, t, pin, grad):
        """(12-11) one guided velocity with a per-row time t (B,): the passes of _rollout_guided; the text guidance only on
        rows with cfg_from <= t < cfg_until. grad: the conditional pass carries the gradient (checkpointed), the guidance
        deltas are constants (straight-through, as _rollout_guided)."""
        b = x.shape[0]
        cond, mask, g, ctx, ref = ci["cond"], ci["mask"], ci["g"], ci["ctx"], ci["ref"]
        zc = None if ctx is None else torch.zeros_like(ctx)
        ref_off = None if ref is None else (ref[0], ref[1], torch.zeros_like(ref[2]))
        cat2 = lambda a, k: None if a is None else torch.cat([a] * k)  # noqa: E731
        pc = (lambda x_: x_) if pin is None else (lambda x_: torch.where(pin[0], pin[1].to(x_.dtype), x_))  # noqa: E731
        ctx_av = None
        kn_ = ci.get("known")
        kn_ = pin[0] if pin is not None else (None if kn_ is None or not bool(kn_.any()) else kn_[..., None].bool())
        if self.anti_voice > 0 and ctx is not None and kn_ is not None:
            kf = kn_.to(ctx.dtype)
            D_ = x.shape[-1]
            pm = (ctx[..., :D_] * kf).sum(1, keepdim=True) / kf.sum(1, keepdim=True).clamp(min=1)
            ctx_av = ctx.clone()
            ctx_av[..., :D_] = (ctx[..., :D_] - pm) * kf
        tt = t.view(-1, 1, 1)
        fl = getattr(decoder, "flag_on", False)

        def cpass(x_):  # (the checkpoint recomputes this in the backward, after the flag is reset: it carries its own flag)
            f0 = getattr(decoder, "flag_on", False)
            decoder.flag_on = fl
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x_.is_cuda):
                    return decoder.forward(x_, t, cond, mask, g, ctx=ctx, ref=ref).float()
            finally:
                decoder.flag_on = f0
        xc = pc(x)
        vc = checkpoint(cpass, xc, use_reentrant=False) if grad else cpass(xc)
        xd = x.detach()
        xn = xd if pin is None else torch.where(pin[0], ((1 - (1 - self.sigma_min) * tt) * pin[2] + tt * pin[1]).to(xd.dtype), xd)
        P = []
        on_u = ((t >= self.cfg_from) & (t < self.cfg_until)).float().view(-1, 1, 1)
        if self.guidance != 1.0 and bool(on_u.any()):
            P.append(("u", torch.zeros_like(cond), xn, ctx if self.cfg_text_only else zc, ref if self.cfg_text_only else ref_off))
        if self.pg != 1.0 and ctx is not None:
            P.append(("np", cond, xn, zc, ref_off))
        if ctx_av is not None:
            P.append(("av", cond, xd if pin is None else torch.where(pin[0], ctx_av[..., : xd.shape[-1]].to(xd.dtype), xd), ctx_av, ref))
        if not P:
            return vc
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = decoder.forward(torch.cat([p[2] for p in P]), torch.cat([t] * len(P)), torch.cat([p[1] for p in P]),
                                  cat2(mask, len(P)), cat2(g, len(P)),
                                  ctx=None if ctx is None else torch.cat([p[3] for p in P]),
                                  ref=None if ref is None else tuple(torch.cat([p[4][i] for p in P]) for i in range(3))).float()
        V = {p[0]: out[i * b:(i + 1) * b] for i, p in enumerate(P)}
        vcd = vc.detach()
        gd = 0.0
        if "u" in V:
            gd = gd + (self.guidance - 1.0) * on_u * (vcd - V["u"])
        if "np" in V:
            gd = gd + (self.pg - 1.0) * (vcd - V["np"])
        if "av" in V:
            gd = gd + self.anti_voice * (vcd - V["av"])
        return vc + gd

    def _distill(self, decoder, ci, weight, patch):
        """(12-11 Solver, v18sd) step distillation with a switch. Teacher: guided midpoint over teacher_steps (Ultra), no
        gradient, flag off; its states at Full's grid points (every (teacher_steps / full_steps)-th point of the same sway
        grid). Student: per row one Full step k, from the teacher's state at k, ONE guided midpoint step with gradient, flag
        ON. Loss: mean over generated frames of ((student end - teacher end) / dt)^2. -> (loss detached, loss detached)."""
        B = ci["x1"].shape[0]
        nr = min(int(ci.get("n_real", B)), B)
        if nr == 0:
            return None
        ci = {k: ((tuple(r[:nr] for r in v) if k == "ref" and v is not None else
                   v[:nr] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v)) for k, v in ci.items()}
        n, nf = int(self.teacher_steps), int(self.full_steps)
        assert n % nf == 0, (n, nf)
        r_ = n // nf
        u = torch.linspace(0, 1, n + 1)
        ts = (u + self.sway * (torch.cos(math.pi / 2 * u) - 1 + u)).tolist()
        x0 = torch.randn_like(ci["x1"])
        pin = self._pin_parts(ci, x0)
        dev = x0.device
        flag0 = getattr(decoder, "flag_on", False)
        try:
            decoder.flag_on = False
            S, x = [x0.clone()], x0.clone()
            with torch.no_grad():
                for k in range(n):
                    dt = ts[k + 1] - ts[k]
                    tk = torch.full((nr,), ts[k], device=dev)
                    xm = x + 0.5 * dt * self._gvel_rows(decoder, ci, x, tk, pin, False)
                    x = x + dt * self._gvel_rows(decoder, ci, xm, tk + 0.5 * dt, pin, False)
                    if (k + 1) % r_ == 0:
                        S.append(x.clone())
            S = torch.stack(S)  # (nf + 1, nr, T, C)
            kk = torch.randint(nf, (nr,), device=dev)
            ar = torch.arange(nr, device=dev)
            xa, xb = S[kk, ar], S[kk + 1, ar]
            tg = torch.tensor(ts, device=dev)
            t0, t1 = tg[kk * r_], tg[(kk + 1) * r_]
            dt = (t1 - t0).view(-1, 1, 1)
            decoder.flag_on = True
            xm = xa + 0.5 * dt * self._gvel_rows(decoder, ci, xa, t0, pin, True)
            xs = xa + dt * self._gvel_rows(decoder, ci, xm, t0 + 0.5 * (t1 - t0), pin, True)
            decoder.flag_on = False  # (12-11 Solver) the same step with the flag OFF, no gradient: the switch's gain on the same calls
            with torch.no_grad():
                xm0 = xa + 0.5 * dt * self._gvel_rows(decoder, ci, xa, t0, pin, False)
                xs0 = xa + dt * self._gvel_rows(decoder, ci, xm0, t0 + 0.5 * (t1 - t0), pin, False)
        finally:
            decoder.flag_on = flag0
        gm = ci["gen"].to(xs.dtype)  # (nr, T) generated frames (patched frames: the latents' own time axis)
        err = (((xs - xb) / dt) ** 2).mean(-1)
        loss = (err * gm).sum() / gm.sum().clamp(min=1.0)
        self.last_step_err = loss.detach()
        self.last_step_err_off = (((((xs0 - xb) / dt) ** 2).mean(-1) * gm).sum() / gm.sum().clamp(min=1.0)).detach()
        if weight is not None:
            (weight * loss).backward()
            return loss.detach(), loss.detach()
        return loss, loss.detach()

    def forward(self, decoder, ci, patch: int = 1, fast: bool = False, weight: float | None = None):
        """-> (loss, mean cosine) or None when no window has room for a crop of the take and of its prompt.
        weight: backpropagate weight * loss right here and return the loss detached. Same gradients, far less memory:
        each row's decode + fingerprint graph (~2.5 GB in fp32, speedups/scratch/critic_mem.py) is backpropagated into
        the take and freed before the next row, then the rollout once -- holding all rows' graphs for one backward ran
        the 15 GB card out of memory on most critic steps (v14xl-vc1: 242 of its 251 skipped batches, 2026-10-30)."""
        from .model import unpatchify
        self._paired = False
        self._teach = False
        self.last_kind = "voice"
        if self.peek_distill(ci):  # (12-11 v18sd) a step-distillation call: no voice / word / agreement terms
            self._dcalls += 1
            self.last_kind = "distill"
            self.last_agree = self.last_step = None
            return self._distill(decoder, ci, weight, patch)
        if self.step_distill > 0 and self.agree_w > 0 and not ci.get("edit") and self.group % 2 == 0:
            self._dcalls += 1  # (counts every pairable call, so every Nth one distils)
        if self.agree_w > 0 and not ci.get("edit"):
            ci = self._pair(ci)
            if self.step_teacher > 0 and self._paired:  # (12-10) every Nth paired call: same noise, copy B = the Ultra teacher
                self._pcalls += 1
                self._teach = self._pcalls % self.step_teacher == 0
        rw = getattr(self, "ref_weight", None)  # (11-24) the word critic follows the call's weight (see _grouped)
        self._wscale = float(weight) / rw if (weight is not None and rw) else 1.0
        # where the crops can go, copied to the CPU while the rollout is queued: no GPU wait per row below
        gk = torch.stack([ci["gen"], ci["known"]]).repeat_interleave(patch, dim=2)
        ev = None
        if gk.is_cuda:
            gk, ev = gk.to("cpu", non_blocking=True), torch.cuda.Event()
            ev.record()
        xh = unpatchify(self.rollout(decoder, ci, fast), patch)
        x1 = unpatchify(ci["x1"], patch)
        if ev is not None:
            ev.synchronize()
        gen, known = gk[0], gk[1]
        nr = ci.get("n_real", gen.shape[0])  # (filler rows past n_real: rolled out for the fixed shape, never scored)
        gen, known = gen[:nr], known[:nr]
        L, cos = self.crop, []
        self._edit_gen = None
        if ci.get("edit"):  # (word-gap rows) one crop per row, centred on the gap, the SAME frames as the real target
            ok_g, ok_k = [], []
            for i in range(gen.shape[0]):
                gi = gen[i].nonzero().flatten()
                if not len(gi) or gen.shape[1] < L:
                    ok_g.append(gen.new_zeros(0)); ok_k.append((gen.new_zeros(0), L))
                    continue
                s_ = int(min(max(int((gi[0] + gi[-1]) // 2) - L // 2, 0), gen.shape[1] - L))
                ok_g.append(torch.tensor([s_])); ok_k.append((torch.tensor([s_]), L))
            self._edit_gen = gen.to(xh.device)
        else:
            ok_g = [gen[i].unfold(0, L, 1).all(-1).nonzero().flatten() if gen.shape[1] >= L else gen.new_zeros(0)
                    for i in range(gen.shape[0])]
            ok_k = []
            for i in range(gen.shape[0]):
                for kl in (L, 100):  # an all-prompt stretch: 3 s, else 2 s (same-clip prompts can sit on both sides)
                    k_ok = known[i].unfold(0, kl, 1).all(-1).nonzero().flatten() if known.shape[1] >= kl else known.new_zeros(0)
                    if len(k_ok):
                        break
                ok_k.append((k_ok, kl))
        n = sum(1 for g_ok, (k_ok, _) in zip(ok_g, ok_k) if len(g_ok) and len(k_ok))  # rows in the mean (no random draws)
        take = xh if weight is None else xh.detach().requires_grad_()
        # d(weight * (1 - mean cos)) / d cos_i as the one backward computed it: (-weight) / n, in fp32
        seed = torch.full((1,), -weight, device=xh.device) / n if weight is not None and n else None
        if self.group > 1:
            return self._grouped(xh, x1, take, seed, ok_g, ok_k, nr)
        for i in range(nr):
            g_ok, (k_ok, kl) = ok_g[i], ok_k[i]
            if not len(g_ok) or not len(k_ok):
                continue
            # (the draws stay between the rows' fingerprints: WavLM's layer drop draws from the same CPU generator)
            s = int(g_ok[torch.randint(len(g_ok), (1,))])
            ks = int(k_ok[torch.randint(len(k_ok), (1,))])
            with self._prec():
                with torch.no_grad():
                    er = self.embed(x1[i:i + 1, ks:ks + kl])
                eh = self.embed(self._crop(take, x1, i, s, L)[None])
            c_i = (eh * er).sum(-1)
            if seed is not None:
                c_i.backward(seed)  # into take.grad; this row's graph is freed here
                c_i = c_i.detach()
            cos.append(c_i)
        if not cos:
            return None
        c = torch.cat(cos).mean()
        if seed is not None:
            xh.backward(take.grad)  # the rollout: gradients into the decoder, as (weight * loss).backward() did
            return (1 - c).detach(), c.detach()
        return 1 - c, c.detach()

    def _pair(self, ci):
        """(12-08 seed agreement) the first n_real // 2 rows, each twice in place ([0, 0, 1, 1, ...]), the rest filler as
        critic_windows makes it. Same row count and shapes (the compiled rollout / decode are unchanged); rollout() draws
        its own noise per row, so the two copies of a row get different starting noise."""
        B = ci["x1"].shape[0]
        if ci.get("pair_all") and self.group % 2 == 0:
            # (12-08 Solver sweep, cfg.critic_pair_pool) the pool handed out half a call's worth of real rows: every one
            # twice ([0, 0, 1, 1, ...]), no filler. The batch doubles to the usual call size (the compiled shapes are the
            # ones a call has today) and the harvested rows 4..7 are no longer thrown away.
            h = min(int(ci.get("n_real", B)), B)
            if h == 0:
                return ci
            idx = torch.arange(h).repeat_interleave(2).to(ci["x1"].device)
        else:
            h = min(int(ci.get("n_real", B)), B) // 2
            if h == 0 or self.group % 2:
                return ci
            idx = torch.cat([torch.arange(h).repeat_interleave(2), torch.zeros(B - 2 * h, dtype=torch.long)]).to(ci["x1"].device)
        take = lambda a: a[idx] if torch.is_tensor(a) and a.dim() >= 1 and a.shape[0] == B else a  # noqa: E731
        out = {}
        for k, v in ci.items():
            if k == "ref" and v is not None:
                out[k] = tuple(take(r) for r in v)
            else:
                out[k] = take(v)
        out["n_real"] = 2 * h
        self._paired = True
        return out

    def _crop(self, take, x1, i, s, L):
        """the take's crop of row i; on word-gap windows only its generated frames, the rest the real recording
        (gradient flows through the filled-in words only)"""
        c = take[i, s:s + L]
        if self._edit_gen is None:
            return c
        return torch.where(self._edit_gen[i, s:s + L, None], c, x1[i, s:s + L].to(c.dtype))

    def _grouped(self, xh, x1, take, seed, ok_g, ok_k, nr):
        """forward()'s per-row loop with the fingerprints in groups of self.group rows (2026-11-07, you: "make the jobs
        bigger"): one decode + WavLM call per group instead of per row. Shapes stay fixed -- every group is padded to
        `group` rows by repeating its first row, the padding's cosines get a zero seed and are left out of the mean --
        so the compiled KVAE decode sees (group, crop) and at most two prompt lengths, never a new shape. The crops are
        all drawn first (other dice than the per-row loop, the same distribution); the maths per row is unchanged."""
        L, G, dev = self.crop, self.group, xh.device
        draws = {}
        for i in range(nr):
            g_ok, (k_ok, kl) = ok_g[i], ok_k[i]
            if len(g_ok) and len(k_ok):
                draws[i] = (int(g_ok[torch.randint(len(g_ok), (1,))]), int(k_ok[torch.randint(len(k_ok), (1,))]), kl)
        if self._paired:  # (12-08) both takes of a pair: the same crop of the take and of the prompt (same words; only the voice differs)
            for i in list(draws):
                if i % 2 == 1 and (i - 1) in draws:
                    draws[i] = draws[i - 1]
                elif i % 2 == 1:
                    draws.pop(i)
            for i in list(draws):
                if i % 2 == 0 and (i + 1) not in draws:
                    draws.pop(i)
        if not draws:
            return None
        rows = list(draws)
        chunks = lambda ids: [ids[c:c + G] for c in range(0, len(ids), G)]  # noqa: E731
        padded = lambda ch: ch + [ch[0]] * (G - len(ch))  # noqa: E731
        er, er2 = {}, {}
        with self._prec(), torch.no_grad():
            for kl in sorted({d[2] for d in draws.values()}):
                for ch in chunks([i for i in rows if draws[i][2] == kl]):
                    a_ = self.wav16(torch.stack([x1[i, draws[i][1]:draws[i][1] + kl] for i in padded(ch)]))
                    e = self.embed(None, a_)
                    er.update({i: e[q] for q, i in enumerate(ch)})
                    if self.sv2 is not None:
                        e2 = self.sv2(a_)
                        er2.update({i: e2[q] for q, i in enumerate(ch)})
        cos, cos2, words, cst, tops, ags, stp = [], [], [], [], [], [], []
        tch = self._paired and self._teach  # (12-10) copy B (odd rows) is the no-gradient teacher: voice / word terms on A only, x2
        use_c = self.contrast_w > 0 and len(self.bank) >= 32
        for ch in chunks(rows):
            pc = padded(ch)
            top = getattr(self, "top", None)
            with self._prec():
                a44 = self.wav44(torch.stack([self._crop(take, x1, i, draws[i][0], L) for i in pc]))
                ah = self.rs(a44)
                eh = self.embed(None, ah)
            c_g = (eh * torch.stack([er[i] for i in pc])).sum(-1)  # (G,)
            c_v = c_g
            if self.sv2 is not None:  # both verifiers, each against its own fingerprint of the prompt crop
                e2h = self.sv2(ah)
                c2 = (e2h * torch.stack([er2[i] for i in pc])).sum(-1)
                c_v = self.sv_w * c_g + self.sv2_w * c2
                cos2.append(c2[:len(ch)].detach())
            obj = None
            if seed is not None:
                rw_ = torch.cat([seed.expand(len(ch)), seed.new_zeros(G - len(ch))])
                if tch:  # A rows carry the pair's weight (same total as today), B rows (the teacher's take) none
                    rw_ = rw_ * torch.tensor([2.0 if i % 2 == 0 else 0.0 for i in ch] + [0.0] * (G - len(ch)), device=rw_.device)
                obj = (c_v * rw_).sum()
            if self._paired and len(ch) >= 2:  # (12-08) take A against take B of the same row (chunks hold whole pairs: G even)
                m_ = len(ch) // 2 * 2
                eB = eh[1:m_:2].detach() if tch else eh[1:m_:2]  # (12-10 step teacher: B is the target, never pulled)
                ag = (eh[0:m_:2] * eB).sum(-1)
                (stp if tch else ags).append(ag.detach())
                if self.sv2 is not None:  # (e2h from the voice term above)
                    ag = self.sv_w * ag + self.sv2_w * (e2h[0:m_:2] * (e2h[1:m_:2].detach() if tch else e2h[1:m_:2])).sum(-1)
                if seed is not None:  # weight x agree_w x (1 - mean over pairs): seed = -weight / n rows, pairs = n / 2
                    a_obj = (2.0 * self.agree_w) * (ag * seed).sum()
                    obj = a_obj if obj is None else obj + a_obj
            if use_c:  # the take must beat the nearest OTHER voice by m (padding rows weigh nothing)
                l_c, wrong, margin = contrast_loss(eh, torch.stack([er[i] for i in pc]), self.bank.e, self.contrast_m, self.contrast_tau)
                cst.append(torch.stack([l_c[:len(ch)].detach(), wrong[:len(ch)], margin[:len(ch)]], 1))
                if seed is not None:
                    real = torch.cat([seed.new_ones(len(ch)), seed.new_zeros(G - len(ch))])
                    obj = obj + (-seed) * self.contrast_w * (l_c * real).sum()  # (-seed = weight / n)
            if self.asr is not None:  # word critic on the same crops: the real clip's same frames as the target
                with self._prec():
                    with torch.no_grad():
                        lr_ = self.letters(self.wav16(torch.stack([x1[i, draws[i][0]:draws[i][0] + L] for i in pc])))
                    lh = self.letters(ah)
                # (Solver 11-14: a per-frame KL mostly scores spike TIMING -- 10 ms shift 1.9, other words 7.8; CTC against
                # the real crop's own greedy letters separates them 40-70x: shift 0.14, other words 10.2)
                kl, ok = self._word_ctc(lr_, lh)  # (G,) per-letter CTC loss, (G,) rows with >= 3 letters
                ok = ok & torch.cat([ok.new_ones(len(ch)), ok.new_zeros(G - len(ch))])
                if ok.any():
                    words.append(kl[ok].detach())
                if seed is not None:  # weight * mean over the scored rows (padding / near-silent rows weigh nothing)
                    # (11-24 Solver) scaled with the call's weight like the voice terms (_wscale = weight / cfg.critic_weight:
                    # 1.0 exactly as v17 ran; the pooled critic's own weight moved only the voice part, and nc ran away)
                    okw = ok.float()
                    if tch:  # (12-10) words on A only, x2 (B is the teacher's take)
                        okw = okw * torch.tensor([2.0 if i % 2 == 0 else 0.0 for i in ch] + [0.0] * (G - len(ch)), device=okw.device)
                    obj = obj + self.asr_weight * getattr(self, "_wscale", 1.0) * (kl * okw).sum() / len(rows)
            if top is not None and self._edit_gen is None:  # (2026-11-30) top-band judge: the take's 44.1 kHz crop vs
                # the real recording's SAME frames (training durations line the take up with x1, as the word critic uses)
                with self._prec(), torch.no_grad():
                    r44 = self.wav44(torch.stack([x1[i, draws[i][0]:draws[i][0] + L] for i in pc]))[:len(ch)]  # (padded: the compiled decode keeps one shape)
                # (11-30: the judge on whole 3 s crops needed > 2.4 GB on its own and froze v18: one random 1 s slice, the
                # same samples of take and real)
                n1 = min(44100, r44.shape[-1])
                o1 = int(torch.randint(0, r44.shape[-1] - n1 + 1, (1,)))
                g_top = top.step(a44[:len(ch), o1:o1 + n1], r44[:, o1:o1 + n1])
                if g_top is not None:
                    tops.append(g_top.detach())
                    if seed is not None:  # weight follows the call's (like the word critic), share of this call's rows
                        t_obj = self.top_w * getattr(self, "_wscale", 1.0) * g_top * len(ch) / len(rows)
                        if top.calls % 20 == 0 and obj is not None:  # (guard, as the word critic's wgrad_ratio): the top
                            # term's push on this chunk's audio vs the voice terms', logged as top_ratio
                            g1 = torch.autograd.grad(t_obj, a44, retain_graph=True)[0].norm()
                            g0 = torch.autograd.grad(obj, a44, retain_graph=True)[0].norm()
                            top.last["top_ratio"] = float(g1 / g0.clamp(min=1e-12))
                        obj = obj + t_obj
            if obj is not None:
                obj.backward()
                c_g = c_g.detach()
            cos.append(c_g[:len(ch)][0::2] if tch else c_g[:len(ch)])  # (12-10 teach calls: the student's rows only)
        self.last_word = torch.cat(words).mean() if words else None
        self.last_top = torch.stack(tops).mean() if tops else None
        self.last_cos2 = torch.cat(cos2).mean() if cos2 else None
        self.last_agree = torch.cat(ags).mean() if ags else None
        self.last_step = torch.cat(stp).mean() if stp else None
        self.last_contrast = torch.nanmean(torch.cat(cst), 0) if cst else None  # (loss, weight on wrong prompts, margin)
        if self.contrast_w > 0:
            self.bank.push(torch.stack([er[i] for i in rows]))
        c = torch.cat(cos).mean()
        if seed is not None:
            xh.backward(take.grad)
            return (1 - c).detach(), c.detach()
        return 1 - c, c.detach()
