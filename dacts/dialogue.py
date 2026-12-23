"""Grey Dialogue (2026-12-02, you: "for now I think we can go ahead with this idea"): two (later three) talkers
generated together. Layout = Solver review notes_solver/DIALOGUE_REVIEW.md, layout C:

- every talker is its own batch row, exactly as a single Grey take (own voice vector, reference, prompt, text,
  labels, mask); the rows of one conversation sit next to each other in the batch: a GROUP of G rows (G = 2, or 3
  with a third row that only listens)
- new: a partner look-up (PartnerBlock) after every 4th decoder block: the row's frames attend to the hidden states
  of the OTHER rows of its group at the same depth, with RoPE positions on the shared clock (every row of a group
  has the same prefix length, so frame index = conversation time in all of them). The partners' prompt frames and
  padding are hidden. Output projection starts at zero and a per-row gate (0 = no partner): at step 0 a group is
  exactly G independent Grey takes.
- everything else of FlowDecoder is unchanged; dialogue_forward() is FlowDecoder.forward's loop with the look-ups
  added (kept in this file so the running main trainer's code is not touched; merge into model.py for the main run).

Not here yet: <listen> / <voc> tokens, word-banded MAS, the Swift-RM turn onsets, the pair data loader.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dacts.model import _rms_norm, apply_rope, rope, timestep_embedding

PARTNER_EVERY = 4


class PartnerBlock(nn.Module):
    """Cross-attention from a talker's frames to its partners' frames, positions on the shared clock."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n_q, self.n_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.q_norm = nn.Parameter(torch.ones(self.hd))
        self.k_norm = nn.Parameter(torch.ones(self.hd))
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mem, mem_mask, rot_q, rot_k, gate):
        b, t, d = x.shape
        tm = mem.shape[1]
        q = self.q(self.n_q(x)).view(b, t, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(self.n_kv(mem)).view(b, tm, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(_rms_norm(q, self.q_norm.to(q.dtype)), *rot_q)
        k = apply_rope(_rms_norm(k.to(q.dtype), self.k_norm.to(q.dtype)), *rot_k)
        o = F.scaled_dot_product_attention(q, k, v.to(q.dtype), attn_mask=mem_mask[:, None, None, :])
        o = self.out(o.transpose(1, 2).reshape(b, t, d)) * OUT_SCALE
        return x + o * gate.to(o.dtype)[:, None, None]


# (Solver review 12-02, point 6) the new parts learn one step in eight at the main run's tiny rate (6e-6 with
# new_lr_mult 2): their zero-start outputs are scaled, so Adam's ~lr-sized steps move the output OUT_SCALE x faster
# (same effect as their own learning rate, without a new optimizer group that would shift the resume's group order)
OUT_SCALE = 16.0
TOK_SCALE = 16.0


def add_partner_blocks(decoder, every=PARTNER_EVERY):
    """Attach the look-ups to a FlowDecoder (zero start: the decoder's output does not change)."""
    d = decoder.blocks[0].attn.out.in_features
    n = len(decoder.blocks) // every
    decoder.partner_x = nn.ModuleList([PartnerBlock(d, decoder.heads) for _ in range(n)]).to(
        next(decoder.parameters()).device)
    decoder.partner_every = every
    return decoder.partner_x


def group_memory(h, key_ok, G):
    """h: (B, T, d) with B = groups x G, rows of a group contiguous. Returns each row's partners concatenated along
    time: mem (B, (G-1) T, d) and its key mask (B, (G-1) T)."""
    b, t, d = h.shape
    hg, kg = h.view(b // G, G, t, d), key_ok.view(b // G, G, t)
    mem = torch.cat([torch.roll(hg, -j, dims=1) for j in range(1, G)], dim=2).reshape(b, (G - 1) * t, d)
    km = torch.cat([torch.roll(kg, -j, dims=1) for j in range(1, G)], dim=2).reshape(b, (G - 1) * t)
    return mem, km


def partner_keys(mask, known, gate):
    """Keys a row may read in its partners. known: (B, T) frames to hide (an UNRELATED voice clip as prompt); None =
    all real frames visible (v1: the prefix is the same conversation, real context; and a fully known lane is the
    editor's "re-make one talker against a fixed partner", Solver review point 3)."""
    ok = mask.bool() if known is None else (mask.bool() & ~known.bool())
    return ok


def dialogue_forward(dec, x_t, t, cond, mask, G, g=None, ctx=None, ref=None, known=None, gate=None, tap=None):
    # known: frames hidden from the partners (None in v1: see partner_keys)
    """FlowDecoder.forward (model.py) + the partner look-ups. G = rows per group. gate: (B,) 1 = listen to the
    partners, 0 = a plain single take (also for the "u" / "np" guidance passes keep it ON: Solver review).
    known: (B, T) prompt frames, hidden from the partners. Beat / notes / flex are not used by dialogue rows."""
    b = x_t.shape[0]
    assert b % G == 0, (b, G)
    if gate is None:
        gate = torch.ones(b, device=x_t.device)
    h = dec.inp(torch.cat([x_t, cond.to(x_t.dtype)], dim=-1))
    if ctx is not None and dec.ctx_in is not None:
        k = dec.ctx_in.in_features
        h = h + dec.ctx_in(ctx[..., :k].to(h.dtype))
        if ctx.shape[-1] > k and dec.clab_in is not None:
            h = h + dec.clab_in(ctx[..., k:].to(h.dtype))
    c = dec.t_mlp(timestep_embedding(t).to(dec.t_mlp[0].weight.dtype))
    if g is not None:
        c = c + dec.g_proj(g)
    T = h.shape[1]
    rot = rope(T, h.shape[-1] // dec.heads, h.device)
    rot_k = tuple(r.repeat(G - 1, 1) for r in rot)  # partners' frames on the same clock
    key_ok = partner_keys(mask, known, gate)
    tapped = []
    n, saved = len(dec.blocks), []
    half = n // 2 if dec.skip_up is not None else 0
    every = getattr(dec, "partner_every", PARTNER_EVERY)
    px = getattr(dec, "partner_x", None)
    for i, blk in enumerate(dec.blocks):
        if half and i >= n - half:
            k = i - (n - half)
            h = h + dec.skip_up[k](dec.skip_down[k](dec.skip_norm[k](saved[n - 1 - i])))
        h = blk(h, mask, rot, c, None)
        if ref is not None and dec.ref_x is not None and (i + 1) % dec.ref_every == 0 and i // dec.ref_every < len(dec.ref_x):
            if getattr(dec, "ref_f", None) is not None:  # (12-09 ref_frames, as FlowDecoder.forward)
                T0 = dec.ref_tok
                h = dec.ref_x[i // dec.ref_every](h, ref[0][:, :T0], ref[1][:, :T0], ref[2])
                h = dec.ref_f[i // dec.ref_every](h, ref[0], ref[1], ref[2])
            else:
                h = dec.ref_x[i // dec.ref_every](h, ref[0], ref[1], ref[2])
        elif ref is not None and dec.ref_x2 is not None and dec.ref_x2_idx[i] >= 0:
            h = dec.ref_x2[dec.ref_x2_idx[i]](h, ref[0], ref[1], ref[2])
        if px is not None and G > 1 and (i + 1) % every == 0 and i // every < len(px):
            mem, km = group_memory(h, key_ok, G)
            empty = ~km.any(1)
            g_row = gate * (~empty).to(gate.dtype)
            km = km.clone()
            km[empty, 0] = True
            h = px[i // every](h, mem, km, rot, rot_k, g_row)
        if i < half:
            saved.append(h)
        if tap is not None and (any(i == j for j in tap) if isinstance(tap, tuple) else i == tap):
            tapped.append(h)
    sh, sc = dec.ada_out(F.silu(c))[:, None].chunk(2, dim=-1)
    out = dec.out(dec.norm_out(h) * (1 + sc) + sh) * mask[..., None]
    return out if tap is None else (out, tapped if isinstance(tap, tuple) else tapped[0])


# ---------------------------------------------------------------- tokens, data, training step (2026-12-02)
import json  # noqa: E402
import math  # noqa: E402
import types  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from dacts import text as T  # noqa: E402

FPS = 50
LISTEN, VOC = T.VOCAB_SIZE, T.VOCAB_SIZE + 1  # virtual ids: they reach the encoder as BLANK + a learned offset
N_DLG_TOK = 2


def attach(model, turn_timing=False):
    """The new parameters, before the optimizer is built: partner look-ups in the decoder, the two token offsets, and
    (turn_timing, 12-02) the turn-timing extension of Swift-RM (dacts/dialogue_rm.py: DialogueRM, zero start)."""
    add_partner_blocks(model.decoder)
    d = model.encoder.emb.weight.shape[1]
    model.dialogue_tok = nn.Embedding(N_DLG_TOK, d).to(model.encoder.emb.weight.device)
    nn.init.zeros_(model.dialogue_tok.weight)  # step 0: <listen> / <voc> are exactly BLANK (init_tokens after the load)
    if turn_timing and getattr(model, "rhythm", None) is not None:
        from dacts.dialogue_rm import DialogueRM
        model.dialogue_rm = DialogueRM(model.rhythm).to(model.encoder.emb.weight.device)
    return model


def init_tokens(model):
    """After the trained weights are loaded, for a FRESH dialogue_tok (Solver review point 2): <voc> starts as "some
    sound" (the letters' mean row minus BLANK), not as BLANK, the main model's pause token; <listen> stays BLANK
    (silence either way)."""
    E = model.encoder.emb.weight.detach().float()
    letters = [T._VOCAB[c] for c in "abcdefghijklmnopqrstuvwxyz"]
    with torch.no_grad():
        model.dialogue_tok.weight.zero_()
        model.dialogue_tok.weight[VOC - LISTEN] = ((E[letters].mean(0) - E[T.BLANK]) / TOK_SCALE).to(model.dialogue_tok.weight.dtype)


def _sym_ids(word):
    return [T._VOCAB[c] for c in T.to_symbols(word, "en") if c in T._VOCAB]


class DialogueData:
    """Windows of the Seamless conversations: both tracks, same clock. Window edges sit where NEITHER person is
    inside a word. Per row: tokens (with LISTEN / VOC), each token's allowed frame band, the latents, the text."""

    def __init__(self, root, speakers, win=20.0, prefix=5.0, prefix_prob=0.7, min_win=8.0, seed=0, exclude=()):
        root = Path(root)
        self.idx = {}
        for ln in open(root / "latents_index.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            self.idx[r["pair"]] = r
        self.lat = np.memmap(root / "latents.f16", dtype=np.float16, mode="r").reshape(-1, 64)
        self.pairs, self.skipped = [], 0
        for ln in open(root / "pairs.jsonl", encoding="utf-8"):
            p = json.loads(ln)
            if p["holdout"] or p["pair"] not in self.idx:
                continue
            names = [f"si_00_{x}" for x in p["people"]]
            ids = [speakers.get(n) for n in names]
            if any(i is None for i in ids) or any(n in exclude for n in names):  # (removed voices stay removed)
                self.skipped += 1
                continue
            p["spk"] = ids
            self.pairs.append(p)
        self.win, self.prefix, self.prefix_prob = int(win * FPS), int(prefix * FPS), prefix_prob
        self.min_win = int(min_win * FPS)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.pairs)

    def _window(self, p, n):
        busy = np.zeros(n + 1, bool)
        for t in p["turns"]:
            for w in t["words"]:
                busy[max(0, int((w[1] - 0.05) * FPS)):min(n, int(math.ceil((w[2] + 0.05) * FPS)))] = True
        free = np.flatnonzero(~busy[:n])
        starts = free[free < n - self.min_win]
        if len(starts) == 0:
            return None
        for _ in range(20):
            s = int(self.rng.choice(starts))
            ends = free[(free >= s + self.min_win) & (free <= s + self.win)]
            if len(ends):
                return s, int(ends.max())
        return None

    def _row(self, p, spk_i, s, e):
        """tokens, bands (lo, hi) in window frames, text, for one track."""
        L, t0, t1 = e - s, s / FPS, e / FPS
        ev = []
        for ti, t in enumerate(p["turns"]):
            if t["spk"] != spk_i:
                continue
            j = 0  # (the word's index among the turn's words INSIDE the window: the plan's word index, _plan)
            for w in t["words"]:
                if w[1] >= t0 and w[2] <= t1:
                    ev.append((w[1], w[2], "w", (ti, j), w[0], w[3]))
                    j += 1
        for a, b in p["voc"][spk_i]:
            a, b = max(a, t0), min(b, t1)
            if b - a >= 0.2:
                ev.append((a, b, "v", -1, None, 1.0))
        ev.sort(key=lambda x: x[0])

        def fb(a, b):
            lo = min(L - 1, max(0, int(a * FPS) - s))
            return lo, max(lo + 1, min(L, int(math.ceil(b * FPS)) - s))

        ids, band, words, wmap = [T.BLANK], [None], [], [None]  # wmap: per token (turn, word) for the turn timing
        last_end, last_turn, last_kind = t0, None, None
        for a, b, kind, ti, word, score in ev:
            tw = ti if kind == "w" else None
            ti = ti[0] if kind == "w" else ti
            new_turn = kind == "w" and last_turn is not None and ti != last_turn
            if (a - last_end > 1.0 or new_turn or (last_kind is None and a - t0 > 0.3)) and a > last_end:
                ids += [LISTEN, T.BLANK]
                band += [fb(last_end - 0.1, a + 0.1), None]
                wmap += [None, None]
            if kind == "v":
                ids += [VOC, T.BLANK]
                band += [fb(a - 0.1, b + 0.1), None]
                wmap += [None, None]
            else:
                sy = _sym_ids(word)
                if not sy:
                    continue
                if last_kind == "w" and ti == last_turn:
                    ids += [T._VOCAB[" "], T.BLANK]  # (the space goes with the word after it)
                    band += [None, None]
                    wmap += [tw, tw]
                wide = 0.5 if score < 0.3 else 0.1
                for c in sy:
                    ids += [c, T.BLANK]
                    band += [fb(a - wide, b + wide), fb(a - wide, b + wide)]
                    wmap += [tw, tw]
                words.append(word)
                last_turn = ti
            last_end, last_kind = max(last_end, b), kind
        if t1 - last_end > 0.3 or len(ids) == 1:
            ids += [LISTEN, T.BLANK]
            band += [fb(last_end - 0.1, t1), None]
            wmap += [None, None]
        n = len(ids)  # unconstrained tokens: from the previous constrained token's start to the next one's end
        nxt, h = [L] * n, L
        for k in range(n - 1, -1, -1):
            if band[k] is not None:
                h = band[k][1]
            nxt[k] = h
        out, lo_prev = [], 0
        for k in range(n):
            if band[k] is not None:
                lo_prev = band[k][0]
                out.append(band[k])
            else:
                out.append((lo_prev, max(lo_prev + 1, nxt[k])))
        return ids, out, " ".join(words), wmap

    def group(self):
        """One conversation window: its two rows."""
        for _ in range(50):
            p = self.pairs[int(self.rng.integers(len(self.pairs)))]
            r = self.idx[p["pair"]]
            n = min(r["a"][1], r["b"][1])
            w = self._window(p, n)
            if w is None:
                continue
            s, e = w
            k = self.prefix if (self.rng.random() < self.prefix_prob and e - s > self.prefix + self.min_win // 2) else 0
            rows = []
            for i, key in enumerate("ab"):
                ids, band, text, wmap = self._row(p, i, s, e)
                if len(ids) > 0.98 * (e - s):  # (Solver point 4) more tokens than frames: MAS undefined
                    rows = None
                    break
                o = r[key][0]
                rows.append({"ids": ids, "band": band, "text": text, "lat": np.asarray(self.lat[o + s:o + e], np.float32),
                             "spk": p["spk"][i], "known": k, "pair": p["pair"], "wmap": wmap})
            if rows is None:
                continue
            rows[0]["plan"] = self._plan(p, s, e)
            return rows
        raise RuntimeError("no usable window in 50 tries")

    def _plan(self, p, s, e):
        """The window's turn plan (dacts/dialogue_rm.plan_training): the turns cut to the words inside the window, word
        indices as in _row's wmap; onsets in frames from the real word times."""
        from dacts.dialogue_rm import plan_training
        t0, t1 = s / FPS, e / FPS
        turns = [{"spk": t["spk"], "words": [w for w in t["words"] if w[1] >= t0 and w[2] <= t1]} for t in p["turns"]]
        return plan_training(turns)

    def batch(self, n_groups):
        rows = [r for _ in range(n_groups) for r in self.group()]
        B = len(rows)
        Tx = max(len(r["ids"]) for r in rows)
        Ty = max(len(r["lat"]) for r in rows)
        tokens = torch.zeros(B, Tx, dtype=torch.long)
        band = torch.zeros(B, Tx, Ty, dtype=torch.bool)
        lat = torch.zeros(B, Ty, 64)
        known = torch.zeros(B, Ty, dtype=torch.bool)
        for i, r in enumerate(rows):
            tokens[i, :len(r["ids"])] = torch.tensor(r["ids"])
            for k, (lo, hi) in enumerate(r["band"]):
                band[i, k, lo:hi] = True
            lat[i, :len(r["lat"])] = torch.from_numpy(r["lat"])
            known[i, :r["known"]] = True
        return {"tokens_virtual": tokens, "tokens": encoder_tokens(tokens),
                "x_len": torch.tensor([len(r["ids"]) for r in rows]), "lat": lat,
                "y_len": torch.tensor([len(r["lat"]) for r in rows]), "band": band, "known": known,
                "spk": torch.tensor([r["spk"] for r in rows]), "texts": [r["text"] for r in rows], "G": 2,
                "pairs": [r["pair"] for r in rows],
                "plans": [(rows[i]["plan"], [rows[i + j]["wmap"] for j in range(2)]) for i in range(0, B, 2)]}


def encoder_tokens(tokens):
    """virtual ids -> what the embedding table sees (BLANK); the hook adds the learned offset."""
    t = tokens.clone()
    t[t >= LISTEN] = T.BLANK
    return t


def dialogue_flow_loss(self, x1, cond, mask, g, ref_seg=None, **_):
    """flow_loss for a dialogue batch: ONE noise level and one CFG drop per conversation (Solver review 7.2), the
    conversation's own known prefix (same length on both rows), the partner look-ups in the decoder."""
    D = self._dialogue
    G, b = D["G"], x1.shape[0]
    ng = b // G
    t = torch.sigmoid(torch.randn(ng, device=x1.device)).repeat_interleave(G)
    keep = torch.ones(b, device=x1.device)
    if self.training and self.cfg.cfg_drop > 0:
        keep = (torch.rand(ng, device=x1.device) > self.cfg.cfg_drop).float().repeat_interleave(G)
        cond = cond * keep.to(cond.dtype)[:, None, None]
    x0 = torch.randn_like(x1)
    s = self.cfg.sigma_min
    tt = t[:, None, None]
    x_t = (1 - (1 - s) * tt) * x0 + tt * x1
    u = x1 - (1 - s) * x0
    known = D["known"][:, : x1.shape[1]] & mask & (keep > 0)[:, None]
    ctx = torch.cat([x1 * known[..., None], known[..., None].to(x1.dtype)], dim=-1)
    if self.decoder.clab_in is not None:
        from dacts.model import CLAB_DIM
        ctx = torch.cat([ctx, torch.zeros(*known.shape, CLAB_DIM, device=x1.device, dtype=x1.dtype)], dim=-1)
    gen = mask & ~known
    if ref_seg is not None:
        ref_seg = (ref_seg[0], ref_seg[1], ref_seg[2] * keep)
    v = dialogue_forward(self.decoder, x_t, t, cond, mask, G, g=g, ctx=ctx, ref=ref_seg, known=None).float()
    return {"fm": ((v - u) ** 2 * gen[..., None]).sum() / (gen.sum().clamp(min=1) * self.cfg.token_dim)}


def conversation_sequence(plan, wmaps, w_tok, h, g, talker_ids):
    """One conversation in DialogueRM's spoken-order sequence (dacts/dialogue_rm.py).
    plan: [Seg] | wmaps[r]: per token of row r, (turn, word) or None | w_tok (G, Tx) values at the text tokens
    (log(1 + frames); None at inference) | h (G, Tx, hd), g (G, gd) | talker_ids: the talker id (0..2) of each row.
    -> dict of tensors (T,) / (T, d): w, h, g, spk, kind, row, tok (tok -1 / row = talker at a turn token)."""
    from dacts.dialogue_rm import FIRST, build_sequence, symlog
    G = len(wmaps)
    bs = build_sequence(plan, None, {r: [x if x is not None else (-1, -1) for x in wmaps[r]] for r in range(G)})
    lane = torch.tensor(bs["lane"], dtype=torch.long, device=h.device)
    tok = torch.tensor(bs["tok"], dtype=torch.long, device=h.device)
    kind = torch.tensor(bs["kind"], dtype=torch.long, device=h.device)
    is_turn = tok < 0
    tk = tok.clamp(min=0)
    hs = h[lane, tk] * (~is_turn)[:, None].to(h.dtype)
    out = {"h": hs, "g": g[lane], "spk": torch.as_tensor(talker_ids, device=h.device)[lane], "kind": kind,
           "row": lane, "tok": tok, "seg": bs["seg"]}
    if w_tok is not None:
        on = torch.tensor([float(plan[k].onset or 0.0) if plan[k].kind != FIRST else 0.0 for k in bs["seg"]],
                          device=h.device)
        out["w"] = torch.where(is_turn, symlog(on).to(h.device), w_tok[lane, tk].float())
    return out


def pad_sequences(seqs):
    """[conversation_sequence(...)] -> batched (B, T[, d]) tensors + mask."""
    n = max(len(q["kind"]) for q in seqs)
    B = len(seqs)
    dev = seqs[0]["h"].device

    def pad(k, fill, dt):
        x0 = seqs[0][k]
        t = torch.full((B, n) + tuple(x0.shape[1:]), fill, dtype=dt, device=dev)
        for i, q in enumerate(seqs):
            t[i, : len(q[k])] = q[k].to(dt)
        return t
    out = {"h": pad("h", 0.0, torch.float32), "g": pad("g", 0.0, torch.float32), "spk": pad("spk", 0, torch.long),
           "kind": pad("kind", -1, torch.long), "mask": torch.zeros(B, n, dtype=torch.bool, device=dev)}
    for i, q in enumerate(seqs):
        out["mask"][i, : len(q["kind"])] = True
    if "w" in seqs[0]:
        out["w"] = pad("w", 0.0, torch.float32)
    return out


def turn_timing_loss(model, plans, G):
    """In place of Swift-RM's loss on a conversation step (Swift-RM.loss(w1, h, mask, g) is what DacTTS.forward
    calls): DialogueRM over each conversation -- every token's length and every turn's onset, both talkers in one
    sequence. Talker ids: two of the three at random (Solver review)."""
    drm = model.dialogue_rm

    def loss(w1, h, mask, g=None):
        seqs = []
        for gi, (plan, wmaps) in enumerate(plans):
            r0 = gi * G
            ids = torch.randperm(3)[:G].tolist()
            q = conversation_sequence(plan, wmaps, w1[r0:r0 + G] * mask[r0:r0 + G], h[r0:r0 + G], g[r0:r0 + G], ids)
            if len(q["kind"]):  # (12-02 crash: a window with no timed word at all has nothing to learn)
                seqs.append(q)
        if not seqs:
            z = sum(p_.sum() for p_ in drm.parameters()) * 0  # (no conversation timing this step: a zero that keeps the graph)
            model._turn_parts = {}
            return z
        b = pad_sequences(seqs)
        with torch.autocast(device_type=h.device.type, enabled=False):
            # (onset weight small: at the start its error is ~9 and its gradient ~1e3, which under the global clip would
            # shrink everything else on the step; Adam's step size does not depend on it, so the onset part still learns)
            r = drm.loss(b["w"], b["h"], b["mask"], b["g"], b["spk"], b["kind"],
                         onset_weight=float(getattr(model.cfg, "dialogue_onset_weight", 0.005)))
        model._turn_parts = {"dlg_len": r["len"].detach(), "dlg_onset": r["onset"].detach()}
        return r["loss"]
    return loss


@contextmanager
def dialogue_step(model, batch):
    """Inside: model.forward() trains on a dialogue batch: word-banded MAS, the <listen> / <voc> offsets on the
    encoder's input, the dialogue flow loss. The encoder runs eager here (its compiled graph is left alone)."""
    import dacts.model as M
    dev = model.encoder.emb.weight.device
    band = batch["band"].to(dev)
    virt = batch["tokens_virtual"].to(dev)
    model._dialogue = {"G": batch["G"], "known": batch["known"].to(dev)}
    orig_mp = M.maximum_path
    enc = model.encoder
    orig_cc = getattr(enc, "_compiled_call_impl", None)

    def banded(logp, mask):
        bb = band[: logp.shape[0], : logp.shape[1], : logp.shape[2]]
        if bb.shape != logp.shape:
            raise RuntimeError(f"dialogue band {tuple(band.shape)} does not cover the alignment {tuple(logp.shape)}")
        # (Solver review point 1) -1e4, not -1e9: MAS sums in float32, and after one -1e9 on the path every later
        # value lost its detail (33 % of frames on the right token); a band a frame too tight just costs 1e4
        return orig_mp(logp.masked_fill(~bb, -1e4), mask)

    def hook(_m, _inp, out):
        sel = (virt >= LISTEN)[:, : out.shape[1]]
        add = model.dialogue_tok((virt[:, : out.shape[1]] - LISTEN).clamp(min=0)).to(out.dtype) * TOK_SCALE
        return out + add * sel[..., None].to(out.dtype)

    h = enc.emb.register_forward_hook(hook)
    rm_on = getattr(model, "dialogue_rm", None) is not None and batch.get("plans") is not None
    if rm_on:  # (12-02, you: "make swiftrm handle that") Swift-RM learns the conversation's timing, turns included
        model.rhythm.loss = turn_timing_loss(model, batch["plans"], batch["G"])
    M.maximum_path = banded
    model.flow_loss = types.MethodType(dialogue_flow_loss, model)
    # forward()'s own random prompt spans off: the conversation's prefix (dialogue_flow_loss) is the only known audio,
    # so the prompt-prosody input (pctx) and clip labels never see frames the decoder has to make
    pp = model.cfg.prompt_prob
    model.cfg.prompt_prob = 0.0
    if orig_cc is not None:
        enc._compiled_call_impl = None
    try:
        yield
    finally:
        h.remove()
        if rm_on:
            del model.rhythm.loss
        M.maximum_path = orig_mp
        del model.flow_loss  # (the instance attribute goes: the class method is back)
        model.cfg.prompt_prob = pp
        if orig_cc is not None:
            enc._compiled_call_impl = orig_cc
        model._dialogue = None
