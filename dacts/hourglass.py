"""V20b decoder (Solver's design, notes_solver/V20_MODERN.md; you 12-05: "Just better voice cloning ... see if we can copy
that or make it better" + "Faster training"): an hourglass flow decoder.

  shell  (50 Hz, width 512): v18.5's input layers, its first `shell` blocks and its last `shell` blocks, their U-Net skips,
         reference look-ups and output head, weights copied from v18.5
  merge  every 4 frames -> one core token (4 x 512 -> W)
  core   `core_layers` blocks of width W at 12.5 Hz (the same Block class: adaLN on the same time + voice vector,
         RoPE, ConvFFN), reference look-ups on the 32-token memory through a projection (zero start)
  split  one core token -> 4 frames (W -> 4 x 512), ZERO-initialised and added onto the shell stream

At step 0 the split adds nothing, so the model is v18.5's 8 outer blocks (a defined start, not noise); training (copy
stage: also regress frozen v18.5's velocity) grows the core in. LongCat-AudioDiT found a lower latent rate better for
TTS (11.7 Hz) and size scaling is the steadiest gain published (MegaTTS 3: 0.5B -> 1.5B +0.06); the 4x shorter core
sequence pays for a ~2-3x wider / bigger core at about today's step cost. Same forward() as FlowDecoder, so the sampler,
critic and trainer call it unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, CrossBlock, FlowDecoder, rope, timestep_embedding


def _as_trained(pin, x_t, t, ctx):
    """(12-06, Solver notes_solver/v20/V20B_DIAGNOSIS.md, +0.093 voice match) clean_prompt sampling: the sampler pins the
    CLEAN prompt frames into x for every guidance pass, but training only showed clean prompt frames to rows that carry
    the prompt flag. Rows without the flag (no-text / no-prompt passes) get the prompt span noised to the step's level,
    as a prompt-less training row; other flagged passes (anti-voice) get the frames their own context shows.
    pin = (tp, unit noise (tp, D), clean prompt (tp, D), sigma_min), set by DacTTS.synthesize; eval only."""
    tp, n0, x1, s = pin
    D = n0.shape[-1]
    if ctx is None or x_t.shape[1] < tp or ctx.shape[-1] <= D:
        return x_t
    flag = (ctx[..., D] > 0.5).any(1)
    x_t = x_t.clone()
    tt = t.reshape(-1).to(x_t.dtype)
    for r in range(x_t.shape[0]):
        if not bool(flag[r]):
            tr = tt[r] if tt.numel() > 1 else tt[0]
            x_t[r, :tp] = (1 - (1 - s) * tr) * n0.to(x_t.dtype) + tr * x1.to(x_t.dtype)
        elif r > 0:
            x_t[r, :tp] = ctx[r, :tp, :D].to(x_t.dtype)
    return x_t


class HourglassDecoder(nn.Module):
    def __init__(self, cfg, core_dim: int = 1024, core_layers: int = 12, core_heads: int = 16, shell: int = 4,
                 rate: int = 4, core_ref_every: int = 2):
        super().__init__()
        base = FlowDecoder(cfg)  # (built to take its shell parts; the inner blocks are dropped)
        d, n = cfg.dec_dim, cfg.dec_layers
        self.d, self.rate, self.heads, self.core_heads = d, rate, cfg.dec_heads, core_heads
        self.inp, self.ctx_in, self.clab_in, self.note_in, self.beat_in = base.inp, base.ctx_in, base.clab_in, base.note_in, base.beat_in
        self.t_mlp, self.g_proj = base.t_mlp, base.g_proj
        self.n_full = n
        self.idx_in = list(range(shell))                 # v18.5 block numbers kept in the shell
        self.idx_out = list(range(n - shell, n))
        self.blocks_in = nn.ModuleList([base.blocks[i] for i in self.idx_in])
        self.blocks_out = nn.ModuleList([base.blocks[i] for i in self.idx_out])
        # U-Net skips: v18.5's second-half block i takes block (n-1-i)'s output; for the outer blocks those are shell blocks
        self.has_skips = base.skip_up is not None
        if self.has_skips:
            half = n // 2
            ks = [i - (n - half) for i in self.idx_out]  # skip index of each out block
            self.skip_norm = nn.ModuleList([base.skip_norm[k] for k in ks])
            self.skip_down = nn.ModuleList([base.skip_down[k] for k in ks])
            self.skip_up = nn.ModuleList([base.skip_up[k] for k in ks])
        # reference look-ups after shell blocks, where v18.5 had them (ref_x every `ref_every` blocks)
        self.ref_every = getattr(base, "ref_every", 0)
        self.ref_in = nn.ModuleDict()
        self.ref_out = nn.ModuleDict()
        if base.ref_x is not None:
            for i in self.idx_in:
                if (i + 1) % self.ref_every == 0 and i // self.ref_every < len(base.ref_x):
                    self.ref_in[str(i)] = base.ref_x[i // self.ref_every]
            for i in self.idx_out:
                if (i + 1) % self.ref_every == 0 and i // self.ref_every < len(base.ref_x):
                    self.ref_out[str(i)] = base.ref_x[i // self.ref_every]
        self.norm_out, self.ada_out, self.out = base.norm_out, base.ada_out, base.out
        del base
        # the core
        W = core_dim
        self.merge = nn.Linear(rate * d, W)
        self.core = nn.ModuleList([Block(W, core_heads, cfg.ffn_mult, cfg.dropout, cond_dim=d) for _ in range(core_layers)])
        self.core_ref_every = core_ref_every
        self.ref_proj = nn.Linear(d, W)  # the 32-token memory (B, Tr, 512) -> core width
        self.core_ref = nn.ModuleList([CrossBlock(W, core_heads) for _ in range(core_layers // core_ref_every)])
        self.core_norm = nn.LayerNorm(W)
        self.split = nn.Linear(W, rate * d)
        nn.init.zeros_(self.split.weight)
        nn.init.zeros_(self.split.bias)
        # (Solver 12-06, V20b push; probe notes_solver/v20/probe/fwd_probe_150k: at t=0.8 the error sat on the linear
        # 1280-per-4-frames floor) a per-frame MLP next to the split: the core's full output for the frame's group + the
        # frame's own full-rate stream + its slot in the group -> 512. Last layer zero-initialised: no change at its start.
        hid = int(getattr(cfg, "hg_up_mlp", 0) or 0)
        self.up_mlp = None
        if hid > 0:
            self.up_slot = nn.Parameter(torch.randn(rate, W) * 0.02)
            self.up_hnorm = nn.LayerNorm(d)
            self.up_mlp = nn.Sequential(nn.Linear(W + d, hid), nn.GELU(), nn.Linear(hid, d))
            nn.init.zeros_(self.up_mlp[2].weight)
            nn.init.zeros_(self.up_mlp[2].bias)
        self.use_flex = False

    @classmethod
    def from_flow(cls, cfg, flow_sd: dict, **kw):
        """An hourglass whose shell holds v18.5's weights (flow_sd = the FlowDecoder state dict, 'decoder.' stripped)."""
        m = cls(cfg, **kw)
        ref = FlowDecoder(cfg)
        ref.load_state_dict(flow_sd, strict=False)  # (Dialogue partner_x lives on the decoder too: not in the hourglass yet)
        m.inp.load_state_dict(ref.inp.state_dict())
        for a in ("ctx_in", "clab_in", "note_in", "beat_in"):
            if getattr(ref, a) is not None:
                getattr(m, a).load_state_dict(getattr(ref, a).state_dict())
        m.t_mlp.load_state_dict(ref.t_mlp.state_dict())
        m.g_proj.load_state_dict(ref.g_proj.state_dict())
        for j, i in enumerate(m.idx_in):
            m.blocks_in[j].load_state_dict(ref.blocks[i].state_dict())
        for j, i in enumerate(m.idx_out):
            m.blocks_out[j].load_state_dict(ref.blocks[i].state_dict())
        if m.has_skips:
            half = cfg.dec_layers // 2
            for j, i in enumerate(m.idx_out):
                k = i - (cfg.dec_layers - half)
                m.skip_norm[j].load_state_dict(ref.skip_norm[k].state_dict())
                m.skip_down[j].load_state_dict(ref.skip_down[k].state_dict())
                m.skip_up[j].load_state_dict(ref.skip_up[k].state_dict())
        for key, cb in list(m.ref_in.items()) + list(m.ref_out.items()):
            cb.load_state_dict(ref.ref_x[int(key) // m.ref_every].state_dict())
        for a in ("norm_out", "ada_out", "out"):
            getattr(m, a).load_state_dict(getattr(ref, a).state_dict())
        del ref
        return m

    def forward(self, x_t, t, cond, mask, g=None, tap=None, ctx=None, beat=None, notes=None, ref=None):
        if not self.training and getattr(self, "_pin", None) is not None:
            x_t = _as_trained(self._pin, x_t, t, ctx)
        h = self.inp(torch.cat([x_t, cond.to(x_t.dtype)], dim=-1))
        if ctx is not None and self.ctx_in is not None:
            k = self.ctx_in.in_features
            h = h + self.ctx_in(ctx[..., :k].to(h.dtype))
            if ctx.shape[-1] > k and self.clab_in is not None:
                h = h + self.clab_in(ctx[..., k:].to(h.dtype))
        if beat is not None and self.beat_in is not None:
            h = h + self.beat_in(beat.to(h.dtype))
        c = self.t_mlp(timestep_embedding(t).to(self.t_mlp[0].weight.dtype))
        if g is not None:
            c = c + self.g_proj(g)
        B, T, d = h.shape
        rot = rope(T, d // self.heads, h.device)
        saved = {}
        for j, i in enumerate(self.idx_in):
            h = self.blocks_in[j](h, mask, rot, c)
            if ref is not None and str(i) in self.ref_in:
                h = self.ref_in[str(i)](h, ref[0], ref[1], ref[2])
            saved[i] = h
        # ---- core at T / rate
        r = self.rate
        pad = (-T) % r
        hp = F.pad(h, (0, 0, 0, pad)) if pad else h
        mp = F.pad(mask, (0, pad)) if pad else mask
        Tc = (T + pad) // r
        z = self.merge(hp.reshape(B, Tc, r * d))
        mc = mp.reshape(B, Tc, r).any(-1)
        rc = rope(Tc, z.shape[-1] // self.core_heads, h.device)
        mem = None if ref is None else self.ref_proj(ref[0].to(z.dtype))
        for j, blk in enumerate(self.core):
            z = blk(z, mc, rc, c)
            if mem is not None and (j + 1) % self.core_ref_every == 0:
                z = self.core_ref[j // self.core_ref_every](z, mem, ref[1], ref[2])
        zn = self.core_norm(z)
        up = self.split(zn).reshape(B, Tc * r, d)[:, :T]
        if self.up_mlp is not None:
            zf = zn.repeat_interleave(r, 1)[:, :T] + self.up_slot.to(zn.dtype).repeat(Tc, 1)[None, :T]
            up = up + self.up_mlp(torch.cat([zf, self.up_hnorm(h).to(zf.dtype)], -1))
        h = h + up
        h_mid = h  # (Solver 12-06 feature target: the point v18.5's block-39 tap sits at; tap="mid" returns it)
        # ---- out shell (+ the U-Net skips from the in shell, as v18.5)
        n = self.n_full
        for j, i in enumerate(self.idx_out):
            if self.has_skips:
                h = h + self.skip_up[j](self.skip_down[j](self.skip_norm[j](saved[n - 1 - i])))
            h = self.blocks_out[j](h, mask, rot, c)
            if ref is not None and str(i) in self.ref_out:
                h = self.ref_out[str(i)](h, ref[0], ref[1], ref[2])
        sh, sc = self.ada_out(F.silu(c))[:, None].chunk(2, dim=-1)
        out = self.out(self.norm_out(h) * (1 + sc) + sh) * mask[..., None]
        return (out, h_mid) if (isinstance(tap, str) and tap == "mid") else out


class HourglassReuse(nn.Module):
    """(12-05, you: "Can we start from the already learned weights, or what we can fit in?" / "Let's just do patch 4 there")
    The hourglass with v18.5's OWN inner blocks as the core: blocks shell .. n-shell-1 run at 50 / rate Hz on frames
    averaged in groups of `rate`, with their U-Net skips and reference look-ups; what the core changes is spread back
    onto each group's frames (split starts as a copy, merge as the average), so step 0 is close to v18.5 itself.
    Same width as v18.5 (512); widening comes after this start is shown to hold."""

    def __init__(self, cfg, shell: int = 4, rate: int = 4):
        super().__init__()
        base = FlowDecoder(cfg)
        d, n = cfg.dec_dim, cfg.dec_layers
        self.d, self.rate, self.heads, self.n_full, self.shell = d, rate, cfg.dec_heads, n, shell
        for a in ("inp", "ctx_in", "clab_in", "note_in", "beat_in", "t_mlp", "g_proj", "norm_out", "ada_out", "out"):
            setattr(self, a, getattr(base, a))
        self.blocks = base.blocks                     # all 44, v18.5's numbering: 0..shell-1 and n-shell.. at 50 Hz, the rest the core
        self.skip_up = base.skip_up
        if self.skip_up is not None:
            self.skip_norm, self.skip_down = base.skip_norm, base.skip_down
        self.ref_x, self.ref_every = base.ref_x, getattr(base, "ref_every", 4)
        self.merge = nn.Linear(rate * d, d)           # starts as the average of the group's frames
        self.split = nn.Linear(d, rate * d)           # starts as a copy to each frame of the group
        with torch.no_grad():
            eye = torch.eye(d)
            self.merge.weight.copy_(torch.cat([eye / rate] * rate, 1)); self.merge.bias.zero_()
            self.split.weight.copy_(torch.cat([eye] * rate, 0)); self.split.bias.zero_()
        self.use_flex = False
        del base

    def _ref(self, i, h, ref):
        if ref is not None and self.ref_x is not None and (i + 1) % self.ref_every == 0 and i // self.ref_every < len(self.ref_x):
            h = self.ref_x[i // self.ref_every](h, ref[0], ref[1], ref[2])
        return h

    def forward(self, x_t, t, cond, mask, g=None, tap=None, ctx=None, beat=None, notes=None, ref=None):
        if not self.training and getattr(self, "_pin", None) is not None:
            x_t = _as_trained(self._pin, x_t, t, ctx)
        h = self.inp(torch.cat([x_t, cond.to(x_t.dtype)], dim=-1))
        if ctx is not None and self.ctx_in is not None:
            k = self.ctx_in.in_features
            h = h + self.ctx_in(ctx[..., :k].to(h.dtype))
            if ctx.shape[-1] > k and self.clab_in is not None:
                h = h + self.clab_in(ctx[..., k:].to(h.dtype))
        c = self.t_mlp(timestep_embedding(t).to(self.t_mlp[0].weight.dtype))
        if g is not None:
            c = c + self.g_proj(g)
        B, T, d = h.shape
        n, s, r = self.n_full, self.shell, self.rate
        half = n // 2 if self.skip_up is not None else 0
        rot = rope(T, d // self.heads, h.device)
        saved = {}

        def skip(i, x, store):
            if half and i >= n - half:
                k = i - (n - half)
                x = x + self.skip_up[k](self.skip_down[k](self.skip_norm[k](store[n - 1 - i])))
            return x
        for i in range(s):
            h = self._ref(i, self.blocks[i](h, mask, rot, c), ref)
            saved[i] = h
        # ---- core at T / rate
        pad = (-T) % r
        hp = F.pad(h, (0, 0, 0, pad)) if pad else h
        mp = F.pad(mask, (0, pad)) if pad else mask
        Tc = (T + pad) // r
        z0 = self.merge(hp.reshape(B, Tc, r * d))
        mc = mp.reshape(B, Tc, r).any(-1)
        rc = rope(Tc, d // self.heads, h.device)
        z, zsaved = z0, {}
        for i in range(s, n - s):
            z = skip(i, z, zsaved)
            z = self._ref(i, self.blocks[i](z, mc, rc, c), ref)
            if i < half:
                zsaved[i] = z
        h = h + (self.split(z) - self.split(z0)).reshape(B, Tc * r, d)[:, :T]
        # ---- out shell
        for i in range(n - s, n):
            h = skip(i, h, saved)
            h = self._ref(i, self.blocks[i](h, mask, rot, c), ref)
        sh, sc = self.ada_out(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(self.norm_out(h) * (1 + sc) + sh) * mask[..., None]


# ------------------------------------------------------------------------------------------------ v18.5's blocks, widened
def _dup_in(w):   # a weight reading a duplicated input [x, x]: each half gets W / 2
    return torch.cat([w / 2, w / 2], 1)


def _widen_linear(src: nn.Linear, dst: nn.Linear, out_groups: int = 1, in_dup: bool = True):
    """dst = src on a duplicated stream: input [x, x] (if in_dup), output = each of `out_groups` output groups doubled
    ([g1, g1, g2, g2, ...] per group's rows: q|k|v or the 6 adaLN chunks keep their place)."""
    w, b = src.weight.data, src.bias.data if src.bias is not None else None
    if in_dup:
        w = _dup_in(w)
    rows = torch.cat([torch.cat([r, r], 0) for r in w.chunk(out_groups, 0)], 0)
    dst.weight.data.copy_(rows)
    if b is not None:
        dst.bias.data.copy_(torch.cat([torch.cat([c, c]) for c in b.chunk(out_groups)]))


def widen_block(src, dst, k=3):
    """dst (width 2d, 2x the heads) = src (width d) exactly, on a stream [x, x]: duplicated heads, hidden units and
    adaLN outputs; every weight reading the stream takes half from each copy."""
    _widen_linear(src.ada, dst.ada, out_groups=6, in_dup=False)          # cond (d) -> 6 chunks, each doubled
    _widen_linear(src.attn.qkv, dst.attn.qkv, out_groups=3)              # q | k | v: heads doubled
    _widen_linear(src.attn.out, dst.attn.out, out_groups=1)
    dst.attn.q_norm.data.copy_(src.attn.q_norm.data); dst.attn.k_norm.data.copy_(src.attn.k_norm.data)
    d = src.attn.out.in_features
    w = src.ffn.c1.proj.weight.data                                       # (4d, k*d): per shift a d-wide column group
    cols = torch.cat([_dup_in(g) for g in w.split(d, 1)], 1)              # (4d, k*2d)
    dst.ffn.c1.proj.weight.data.copy_(torch.cat([cols, cols], 0))        # hidden units doubled
    dst.ffn.c1.proj.bias.data.copy_(torch.cat([src.ffn.c1.proj.bias.data] * 2))
    _widen_linear(src.ffn.c2, dst.ffn.c2, out_groups=1)


def widen_cross(src, dst):
    """CrossBlock on the doubled stream; its memory arrives doubled too (ref_proj = [I; I])."""
    dst.n.weight.data.copy_(torch.cat([src.n.weight.data] * 2)); dst.n.bias.data.copy_(torch.cat([src.n.bias.data] * 2))
    _widen_linear(src.q, dst.q)
    _widen_linear(src.kv, dst.kv, out_groups=2)
    _widen_linear(src.out, dst.out)


class HourglassWide(nn.Module):
    """(12-05, you: "let's reuse as much of v18g ... knowing something is better than nothing") The V20b hourglass with
    EVERY weight from v18.5: shell = blocks 0-3 and 40-43 at 50 Hz (as HourglassDecoder); core = 18 of the 36 inner blocks
    (first-half evens 4..20 + second-half odds 23..39, so each U-Net skip keeps its own partner), widened 2x exactly
    (widen_block: at step 0 each computes what it did), at 12.5 Hz, with their reference look-ups and core skips.
    merge starts as the average of a group's 4 frames (doubled), the core's change is spread back onto the frames."""

    def __init__(self, cfg, shell: int = 4, rate: int = 4, widen: int = 2):
        super().__init__()
        base = FlowDecoder(cfg)
        d, n = cfg.dec_dim, cfg.dec_layers
        W, H = widen * d, widen * cfg.dec_heads
        self.d, self.W, self.rate, self.heads, self.core_heads, self.n_full, self.shell = d, W, rate, cfg.dec_heads, H, n, shell
        for a in ("inp", "ctx_in", "clab_in", "note_in", "beat_in", "t_mlp", "g_proj", "norm_out", "ada_out", "out"):
            setattr(self, a, getattr(base, a))
        self.idx_in, self.idx_out = list(range(shell)), list(range(n - shell, n))
        self.blocks_in = nn.ModuleList([base.blocks[i] for i in self.idx_in])
        self.blocks_out = nn.ModuleList([base.blocks[i] for i in self.idx_out])
        half = n // 2
        self.core_idx = list(range(shell, half, 2)) + list(range(half + 1, n - shell, 2))  # 4,6..20 + 23,25..39
        self.core = nn.ModuleList([Block(W, H, cfg.ffn_mult, cfg.dropout, cond_dim=d) for _ in self.core_idx])
        self.ref_every = getattr(base, "ref_every", 4)
        self.has_skips = base.skip_up is not None
        if self.has_skips:
            r = base.skip_down[0].out_features
            ks = [i - (n - half) for i in self.idx_out]
            self.skip_norm = nn.ModuleList([base.skip_norm[k] for k in ks])
            self.skip_down = nn.ModuleList([base.skip_down[k] for k in ks])
            self.skip_up = nn.ModuleList([base.skip_up[k] for k in ks])
            nc = len(self.core_idx)
            self.core_skip_norm = nn.ModuleList([nn.LayerNorm(W) for _ in range(nc // 2)])
            self.core_skip_down = nn.ModuleList([nn.Linear(W, r, bias=False) for _ in range(nc // 2)])
            self.core_skip_up = nn.ModuleList([nn.Linear(r, W, bias=False) for _ in range(nc // 2)])
        self.ref_in, self.ref_out, self.core_ref = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        has_ref = lambda i: base.ref_x is not None and (i + 1) % self.ref_every == 0 and i // self.ref_every < len(base.ref_x)  # noqa: E731
        for i in self.idx_in:
            if has_ref(i):
                self.ref_in[str(i)] = base.ref_x[i // self.ref_every]
        for i in self.idx_out:
            if has_ref(i):
                self.ref_out[str(i)] = base.ref_x[i // self.ref_every]
        for j, i in enumerate(self.core_idx):
            if has_ref(i):
                self.core_ref[str(j)] = CrossBlock(W, H)
        self.ref_proj = nn.Linear(d, W)
        self.merge = nn.Linear(rate * d, W)
        self.split = nn.Linear(W, rate * d)
        self.use_flex = False
        self._base = [base]  # (kept out of the module tree: from_flow copies from it, then drops it)

    @classmethod
    def from_flow(cls, cfg, flow_sd: dict, **kw):
        m = cls(cfg, **kw)
        base = m._base.pop()
        base.load_state_dict(flow_sd, strict=False)  # (Dialogue partner_x: not in the hourglass yet)
        d, n, half, r = m.d, m.n_full, m.n_full // 2, m.rate
        # the shell modules ARE base's modules (shared objects): loading base filled them
        with torch.no_grad():
            for j, i in enumerate(m.core_idx):
                widen_block(base.blocks[i], m.core[j])
                if str(j) in m.core_ref:
                    widen_cross(base.ref_x[i // m.ref_every], m.core_ref[str(j)])
            if m.has_skips:
                nc = len(m.core_idx)
                for j in range(nc // 2, nc):  # core second half: block core_idx[j] took block (n-1-i)'s output in v18.5
                    k = m.core_idx[j] - (n - half)
                    q = j - nc // 2
                    m.core_skip_norm[q].weight.copy_(torch.cat([base.skip_norm[k].weight] * 2)); m.core_skip_norm[q].bias.copy_(torch.cat([base.skip_norm[k].bias] * 2))
                    m.core_skip_down[q].weight.copy_(_dup_in(base.skip_down[k].weight))
                    m.core_skip_up[q].weight.copy_(torch.cat([base.skip_up[k].weight] * 2, 0))
            eye = torch.eye(d)
            m.ref_proj.weight.copy_(torch.cat([eye, eye], 0)); m.ref_proj.bias.zero_()
            avg = torch.cat([eye / r] * r, 1)                       # (d, r*d): the group's average
            m.merge.weight.copy_(torch.cat([avg, avg], 0)); m.merge.bias.zero_()
            m.split.weight.copy_(torch.cat([_dup_in(eye)] * r, 0)); m.split.bias.zero_()  # each frame <- the (doubled) core stream
        del base
        return m

    def forward(self, x_t, t, cond, mask, g=None, tap=None, ctx=None, beat=None, notes=None, ref=None):
        if not self.training and getattr(self, "_pin", None) is not None:
            x_t = _as_trained(self._pin, x_t, t, ctx)
        h = self.inp(torch.cat([x_t, cond.to(x_t.dtype)], dim=-1))
        if ctx is not None and self.ctx_in is not None:
            k = self.ctx_in.in_features
            h = h + self.ctx_in(ctx[..., :k].to(h.dtype))
            if ctx.shape[-1] > k and self.clab_in is not None:
                h = h + self.clab_in(ctx[..., k:].to(h.dtype))
        if beat is not None and self.beat_in is not None:
            h = h + self.beat_in(beat.to(h.dtype))
        c = self.t_mlp(timestep_embedding(t).to(self.t_mlp[0].weight.dtype))
        if g is not None:
            c = c + self.g_proj(g)
        B, T, d = h.shape
        rot = rope(T, d // self.heads, h.device)
        saved = {}
        for j, i in enumerate(self.idx_in):
            h = self.blocks_in[j](h, mask, rot, c)
            if ref is not None and str(i) in self.ref_in:
                h = self.ref_in[str(i)](h, ref[0], ref[1], ref[2])
            saved[i] = h
        r = self.rate
        pad = (-T) % r
        hp = F.pad(h, (0, 0, 0, pad)) if pad else h
        mp = F.pad(mask, (0, pad)) if pad else mask
        Tc = (T + pad) // r
        z0 = self.merge(hp.reshape(B, Tc, r * d))
        mc = mp.reshape(B, Tc, r).any(-1)
        rc = rope(Tc, self.W // self.core_heads, h.device)
        mem = None if ref is None else self.ref_proj(ref[0].to(z0.dtype))
        z, zs, nc = z0, [], len(self.core)
        for j, blk in enumerate(self.core):
            if self.has_skips and j >= nc // 2:
                q = j - nc // 2
                z = z + self.core_skip_up[q](self.core_skip_down[q](self.core_skip_norm[q](zs[nc - 1 - j])))
            z = blk(z, mc, rc, c)
            if mem is not None and str(j) in self.core_ref:
                z = self.core_ref[str(j)](z, mem, ref[1], ref[2])
            if j < nc // 2:
                zs.append(z)
        h = h + (self.split(z) - self.split(z0)).reshape(B, Tc * r, d)[:, :T]
        n = self.n_full
        for j, i in enumerate(self.idx_out):
            if self.has_skips:
                h = h + self.skip_up[j](self.skip_down[j](self.skip_norm[j](saved[n - 1 - i])))
            h = self.blocks_out[j](h, mask, rot, c)
            if ref is not None and str(i) in self.ref_out:
                h = self.ref_out[str(i)](h, ref[0], ref[1], ref[2])
        sh, sc = self.ada_out(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(self.norm_out(h) * (1 + sc) + sh) * mask[..., None]
