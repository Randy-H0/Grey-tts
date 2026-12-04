"""dacts/dialogue_rm.py = notes_solver/dialogue/onset.py (Solver 2026-12-02), copied 12-02 for the main run (you: "I told
you to make swiftrm handle that"). Changes vs the Solver's file: DialogueRM holds Swift-RM WITHOUT registering it
(it already lives at model.rhythm: no second copy in the state dict), and its zero-start parts are scaled by NEW_SCALE
(the main run's tiny rate, as the partner look-ups: Solver review point 6).

onset.py (Solver 2026-12-02): turn timing for Grey Dialogue inside Swift-RM.

WHAT IT IS
  A conversation is planned before any audio is made: Swift-RM gives every token its length, and every turn gets ONE
  extra number, its onset. This module holds
    1. the onset definition and the order of the conversation sequence      (plan_training / plan_script)
    2. the way back from sampled numbers to times on each talker's lane     (decode, listen_gaps)
    3. the Swift-RM extension that samples lengths and onsets together      (DialogueRM)

THE ONSET (measured on all 3,324 pairs, anchor_probe.py)
  onset = this turn's start minus the END of the last word said before it starts.
    - that word is another talker's (81 % of turns): kind AFTER. Middle half -0.06 .. +0.55 s, 3.5 % deeper than
      -1.5 s (0.8 % for backchannels). Against "the previous turn's end": 19 % deeper than -1.5 s, 63 % for backchannels.
    - that word is the talker's own (19 %): kind RESUME, a turn after 1 s or more of nobody talking. Always >= 0.
  So one form is enough. The price: the sequence is in SPOKEN order. A long turn is cut after the word where another
  talker comes in; the part after the cut is a continuation (kind CONT): no onset, it simply goes on on its own lane.

UNITS
  frames, 50 a second. Lengths live in log(1 + frames) as in Swift-RM; onsets in a signed log of frames (same scale).

Nothing here touches dacts/ or tools/. Tests: onset_test.py (CPU)."""
import math

import torch
import torch.nn as nn

FPS = 50
FIRST, AFTER, RESUME, CONT = 0, 1, 2, 3   # segment kinds
KIND_NAMES = ("first", "after", "resume", "cont")
MAX_TALKERS = 3
NEW_SCALE = 16.0  # (see the top)


def symlog(x):
    """signed log of frames: 0 -> 0, +-1 frame -> +-0.69, +-50 frames (1 s) -> +-3.93"""
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(y):
    y = torch.as_tensor(y, dtype=torch.float32)
    return torch.sign(y) * torch.expm1(y.abs())


# ------------------------------------------------------------------------------------------------ the plan
class Seg:
    """A run of one talker's words in the conversation sequence.
    spk: talker 0..2 | turn: index of the talker's turn it belongs to | w0, w1: its words [w0, w1) of that turn
    kind: FIRST / AFTER / RESUME / CONT | anchor: index (in the sequence) of the segment whose LAST word the onset is
    measured from (AFTER only) | onset: frames, signed (AFTER, RESUME; None when it is to be sampled)"""
    __slots__ = ("spk", "turn", "w0", "w1", "kind", "anchor", "onset")

    def __init__(self, spk, turn, w0, w1, kind, anchor=-1, onset=None):
        self.spk, self.turn, self.w0, self.w1, self.kind, self.anchor, self.onset = spk, turn, w0, w1, kind, anchor, onset

    def __repr__(self):
        return f"Seg(spk={self.spk}, turn={self.turn}, words={self.w0}:{self.w1}, {KIND_NAMES[self.kind]}, anchor={self.anchor}, onset={self.onset})"


def _good(w, max_len=1.2, min_score=0.3):
    """a word whose time can be trusted as an anchor (the aligner's long or low-score words cannot)"""
    return (w[2] - w[1]) <= max_len and (len(w) < 4 or w[3] is None or w[3] >= min_score)


def plan_training(turns, fps=FPS):
    """turns: the index's list for one pair / group, each {"spk", "start", "end", "words": [[text, start, end, score], ..]}
    (seconds), any order. -> the conversation sequence [Seg, ...] in spoken order, onsets filled in frames.
    A turn is cut after every word that another talker's turn is anchored on."""
    T = sorted((i for i in range(len(turns)) if turns[i]["words"]), key=lambda i: (turns[i]["words"][0][1], turns[i]["spk"]))  # (turns without a timed word: left out)
    words = []  # (start, end, turn, word index, spk, good)
    for i in T:
        for j, w in enumerate(turns[i]["words"]):
            words.append((w[1], w[2], i, j, turns[i]["spk"], _good(w)))
    words.sort()
    starts = [w[0] for w in words]
    import bisect
    # per talker, the latest-ENDING word among the first k words (in start order): any word / trusted words only
    talkers = sorted({w[4] for w in words})
    run_any = {sp: [None] for sp in talkers}
    run_ok = {sp: [None] for sp in talkers}
    for st, en, ti, wj, sp, ok in words:
        for q in talkers:
            a_, o_ = run_any[q][-1], run_ok[q][-1]
            if q == sp:
                if a_ is None or en > a_[0]:
                    a_ = (en, ti, wj)
                if ok and (o_ is None or en > o_[0]):
                    o_ = (en, ti, wj)
            run_any[q].append(a_)
            run_ok[q].append(o_)
    info, cuts = {}, {i: set() for i in T}
    for n, i in enumerate(T):
        t0, s = turns[i]["words"][0][1], turns[i]["spk"]
        hi = bisect.bisect_left(starts, t0)        # words that started before this turn (its own start at t0 or later)
        best_o = run_any[s][hi]
        others = [run_ok[q][hi] for q in talkers if q != s and run_ok[q][hi] is not None] or                  [run_any[q][hi] for q in talkers if q != s and run_any[q][hi] is not None]   # (no trusted word yet: any)
        best_p = max(others) if others else None
        if n == 0 or (best_p is None and best_o is None):
            info[i] = (FIRST, None, None)
        elif best_p is not None and (best_o is None or best_p[0] >= best_o[0]):
            info[i] = (AFTER, best_p, round((t0 - best_p[0]) * fps))
            if best_p[2] < len(turns[best_p[1]]["words"]) - 1:
                cuts[best_p[1]].add(best_p[2] + 1)
        else:
            info[i] = (RESUME, best_o, max(0, round((t0 - best_o[0]) * fps)))
    pieces = []  # (start time, is continuation, turn, w0, w1)
    for i in T:
        edges = [0] + sorted(cuts[i]) + [len(turns[i]["words"])]
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                pieces.append((turns[i]["words"][a][1], 0 if a == 0 else 1, i, a, b))
    pieces.sort(key=lambda p: (p[0], p[1]))   # at the same instant the turn that comes in goes first
    where, seq = {}, []
    for st, cont, i, a, b in pieces:
        s = turns[i]["spk"]
        if cont:
            seq.append(Seg(s, i, a, b, CONT))
        else:
            kind, anc, on = info[i]
            seq.append(Seg(s, i, a, b, kind, -1, on))
        where[(i, b - 1)] = len(seq) - 1     # the segment that ENDS with word b - 1 of turn i
    for sg in seq:
        if sg.kind == AFTER:
            _, anc, _ = info[sg.turn]
            sg.anchor = where.get((anc[1], anc[2]), -1)
    return seq


def plan_script(lines):
    """lines: the script in written order, [(spk, n_words, inside), ...]; inside=True marks a line that is said INTO the
    line before it (a backchannel, a talk-over), so the same talker's next line continues that earlier line.
    -> [Seg, ...] with onsets None (to be sampled, or set by the editor)."""
    seq, last_turn, open_host = [], {}, {}
    for n, (s, nw, inside) in enumerate(lines):
        host = open_host.pop(s, None)
        if host is not None:                       # this talker was talked into: the line goes on with the same turn
            seq.append(Seg(s, host[0], host[1], host[1] + nw, CONT))
            last_turn[s] = (host[0], host[1] + nw)
            continue
        turn = max([t for t, _ in last_turn.values()] + [-1]) + 1
        prev = next((k for k in range(len(seq) - 1, -1, -1) if seq[k].spk != s), -1)
        own = next((k for k in range(len(seq) - 1, -1, -1) if seq[k].spk == s), -1)
        if not seq:
            kind, anc = FIRST, -1
        elif prev > own or prev >= 0:
            kind, anc = AFTER, prev
        else:
            kind, anc = RESUME, -1
        seq.append(Seg(s, turn, 0, nw, kind, anc))
        last_turn[s] = (turn, nw)
        if inside and prev >= 0:                   # the talker of the line before goes on after this one
            ps = seq[prev].spk
            open_host[ps] = (seq[prev].turn, seq[prev].w1)
    return seq


def decode(seq, seg_frames, last_word_frames=None, first_start=0):
    """Sampled numbers -> times. seq: [Seg] with onsets set (frames) | seg_frames[k]: length of segment k in frames
    (the sum of its tokens' lengths) | last_word_frames[k]: unused today (kept for a start-anchored variant).
    -> (starts, ends) in frames per segment. A lane never runs backwards: a turn starts at or after its talker's
    previous end."""
    starts, ends, cursor = [0] * len(seq), [0] * len(seq), {}
    for k, sg in enumerate(seq):
        cur = cursor.get(sg.spk, 0)
        if sg.kind == CONT:
            st = cur
        elif sg.kind == FIRST:
            st = max(cur, first_start)
        elif sg.kind == AFTER and sg.anchor >= 0:
            st = max(cur, ends[sg.anchor] + int(round(sg.onset)))
        else:                                      # RESUME (or an AFTER without an anchor): from the talker's own end
            st = cur + max(0, int(round(sg.onset or 0)))
        st = max(0, st)
        starts[k], ends[k] = st, st + int(seg_frames[k])
        cursor[sg.spk] = ends[k]
    return starts, ends


def listen_gaps(seq, starts, ends, total=None):
    """Per talker: the <listen> lengths around its segments, in lane order.
    -> {spk: [(gap frames before segment k, k), ..., (gap after the last one, None)]}; a CONT segment has gap 0."""
    out, cursor = {}, {}
    for k, sg in enumerate(seq):
        out.setdefault(sg.spk, []).append((max(0, starts[k] - cursor.get(sg.spk, 0)), k))
        cursor[sg.spk] = ends[k]
    end = max(ends) if total is None else total
    for s in out:
        out[s].append((max(0, end - cursor[s]), None))
    return out


# ------------------------------------------------------------------------------------------------ the model
class DialogueRM(nn.Module):
    """Swift-RM over a whole conversation. It WRAPS the built-in Swift-RM (its weights are used as they are and keep
    training); everything added starts at zero, so with one talker and no turn tokens it IS Swift-RM.

    The sequence (B, T): tokens of every segment in spoken order; before each segment that is not a continuation one
    turn token. Per position:
      h      (B, T, h_dim)  the text encoder's state of the token (from its talker's own row); zeros on turn tokens
      g_tok  (B, T, g_dim)  the global condition of the token's talker
      spk    (B, T) long    talker id 0..2 (a two-person conversation gets two of the three AT RANDOM in training)
      kind   (B, T) long    -1 for a text token, else the turn token's kind (FIRST / AFTER / RESUME)
      mask   (B, T) bool
      known  (B, T) bool    this value is given (a dragged block, a kept turn): it is read, not sampled
    The value at a text token is log(1 + frames); at a turn token symlog(onset frames) (FIRST: 0, never in the loss)."""

    def __init__(self, rm):
        super().__init__()
        object.__setattr__(self, "_rm", rm)  # (not registered: Swift-RM's weights stay model.rhythm.*)
        d = rm.cfg["d"]
        self.spk_emb = nn.Embedding(MAX_TALKERS, d)
        self.kind_emb = nn.Embedding(3, d)
        self.known_in = nn.Linear(2, d, bias=False)
        self.out_onset = nn.Linear(d, 1)
        for m in (self.spk_emb, self.kind_emb, self.known_in, self.out_onset):
            for p in m.parameters():
                nn.init.zeros_(p)

    @property
    def rm(self):
        return self._rm

    def velocity(self, w_t, t, h, mask, g_tok, spk, kind, known=None, w_known=None):
        rm = self.rm
        m = mask.bool()
        is_turn = kind >= 0
        x = rm.inp(torch.cat([h.float(), w_t.float()[..., None]], -1)) + rm.t_mlp(_t_embed(t))[:, None]
        x = x + rm.g_proj(g_tok.float()) + self.spk_emb(spk.clamp(0, MAX_TALKERS - 1)) * NEW_SCALE
        x = x + self.kind_emb(kind.clamp(min=0)) * is_turn[..., None].to(x.dtype) * NEW_SCALE
        if known is not None:
            kf = known.to(x.dtype)
            x = x + self.known_in(torch.stack([kf, w_known.float() * kf], -1)) * NEW_SCALE
        x = x + rm.pos((x * m[..., None]).transpose(1, 2)).transpose(1, 2)
        for b in rm.blocks:
            x = b(x, src_key_padding_mask=~m)
        x = rm.norm(x)
        v = torch.where(is_turn, self.out_onset(x).squeeze(-1) * NEW_SCALE, rm.out(x).squeeze(-1))
        return v * m

    def loss(self, w1, h, mask, g_tok, spk, kind, known_p=0.3, onset_weight=1.0):
        """w1: the true values (see the class text). known_p: share of rows where a random part of the turns is GIVEN
        (their onset and their tokens' lengths), as when blocks are fixed in the editor.
        -> {"len": loss on text tokens, "onset": loss on turn tokens, "loss": their weighted sum}"""
        b, T = w1.shape
        m = mask.bool()
        is_turn = kind >= 0
        known = torch.zeros_like(m)
        if known_p > 0:
            # a whole turn is given or not: turn id = running count of turn tokens along the row
            tid = torch.cumsum(is_turn.long(), 1)
            pick = torch.rand(b, int(tid.max()) + 1, device=w1.device) < torch.rand(b, 1, device=w1.device)
            rows = torch.rand(b, device=w1.device) < known_p
            known = pick.gather(1, tid) & rows[:, None] & m
        t = torch.sigmoid(torch.randn(b, device=w1.device))
        w0 = torch.randn_like(w1)
        w_t = (1 - t[:, None]) * w0 + t[:, None] * w1
        w_t = torch.where(known, w1, w_t)
        v = self.velocity(w_t, t, h, mask, g_tok, spk, kind, known, w1)
        err = (v - (w1 - w0)) ** 2
        free = m & ~known
        lt = (free & ~is_turn).float()
        ot = (free & is_turn & (kind != FIRST)).float()
        l_len = (err * lt).sum() / lt.sum().clamp(min=1)
        l_on = (err * ot).sum() / ot.sum().clamp(min=1)
        return {"len": l_len, "onset": l_on, "loss": l_len + onset_weight * l_on}

    @torch.no_grad()
    def sample(self, h, mask, g_tok, spk, kind, known=None, w_known=None, steps=10, temperature=0.8, onset_temperature=None):
        """-> (B, T) values: log(1 + frames) at text tokens, symlog(onset frames) at turn tokens. Known positions
        come back as given."""
        ot = temperature if onset_temperature is None else onset_temperature
        is_turn = kind >= 0
        w = torch.randn(h.shape[:2], device=h.device) * torch.where(is_turn, torch.full_like(mask, ot, dtype=torch.float32),
                                                                    torch.full_like(mask, temperature, dtype=torch.float32))
        if known is None:
            known, w_known = torch.zeros_like(mask.bool()), torch.zeros_like(w)
        for i in range(steps):
            w = torch.where(known, w_known.float(), w)
            t = torch.full((h.shape[0],), i / steps, device=h.device)
            w = w + self.velocity(w, t, h, mask, g_tok, spk, kind, known, w_known) / steps
        w = torch.where(known, w_known.float(), w)
        w = torch.where(is_turn & (kind == FIRST), torch.zeros_like(w), w)
        return w * mask


def _t_embed(t, dim=256):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


def build_sequence(seq, lane_tokens, word_of_token):
    """The index arrays of one conversation for DialogueRM.
    seq: [Seg] | lane_tokens[spk]: number of tokens of that talker's row (without <listen>) | word_of_token[spk]:
    list, per token of that row, (turn, word index) it belongs to (a blank goes with the word after it).
    -> dict of lists over the sequence: lane (talker), tok (index into that talker's row, -1 at a turn token),
       spk, kind (-1 at text tokens), seg (segment index)."""
    by = {}
    for s, wt in word_of_token.items():
        for n, tw in enumerate(wt):
            by.setdefault((s, tw[0], tw[1]), []).append(n)
    out = {"lane": [], "tok": [], "spk": [], "kind": [], "seg": []}
    for k, sg in enumerate(seq):
        if sg.kind != CONT:
            for key, v in (("lane", sg.spk), ("tok", -1), ("spk", sg.spk), ("kind", sg.kind), ("seg", k)):
                out[key].append(v)
        for w in range(sg.w0, sg.w1):
            for n in by.get((sg.spk, sg.turn, w), []):
                for key, v in (("lane", sg.spk), ("tok", n), ("spk", sg.spk), ("kind", -1), ("seg", k)):
                    out[key].append(v)
    return out


def slice_plan(seq, keep):
    """A training window: keep = the indices (into seq, ascending) of the segments inside it. -> a new [Seg] with
    anchors renumbered. A turn whose anchor fell outside becomes FIRST (no onset to learn: the model cannot see what
    it follows); a continuation whose earlier part fell outside becomes FIRST as well; a RESUME whose talker has no
    earlier segment in the window becomes FIRST."""
    pos = {k: n for n, k in enumerate(keep)}
    out, seen_turn, seen_spk = [], set(), set()
    for k in keep:
        sg = seq[k]
        kind, anchor, onset = sg.kind, -1, sg.onset
        if kind == AFTER:
            if sg.anchor in pos:
                anchor = pos[sg.anchor]
            else:
                kind, onset = FIRST, None
        elif kind == CONT and (sg.spk, sg.turn) not in seen_turn:
            kind = FIRST
        elif kind == RESUME and sg.spk not in seen_spk:
            kind, onset = FIRST, None
        out.append(Seg(sg.spk, sg.turn, sg.w0, sg.w1, kind, anchor, onset))
        seen_turn.add((sg.spk, sg.turn))
        seen_spk.add(sg.spk)
    return out
