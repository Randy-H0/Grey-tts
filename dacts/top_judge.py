"""Top-band judge for Grey's voice critic (2026-11-30, you: "Let's continue with your idea and hope it works. And also,
this model is V18"). The same judge that made Preen-RS's highs sound real to you (tools/latent_sr.py TopJudge, 11-29:
"That helped a bit!"): log |STFT| above 4 kHz at 3 resolutions -> small conv stacks -> a score per time-frequency patch
(no averaging away short glitches). Here it hears Grey's OWN take (the critic's rollout, decoded at 44.1 kHz) next to
the real recording of the same frames, and pushes the take's top-band texture toward real -- the fix in the generator,
which is what the literature found works better than repairing the audio afterwards (fixer v1/v2, 11-29/30, failed).
Least-squares GAN; plus the over-brightening guard (HF share above the real crop's + 2 %)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopJudge(nn.Module):
    def __init__(self, lo=4000, ffts=(2048, 1024, 512), sr=44100):
        super().__init__()
        self.lo, self.ffts, self.sr = lo, ffts, sr

        def stack():
            return nn.ModuleList([nn.Conv2d(1, 32, (3, 9), padding=(1, 4)), nn.Conv2d(32, 64, (3, 9), stride=(1, 2), padding=(1, 4)),
                                  nn.Conv2d(64, 64, (3, 9), stride=(1, 2), padding=(1, 4)), nn.Conv2d(64, 64, (3, 3), padding=1),
                                  nn.Conv2d(64, 1, (3, 3), padding=1)])
        self.nets = nn.ModuleList(stack() for _ in ffts)

    def forward(self, a):
        out = []
        for n, net in zip(self.ffts, self.nets):
            S = torch.stft(a, n, n // 4, window=torch.hann_window(n, device=a.device), return_complex=True).abs()
            f = torch.fft.rfftfreq(n, 1 / self.sr).to(a.device)
            x = ((torch.log(S[:, f >= self.lo] + 1e-5) + 5) / 3)[:, None]
            feats = []
            for k, conv in enumerate(net):
                x = conv(x)
                if k < len(net) - 1:
                    x = F.leaky_relu(x, 0.1)
                feats.append(x)
            out.append(feats)
        return out


def hf_share(w, sr=44100, lo=4000):
    S = torch.stft(w, 1024, 256, window=torch.hann_window(1024, device=w.device), return_complex=True).abs().pow(2)
    f = torch.fft.rfftfreq(1024, 1 / sr).to(w.device)
    return S[:, f >= lo].sum(1) / S.sum(1).clamp(min=1e-8)


class TopCritic:
    """Owns the judge + its optimizer (not in the model's checkpoint: after a restart it re-learns during `warm` calls).
    step(fake, real) -> generator loss (graph to fake) or None during warm-up; the judge is updated first, on detached
    audio. fake / real: (B, N) 44.1 kHz audio of the same frames."""

    def __init__(self, device, lr=2e-4, warm=200, hf_w=5.0):
        # (11-30: v18 spilled 3 GB into system RAM with the judge on -- cuFFT plans live OUTSIDE torch's memory cap)
        torch.backends.cuda.cufft_plan_cache[0].max_size = 16
        self.D = TopJudge().to(device)
        self.opt = torch.optim.AdamW(self.D.parameters(), lr=lr, betas=(0.8, 0.99))
        self.warm, self.hf_w, self.calls, self.d_steps = warm, hf_w, 0, 3
        self.last = {}

    def step(self, fake, real):
        self.calls += 1
        with torch.autocast("cuda", enabled=False):
            fake, real = fake.float(), real.float()
            # (11-30: after ~100 critic calls the judge still sat at chance on Grey's takes -- the artifact is subtle and the
            # judge gets one batch per ~9 training steps: d_steps updates per batch)
            for _ in range(self.d_steps):
                d_r, d_f = self.D(real), self.D(fake.detach())
                ld = sum(((r[-1] - 1) ** 2).mean() + (f_[-1] ** 2).mean() for r, f_ in zip(d_r, d_f))
                self.opt.zero_grad(set_to_none=True)
                ld.backward()
                self.opt.step()
            # (judge accuracy on this call: share of patches it calls right -- 0.5 = fooled)
            acc = 0.5 * (torch.cat([(r[-1] > 0.5).float().flatten() for r in d_r]).mean()
                         + torch.cat([(f_[-1] < 0.5).float().flatten() for f_ in d_f]).mean())
            self.last = {"top_d": float(ld.detach()), "top_acc": float(acc)}
            if self.calls <= self.warm:
                return None
            adv = sum(((f_[-1] - 1) ** 2).mean() for f_ in self.D(fake))
            hf = F.relu(hf_share(fake) - hf_share(real) - 0.02).mean()
            self.last.update(top_g=float(adv.detach()), top_hf=float(hf.detach()))
            return adv + self.hf_w * hf
