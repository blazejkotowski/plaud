"""
Staged attribution test for v3: freeze the finished v3 model, cache (rough=v3 output, real,
cond=z@1500Hz from v3's waveform encoder) triplets, then train the ORACLE-STYLE non-causal
refiner conditioned on (rough, cond).

Interpretation against the oracle reference (0.20 with an oracle code):
  ~0.2-0.3 -> v3's encoder learned transient-grade latents; the joint gap was causality +
              joint optimization. Deployable path = staged training.
  ~0.5+    -> the joint encoder is the weak link -> adopt the oracle encoder as latent extractor.

Also trains a rough-only ablation (no cond) to isolate what z adds beyond the synth path.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# STAGED_CARRIER=synth  -> use the PRE-post-net synth output as the carrier (corrected encoder
#                          test: free decoder from (collapsed carrier, z) — oracle analog).
# STAGED_RUNS=cond      -> only train the conditioned variant.
CARRIER = os.environ.get("STAGED_CARRIER", "full")
RUNS = os.environ.get("STAGED_RUNS", "both")
CFG_OVR = os.environ.get("STAGED_CFG")     # override the (config, ckpt) the triplets come from
CKPT_OVR = os.environ.get("STAGED_CKPT")
TAG_OVR = os.environ.get("STAGED_TAG", "")

from experiments.postnet import common
from experiments.postnet.eval_ckpt import load_model

DEV = common.DEVICE
V3_CFG = CFG_OVR or "configs/user/ybalferran_v3.yaml"
V3_CKPT = CKPT_OVR or "training/synth/ybalferran_v3/last.ckpt"
W_S = 2.0
N_EVAL = 45
TRAIN_HOP_S = 0.5
STEPS = int(os.environ.get("STAGED_STEPS", 4000))
BATCH = 12


class SpectralGain(nn.Module):
    def __init__(self, n_fft=1024, hop=256, ch=64, layers=6, cycle=4):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        Fb = n_fft // 2 + 1
        self.inp = nn.Conv1d(Fb, ch, 1)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=2 ** (i % cycle), padding=2 ** (i % cycle)) for i in range(layers)])
        self.out = nn.Conv1d(ch, Fb, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self.Fb = Fb

    def forward(self, x):
        X = torch.stft(x.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        h = self.inp(torch.log1p(mag))
        for b in self.blocks:
            h = h + F.gelu(b(h))
        y = torch.istft(torch.polar(mag * torch.exp(self.out(h).clamp(-4, 4)), ph),
                        self.n_fft, self.hop, window=self.win, length=x.shape[-1])
        return y.unsqueeze(1)


class CondRefiner(nn.Module):
    """Oracle-style refiner: refined = spec(rough + tcn([rough, cond_up])). causal=True left-pads
    the TCN (streaming-compatible), isolating the causality penalty vs the non-causal reference."""
    def __init__(self, cond_dim=4, ch=64, layers=10, kernel=7, cycle=8, use_spec=True, causal=False):
        super().__init__()
        self.cond_dim = cond_dim
        self.causal = causal
        self.inp = nn.Conv1d(1 + cond_dim, ch, 1)
        self.convs = nn.ModuleList(); self.res = nn.ModuleList(); self.trims = []
        for i in range(layers):
            d = 2 ** (i % cycle)
            if causal:
                pad = d * (kernel - 1)          # full left pad; trim right after conv
                self.trims.append(pad)
                self.convs.append(nn.Conv1d(ch, ch, kernel, dilation=d, padding=pad))
            else:
                self.trims.append(0)
                self.convs.append(nn.Conv1d(ch, ch, kernel, dilation=d, padding=d * (kernel - 1) // 2))
            self.res.append(nn.Conv1d(ch, ch, 1))
        self.out = nn.Conv1d(ch, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.spec = SpectralGain() if use_spec else None

    def forward(self, rough, cond):
        x = rough
        if self.cond_dim > 0:
            cu = F.interpolate(cond, size=rough.shape[-1], mode="linear", align_corners=False)
            h = torch.cat([x, cu], 1)
        else:
            h = x
        h = self.inp(h)
        for c, r, t in zip(self.convs, self.res, self.trims):
            v = c(h)
            if t > 0:
                v = v[..., :-t]
            h = h + r(F.gelu(v))
        y = x + self.out(h)
        if self.spec is not None:
            y = self.spec(y)
        return y


def build_triplets():
    model, cfg, cs = load_model(V3_CFG, V3_CKPT)
    rf = int(cfg["model"]["resampling_factor"])
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    W = int(common.FS * W_S)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                             sampling_rate=common.FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features
    N = audio.shape[-1]; hop = int(common.FS * TRAIN_HOP_S)
    ev_starts = torch.linspace(0, N - W - 1, N_EVAL).long().tolist()
    spans = [(s, s + W) for s in ev_starts]
    tr_starts = [s for s in range(0, N - W, hop)
                 if not any(not (s + W <= a or s >= b) for a, b in spans)]

    def render(starts):
        R, X, C_ = [], [], []
        with torch.no_grad():
            for i in range(0, len(starts), 4):
                batch = starts[i:i + 4]
                a = torch.stack([audio[:, s:s + W] for s in batch]).to(DEV)
                T_ctl = math.ceil(W / rf)
                fd = torch.stack([
                    F.interpolate(feats[s:s + W].T.unsqueeze(0), size=T_ctl, mode="linear",
                                  align_corners=False).squeeze(0).T for s in batch]).to(DEV)
                mu, _ = model.encoder(a)
                z = model._smooth_latents(mu)                      # deterministic latents
                Tm = min(fd.shape[1], z.shape[1])
                sp = model.decoder(fd[:, :Tm], z[:, :Tm])
                rough = model._synthesize(sp)
                if CARRIER == "full":
                    rough = model.post_net(rough, torch.cat([fd[:, :Tm], z[:, :Tm]], -1))  # full v3 out
                # CARRIER == "synth": keep the pre-post-net carrier (corrected encoder test)
                real = model._to_bnt(a)[..., :rough.shape[-1]].float()
                cond = z[:, :Tm].permute(0, 2, 1)                  # [B, latent, T_ctl] @1500Hz
                Cn = rough.shape[1]
                for c in range(Cn):                                # fold stereo; same cond per channel
                    R.append(rough[:, c:c + 1].cpu()); X.append(real[:, c:c + 1].cpu()); C_.append(cond.cpu())
        return torch.cat(R), torch.cat(X), torch.cat(C_)

    er, el, ec = render(ev_starts)
    rr, rl, rc = render(tr_starts)
    return (rr, rl, rc), (er, el, ec)


def train_refiner(cond_dim, tr, ev, tag, causal=False):
    rr, rl, rc = tr; er, el, ec = ev
    rr, rl, rc = rr.to(DEV), rl.to(DEV), rc.to(DEV)
    torch.manual_seed(0)
    net = CondRefiner(cond_dim=cond_dim, causal=causal).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    mr = common.mrstft()

    def ev_metric():
        net.eval(); tot = 0.0
        with torch.no_grad():
            for i in range(0, er.shape[0], 16):
                y = net(er[i:i + 16].to(DEV), ec[i:i + 16].to(DEV))
                tot += float(mr(y.float(), el[i:i + 16].to(DEV).float())) * y.shape[0]
        net.train()
        return tot / er.shape[0]

    base = 0.0
    with torch.no_grad():
        for i in range(0, er.shape[0], 16):
            base += float(mr(er[i:i + 16].to(DEV).float(), el[i:i + 16].to(DEV).float())) * min(16, er.shape[0] - i)
    base /= er.shape[0]

    N = rr.shape[0]; t0 = time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N, (BATCH,), device=DEV)
        opt.zero_grad()
        loss = mr(net(rr[idx], rc[idx]).float(), rl[idx].float())
        loss.backward(); opt.step(); sched.step()
        if step % 800 == 0 or step == STEPS:
            print(f"  [{tag}] step {step} train {float(loss):.4f} eval {ev_metric():.4f} base {base:.4f} {time.time()-t0:.0f}s", flush=True)
    final = ev_metric()
    torch.save({"state": net.state_dict(), "cond_dim": cond_dim, "eval": final},
               f"experiments/postnet/runs/staged_v3_{tag}.pt")
    print(f"RESULT staged_v3_{tag}: eval={final:.4f} base={base:.4f}", flush=True)
    return final


if __name__ == "__main__":
    print(f"building (rough[{CARRIER}], real, z) triplets from frozen v3...", flush=True)
    tr, ev = build_triplets()
    print(f"train {tr[0].shape} eval {ev[0].shape} cond {tr[2].shape}", flush=True)
    tag_sfx = ("" if CARRIER == "full" else f"_{CARRIER}") + (f"_{TAG_OVR}" if TAG_OVR else "")
    if RUNS == "causal":
        train_refiner(4, tr, ev, "cond_causal" + tag_sfx, causal=True)   # causality-cost probe
    else:
        train_refiner(4, tr, ev, "cond" + tag_sfx)     # (carrier, z) — attribution test
        if RUNS == "both":
            train_refiner(0, tr, ev, "nocond" + tag_sfx)  # carrier only
