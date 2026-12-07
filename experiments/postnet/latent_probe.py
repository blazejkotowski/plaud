"""
Latent-meaningfulness probe — quantifies "are the latents just downsampled audio?"

Checks (per model):
  1. WAVEFORM-PROBE: train a small conv decoder from latents ALONE -> waveform (~4 min).
     If it reconstructs well (MRSTFT much below the rough baseline ~0.85), the latents carry the
     waveform itself -> FAIL. Meaningful latents should leave the probe near/above ~0.9.
  2. BANDWIDTH: fraction of latent-trajectory spectral energy above 20 Hz (meaningful timbre
     trajectories are slow; audio-like codes are broadband).
  3. REDUNDANCY: |corr| of each latent with loudness / spectral-centroid features (should be low
     when those controls are explicit).
  4. PLOTS: latent trajectories over the audio for visual inspection -> outputs/<tag>_latents.png

Usage: python -m experiments.postnet.latent_probe <config> <ckpt> <tag>
"""
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.postnet import common
from experiments.postnet.eval_ckpt import load_model

DEV = common.DEVICE


class WaveProbe(nn.Module):
    """Small transposed-conv decoder: latents [B, D, T_ctl] -> waveform [B, 1, T_ctl*rf]."""

    def __init__(self, latent_dim: int, rf: int, ch: int = 64):
        super().__init__()
        n_up = int(round(math.log2(rf)))
        layers = []
        c = latent_dim
        for i in range(n_up):
            layers += [nn.ConvTranspose1d(c, ch, 8, stride=2, padding=3), nn.GELU()]
            c = ch
        layers += [nn.Conv1d(ch, 1, 7, padding=3)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


def main():
    cfg_path, ckpt, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    model, cfg, cs = load_model(cfg_path, ckpt)
    rf = int(cfg["model"]["resampling_factor"])
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    W = int(common.FS * 1.0)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                             sampling_rate=common.FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features
    N = audio.shape[-1]
    g = torch.Generator().manual_seed(5)
    starts = (torch.rand(300, generator=g) * (N - W - 1)).long().tolist()

    Z, A, FT = [], [], []
    with torch.no_grad():
        for s in starts:
            a = audio[:, s:s + W].unsqueeze(0).to(DEV)
            mu, _ = model.encoder(a)
            z = model._smooth_latents(mu)                     # [1, T_ctl, D]
            Z.append(z[0].T.cpu())                            # [D, T_ctl]
            A.append(a[0].mean(0, keepdim=True).cpu())        # mono [1, W]
            f = feats[s:s + W]
            if f.shape[-1] > 0:
                T_ctl = z.shape[1]
                fd = F.interpolate(f.T.unsqueeze(0), size=T_ctl, mode="linear",
                                   align_corners=False)[0]
                FT.append(fd.cpu())
    Z = torch.stack(Z)                                        # [N, D, T_ctl]
    A = torch.stack(A)                                        # [N, 1, W]
    D = Z.shape[1]
    lat_rate = common.FS / rf * (Z.shape[-1] / (W // rf))     # ~ frames per second

    # ---- 1. waveform-probe ----
    probe = WaveProbe(D, rf).to(DEV)
    opt = torch.optim.Adam(probe.parameters(), lr=3e-4)
    mr = common.mrstft()
    Zg, Ag = Z.to(DEV), A.to(DEV)
    n_tr = int(0.85 * len(Z))
    torch.manual_seed(0)
    for step in range(1500):
        idx = torch.randint(0, n_tr, (16,), device=DEV)
        opt.zero_grad()
        y = probe(Zg[idx])
        L = min(y.shape[-1], Ag.shape[-1])
        loss = mr(y[..., :L], Ag[idx][..., :L])
        loss.backward(); opt.step()
    probe.eval()
    with torch.no_grad():
        y = probe(Zg[n_tr:])
        L = min(y.shape[-1], Ag.shape[-1])
        probe_mrstft = float(mr(y[..., :L], Ag[n_tr:][..., :L]))

    # ---- 2. bandwidth ----
    z_flat = Z - Z.mean(dim=-1, keepdim=True)
    spec = torch.fft.rfft(z_flat, dim=-1).abs() ** 2          # [N, D, F]
    freqs = torch.fft.rfftfreq(Z.shape[-1], d=1.0 / lat_rate)
    hi = float(spec[..., freqs > 20.0].sum() / spec.sum().clamp_min(1e-12))

    # ---- 3. redundancy vs explicit features ----
    red = []
    if len(FT):
        Fts = torch.stack(FT)                                 # [N, Df, T_ctl]
        for d in range(D):
            for fi in range(Fts.shape[1]):
                zc = z_flat[:, d, :].flatten()
                fc = (Fts[:, fi, :] - Fts[:, fi, :].mean(dim=-1, keepdim=True)).flatten()
                c = float(torch.corrcoef(torch.stack([zc, fc]))[0, 1])
                red.append(abs(c))
    max_red = max(red) if red else float("nan")

    # ---- 4. plot ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(D + 1, 1, figsize=(12, 2 * (D + 1)), sharex=True)
        t = np.linspace(0, 8 * W / common.FS, Z.shape[-1] * 8)
        zcat = torch.cat([Z[i] for i in range(8)], dim=-1).numpy()
        acat = torch.cat([A[i, 0] for i in range(8)]).numpy()
        axes[0].plot(np.linspace(0, len(acat) / common.FS, len(acat)), acat, lw=0.2)
        axes[0].set_ylabel("audio")
        for d in range(D):
            axes[d + 1].plot(t, zcat[d], lw=0.7)
            axes[d + 1].set_ylabel(f"z{d}")
        plt.tight_layout()
        plt.savefig(f"outputs/{tag}_latents.png", dpi=110)
        plt.close()
        plot = f"outputs/{tag}_latents.png"
    except Exception as e:
        plot = f"(plot failed: {e})"

    print(f"===== LATENT PROBE [{tag}] (D={D}, rate~{lat_rate:.0f}Hz) =====")
    print(f"1. waveform-probe MRSTFT : {probe_mrstft:.4f}   (<0.6 = audio-like FAIL; >0.85 = pass)")
    print(f"2. energy above 20 Hz    : {hi*100:.1f}%        (audio-like codes are broadband)")
    print(f"3. max |corr| w/ features: {max_red:.3f}        (high = redundant with loudness/centroid)")
    print(f"4. plot: {plot}")


if __name__ == "__main__":
    main()
