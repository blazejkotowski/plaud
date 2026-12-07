"""
Standard post-training diagnostic for joint synth+postnet models. Reports the three headline
questions in one table:
  1. FULL quality:   MRSTFT(full output, real)          — the reconstruction number
  2. ROUGH quality:  MRSTFT(pre-postnet synth, real)    — is the NoiseBandNet a real recon?
  3. ROUGH usage:    deltas when the post-net gets a shuffled/zeroed rough or zeroed cond
       - shuffled-rough delta LARGE  -> post-net genuinely builds on the rough (healthy)
       - zero-cond delta SMALL      -> post-net can work from rough alone (healthy)
Also renders a 4-way listening set (ORIGINAL | ROUGH | FULL | FULL-with-shuffled-rough).

Usage: python -m experiments.postnet.diagnose_v4 <config> <ckpt> [out_tag]
"""
import math
import sys

import torch
import torch.nn.functional as F
import torchaudio

from experiments.postnet import common
from experiments.postnet.eval_ckpt import load_model

DEV = common.DEVICE
N_SPANS = 30
CLIP_S = 5.0
N_CLIPS = 4


def main():
    cfg_path, ckpt = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "diag"
    model, cfg, cs = load_model(cfg_path, ckpt)
    rf = int(cfg["model"]["resampling_factor"])
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    W = int(common.FS * 2.0)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                             sampling_rate=common.FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features
    N = audio.shape[-1]
    starts = torch.linspace(0, N - W - 1, N_SPANS).long().tolist()
    mr = common.mrstft()

    def prep(s, width=W):
        a = audio[:, s:s + width].unsqueeze(0).to(DEV)
        f = feats[s:s + width]
        T_ctl = math.ceil(width / rf)
        fd = F.interpolate(f.T.unsqueeze(0), size=T_ctl, mode="linear",
                           align_corners=False).squeeze(0).T.unsqueeze(0).to(DEV)
        mu, _ = model.encoder(a)
        z = model._smooth_latents(mu)
        Tm = min(fd.shape[1], z.shape[1])
        fdc, zc = fd[:, :Tm], z[:, :Tm]
        rough = model._synthesize(model.decoder(fdc, zc))
        cond = torch.cat([fdc, zc], -1)
        real = model._to_bnt(a)[..., :rough.shape[-1]].float()
        return rough, cond, real

    def m(y, real):
        B, C = y.shape[0], y.shape[1]
        return float(mr(y.reshape(B * C, 1, -1).float(), real.reshape(B * C, 1, -1))) * C

    acc = {"full": 0.0, "rough": 0.0, "shuffled_rough": 0.0, "zero_cond": 0.0}
    n = 0
    with torch.no_grad():
        pool = [prep(s) for s in starts]
        for i, (rough, cond, real) in enumerate(pool):
            other = pool[(i + 7) % len(pool)][0][..., :rough.shape[-1]]
            acc["full"] += m(model.post_net(rough, cond), real)
            acc["rough"] += m(rough, real)
            acc["shuffled_rough"] += m(model.post_net(other, cond), real)
            acc["zero_cond"] += m(model.post_net(rough, torch.zeros_like(cond)), real)
            n += rough.shape[1]

    full = acc["full"] / n; rough_q = acc["rough"] / n
    shuf = acc["shuffled_rough"] / n; zc = acc["zero_cond"] / n
    print("================ DIAGNOSTIC ================", flush=True)
    print(f"1. FULL quality        : {full:.4f}", flush=True)
    print(f"2. ROUGH (NBN) quality : {rough_q:.4f}   (real recon? lower=better)", flush=True)
    print(f"3a. shuffled-rough     : {shuf:.4f}   (delta {shuf-full:+.4f}; LARGE = builds on rough)", flush=True)
    print(f"3b. zero-cond          : {zc:.4f}   (delta {zc-full:+.4f}; SMALL = can read rough alone)", flush=True)

    # 4-way listening set on 5s clips
    Wc = int(common.FS * CLIP_S)
    g = torch.Generator().manual_seed(11)
    cstarts = (torch.rand(N_CLIPS, generator=g) * (N - Wc - 1)).long().tolist()
    nch = int(cfg["audio"]["n_channels"])
    sil = torch.zeros(nch, int(common.FS * 0.4)); gap = torch.zeros(nch, int(common.FS * 1.2))
    parts = []

    def nz(x):
        x = x[0].cpu()
        return x / x.abs().max().clamp_min(1e-6) * 0.9

    with torch.no_grad():
        cpool = [prep(s, Wc) for s in cstarts]
        for i, (rough, cond, real) in enumerate(cpool):
            other = cpool[(i + 1) % len(cpool)][0][..., :rough.shape[-1]]
            full_y = model.post_net(rough, cond)
            swap_y = model.post_net(other, cond)
            parts += [nz(real), sil, nz(rough), sil, nz(full_y), sil, nz(swap_y), gap]
    out = torch.cat(parts, -1)
    dst = f"outputs/{tag}_diagnostic.wav"
    torchaudio.save(dst, out, common.FS)
    print(f"wrote {dst}  (per clip: ORIGINAL | ROUGH | FULL | FULL-with-wrong-rough)", flush=True)


if __name__ == "__main__":
    main()
