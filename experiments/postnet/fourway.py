"""
Per-refiner diagnostic + 4-way listening render on the v7 base.

For a given stage-2 refiner checkpoint (codec or specmask arch):
  - metrics on 30x2s spans: FULL / ROUGH / SHUFFLED-ROUGH / ZERO-CODE
  - renders 5x5s active clips: ORIGINAL | ROUGH | REFINED | REFINED-WITH-WRONG-ROUGH
    -> outputs/<tag>_4way.wav

Usage: python -m experiments.postnet.fourway <runs/xxx.pt> <tag>
"""
import math
import sys

import torch
import torch.nn.functional as F
import torchaudio

from experiments.postnet import common
from experiments.postnet.eval_ckpt import load_model
from experiments.postnet.lab import build

DEV = common.DEVICE
BASE_CFG = "configs/user/ybalferran_v7.yaml"
BASE_CKPT = "training/synth/ybalferran_v7/last.ckpt"


def main():
    ckpt_path, tag = sys.argv[1], sys.argv[2]
    base, cfg, cs = load_model(BASE_CFG, BASE_CKPT)
    ck = torch.load(ckpt_path, map_location="cpu")
    refiner = build(ck["cfg"]).to(DEV)
    refiner.load_state_dict(ck["state"])
    refiner.eval()
    rf = int(cfg["model"]["resampling_factor"])
    from ddsp.audio_feature_dataset import AudioFeatureDataset

    def prep(W, s, ds):
        a = ds._audio[:, s:s + W].unsqueeze(0).to(DEV)
        mu, _ = base.encoder(a)
        z = base._smooth_latents(mu)
        dummy = torch.zeros(1, z.shape[1], 1, device=DEV)
        rough = base._synthesize(base.decoder(dummy, z))
        real = base._to_bnt(a)[..., :rough.shape[-1]].float()
        return rough, real

    mr = common.mrstft()

    def m(y, t):
        B, C = y.shape[0], y.shape[1]
        L = min(y.shape[-1], t.shape[-1])
        return float(mr(y[..., :L].reshape(B * C, 1, -1).float(), t[..., :L].reshape(B * C, 1, -1))) * C

    def refine(rough, real_for_code, C):
        return torch.cat([refiner(rough[:, c:c + 1], real_for_code[:, c:c + 1]) for c in range(C)], dim=1)

    # metrics
    W = int(common.FS * 2.0)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W, sampling_rate=common.FS,
                             resampling_factor=rf, control_space=cs, transform_fn=None, n_channels=2)
    N = ds._audio.shape[-1]
    starts = torch.linspace(0, N - W - 1, 30).long().tolist()
    acc = dict(full=0.0, rough=0.0, shuf=0.0, zerocode=0.0)
    n = 0
    with torch.no_grad():
        pool = [prep(W, s, ds) for s in starts]
        for i, (rough, real) in enumerate(pool):
            other = pool[(i + 7) % len(pool)][0][..., :rough.shape[-1]]
            C = rough.shape[1]
            acc["full"] += m(refine(rough, real, C), real)
            acc["rough"] += m(rough, real)
            acc["shuf"] += m(refine(other, real, C), real)
            acc["zerocode"] += m(refine(rough, torch.zeros_like(real), C), real)
            n += C
    print(f"[{tag}] FULL {acc['full']/n:.4f} | ROUGH {acc['rough']/n:.4f} | "
          f"SHUF {acc['shuf']/n:.4f} (d{(acc['shuf']-acc['full'])/n:+.3f}) | "
          f"ZEROCODE {acc['zerocode']/n:.4f} (d{(acc['zerocode']-acc['full'])/n:+.3f})", flush=True)

    # 4-way render
    W5 = int(common.FS * 5.0)
    ds5 = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W5, sampling_rate=common.FS,
                              resampling_factor=rf, control_space=cs, transform_fn=None, n_channels=2)
    N5 = ds5._audio.shape[-1]
    cands = torch.linspace(0, N5 - W5 - 1, 60).long().tolist()
    scored = sorted(((float(ds5._audio[:, s:s + W5].pow(2).mean().sqrt()), s) for s in cands), reverse=True)
    picks = [s for _, s in scored[:20]][::4][:5]
    sil = torch.zeros(2, common.FS // 2)
    gap = torch.zeros(2, common.FS)
    parts = []
    with torch.no_grad():
        cpool = [prep(W5, s, ds5) for s in picks]
        for i, (rough, real) in enumerate(cpool):
            other = cpool[(i + 1) % len(cpool)][0][..., :rough.shape[-1]]
            C = rough.shape[1]
            full = refine(rough, real, C)
            wrong = refine(other, real, C)
            pk = real.abs().max().clamp_min(1e-6)
            for x in (real, rough, full, wrong):
                parts += [(x[0] / pk * 0.9).clamp(-1, 1).cpu(), sil.clone()]
            parts += [gap.clone()]
    out = torch.cat(parts, -1)
    dst = f"outputs/{tag}_4way.wav"
    torchaudio.save(dst, out, common.FS)
    print(f"[{tag}] wrote {dst} ({out.shape[-1]/common.FS:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
