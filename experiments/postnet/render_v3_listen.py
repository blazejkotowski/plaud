"""
Listening set for v3: per clip renders ORIGINAL | OLD BASELINE | V3 WITHOUT POST-NET | V3 FULL,
5s each, separated by short silences. Each block is peak-normalized for comfortable A/B listening
(the v3-without-post-net stage is expected to sound broken/overdriven — in joint training the
post-net became the final synthesis stage; this render lets you hear exactly that).

Output: outputs/ybalferran_v3_listen.wav (+ prints per-clip MRSTFT for reference)
"""
import math

import torch
import torch.nn.functional as F
import torchaudio

from experiments.postnet import common
from experiments.postnet.eval_ckpt import load_model

DEV = common.DEVICE
CLIP_S = 5.0
N_CLIPS = 5
SEED = 11


def recon(model, a, fd, use_postnet=True):
    """Deterministic (z=mu) reconstruction; optionally bypass a joint post-net."""
    with torch.no_grad():
        mu, _ = model.encoder(a)
        z = model._smooth_latents(mu)
        Tm = min(fd.shape[1], z.shape[1])
        fdc, zc = fd[:, :Tm], z[:, :Tm]
        sp = model.decoder(fdc, zc)
        y = model._synthesize(sp)
        if use_postnet and model._post_net_joint:
            y = model.post_net(y, torch.cat([fdc, zc], dim=-1))
    return y


def main():
    old, old_cfg, old_cs = load_model("configs/user/ybalferran.yaml", "training/synth/ybalferran/best.ckpt")
    v3, v3_cfg, v3_cs = load_model("configs/user/ybalferran_v3.yaml", "training/synth/ybalferran_v3/last.ckpt")

    from ddsp.audio_feature_dataset import AudioFeatureDataset
    W = int(common.FS * CLIP_S)
    nch = int(v3_cfg["audio"]["n_channels"])

    def dataset_for(cfg, cs):
        return AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                                   sampling_rate=common.FS, resampling_factor=int(cfg["model"]["resampling_factor"]),
                                   control_space=cs, transform_fn=None, n_channels=nch)

    ds_old = dataset_for(old_cfg, old_cs)
    ds_v3 = dataset_for(v3_cfg, v3_cs)
    audio = ds_v3._audio
    N = audio.shape[-1]
    g = torch.Generator().manual_seed(SEED)
    starts = (torch.rand(N_CLIPS, generator=g) * (N - W - 1)).long().tolist()

    def feats_for(ds, cfg, s):
        rf = int(cfg["model"]["resampling_factor"])
        f = ds._features[s:s + W]
        T_ctl = math.ceil(W / rf)
        return F.interpolate(f.T.unsqueeze(0), size=T_ctl, mode="linear",
                             align_corners=False).squeeze(0).T.unsqueeze(0).to(DEV)

    mr = common.mrstft()
    sil = torch.zeros(nch, int(common.FS * 0.4))
    gap = torch.zeros(nch, int(common.FS * 1.2))
    parts = []

    def nz(x):
        x = x[0].cpu()
        return x / x.abs().max().clamp_min(1e-6) * 0.9

    for k, s in enumerate(starts):
        a = audio[:, s:s + W].unsqueeze(0).to(DEV)
        y_old = recon(old, a, feats_for(ds_old, old_cfg, s))
        y_raw = recon(v3, a, feats_for(ds_v3, v3_cfg, s), use_postnet=False)
        y_v3 = recon(v3, a, feats_for(ds_v3, v3_cfg, s), use_postnet=True)
        real = a[..., :y_v3.shape[-1]].float()

        def m(y):
            B, C = y.shape[0], y.shape[1]
            L = min(y.shape[-1], real.shape[-1])
            return float(mr(y[..., :L].reshape(B * C, 1, -1).float(), real[..., :L].reshape(B * C, 1, -1)))
        print(f"clip {k}: old={m(y_old):.3f}  v3_nopost={m(y_raw):.3f}  v3_full={m(y_v3):.3f}", flush=True)
        parts += [nz(real), sil, nz(y_old), sil, nz(y_raw), sil, nz(y_v3), gap]

    out = torch.cat(parts, -1)
    torchaudio.save("outputs/ybalferran_v3_listen.wav", out, common.FS)
    print(f"wrote outputs/ybalferran_v3_listen.wav ({out.shape[-1]/common.FS:.0f}s)  "
          f"order per clip: ORIGINAL | OLD BASELINE | V3 no post-net | V3 full", flush=True)


if __name__ == "__main__":
    main()
