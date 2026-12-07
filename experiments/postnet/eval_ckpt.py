"""
Apples-to-apples base-model comparison: render the FIXED v3 eval spans through any (config, ckpt)
DDSP autoencoder and report paired MRSTFT vs the real audio. The spans match build_cache_v3 exactly,
so numbers are directly comparable with the post-net leaderboard (rough baseline 0.8764).

Usage: python -m experiments.postnet.eval_ckpt <config-path> <ckpt-path> [--render out.wav]
"""
import argparse
import math

import torch
import torchaudio
import yaml

from experiments.postnet import common

DEV = common.DEVICE


def load_model(cfg_path, ckpt_path):
    import cached_conv as cc
    cc.use_cached_conv(False)
    from ddsp.ddsp import DDSP
    from ddsp.interfaces import build_control_space
    cfg = yaml.safe_load(open(cfg_path))
    m = cfg["model"]
    cs = build_control_space(m["control_space"])
    sc = [{"class": s["type"], "params": dict(s["params"])} for s in m["synths"]]
    model = DDSP(control_space=cs, synth_configs=sc, fs=int(cfg["audio"]["fs"]),
                 n_channels=int(cfg["audio"]["n_channels"]), resampling_factor=int(m["resampling_factor"]),
                 latent_smoothing_kernel=int(m["latent_smoothing_kernel"]),
                 decoder_gru_layers=int(m["decoder_gru_layers"]),
                 decoder_temporal_stride=int(m["decoder_temporal_stride"]),
                 capacity=int(m["capacity"]), adversarial_loss=False, device=DEV,
                 post_net=(dict(m["post_net"]) if "post_net" in m else None),
                 encoder_kind=str(m.get("encoder_kind", "mel")),
                 encoder_ckpt=m.get("encoder_ckpt"))
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("_discriminator")}  # eval never runs D
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {ckpt_path}: {len(missing)} missing / {len(unexpected)} unexpected keys")
    return model.to(DEV).eval(), cfg, cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("ckpt")
    ap.add_argument("--render", default=None, help="optional A/B wav (ORIGINAL | RECON per span)")
    args = ap.parse_args()

    model, cfg, cs = load_model(args.config, args.ckpt)
    rf = int(cfg["model"]["resampling_factor"])
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    W = int(common.FS * common.V3_CHUNK_S)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                             sampling_rate=common.FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features
    N = audio.shape[-1]
    starts = torch.linspace(0, N - W - 1, common.V3_N_EVAL).long().tolist()   # same spans as v3 cache

    mr = common.mrstft()
    tot, n = 0.0, 0
    parts = []
    sil = torch.zeros(int(cfg["audio"]["n_channels"]), common.FS // 2)
    with torch.no_grad():
        for k, s in enumerate(starts):
            a = audio[:, s:s + W].unsqueeze(0).to(DEV)
            f = feats[s:s + W]
            T_ctl = math.ceil(W / rf)
            if f.shape[-1] == 0:
                fd = torch.zeros(1, T_ctl, 0, device=DEV)
            else:
                fd = torch.nn.functional.interpolate(f.T.unsqueeze(0), size=T_ctl, mode="linear",
                                                     align_corners=False).squeeze(0).T.unsqueeze(0).to(DEV)
            y, _ = model._autoencode(a, fd)
            real = model._to_bnt(a)[..., :y.shape[-1]].float()
            B, C = y.shape[0], y.shape[1]
            tot += float(mr(y.reshape(B * C, 1, -1).float(), real.reshape(B * C, 1, -1))) * C
            n += C
            if args.render and k % 9 == 0:                     # every 9th span -> ~5 clips
                def nz(x):
                    return (x / x.abs().max().clamp_min(1e-6) * 0.9).cpu()
                parts += [nz(real[0]), sil, nz(y[0]), sil, sil]
    print(f"EVAL {args.ckpt}: paired MRSTFT = {tot / n:.4f}  (rough baseline 0.8764)")
    if args.render and parts:
        torchaudio.save(args.render, torch.cat(parts, -1), common.FS)
        print(f"wrote {args.render} (ORIGINAL | RECON per clip)")


if __name__ == "__main__":
    main()
