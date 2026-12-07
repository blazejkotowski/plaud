"""
Render a 5s A/B for the current best refiner: ORIGINAL | ROUGH | REFINED, using the frozen base to
produce rough on fresh 5s eval chunks. Also reports the trained MRSTFT and an independent logmag-L1.
"""
import torch
import torchaudio

from experiments.postnet import common
from experiments.postnet.lab import build

DEV = common.DEVICE
CLIP_S = 5.0
N_CLIPS = 6


@torch.no_grad()
def logmag_l1(y, t, ffts=(2048, 512, 128)):
    tot = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=y.device)
        Y = torch.stft(y.squeeze(1), n, n // 4, window=w, return_complex=True).abs()
        T = torch.stft(t.squeeze(1), n, n // 4, window=w, return_complex=True).abs()
        tot += (torch.log1p(Y) - torch.log1p(T)).abs().mean()
    return float(tot / len(ffts))


def main():
    import sys
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "experiments/postnet/best.pt"
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["cfg"]
    model = build(cfg).to(DEV)
    model.load_state_dict(ck["state"]); model.eval()
    needs_real = bool(getattr(model, "needs_real", False))
    iters = int(cfg.get("iters", 1))

    def refine(rough, real):
        if needs_real:
            return model(rough, real)
        out = rough
        for _ in range(iters):
            out = model(out)
        return out

    # fresh 5s chunks through the frozen base
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    base, bcfg, cs = common._load_base()
    rf = int(bcfg["model"]["resampling_factor"]); nch = int(bcfg["audio"]["n_channels"])
    ds = AudioFeatureDataset(dataset_path=bcfg["data"]["dataset_path"], n_signal=int(common.FS * CLIP_S),
                             sampling_rate=common.FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=nch)
    g = torch.Generator().manual_seed(7)
    idxs = torch.randperm(len(ds), generator=g)[:N_CLIPS].tolist()

    mr = common.mrstft()
    sil = torch.zeros(1, common.FS // 2, device=DEV)
    parts = []
    rough_mr = ref_mr = rough_lm = ref_lm = 0.0; nchan = 0
    for i in idxs:
        a, f = ds[i]; a = a.unsqueeze(0).to(DEV); f = f.unsqueeze(0).to(DEV)
        with torch.no_grad():
            rough, _ = base._autoencode(a, f)                      # [1, C, T]
            real = base._to_bnt(a)[..., :rough.shape[-1]].float()
            C = rough.shape[1]
            for c in range(C):                                     # per-channel mono
                rc = rough[:, c:c + 1]; tc = real[:, c:c + 1]
                yc = refine(rc, tc)
                rough_mr += float(mr(rc.float(), tc.float())); ref_mr += float(mr(yc.float(), tc.float()))
                rough_lm += logmag_l1(rc, tc); ref_lm += logmag_l1(yc, tc); nchan += 1
                def nz(x):
                    return x / x.abs().max().clamp_min(1e-6) * 0.9
                parts += [nz(tc[0]), sil, nz(rc[0]), sil, nz(yc[0]), sil, sil]

    print(f"best = {cfg['name']}  ({sum(p.numel() for p in model.parameters())/1e3:.0f}K, "
          f"needs_real={needs_real}, code_rate={cfg.get('code_dim',0)/cfg.get('down',1) if cfg.get('arch')=='codec' else 'n/a'})")
    print(f"MRSTFT   rough={rough_mr/nchan:.4f}  refined={ref_mr/nchan:.4f}")
    print(f"logmagL1 rough={rough_lm/nchan:.4f}  refined={ref_lm/nchan:.4f}")
    out = torch.cat(parts, -1).cpu()
    dst = f"outputs/ybalferran_postnet_{cfg['name']}_ab.wav"
    torchaudio.save(dst, out, common.FS)
    print(f"wrote {dst}  (5s clips: ORIGINAL | ROUGH | REFINED)")


if __name__ == "__main__":
    main()
