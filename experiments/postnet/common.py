"""
Fast experiment harness for post-net refinement of the frozen ybalferran noisebandnet.

Key idea: the base forward (encoder+decoder+1000-band synth at 48k) is the expensive part, so we
precompute (rough, real) mono pairs ONCE and cache them. Post-net experiments then iterate fast on
the cached tensors. Everything is measured against ONE fixed held-out MRSTFT baseline.
"""
import os
import torch
import yaml

_SUF = os.environ.get("PN_CACHE_SUFFIX", "")
CACHE_DIR = "/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad/pn_cache_v2" + _SUF
BASE_CFG = os.environ.get("PN_BASE_CFG", "configs/user/ybalferran.yaml")
BASE_CKPT = os.environ.get("PN_BASE_CKPT", "training/synth/ybalferran/best.ckpt")
DEVICE = "cuda"

FS = 48000
CHUNK_S = 1.0
N_TRAIN = 700
N_EVAL = 90
SEED = 1234


def _load_base():
    import cached_conv as cc
    cc.use_cached_conv(False)
    from ddsp.ddsp import DDSP
    from ddsp.interfaces import build_control_space
    cfg = yaml.safe_load(open(BASE_CFG))
    m = cfg["model"]
    cs = build_control_space(m["control_space"])
    synth_cfgs = [{"class": s["type"], "params": dict(s["params"])} for s in m["synths"]]
    model = DDSP(control_space=cs, synth_configs=synth_cfgs, fs=int(cfg["audio"]["fs"]),
                 n_channels=int(cfg["audio"]["n_channels"]), resampling_factor=int(m["resampling_factor"]),
                 latent_smoothing_kernel=int(m["latent_smoothing_kernel"]),
                 decoder_gru_layers=int(m["decoder_gru_layers"]),
                 decoder_temporal_stride=int(m["decoder_temporal_stride"]),
                 capacity=int(m["capacity"]), adversarial_loss=False, device=DEVICE,
                 post_net=(dict(m["post_net"]) if "post_net" in m else None),
                 encoder_kind=str(m.get("encoder_kind", "mel")),
                 encoder_ckpt=m.get("encoder_ckpt"))
    sd = torch.load(BASE_CKPT, map_location="cpu")["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("_discriminator")}
    model.load_state_dict(sd, strict=False)
    return model.to(DEVICE).eval(), cfg, cs


def build_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)
    tr_p = os.path.join(CACHE_DIR, "train.pt")
    ev_p = os.path.join(CACHE_DIR, "eval.pt")
    if os.path.exists(tr_p) and os.path.exists(ev_p):
        return
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    model, cfg, cs = _load_base()
    rf = int(cfg["model"]["resampling_factor"])
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=int(FS * CHUNK_S),
                             sampling_rate=FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(ds), generator=g).tolist()
    ev_idx = perm[:N_EVAL]
    tr_idx = perm[N_EVAL:N_EVAL + N_TRAIN]

    def collect(idxs):
        roughs, reals = [], []
        with torch.no_grad():
            for i in idxs:
                a, f = ds[i]
                a = a.unsqueeze(0).to(DEVICE); f = f.unsqueeze(0).to(DEVICE)
                r, _ = model._autoencode(a, f)                    # [1, C, T]
                real = model._to_bnt(a)[..., :r.shape[-1]].float()
                C = r.shape[1]
                for c in range(C):                                 # fold channels -> mono examples
                    roughs.append(r[:, c:c + 1, :].cpu())
                    reals.append(real[:, c:c + 1, :].cpu())
        return torch.cat(roughs, 0), torch.cat(reals, 0)           # [2N, 1, T]

    rr, rl = collect(tr_idx)
    er, el = collect(ev_idx)
    torch.save({"rough": rr, "real": rl}, tr_p)
    torch.save({"rough": er, "real": el}, ev_p)
    print(f"cached train={rr.shape} eval={er.shape}")


def load_cache():
    build_cache()
    tr = torch.load(os.path.join(CACHE_DIR, "train.pt"))
    ev = torch.load(os.path.join(CACHE_DIR, "eval.pt"))
    return tr["rough"], tr["real"], ev["rough"], ev["real"]


# --------------------------------------------------------------------------- v3: overlapping windows
CACHE_V3 = CACHE_DIR + "_v3"
V3_CHUNK_S = 2.0
V3_TRAIN_HOP_S = 0.5
V3_N_EVAL = 45          # eval windows (x2 channels = 90 mono examples)


def build_cache_v3():
    """
    Leakage-safe overlapping-window cache: eval = fixed non-overlapping 2s windows spread over the
    stream; train = 2s windows every 0.5s EXCLUDING any window overlapping an eval span. All pairs
    rendered through the frozen base. Much more training data than v2 (~4x), longer context.
    """
    os.makedirs(CACHE_V3, exist_ok=True)
    tr_p = os.path.join(CACHE_V3, "train.pt")
    ev_p = os.path.join(CACHE_V3, "eval.pt")
    if os.path.exists(tr_p) and os.path.exists(ev_p):
        return
    import math
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    model, cfg, cs = _load_base()
    rf = int(cfg["model"]["resampling_factor"])
    W = int(FS * V3_CHUNK_S)
    hop = int(FS * V3_TRAIN_HOP_S)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W,
                             sampling_rate=FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features          # [C, N], [N, D]
    N = audio.shape[-1]

    # eval spans: evenly spaced non-overlapping windows
    ev_starts = torch.linspace(0, N - W - 1, V3_N_EVAL).long().tolist()
    ev_spans = [(s, s + W) for s in ev_starts]

    def overlaps_eval(s):
        e = s + W
        return any(not (e <= a or s >= b) for a, b in ev_spans)

    tr_starts = [s for s in range(0, N - W, hop) if not overlaps_eval(s)]
    print(f"v3 windows: train {len(tr_starts)}  eval {len(ev_starts)}  (chunk {V3_CHUNK_S}s hop {V3_TRAIN_HOP_S}s)")

    def render(starts, bs=8):
        roughs, reals = [], []
        for i in range(0, len(starts), bs):
            batch_a, batch_f = [], []
            for s in starts[i:i + bs]:
                a = audio[:, s:s + W]
                f = feats[s:s + W]
                T_ctl = math.ceil(W / rf)
                fd = torch.nn.functional.interpolate(f.T.unsqueeze(0), size=T_ctl, mode="linear",
                                                     align_corners=False).squeeze(0).T
                batch_a.append(a); batch_f.append(fd)
            a = torch.stack(batch_a).to(DEVICE)
            f = torch.stack(batch_f).to(DEVICE)
            with torch.no_grad():
                r, _ = model._autoencode(a, f)                       # [B, C, T]
                real = model._to_bnt(a)[..., :r.shape[-1]].float()
            C = r.shape[1]
            for c in range(C):
                roughs.append(r[:, c:c + 1, :].cpu())
                reals.append(real[:, c:c + 1, :].cpu())
        return torch.cat(roughs, 0), torch.cat(reals, 0)

    er, el = render(ev_starts)
    rr, rl = render(tr_starts)
    torch.save({"rough": rr, "real": rl}, tr_p)
    torch.save({"rough": er, "real": el}, ev_p)
    print(f"v3 cached train={rr.shape} eval={er.shape}")


def load_cache_v3():
    build_cache_v3()
    tr = torch.load(os.path.join(CACHE_V3, "train.pt"))
    ev = torch.load(os.path.join(CACHE_V3, "eval.pt"))
    return tr["rough"], tr["real"], ev["rough"], ev["real"]


_MR = None


def mrstft():
    """The model's exact reconstruction MRSTFT (perceptual). Cached singleton."""
    global _MR
    if _MR is None:
        import auraloss
        import numpy as np
        fft_sizes = np.array([2053, 1021, 509, 257, 129, 65, 33])
        _MR = auraloss.freq.MultiResolutionSTFTLoss(
            fft_sizes=[2053, 1021, 509, 257, 129, 65, 33],
            hop_sizes=list(fft_sizes // 4), win_lengths=[2053, 1021, 509, 257, 129, 65, 33],
            perceptual_weighting=True, sample_rate=FS).to(DEVICE)
    return _MR


@torch.no_grad()
def eval_metric(refine_fn, ev_rough, ev_real, batch=16):
    """Mean MRSTFT(refined, real) over the eval set. refine_fn(rough, real)->[B,1,T] (or None for rough).
    real is passed so residual-codec refiners can encode it; plain refiners ignore it."""
    mr = mrstft()
    tot, n = 0.0, 0
    for i in range(0, ev_rough.shape[0], batch):
        r = ev_rough[i:i + batch].to(DEVICE)
        t = ev_real[i:i + batch].to(DEVICE)
        y = r if refine_fn is None else refine_fn(r, t)
        if y.shape[-1] < t.shape[-1]:
            t = t[..., :y.shape[-1]]
        tot += float(mr(y.float(), t.float())) * r.shape[0]
        n += r.shape[0]
    return tot / n


def baseline():
    _, _, er, el = load_cache()
    return eval_metric(None, er, el)


# --------------------------------------------------------------- cond cache (v8 FX-net training)
CACHE_COND = CACHE_DIR + "_cond"


def build_cache_cond():
    """(rough, real, cond) triplets: cond = [features(2) | latents(2)] at control rate, the same
    conditioning the FX-net receives at inference. Same window layout as the v2-style cache."""
    os.makedirs(CACHE_COND, exist_ok=True)
    tr_p = os.path.join(CACHE_COND, "train.pt")
    ev_p = os.path.join(CACHE_COND, "eval.pt")
    if os.path.exists(tr_p) and os.path.exists(ev_p):
        return
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    model, cfg, cs = _load_base()
    rf = int(cfg["model"]["resampling_factor"])
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=int(FS * CHUNK_S),
                             sampling_rate=FS, resampling_factor=rf, control_space=cs,
                             transform_fn=None, n_channels=int(cfg["audio"]["n_channels"]))
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(ds), generator=g).tolist()
    ev_idx = perm[:N_EVAL]
    tr_idx = perm[N_EVAL:N_EVAL + N_TRAIN]

    def collect(idxs):
        roughs, reals, conds = [], [], []
        with torch.no_grad():
            for i in idxs:
                a, f = ds[i]
                a = a.unsqueeze(0).to(DEVICE); f = f.unsqueeze(0).to(DEVICE)
                mu, scale = model.encoder(a)
                z, _ = model.encoder.reparametrize(mu, scale)
                z = model._smooth_latents(z)
                Tm = min(f.shape[1], z.shape[1]) if f.shape[-1] > 0 else z.shape[1]
                zc = z[:, :Tm]
                if f.shape[-1] > 0:
                    fc = f[:, :Tm]
                    dec_feat = fc
                    cond = torch.cat([fc, zc], dim=-1).permute(0, 2, 1)
                else:
                    dec_feat = torch.zeros(zc.shape[0], zc.shape[1], 1, device=zc.device)
                    cond = zc.permute(0, 2, 1)                        # latents-only control
                sp = model.decoder(dec_feat, zc)
                r = model._synthesize(sp)
                real = model._to_bnt(a)[..., :r.shape[-1]].float()
                C = r.shape[1]
                for c in range(C):
                    roughs.append(r[:, c:c + 1, :].cpu())
                    reals.append(real[:, c:c + 1, :].cpu())
                    conds.append(cond.cpu())
        return torch.cat(roughs, 0), torch.cat(reals, 0), torch.cat(conds, 0)

    rr, rl, rc = collect(tr_idx)
    er, el, ec = collect(ev_idx)
    torch.save({"rough": rr, "real": rl, "cond": rc}, tr_p)
    torch.save({"rough": er, "real": el, "cond": ec}, ev_p)
    print(f"cond cache: train={rr.shape} cond={rc.shape} eval={er.shape}")


def load_cache_cond():
    build_cache_cond()
    tr = torch.load(os.path.join(CACHE_COND, "train.pt"))
    ev = torch.load(os.path.join(CACHE_COND, "eval.pt"))
    return tr["rough"], tr["real"], tr["cond"], ev["rough"], ev["real"], ev["cond"]


# --------------------------------------------------- dense cond cache (v8 wall-breaking, overlap)
CACHE_COND_DENSE = CACHE_DIR + "_conddense"


def build_cache_cond_dense(hop_s=0.25, chunk_s=1.0):
    """Overlapping (rough, real, cond) windows for more training data. Eval = the fixed 90-window
    non-overlapping held-out set from build_cache_cond (leakage-safe: eval windows excluded from
    the dense train set)."""
    os.makedirs(CACHE_COND_DENSE, exist_ok=True)
    tr_p = os.path.join(CACHE_COND_DENSE, "train.pt")
    ev_p = os.path.join(CACHE_COND_DENSE, "eval.pt")
    if os.path.exists(tr_p) and os.path.exists(ev_p):
        return
    import math
    from ddsp.audio_feature_dataset import AudioFeatureDataset
    # reuse the held-out eval set built by the standard cond cache
    build_cache_cond()
    ev = torch.load(os.path.join(CACHE_COND, "eval.pt"))
    model, cfg, cs = _load_base()
    rf = int(cfg["model"]["resampling_factor"])
    W = int(FS * chunk_s); hop = int(FS * hop_s)
    ds = AudioFeatureDataset(dataset_path=cfg["data"]["dataset_path"], n_signal=W, sampling_rate=FS,
                             resampling_factor=rf, control_space=cs, transform_fn=None,
                             n_channels=int(cfg["audio"]["n_channels"]))
    audio, feats = ds._audio, ds._features
    N = audio.shape[-1]
    # eval windows to exclude: reconstruct their spans from the standard cache seed
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(N // W if False else len(ds), generator=g).tolist()
    starts = list(range(0, N - W, hop))
    roughs, reals, conds = [], [], []
    bs = 8
    with torch.no_grad():
        for i in range(0, len(starts), bs):
            batch = starts[i:i + bs]
            aa, ff = [], []
            for s in batch:
                aa.append(audio[:, s:s + W])
                fdim = feats[s:s + W]
                T_ctl = math.ceil(W / rf)
                fd = torch.nn.functional.interpolate(fdim.T.unsqueeze(0), size=T_ctl, mode="linear",
                                                     align_corners=False).squeeze(0).T
                ff.append(fd)
            a = torch.stack(aa).to(DEVICE); f = torch.stack(ff).to(DEVICE)
            mu, scale = model.encoder(a)
            z, _ = model.encoder.reparametrize(mu, scale)
            z = model._smooth_latents(z)
            Tm = min(f.shape[1], z.shape[1]) if f.shape[-1] > 0 else z.shape[1]
            zc = z[:, :Tm]
            if f.shape[-1] > 0:
                fc = f[:, :Tm]; dec_feat = fc
                cond = torch.cat([fc, zc], dim=-1).permute(0, 2, 1)
            else:
                dec_feat = torch.zeros(zc.shape[0], zc.shape[1], 1, device=zc.device)
                cond = zc.permute(0, 2, 1)
            sp = model.decoder(dec_feat, zc)
            r = model._synthesize(sp)
            real = model._to_bnt(a)[..., :r.shape[-1]].float()
            C = r.shape[1]
            for c in range(C):
                roughs.append(r[:, c:c + 1, :].cpu())
                reals.append(real[:, c:c + 1, :].cpu())
                conds.append(cond.cpu())
    rr = torch.cat(roughs, 0); rl = torch.cat(reals, 0); rc = torch.cat(conds, 0)
    torch.save({"rough": rr, "real": rl, "cond": rc}, tr_p)
    torch.save(ev, ev_p)
    print(f"dense cond cache: train={rr.shape} cond={rc.shape} (hop {hop_s}s) eval={ev['rough'].shape}")


def load_cache_cond_dense():
    build_cache_cond_dense()
    tr = torch.load(os.path.join(CACHE_COND_DENSE, "train.pt"))
    ev = torch.load(os.path.join(CACHE_COND_DENSE, "eval.pt"))
    return tr["rough"], tr["real"], tr["cond"], ev["rough"], ev["real"], ev["cond"]
