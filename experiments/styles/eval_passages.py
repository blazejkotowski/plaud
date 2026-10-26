"""Reconstruct the first --n passages of a data-size excerpt list with a synth checkpoint trained on
the full set, for the style experiments (scored by score_passages.py in the percept env).

Each passage (16 s) is reconstructed in one pass with the encoder's mean latents, as the plugin
hears it. A style-conditioned model (data.styles in its config) gets each frame's style from the
labels' passage list (<styles>.json).

  python experiments/styles/eval_passages.py --config configs/research_styles/percussion_oracle.yaml \
      --excerpts /mnt/.../datasize/percussion/excerpts.json --ckpt training/.../e39.ckpt --out results/x/e40
writes <out>/pNN_orig.wav and <out>/pNN_recon.wav.
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

from ddsp import DDSP, AudioFeatureDataset
from ddsp.interfaces import build_control_space
from experiments.datasize.eval_recon import chunks


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", required=True)
  ap.add_argument("--excerpts", required=True)
  ap.add_argument("--ckpt", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--n", type=int, default=8)
  ap.add_argument("--flatten-power", type=float, default=1.0)
  ap.add_argument("--device", default="cuda", help="cpu keeps evaluation off a full GPU")
  ap.add_argument("--noise-bits", type=int, default=0, help="re-bake the synth's noise bands at 16 bits (same noise)")
  ap.add_argument("--interp", default="", help="'linear': ramp the band amplitudes between control frames")
  ap.add_argument("--flatten", action="store_true", help="re-bake the bands flattened (8 alternating passes, clean "
                  "stopband), each rescaled to the old band's RMS, so the trained amplitudes still apply")
  ap.add_argument("--bend", default="", help="synth bends for every passage, e.g. 'spectral_stretch=-0.415,waveshaping_factor=0.5'")
  ap.add_argument("--dump-mag", action="store_true", help="also save each StftSynth's predicted magnitudes, pNN_mag.npy")
  ap.add_argument("--synth-set", default="", help="synth attributes to override, e.g. '_phase_mode=3' (StftSynth hybrid phase)")
  ap.add_argument("--ctl-decimate", type=int, default=1, help="average the decoder's inputs (features, latents) over K "
                  "control frames and interpolate back: how much control rate a prior has to generate")
  ap.add_argument("--ctl-only", default="", help="with --ctl-decimate: 'features' or 'latents' to decimate only those")
  ap.add_argument("--ctl-randphase", type=float, default=0.0, help="randomise the phases of the latents' motion above "
                  "this many Hz (same magnitude spectrum): is the fast motion structure or texture?")
  args = ap.parse_args()

  cfg = OmegaConf.load(args.config)
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  cs = build_control_space(cfg.model.control_space)
  model = DDSP.load_from_checkpoint(args.ckpt, control_space=cs, map_location=args.device, weights_only=False, device=args.device).to(args.device).eval()
  if args.noise_bits or args.interp or args.flatten:
    from ddsp.filterbank import FilterBank
    from ddsp.synths.synths import NoiseBandSynth
    for syn in model.synths:
      nbs = getattr(syn, "_noiseband_synth", None)
      if nbs is None:
        continue
      if args.noise_bits or args.flatten:
        old = nbs._filterbank
        kw = dict(flatten_noise=True, flatten_iters=8, clean_stopband=True, flatten_power=args.flatten_power) if args.flatten else {}
        new = FilterBank(n_filters=old._n_filters + 2, fs=old._fs, device=args.device, noise_bits=args.noise_bits or 8, **kw)
        scale = new.noisebands_scale.to(args.device)
        if args.flatten:
          rms = lambda fb: (fb.noisebands.float().to(args.device) * fb.noisebands_scale.to(args.device)[:, None]).pow(2).mean(1).sqrt()
          scale = scale * rms(old) / rms(new).clamp_min(1e-12)
        nbs._filterbank.noisebands, nbs._filterbank.noisebands_scale = new.noisebands.to(args.device), scale
      if args.interp == "linear":
        def fwd(amplitudes, *a, _nbs=nbs, **k):
          rf = int(_nbs._resampling_factor); T = amplitudes.shape[-1] * rf
          bands = _nbs._noisebands.to(torch.float32) * _nbs._filterbank.noisebands_scale[:, None]
          idx = torch.arange(T, device=amplitudes.device) % bands.shape[-1]
          out = torch.zeros(amplitudes.shape[0], 1, T, device=amplitudes.device)
          for b0 in range(0, bands.shape[0], 50):                                 # chunked: [B, 50, T] at a time
            up = torch.nn.functional.interpolate(amplitudes[:, b0:b0 + 50], size=T, mode="linear", align_corners=False)
            out[:, 0] += (up * bands[b0:b0 + 50][:, idx]).sum(1)
          return out
        nbs.forward = fwd
  for kv in filter(None, args.synth_set.split(",")):
    k, v = kv.split("=")
    for syn in model.synths:
      if hasattr(syn, k):                                                         # a multi-synth model: the synths that have it
        setattr(syn, k, type(getattr(syn, k))(float(v)))
  if args.bend:
    bends = {k: (int(float(v)) if k in ("harmonise_notes", "limit_mode") else float(v)) for k, v in (b.split("=") for b in args.bend.split(","))}
    synthesize = model._synthesize
    model._synthesize = lambda p, **k: synthesize(p, **{**bends, **k})
  if args.ctl_decimate > 1:
    k = args.ctl_decimate
    def lp(x):                                                                    # [B, T, D]
      y = torch.nn.functional.avg_pool1d(x.transpose(1, 2), k, k, ceil_mode=True)
      return torch.nn.functional.interpolate(y, size=x.shape[1], mode="linear", align_corners=False).transpose(1, 2)
    fwd = model.decoder.forward
    model.decoder.forward = lambda f, z: fwd(f if args.ctl_only == "latents" else lp(f), z if args.ctl_only == "features" else lp(z))
  if args.ctl_randphase > 0:
    rate = fs / rf
    def rp(z):                                                                    # [B, T, D]
      Z = torch.fft.rfft(z - z.mean(1, keepdim=True), dim=1)
      f = torch.fft.rfftfreq(z.shape[1], 1 / rate).to(z.device).view(1, -1, 1)
      ph = torch.exp(1j * 2 * math.pi * torch.rand(Z.shape, device=z.device))
      Z = torch.where(f > args.ctl_randphase, Z * ph, Z)
      return torch.fft.irfft(Z, n=z.shape[1], dim=1) + z.mean(1, keepdim=True)
    fwd2 = model.decoder.forward
    model.decoder.forward = lambda f, z: fwd2(f, rp(z))
  if model.encoder is not None:
    model.encoder.reparametrize = lambda mean, scale: (mean, torch.tensor(0.0, device=mean.device))
  data = AudioFeatureDataset(dataset_path=cfg.data.dataset_path, n_signal=int(fs * float(cfg.audio.chunk_duration_s)),
                             sampling_rate=fs, resampling_factor=rf, control_space=cs, n_channels=int(cfg.audio.n_channels),
                             device=args.device)
  files = glob.glob(os.path.join(cfg.data.dataset_path, "**", "*.wav"), recursive=True)
  starts = np.cumsum([0] + list(data.file_lengths()))
  file_start = {os.path.realpath(f): int(s) for f, s in zip(files, starts)}
  styles = None
  if getattr(cfg.data, "styles", None):
    meta = json.load(open(os.path.splitext(cfg.data.styles)[0] + ".json"))
    bounds = np.array([p["start"] for p in meta["passages"]])
    labels = np.array([p["label"] for p in meta["passages"]])
    styles = lambda pos: labels[np.searchsorted(bounds, pos, side="right") - 1]

  ex = json.load(open(args.excerpts))
  n = int(ex["excerpt_s"] * fs)
  os.makedirs(args.out, exist_ok=True)
  for i, e in enumerate(ex["excerpts"][: args.n]):
    off = file_start[os.path.realpath(e["file"])] + int(e["start"])
    ref, _ = sf.read(e["file"], start=int(e["start"]), frames=n, dtype="float32", always_2d=True)
    got = data._audio[:, off:off + n].cpu().numpy()
    assert np.abs(got.mean(0) - ref.T.mean(0)).max() < 1e-3, f"passage {i} not at its offset"
    a, f = chunks(data, off, 1, n, rf)
    a, f = a.to(args.device), f.to(args.device)
    style = None
    if styles is not None:
      t = math.ceil(n / rf)
      style = torch.as_tensor(styles(off + np.arange(t) * rf), device=args.device)[None]
    with torch.no_grad():
      rec, _ = model._autoencode(a, f, style)
    rec = rec.reshape(a.shape[1], -1)[:, :n]
    sf.write(os.path.join(args.out, f"p{i:02d}_orig.wav"), a[0].T.cpu().numpy(), fs)
    sf.write(os.path.join(args.out, f"p{i:02d}_recon.wav"), rec.T.cpu().numpy(), fs)
    if args.dump_mag:
      mags = [syn._last_mag for syn in model.synths if hasattr(syn, "_last_mag")]
      np.save(os.path.join(args.out, f"p{i:02d}_mag.npy"), mags[0].cpu().numpy())
  print(f"{args.ckpt}: {args.n} passages -> {args.out}")


if __name__ == "__main__":
  main()
