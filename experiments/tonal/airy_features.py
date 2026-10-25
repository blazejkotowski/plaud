"""Which property of the rendered audio above 2 kHz separates the clips the user judged airy from those judged heavy
(2048 drone, passages p00 / p02)? Airy: the original, airy_hi_orig, airy_top_orig, airy_fine_orig. Heavy: e213
(final_t2), airy_ref, airy_eq, airy_lo_orig, airy_mid_orig, airy_env_orig, noisedetail_2000_t2. Candidate features, on
2-8 kHz:

  crest   long-window (8192) spectrum: mean over frames of (95th percentile / median) of the bins, dB (partial sharpness)
  track   bins that stay a local peak for >= 4 consecutive 8192 frames (hop 1024), % of peaks (partial persistence)
  mod_lo / mod_mid / mod_hi
          1/6-octave band envelopes (hop 64): modulation energy at 2-8 / 8-32 / 32-128 Hz over the envelope's mean, dB
  comod   mean correlation of neighbouring 1/6-octave band envelopes (2-32 Hz modulation)
  lowcor  correlation of the 2-8 kHz envelope with the < 500 Hz envelope (2-32 Hz modulation)

A feature separates when every airy value lies on one side of every heavy value, on both passages.

  python experiments/tonal/airy_features.py
"""

import os

import numpy as np
import scipy.signal as ss
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(HERE, "results")
AIRY = {"orig": None, "hi_orig": "airy_hi_orig", "top_orig": "airy_top_orig", "fine_orig": "airy_fine_orig"}
HEAVY = {"e213": os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/final_t2"), "ref": "airy_ref",
         "eq": "airy_eq", "lo_orig": "airy_lo_orig", "mid_orig": "airy_mid_orig", "env_orig": "airy_env_orig",
         "noise": "noisedetail_2000_t2"}


def load(d, p):
  d = os.path.join(R, "airy_ref") if d is None else (d if os.path.isabs(d) else os.path.join(R, d))
  x, fs = sf.read(os.path.join(d, f"{p}_{'orig' if d.endswith('airy_ref') and load.orig else 'recon'}.wav"), dtype="float64")
  return (x if x.ndim == 1 else x.mean(1)), fs


def bandpass(x, fs, a, b):
  return ss.sosfiltfilt(ss.butter(4, [a, b], btype="band", fs=fs, output="sos"), x)


def env(x, fs, hop=64):
  e = np.sqrt(ss.resample_poly(x * x, 1, hop) .clip(min=0) + 1e-20)
  return e, fs / hop


def modband(e, efs, a, b):
  E = np.abs(np.fft.rfft(e - e.mean())) ** 2
  f = np.fft.rfftfreq(len(e), 1 / efs)
  return 10 * np.log10(E[(f >= a) & (f < b)].sum() / (len(e) * e.mean() ** 2 + 1e-30) + 1e-30)


def lp_mod(e, efs):
  return ss.sosfiltfilt(ss.butter(2, [2.0, 32.0], btype="band", fs=efs, output="sos"), e)


def features(x, fs):
  out = {}
  f, _, Z = ss.stft(x, fs, nperseg=8192, noverlap=8192 - 1024)
  M = np.abs(Z)
  k = (f >= 2000) & (f < 8000)
  Mk = M[k] + 1e-12
  loud = Mk.mean(0) > 1e-3 * Mk.mean(0).max()
  out["crest"] = float(np.mean(20 * np.log10(np.percentile(Mk[:, loud], 95, 0) / np.median(Mk[:, loud], 0))))
  pk = (Mk[1:-1] > Mk[:-2]) & (Mk[1:-1] > Mk[2:]) & (Mk[1:-1] > 2 * np.median(Mk, 0))
  pk = pk | np.roll(pk, 1, 0) | np.roll(pk, -1, 0)                                 # +-1 bin drift allowed
  run = np.zeros_like(pk, dtype=int)
  for t in range(pk.shape[1]):
    run[:, t] = (run[:, t - 1] + 1) * pk[:, t] if t else pk[:, t]
  long = np.zeros_like(pk)
  for t in range(pk.shape[1] - 1, -1, -1):
    long[:, t] = (run[:, t] >= 4) | (pk[:, t] & (long[:, t + 1] if t + 1 < pk.shape[1] else False))
  out["track"] = float(100 * long.sum() / max(pk.sum(), 1))
  edges = 2000 * 2 ** (np.arange(0, 13) / 6)
  envs = []
  for a, b in zip(edges[:-1], edges[1:]):
    e, efs = env(bandpass(x, fs, a, b), fs)
    envs.append(e)
  out["mod_lo"] = float(np.mean([modband(e, efs, 2, 8) for e in envs]))
  out["mod_mid"] = float(np.mean([modband(e, efs, 8, 32) for e in envs]))
  out["mod_hi"] = float(np.mean([modband(e, efs, 32, 128) for e in envs]))
  m = [lp_mod(e, efs) for e in envs]
  out["comod"] = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(m[:-1], m[1:])]))
  eh, _ = env(bandpass(x, fs, 2000, 8000), fs)
  el, _ = env(ss.sosfiltfilt(ss.butter(4, 500, fs=fs, output="sos"), x), fs)
  out["lowcor"] = float(np.corrcoef(lp_mod(eh, efs), lp_mod(el, efs))[0, 1])
  return out


def main():
  rows = {}
  for p in ["p00", "p02"]:
    for grp, d in [("airy", AIRY), ("heavy", HEAVY)]:
      for name, path in d.items():
        load.orig = name == "orig"
        x, fs = load(path, p)
        rows[(p, grp, name)] = features(x, fs)
  keys = list(next(iter(rows.values())).keys())
  print(f"{'':22s}" + "".join(f"{k:>9s}" for k in keys))
  for (p, g, n), v in rows.items():
    print(f"{p} {g:5s} {n:12s}" + "".join(f"{v[k]:9.2f}" for k in keys))
  print("separates (airy all above / below heavy on both passages):")
  for k in keys:
    ok = []
    for p in ["p00", "p02"]:
      a = [v[k] for (pp, g, _), v in rows.items() if pp == p and g == "airy"]
      h = [v[k] for (pp, g, _), v in rows.items() if pp == p and g == "heavy"]
      ok.append("above" if min(a) > max(h) else "below" if max(a) < min(h) else "-")
      ok[-1] += f" (gap {min(a) - max(h) if ok[-1] == 'above' else min(h) - max(a) if ok[-1] == 'below' else 0:.2f})"
    print(f"  {k:8s} p00 {ok[0]:18s} p02 {ok[1]}")


load.orig = False

if __name__ == "__main__":
  main()
