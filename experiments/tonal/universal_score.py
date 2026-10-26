"""Scores for the universal-synth proof (universal_fit.py): drone partial deficit (partial_deficit.py; fine <~4 dB) and,
on percussion, how well the hits survive: 5 ms envelope correlation with the original and onset correlation (positive
envelope steps), with partial deficit for its pitched content. The current models are the reference.

  python experiments/tonal/universal_score.py [SET:LABEL=PATTERN ...]
with arguments, only the current model and the given renders (PATTERN with {} for the passage); a set not in the table (the
factory sets) needs SET:orig=PATTERN, and its first other clip is its reference. e.g.
  drone:seed=experiments/stft/results/drone_sampled_stft_univ/seed/{}_recon.wav
"""

import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import linefidelity as lf  # noqa: E402
from partial_deficit import deficit  # noqa: E402

R, S = os.path.join(HERE, "results"), os.path.join(ROOT, "experiments/stft/results")
SETS = {
  "drone": (f"{S}/drone_sampled_stft_sharp2048/mags/{{}}_orig.wav",
            [("current model", f"{S}/drone_sampled_stft_sharp2048/final_t2/{{}}_recon.wav"),
             ("universal, tied", f"{R}/universal_drone_sampled_stft_sharp2048/avg/{{}}_recon.wav"),
             ("tied, no locking", f"{R}/universal_drone_sampled_stft_sharp2048_t100/avg/{{}}_recon.wav")]),
  "percussion": (f"{S}/percussion_stft_sharp/last_hm1.1/{{}}_orig.wav",
                 [("current model", f"{S}/percussion_stft_sharp/last_hm1.1/{{}}_recon.wav"),
                  ("universal, tied", f"{R}/universal_percussion_stft_sharp/avg/{{}}_recon.wav"),
                  ("tied, no locking", f"{R}/universal_percussion_stft_sharp_t100/avg/{{}}_recon.wav")]),
  "harbour": (f"{S}/harbour_stft_sharp/last_hm1.1/{{}}_orig.wav",
              [("current model", f"{S}/harbour_stft_sharp/last_hm1.1/{{}}_recon.wav")]),
  # machine halls has no StftSynth model: the factory model (noise-band synth) is the reference
  "machine": (f"{S}/machine_halls_factory/last/{{}}_orig.wav",
              [("factory model", f"{S}/machine_halls_factory/last/{{}}_recon.wav")]),
}


def env(x, w=240):
  n = len(x) // w * w
  return 10 * np.log10((x[:n] ** 2).reshape(-1, w).mean(1) + 1e-12)


def mono(p):
  x, fs = sf.read(p, dtype="float64")
  return x if x.ndim == 1 else x.mean(1)


def main():
  if len(sys.argv) > 1:
    extra = {}
    for a in sys.argv[1:]:
      k, v = a.split("=", 1); st, label = k.split(":", 1)
      extra.setdefault(st, []).append((label, v))
    # a set not in the table (the factory sets): the clip labelled "orig" is the original, the rest are scored against it
    for st, items in extra.items():
      if st not in SETS:
        o = [v for l, v in items if l == "orig"]
        assert o, f"set {st}: pass {st}:orig=PATTERN for the original passages"
        SETS[st] = (o[0], [(l, v) for l, v in items if l != "orig"][:1])
        extra[st] = [(l, v) for l, v in items if l != "orig"][1:]
    for st in list(SETS):
      if st in extra:
        SETS[st] = (SETS[st][0], SETS[st][1][:1] + extra[st])
      else:
        del SETS[st]
  for name, (orig, clips) in SETS.items():
    print(f"== {name}: deficit dB | 5 ms envelope corr | 100 ms envelope corr | onset corr, per passage p00-p03")
    for label, pat in clips:
      row = []
      for p in ["p00", "p01", "p02", "p03"]:
        if not os.path.exists(pat.format(p)):
          row.append("      -             "); continue
        lf.ORIG = orig
        f, Po = lf.spectrum(orig.format(p))
        _, Pr = lf.spectrum(pat.format(p))
        pk = lf.partials(f, Po)
        d = deficit(f, Po, Pr, pk) if len(pk) else float("nan")                    # no partials: nothing to lose
        eo, ey = env(mono(orig.format(p))), env(mono(pat.format(p)))
        n = min(len(eo), len(ey))
        c = np.corrcoef(eo[:n], ey[:n])[0, 1]
        o = np.corrcoef(np.maximum(np.diff(eo[:n]), 0), np.maximum(np.diff(ey[:n]), 0))[0, 1]
        x0, y0 = mono(orig.format(p)), mono(pat.format(p))
        e1, e2 = env(x0, 4800), env(y0, 4800)
        m = min(len(e1), len(e2))
        c100 = np.corrcoef(e1[:m], e2[:m])[0, 1]
        row.append(f"{d:5.1f} {c:4.2f} {c100:4.2f} {o:4.2f}")
      print(f"  {label:16s} " + " | ".join(row))


if __name__ == "__main__":
  main()
