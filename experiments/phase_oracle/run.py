"""Phase oracle: is coherent phase worth building a magnitude decoder for? No training. For 4 passages of each set,
the original's STFT magnitude resynthesised with random phase (about what noise bands can do) and with RTPGHI phase;
the factory model's output re-phased with RTPGHI; and percussion bent down by a fourth (magnitude warp) with random,
RTPGHI and half-scrambled RTPGHI phase. Writes take dirs (pNN_orig.wav, pNN_recon.wav), aligned.py scores and a
bench spec.

  python experiments/phase_oracle/run.py
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments/metrics"))
import aligned  # noqa: E402
import pghi  # noqa: E402

RES = os.path.join(ROOT, "experiments/styles/results")
OUT = os.path.join(HERE, "results")
SETS = {"percussion": "Percussion", "harbour": "Harbour", "drone_sampled": "Drone"}
PASSAGES = ["p00", "p01", "p02", "p03"]
# take id -> (name, sub, source: 'orig' or 'factory', n_fft, hop, phase, lookahead, warp ratio, scramble)
TAKES = {
  "orig_random": ("Original magnitude, random phase", "1024/256: about the best noise bands can do", "orig", 1024, 256, "random", 1, 1.0, 0.0),
  "orig_pghi": ("Original magnitude, RTPGHI phase", "1024/256, one-hop lookahead (~27 ms)", "orig", 1024, 256, "pghi", 1, 1.0, 0.0),
  "orig_pghi512": ("Original magnitude, RTPGHI phase", "512/128, no lookahead (~11 ms)", "orig", 512, 128, "pghi", 0, 1.0, 0.0),
  "factory_pghi": ("Factory model, re-phased", "its output's magnitude with RTPGHI phase, 1024/256", "factory", 1024, 256, "pghi", 1, 1.0, 0.0),
}
BENT = {
  "bent_random": ("Bent down a fourth, random phase", "", "orig", 1024, 256, "random", 1, 0.75, 0.0),
  "bent_pghi": ("Bent down a fourth, RTPGHI phase", "", "orig", 1024, 256, "pghi", 1, 0.75, 0.0),
  "bent_pghi_half": ("Bent down a fourth, RTPGHI half-scrambled", "the coherence knob at 50%", "orig", 1024, 256, "pghi", 1, 0.75, 0.5),
}


def render(job):
  st, p, tid, (_, _, src, n_fft, hop, phase, la, ratio, scr) = job
  base = os.path.join(RES, st, "base", "e160")
  x, fs = sf.read(os.path.join(base, f"{p}_{'orig' if src == 'orig' else 'recon'}.wav"), dtype="float64")
  mag = np.abs(pghi.stft(x, n_fft, hop))
  if ratio != 1.0:
    mag = pghi.warp(mag, ratio)
  y = pghi.resynth(mag, n_fft, hop, len(x), phase=phase, lookahead=la, scramble=scr, seed=sum(map(ord, st + p)))
  d = os.path.join(OUT, st, tid); os.makedirs(d, exist_ok=True)
  sf.write(os.path.join(d, f"{p}_recon.wav"), np.clip(y, -1, 1).astype(np.float32), fs, subtype="PCM_16")
  orig = os.path.join(d, f"{p}_orig.wav")
  if not os.path.exists(orig):
    os.symlink(os.path.join(base, f"{p}_orig.wav"), orig)
  sc = aligned.scores(orig, os.path.join(d, f"{p}_recon.wav")) if ratio == 1.0 else {}
  return st, p, tid, sc


def main():
  jobs = [(st, p, tid, t) for st in SETS for p in PASSAGES for tid, t in TAKES.items()]
  jobs += [("percussion", p, tid, t) for p in PASSAGES for tid, t in BENT.items()]
  with ProcessPoolExecutor(12) as ex:
    res = list(ex.map(render, jobs))
  for st in SETS:                                                                # the factory model, scored the same way
    for p in PASSAGES:
      d = os.path.join(RES, st, "base", "e160")
      res.append((st, p, "factory", aligned.scores(os.path.join(d, f"{p}_orig.wav"), os.path.join(d, f"{p}_recon.wav"))))
  keys = ["attack", "tail_cut", "tail_long", "env20", "dyncorr", "hf20", "ltas"]
  table = {}
  for st, p, tid, sc in res:
    if sc:
      table.setdefault(st, {}).setdefault(tid, []).append([sc[k] for k in keys])
  summary = {st: {tid: dict(zip(keys, np.mean(v, 0).round(3).tolist())) for tid, v in t.items()} for st, t in table.items()}
  json.dump(summary, open(os.path.join(HERE, "scores.json"), "w"), indent=1)
  for st, t in summary.items():
    print(f"\n{st:14s}" + "".join(f"{k:>10s}" for k in keys))
    for tid in ["factory", "factory_pghi", "orig_random", "orig_pghi", "orig_pghi512"]:
      print(f"{tid:14s}" + "".join(f"{t[tid][k]:10.2f}" for k in keys))

  fac = lambda st: {"id": "factory", "name": "Factory model", "sub": "as it is", "dir": os.path.join(RES, st, "base", "e160")}
  take = lambda st, tid, t: {"id": tid, "name": t[0], "sub": t[1], "dir": os.path.join(OUT, st, tid)}
  sets = [{"id": st, "title": title, "passages": PASSAGES, "takes": [fac(st)] + [take(st, tid, t) for tid, t in TAKES.items()]}
          for st, title in SETS.items()]
  sets.append({"id": "bent", "title": "Percussion bent down a fourth (rate cleanliness, not likeness)", "passages": PASSAGES,
               "takes": [take("percussion", tid, t) for tid, t in BENT.items()]})
  json.dump({"name": "phase-oracle-2026-10-24", "title": "Phase Oracle",
             "intro": "Does coherent phase make PLAUD-style resynthesis punchier? No training: the original's own spectrogram "
                      "magnitude played back with random phase (roughly the ceiling for noise bands) or with phase rebuilt from "
                      "the magnitude (RTPGHI), plus the factory model as it is and re-phased. Takes are blind and shuffled "
                      "per passage. Rate each against the original (0 = unrelated or broken, 100 = indistinguishable). In the "
                      "last set everything is bent down a fourth, so rate how clean and punchy it stays.",
             "sets": sets}, open(os.path.join(HERE, "spec.json"), "w"), indent=1)


if __name__ == "__main__":
  main()
