"""Spec for the 2026-10-23 morning bench: per set, the factory model, the night's runs at their latest evaluated
checkpoint, and the factory model re-rendered with flattened 16-bit bands and ramps (no retraining). 4 passages per set.

  python experiments/metrics/bench/night_spec.py > spec.json
"""

import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "experiments/styles/results")
FIX = os.path.join(ROOT, "experiments/transients/fix")
PASSAGES = ["p00", "p01", "p02", "p03"]
RUNS = {
  "percussion": [("env", "Envelope loss", "1000 plain bands"), ("transenv", "Envelope loss + transient synth", ""),
                 ("onsetenv", "Envelope loss + onset feature", "no transient synth"), ("flat1000env", "Envelope loss, flattened bands", "")],
  "harbour": [("clean1000env", "Envelope loss", "1000 plain bands, 16-bit, ramps"),
              ("transenv", "Envelope loss + transient synth", ""),
              ("flat1000env", "Envelope loss, flattened bands", "")],
  "drone_sampled": [("clean1000env", "Envelope loss", "1000 plain bands, 16-bit, ramps"),
                    ("transenv", "Envelope loss + transient synth", ""),
                    ("flat1000env", "Envelope loss, flattened bands", "")],
}
TITLES = {"percussion": "Percussion", "harbour": "Harbour", "drone_sampled": "Drone"}


def latest(st, run):
  eps = [d for d in glob.glob(os.path.join(RES, st, run, "e*"))
         if all(os.path.exists(os.path.join(d, f"{p}_recon.wav")) for p in PASSAGES)]
  return max(eps, key=lambda d: int(re.sub(r"\D", "", os.path.basename(d)))) if eps else None


def main():
  sets = []
  for st, runs in RUNS.items():
    takes = [{"id": "factory", "name": "Factory model", "sub": "current", "dir": os.path.join(RES, st, "base", "e160")},
             {"id": "factory_flat", "name": "Factory model, re-rendered", "sub": "flattened 16-bit bands, ramps",
              "dir": os.path.join(FIX, st, "flat16lin")}]
    for run, name, sub in runs:
      d = latest(st, run)
      if d:
        ep = os.path.basename(d)
        takes.append({"id": f"{run}_{ep}", "name": name, "sub": (sub + ", " if sub else "") + f"epoch {ep[1:]}", "dir": d})
    sets.append({"id": st, "title": TITLES[st], "passages": PASSAGES, "takes": takes})
  print(json.dumps({"name": "night-2026-10-23", "title": "PLAUD Night Bench",
                    "intro": "Three sets, four 16 s passages each, blind takes in a different order per passage: the factory "
                             "model, the same model re-rendered with the new noise bands (no retraining), and the night's "
                             "training runs. Rate each against the original (0 = unrelated or broken, 100 = indistinguishable) "
                             "and tick the faults you hear. Use the full scale within a passage.",
                    "sets": sets}, indent=1))


if __name__ == "__main__":
  main()
