"""Spec for the 2026-10-24 StftSynth bench: per set, the factory model (e160) and the StftSynth runs given as
SET:RUN/EPOCH[:NAME] (result dirs under experiments/stft/results), plus a bent set (percussion down a fourth, factory
vs the first percussion take, rendered with eval_passages --bend into experiments/stft/results/bent/<id>).

  python experiments/stft/bench_spec.py percussion:percussion_stft_hybrid/last harbour:harbour_stft_hybrid/last ... > spec.json
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "experiments/styles/results")
STFT = os.path.join(ROOT, "experiments/stft/results")
TITLES = {"percussion": "Percussion", "harbour": "Harbour", "drone_sampled": "Drone"}
PASSAGES = ["p00", "p01", "p02", "p03"]


def main():
  takes = {}
  for a in sys.argv[1:]:
    st, rest = a.split(":", 1)
    run, name = (rest.split(":", 1) + [None])[:2]
    takes.setdefault(st, []).append((run, name or "Spectral synth (STFT magnitudes, rebuilt phase)"))
  sets = []
  for st, ts in takes.items():
    tk = [{"id": "factory", "name": "Factory model", "sub": "noise bands, epoch 160 (2 h)", "dir": os.path.join(RES, st, "base", "e160")}]
    for run, name in ts:
      tk.append({"id": run.replace("/", "_"), "name": name, "sub": run.split("/")[0].split("_stft_")[-1] + ", " + run.split("/")[1] + " (2 h)",
                 "dir": os.path.join(STFT, run)})
    sets.append({"id": st, "title": TITLES[st], "passages": PASSAGES, "takes": tk})
  bent = os.path.join(STFT, "bent")
  if os.path.isdir(bent):
    tk = [{"id": d, "name": "Factory model, bent" if d == "factory" else "Spectral synth, bent", "sub": "spectral stretch -0.415",
           "dir": os.path.join(bent, d)} for d in sorted(os.listdir(bent)) if os.path.exists(os.path.join(bent, d, "p00_recon.wav"))]
    sets.append({"id": "bent", "title": "Percussion bent down (rate cleanliness and punch, not likeness)", "passages": PASSAGES, "takes": tk})
  print(json.dumps({"name": "stft-2026-10-24", "title": "Spectral Synth Bench",
                    "intro": "The factory noise-band model against the new spectral synth (the decoder predicts STFT magnitudes; "
                             "the phase is rebuilt from them, coherent at onsets and on tonal peaks), each trained 2 h on the "
                             "same data with the same controls. Four 16 s passages per set, blind takes in a different order per "
                             "passage. Rate each against the original (0 = unrelated or broken, 100 = indistinguishable) and tick "
                             "the faults you hear. The last set is bent down with the same spectral-stretch setting on both models: "
                             "rate how clean and punchy it stays.",
                    "sets": sets}, indent=1))


if __name__ == "__main__":
  main()
