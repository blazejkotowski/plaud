"""Per-set table of the aligned measures for every evaluated take (experiments/styles/results/<set>/<run>/<epoch>),
mean over passages, with the judging score: env20 + tail_cut + floor, each standardised over the set's takes
per passage, summed, averaged (lower is better; 82% of the user's rating pairs on percussion).

  python experiments/metrics/table.py [--sets percussion harbour drone_sampled] [--runs base env flat1000env]
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from aligned import scores

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(HERE, "aligned_scores.json")
JUDGE = ["env20", "tail_cut", "floor"]
SHOW = ["env20", "tail_cut", "floor", "hf20", "ltas"]


def _job(r):
  return os.path.relpath(r, ROOT), scores(r.replace("_recon.wav", "_orig.wav"), r)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--sets", nargs="+", default=["percussion", "harbour", "drone_sampled"])
  ap.add_argument("--runs", nargs="*", default=None, help="only these runs (default: all)")
  args = ap.parse_args()
  cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
  for st in args.sets:
    files = sorted(glob.glob(os.path.join(ROOT, "experiments/styles/results", st, "*", "*", "p*_recon.wav")))
    if args.runs is not None:
      files = [f for f in files if f.split(os.sep)[-3] in args.runs]
    todo = [f for f in files if os.path.relpath(f, ROOT) not in cache]
    if todo:
      with Pool(16) as pool:
        for key, s in pool.imap_unordered(_job, todo):
          cache[key] = s
      json.dump(cache, open(CACHE, "w"), indent=1)
    keys = [os.path.relpath(f, ROOT) for f in files]
    takes = sorted({os.path.dirname(k).split(os.sep, 4)[-1] for k in keys})
    passages = sorted({os.path.basename(k)[:3] for k in keys})
    judge = {t: [] for t in takes}
    for p in passages:
      have = [t for t in takes if f"experiments/styles/results/{st}/{t}/{p}_recon.wav" in cache]
      z = {t: 0.0 for t in have}
      for m in JUDGE:
        v = np.array([cache[f"experiments/styles/results/{st}/{t}/{p}_recon.wav"][m] for t in have])
        for t, x in zip(have, v):
          z[t] += (x - v.mean()) / (v.std() + 1e-9)
      for t in have:
        judge[t].append(z[t])
    print(f"\n{st}  ({len(passages)} passages; judge = z(env20) + z(tail_cut) + z(floor), lower is better)")
    print(f"  {'take':22s} {'judge':>7s}" + "".join(f"{m:>9s}" for m in SHOW) + "    n")
    rows = []
    for t in takes:
      ks = [k for k in keys if os.path.dirname(k).endswith(os.sep + t)]
      rows.append((np.mean(judge[t]), t, {m: np.mean([cache[k][m] for k in ks]) for m in SHOW}, len(ks)))
    for j, t, v, n in sorted(rows):
      print(f"  {t:22s} {j:7.2f}" + "".join(f"{v[m]:9.2f}" for m in SHOW) + f"  {n:3d}")


if __name__ == "__main__":
  main()
