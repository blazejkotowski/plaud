"""Build a blind rating bench (HTML + mp3s) from a spec, using template.html.

spec.json: {"name": "...", "title": "...", "intro": "...", "sets": [{"id": "percussion", "title": "Percussion",
  "passages": ["p00", ...], "takes": [{"id": "env_e100", "name": "Envelope loss", "sub": "epoch 100",
  "dir": "experiments/styles/results/percussion/env/e100"}, ...]}]}
Each take dir holds pNN_recon.wav; the original comes from the first take's pNN_orig.wav ("ref_label":
[name, sub] relabels it when it is another reference). Ratings are keyed by
"<set>/<passage>" and take id (the page's Copy ratings).

  python experiments/metrics/bench/make_bench.py spec.json OUT_DIR
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
  spec, out = json.load(open(sys.argv[1])), sys.argv[2]
  os.makedirs(os.path.join(out, "audio"), exist_ok=True)
  enc = lambda src, dst: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-b:a", "128k",
                                         os.path.join(out, "audio", dst)], check=True)
  page = {"name": spec["name"], "sets": []}
  for st in spec["sets"]:
    for p in st["passages"]:
      enc(os.path.join(st["takes"][0]["dir"], f"{p}_orig.wav"), f"{st['id']}_{p}_orig.mp3")
      for t in st["takes"]:
        enc(os.path.join(t["dir"], f"{p}_recon.wav"), f"{st['id']}_{p}_{t['id']}.mp3")
    page["sets"].append({"id": st["id"], "title": st["title"], "passages": st["passages"],
                         "takes": [[t["id"], t["name"], t.get("sub", "")] for t in st["takes"]]})
  html = open(os.path.join(HERE, "template.html")).read()
  html = html.replace("/*BENCH*/null/*END*/", json.dumps(page)).replace("/*INTRO*/", spec.get("intro", ""))
  if "ref_label" in spec:                                                     # a reference other than the original
    html = html.replace('["orig", "Original", "reference"]', json.dumps(["orig"] + spec["ref_label"]))
  html = html.replace("<title>PLAUD Rating Bench</title>", f"<title>{spec.get('title', 'PLAUD Rating Bench')}</title>")
  open(os.path.join(out, "index.html"), "w").write(html)
  print(f"{out}: {sum(len(s['passages']) * (len(s['takes']) + 1) for s in spec['sets'])} files")


if __name__ == "__main__":
  main()
