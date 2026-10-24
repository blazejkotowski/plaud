"""Step 0 probe: the original's own magnitudes smoothed in time (moving average over W frames of 2048/256, in the
log domain) and played through StftSynth's hybrid phase. If smoothing alone turns the clean oracle phasy, the decoder's
over-smoothed magnitudes are the cause.   python experiments/tonal/smooth_probe.py W TONAL_DB"""
import os, sys
import numpy as np, soundfile as sf, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp.synths.stft_synth import StftSynth
SRC = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")
W, tdb = int(sys.argv[1]), float(sys.argv[2])
out = os.path.join(HERE, "results", f"smooth_w{W}_t{tdb:g}"); os.makedirs(out, exist_ok=True)
syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=tdb, median_gain=1.1, device="cpu")
for p in ["p00", "p01", "p02", "p03"]:
  x, fs = sf.read(os.path.join(SRC, f"{p}_orig.wav"), dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
  m = syn.analyse(torch.from_numpy(x)[None])
  if W > 1:
    m = torch.exp(torch.nn.functional.avg_pool1d(torch.log(m + 1e-9), W, 1, W // 2, count_include_pad=False))[..., :m.shape[-1]]
  torch.manual_seed(0)
  with torch.no_grad():
    y = syn(m)[0, 0].numpy()
  sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
  sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
print(out)
