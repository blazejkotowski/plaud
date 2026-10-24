"""configs/research_stft/<set>_<recipe>.yaml from a set's factory config (the baseline it is compared with): the
StftSynth recipe applied, everything else (data, features, latents, decoder, losses) as the factory trained it.

  python experiments/stft/make_configs.py RECIPE SET [SET ...]
"""

import copy
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FACTORY = {"percussion": "configs/research_hires/percussion_base.yaml", "harbour": "configs/factory3/04_harbour_nosilence.yaml",
           "drone_sampled": "configs/factory2/04_drone_sampled_nosilence.yaml"}
# recipe -> (features frame/hop or None for the factory's, latent smoothing kernel, n_fft, hop, aux magnitude loss weight,
#            its log epsilon, phase mode)
RECIPES = {
  "stft": (None, 65, 1024, 256, 1.0, 1e-5, "locked"),
  "stft_sharp": ((1024, 256), 1, 1024, 256, 1.0, 1e-5, "locked"),
  # the noise floor (~-70 dB, magnitudes ~1e-5) was below the log loss's epsilon: missing hiss, cut tails
  "stft_sharp_eps": ((1024, 256), 1, 1024, 256, 1.0, 1e-7, "locked"),
  # smooth predicted magnitudes, phase-locked, buzz at the frame rate: coherent phase only at onsets and tonal peaks
  "stft_hybrid": ((1024, 256), 1, 1024, 256, 1.0, 1e-7, "hybrid"),
  "stft_hybrid512": ((512, 128), 1, 512, 128, 1.0, 1e-7, "hybrid"),
  # env20 is mostly the bands below 200 Hz, 4 of 513 bins in a flat magnitude loss: weight the bins per octave
  "stft_hybrid_log": ((1024, 256), 1, 1024, 256, 1.0, 1e-7, "hybrid", "log"),
  # hybrid in training was behind locked training + hybrid playback: the same two ideas on stft_sharp
  "stft_sharp_log": ((1024, 256), 1, 1024, 256, 1.0, 1e-5, "locked", "log"),
  "stft_sharp512": ((512, 128), 1, 512, 128, 1.0, 1e-5, "locked"),
  # drone p00/p02 (partials under 500 Hz, 10-100 Hz apart) came out as noise: even the original's own magnitudes lose
  # 6.5 dB of tonal20 at 1024 with hybrid phase, 0.8 at 2048 locked (experiments/tonal/oracle.py)
  "stft_sharp2048": ((1024, 256), 1, 2048, 256, 1.0, 1e-5, "locked"),
}


def make(recipe, st):
  feat, smooth, n_fft, hop, mag, eps, phase, *rest = RECIPES[recipe]
  c = yaml.safe_load(open(os.path.join(ROOT, FACTORY[st])))
  c = copy.deepcopy(c)
  c["experiment"] = {"name": f"stft_{st}_{recipe}", "training_dir": "training/research"}
  m = c["model"]
  m["resampling_factor"] = hop
  m["decoder_temporal_stride"] = 1
  # drone diverged twice without it (single-batch spikes on near-silent stretches drove the decoder into silence)
  m["grad_clip"] = 1.0
  m["latent_smoothing_kernel"] = smooth
  m["synths"] = [{"type": "StftSynth", "params": {"n_fft": n_fft, "phase": phase, "mag_loss_weight": mag, "mag_eps": eps}}]
  if rest:
    m["synths"][0]["params"]["mag_weighting"] = rest[0]
  if feat:
    for f in m["control_space"]:
      if f["source"] == "feature":
        f["params"]["frame_length"], f["params"]["hop_length"] = feat
  c["trainer"]["max_epochs"] = 10000
  c["trainer"]["max_time"] = "00:02:00:00"
  c["trainer"]["save_every_n_epochs"] = 10
  out = os.path.join(ROOT, f"configs/research_stft/{st}_{recipe}.yaml")
  hdr = (f"# StftSynth recipe '{recipe}' (experiments/stft/make_configs.py) on {FACTORY[st]}, the factory config of the\n"
         f"# baseline it is compared with; 2 h wall clock as the factory synth's training. 2026-10-24 night.\n")
  open(out, "w").write(hdr + yaml.safe_dump(c, sort_keys=False))
  print(out)


if __name__ == "__main__":
  for st in sys.argv[2:]:
    make(sys.argv[1], st)
