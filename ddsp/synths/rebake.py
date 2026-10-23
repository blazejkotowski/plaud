import torch

from ddsp.filterbank import FilterBank


def rebake_noise(model, flatten: bool = True, noise_bits: int = 16, ramp: bool = True, flatten_power: float = 1.0) -> int:
  """
  Re-bake a trained model's noise bands in place, keeping its band layout, so its decoder still applies: flattened
  (constant envelope, 8 alternating passes, clean stopband) and/or stored at `noise_bits`, each band rescaled to the
  old band's RMS; `ramp` turns on linear amplitude ramps between control frames. For models trained on the plain
  int8 bands with stepped amplitudes. Returns the number of noise-band synths changed.
  """
  n = 0
  for syn in model.synths:
    nbs = getattr(syn, "_noiseband_synth", None) or (syn if hasattr(syn, "_filterbank") else None)
    if nbs is None:
      continue
    old = nbs._filterbank
    device = old.noisebands.device
    kw = dict(flatten_noise=True, flatten_iters=8, clean_stopband=True, flatten_power=flatten_power) if flatten else {}
    new = FilterBank(n_filters=old._n_filters + 2, fs=old._fs, device="cpu", noise_bits=noise_bits, **kw)
    rms = lambda fb: (fb.noisebands.float().cpu() * fb.noisebands_scale.cpu()[:, None]).pow(2).mean(1).sqrt()
    scale = new.noisebands_scale * rms(old) / rms(new).clamp_min(1e-12)
    old.noisebands, old.noisebands_scale = new.noisebands.to(device), scale.to(device)
    if ramp:
      nbs._ramp = True
    n += 1
  return n
