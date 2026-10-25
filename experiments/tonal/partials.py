"""Fresh diagnosis (user: forget the descriptors and the 2 kHz assumption; passages 1 / 3 sound bad, 2 / 4 fine). The
full-band spectrograms show the originals of p00 / p02 as stacks of steady partials from ~50 Hz carrying most of the
energy, which the model turns into a noisy smear below ~500 Hz; p01 / p03 have their energy in a few well-separated
partials at 500-1000 Hz. Per octave band, on the rendered audio (8192-point STFT, hop 512, 5.9 Hz bins):

  share   the band's share of the passage's energy, %
  tonal   energy in partial bins (local maxima, +-2 bins, 10 dB over the band's median) / band energy, %

  python experiments/tonal/partials.py LABEL=PATTERN [...]      (PATTERN with {} for the passage, e.g. dir/{}_recon.wav)
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf

OCT = [(31, 62), (62, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def analyse(x, fs):
  f, _, Z = ss.stft(x, fs, nperseg=8192, noverlap=8192 - 512)
  P = np.abs(Z) ** 2
  L = 10 * np.log10(P + 1e-20)
  peak = (L[1:-1] > L[:-2]) & (L[1:-1] >= L[2:])
  peak = np.vstack([np.zeros_like(peak[:1]), peak, np.zeros_like(peak[:1])])
  out = []
  tot = P.sum()
  for a, b in OCT:
    k = (f >= a) & (f < b)
    med = np.median(L[k], 0, keepdims=True)
    pk = peak & k[:, None] & (L > med + 10)
    pk = nd.maximum_filter1d(pk.astype(np.uint8), 5, axis=0).astype(bool) & k[:, None]
    e = P[k].sum()
    out.append((100 * e / tot, 100 * P[pk].sum() / max(e, 1e-30)))
  return out


def main():
  print(f"{'':16s}" + "".join(f"{f'{a}-{b}':>11s}" for a, b in OCT) + "   (share% / tonal%)")
  for arg in sys.argv[1:]:
    label, pat = arg.split("=", 1)
    for p in ["p00", "p02", "p01", "p03"]:
      if not os.path.exists(pat.format(p)):
        continue
      x, fs = sf.read(pat.format(p), dtype="float64")
      r = analyse(x if x.ndim == 1 else x.mean(1), fs)
      print(f"{label:10s} {p}  " + "".join(f"{s:5.0f}/{t:4.0f}" for s, t in r))
    print()


if __name__ == "__main__":
  main()
