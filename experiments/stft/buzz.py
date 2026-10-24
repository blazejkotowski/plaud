"""Frame-rate buzz: envelope modulation at 48000/hop Hz against its neighbourhood, in two bands, mean over p00-p03 (dB;
originals sit near 0).

  python experiments/stft/buzz.py HOP DIR [DIR ...]
"""

import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

FS = 48000


def buzz(path, f0):
  x = sf.read(path)[0]
  out = []
  for lo, hi in ((2000, 4000), (6000, 10000)):
    e = np.abs(sosfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x))
    e = e - np.convolve(e, np.ones(960) / 960, "same")
    E = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2
    fr = np.fft.rfftfreq(len(e), 1 / FS)
    band = lambda a, b: E[(fr > a) & (fr < b)].mean()
    out.append(10 * np.log10(band(f0 - 4, f0 + 4) / (0.5 * (band(f0 * 0.8, f0 * 0.93) + band(f0 * 1.07, f0 * 1.2)))))
  return out


if __name__ == "__main__":
  f0 = FS / int(sys.argv[1])
  for d in sys.argv[2:]:
    r = np.mean([buzz(f"{d}/{p}_recon.wav", f0) for p in ("p00", "p01", "p02", "p03")], 0)
    print(f"{d}: buzz at {f0:.1f} Hz {r[0]:+.1f} dB (2-4 kHz), {r[1]:+.1f} dB (6-10 kHz)")
