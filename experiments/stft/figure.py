"""Spectrograms and broadband level of one passage stretch: the original, then each result dir's reconstruction.

  python experiments/stft/figure.py OUT.png PASSAGE START_S DUR_S NAME=DIR [NAME=DIR ...]
"""

import sys

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
  out, p, t0, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
  takes = [a.split("=", 1) for a in sys.argv[5:]]
  fs = 48000
  a, b = int(t0 * fs), int((t0 + dur) * fs)
  rows = [("original", f"{takes[0][1]}/{p}_orig.wav")] + [(n, f"{d}/{p}_recon.wav") for n, d in takes]
  fig, ax = plt.subplots(len(rows) + 1, 1, figsize=(12, 2.4 * (len(rows) + 1)), sharex=True)
  for i, (name, f) in enumerate(rows):
    x = sf.read(f)[0][a:b]
    S = librosa.amplitude_to_db(np.abs(librosa.stft(x, n_fft=1024, hop_length=128)), ref=1.0)
    ax[i].imshow(S, origin="lower", aspect="auto", vmin=-90, vmax=10, extent=[0, dur, 0, 24], cmap="magma")
    ax[i].set_ylim(0, 16); ax[i].set_ylabel("kHz"); ax[i].set_title(name, loc="left", fontsize=10)
    e = 10 * np.log10(np.convolve(x ** 2, np.ones(240) / 240, "same")[::128] + 1e-10)
    ax[-1].plot(np.linspace(0, dur, len(e)), e, lw=0.8, label=name)
  ax[-1].set_ylim(-90, 0); ax[-1].set_ylabel("dB (5 ms)"); ax[-1].set_xlabel("s"); ax[-1].legend(fontsize=8, ncol=len(rows))
  plt.tight_layout(); plt.savefig(out, dpi=70)


if __name__ == "__main__":
  main()
