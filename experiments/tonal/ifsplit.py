# warble: at the original's tonal peaks (2048-pt STFT, hop 256), the energy-weighted RMS difference between the
# recon's and the original's instantaneous frequency (Hz, from the frame-to-frame phase advance)
import sys, glob, os, numpy as np, scipy.signal as ss, soundfile as sf, scipy.ndimage as nd
N, H = 2048, 256
def stft(x, fs): return ss.stft(x, fs, nperseg=N, noverlap=N-H, boundary=None, padded=False)[2]
def mono(p):
  x, fs = sf.read(p, dtype="float64"); return (x if x.ndim == 1 else x.mean(1)), fs
for d in sys.argv[1:]:
  row = []
  for p in ["p00", "p01", "p02", "p03"]:
    x, fs = mono(f"{d}/{p}_orig.wav"); y, _ = mono(f"{d}/{p}_recon.wav"); n = min(len(x), len(y))
    X, Y = stft(x[:n], fs), stft(y[:n], fs)
    k = np.arange(X.shape[0])[:, None]
    def inst(Z):
      dp = np.angle(Z[:, 1:] * np.conj(Z[:, :-1]) * np.exp(-2j*np.pi*k*H/N))
      return (k/N + dp/(2*np.pi*H)) * fs
    L = 20*np.log10(np.abs(X)+1e-12); C = L - nd.percentile_filter(L, 20, size=(9, 1))
    pk = np.zeros_like(L, bool); pk[1:-1] = (L[1:-1] >= L[:-2]) & (L[1:-1] > L[2:])
    m = (pk & (C > 12) & (L > L.max(0, keepdims=True) - 40))[:, 1:] & (k < 4000*N/fs)
    w = (np.abs(X[:, 1:])**2)[m]
    E = np.clip(inst(Y) - inst(X), -50, 50)
    slow = nd.uniform_filter1d(E, 19, axis=1)          # ~0.1 s: offset; the rest is warble
    for e in (slow[m], (E - slow)[m]):
      row.append(np.sqrt((w*e*e).sum()/w.sum()))
  print(f"{d.replace('experiments/',''):60s} " + " ".join(f"{row[i]:5.2f}/{row[i+1]:5.2f}" for i in range(0, 8, 2)))
