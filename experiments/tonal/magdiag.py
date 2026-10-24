# decoder vs original magnitudes (2048): peak hopping (energy share of bins whose anchor peak changes frame to
# frame), time jitter of log magnitude at loud bins (dB, RMS of 2nd difference), and peak count per frame
import sys, numpy as np, torch, soundfile as sf
sys.path.insert(0, ".")
from ddsp.synths.stft_synth import StftSynth
D = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "experiments/stft/results/drone_sampled_stft_sharp2048/mags"   # an eval_passages --dump-mag dir
syn = StftSynth(n_fft=2048, phase="hybrid", device="cpu")
def stats(m):
  m = torch.from_numpy(m)[None].float(); s = torch.log(m + 1e-9); K = m.shape[1]
  loud = m > 1e-3 * m.amax(1, keepdim=True)
  l = torch.cat([torch.full_like(s[:, :1], -1e9), s[:, :-1]], 1); r = torch.cat([s[:, 1:], torch.full_like(s[:, :1], -1e9)], 1)
  pk = (s >= l) & (s > r) & loud
  idx = torch.arange(K).view(1, K, 1).expand_as(s)
  lp = torch.cummax(torch.where(pk, idx, -1), 1).values
  rp = torch.flip(torch.cummin(torch.flip(torch.where(pk, idx, K), [1]), 1).values, [1])
  peak = torch.where((idx - lp) <= (rp - idx), lp, rp)
  w = (m ** 2 * loud)[..., 1:]
  hop = float(((peak[..., 1:] != peak[..., :-1]) * w).sum() / w.sum())
  d2 = 20 / np.log(10) * (s[..., 2:] - 2 * s[..., 1:-1] + s[..., :-2])
  w2 = (m ** 2 * loud)[..., 1:-1]
  jit = float(torch.sqrt((d2.clamp(-30, 30) ** 2 * w2).sum() / w2.sum()))
  return hop, jit, float(pk.sum(1).float().mean())
def main():
  for p in ["p00", "p01", "p02", "p03"]:
    y = np.load(f"{D}/{p}_mag.npy").reshape(1025, -1)
    x, _ = sf.read(f"{D}/{p}_orig.wav", dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], y.shape[1])
    so, sy = stats(o[:, :T]), stats(y[:, :T])
    print(f"{p}  orig hop {so[0]:.2f} jit {so[1]:5.2f} dB peaks {so[2]:4.0f}  |  decoder hop {sy[0]:.2f} jit {sy[1]:5.2f} dB peaks {sy[2]:4.0f}")


if __name__ == "__main__":
  main()
