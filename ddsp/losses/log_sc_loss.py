import torch


class LogSCLoss(torch.nn.Module):
  """
  Multi-resolution log-magnitude L1 + spectral convergence, with long windows: the loss of the universal-synth proof
  (experiments/tonal/universal_fit.py). The 2048-point and shorter windows of the MRSTFT recipe can't tell the
  drone's partials a few Hz apart from a noise plateau at their level, so a decoder trained on them learns the
  plateau; 32768 and 8192 points resolve them, 512 and 128 keep the hits sharp.

  Magnitudes are divided by the window sum (a sine of amplitude A peaks at A / 2 at every size). The log term's
  epsilon is rel_eps of each chunk's loudest bin plus abs_eps (a muted chunk), the spectral convergence is over the
  whole batch with the denominator floored at abs_eps per bin, so a muted chunk can't blow it up.

  Arguments:
    - fft_sizes: window lengths (Hann), hop a quarter of each
    - rel_eps, abs_eps: the log term's floor
  """

  def __init__(self, fft_sizes=(32768, 8192, 2048, 512, 128), rel_eps: float = 1.0e-4, abs_eps: float = 1.0e-6):
    super().__init__()
    self.fft_sizes = [int(n) for n in fft_sizes]
    self.rel_eps, self.abs_eps = float(rel_eps), float(abs_eps)

  def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    y = pred.reshape(-1, pred.shape[-1]).float()
    x = target.reshape(-1, target.shape[-1]).float()
    total = 0.0
    for n in self.fft_sizes:
      w = torch.hann_window(n, device=x.device)
      X = torch.stft(x, n, n // 4, window=w, return_complex=True).abs() / w.sum()
      Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs() / w.sum()
      eps = self.rel_eps * X.amax(dim=(1, 2), keepdim=True) + self.abs_eps
      log_l1 = (torch.log(Y + eps) - torch.log(X + eps)).abs().mean()
      sc = torch.linalg.norm(X - Y) / torch.sqrt(torch.linalg.norm(X) ** 2 + self.abs_eps ** 2 * X.numel())
      total = total + log_l1 + sc
    return total / len(self.fft_sizes)
