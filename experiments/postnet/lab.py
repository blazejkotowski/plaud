"""
Post-net refinement experiment lab. Trains small refiners on cached (rough->real) pairs and
reports eval MRSTFT vs the fixed rough baseline (0.9045). Persistent leaderboard + best-model save.

Continuous mode:
  python -u -m experiments.postnet.lab run     # processes experiments/postnet/queue.jsonl
"""
import os
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.postnet import common

DEV = common.DEVICE
HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results.jsonl")
QUEUE = os.path.join(HERE, "queue.jsonl")
BEST_JSON = os.path.join(HERE, "best.json")
BEST_PT = os.path.join(HERE, "best.pt")


# ----------------------------------------------------------------------------- architectures
class ResidualTCN(nn.Module):
    def __init__(self, ch=32, layers=8, kernel=5, cycle=6, in_ch=1, out_ch=1):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, ch, 1)
        self.convs = nn.ModuleList(); self.res = nn.ModuleList()
        for i in range(layers):
            d = 2 ** (i % cycle)
            self.convs.append(nn.Conv1d(ch, ch, kernel, dilation=d, padding=d * (kernel - 1) // 2))
            self.res.append(nn.Conv1d(ch, ch, 1))
        self.out = nn.Conv1d(ch, out_ch, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.inp(x)
        for c, r in zip(self.convs, self.res):
            h = h + r(F.gelu(c(h)))
        return x + self.out(h)


class SpectralGainNet(nn.Module):
    def __init__(self, n_fft=1024, hop=256, ch=48, layers=5, phase=False, cycle=4):
        super().__init__()
        self.n_fft, self.hop, self.phase = n_fft, hop, phase
        Fb = n_fft // 2 + 1
        self.inp = nn.Conv1d(Fb, ch, 1)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=2 ** (i % cycle), padding=2 ** (i % cycle)) for i in range(layers)])
        self.out = nn.Conv1d(ch, Fb * (2 if phase else 1), 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self.Fb = Fb

    def forward(self, x):
        X = torch.stft(x.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag = X.abs(); ph = torch.angle(X)
        h = self.inp(torch.log1p(mag))
        for b in self.blocks:
            h = h + F.gelu(b(h))
        o = self.out(h)
        new_mag = mag * torch.exp(o[:, :self.Fb, :].clamp(-4, 4))
        if self.phase:
            ph = ph + o[:, self.Fb:, :]
        y = torch.istft(torch.polar(new_mag, ph), self.n_fft, self.hop, window=self.win, length=x.shape[-1])
        return y.unsqueeze(1)


class WaveUNet(nn.Module):
    """Non-causal 1D U-Net residual enhancer (big receptive field via downsampling)."""
    def __init__(self, ch=24, depth=5, kernel=9, growth=1.4):
        super().__init__()
        self.depth = depth
        chs = [max(8, int(ch * growth ** i)) for i in range(depth + 1)]
        self.enc = nn.ModuleList(); self.down = nn.ModuleList()
        prev = 1
        for i in range(depth):
            self.enc.append(nn.Conv1d(prev, chs[i], kernel, padding=kernel // 2))
            self.down.append(nn.Conv1d(chs[i], chs[i], 4, stride=2, padding=1))
            prev = chs[i]
        self.mid = nn.Conv1d(prev, chs[depth], kernel, padding=kernel // 2)
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        prev = chs[depth]
        for i in reversed(range(depth)):
            self.up.append(nn.ConvTranspose1d(prev, chs[i], 4, stride=2, padding=1))
            self.dec.append(nn.Conv1d(chs[i] * 2, chs[i], kernel, padding=kernel // 2))
            prev = chs[i]
        self.out = nn.Conv1d(prev, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        T0 = x.shape[-1]
        h = x; skips = []
        for e, d in zip(self.enc, self.down):
            h = F.gelu(e(h)); skips.append(h); h = F.gelu(d(h))
        h = F.gelu(self.mid(h))
        for u, dec, s in zip(self.up, self.dec, reversed(skips)):
            h = F.gelu(u(h))
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-1], mode="linear", align_corners=False)
            h = F.gelu(dec(torch.cat([h, s], 1)))
        h = self.out(h)
        if h.shape[-1] != T0:
            h = F.interpolate(h, size=T0, mode="linear", align_corners=False)
        return x + h


class Combo(nn.Module):
    """Chain refiners (each residual); e.g. spectral gain then time-domain TCN cleanup."""
    def __init__(self, stages):
        super().__init__()
        self.stages = nn.ModuleList([ARCHS[s["arch"]](**{k: v for k, v in s.items() if k != "arch"}) for s in stages])

    def forward(self, x):
        for s in self.stages:
            x = s(x)
        return x


class ResidualCodec(nn.Module):
    """
    Residual codec on top of the frozen base: a NEW small encoder extracts a compact code from the
    real target (carrying the info the 2-latent base threw away), and a code-conditioned decoder
    refines rough -> real. This breaks the deterministic many-to-one ceiling. Compression is set
    architecturally by (code_dim, down): the code holds code_dim values every `down` samples.
    """
    needs_real = True

    def __init__(self, code_dim=8, down=64, enc_ch=32, dec_ch=64, dec_layers=10, dec_kernel=7,
                 use_spec=True, spec_nfft=1024, spec_hop=256, spec_ch=64, spec_layers=6,
                 code_smooth=1, code_noise=0.0, encoder_kind="conv", code_dropout=0.0):
        super().__init__()
        # code_smooth: moving-average kernel applied to the code at its own rate (emulates the
        # synth's latent_smoothing_kernel). code_noise: additive N(0, std) on the (unit-var-ish)
        # code (emulates VAE reparameterization sampling). Both let the oracle codec replicate the
        # real latent channel's constraints one at a time.
        self.code_smooth = int(code_smooth)
        self.code_noise = float(code_noise)
        # per-sample whole-code dropout (training only): forces the decoder to mine the rough
        self.code_dropout = float(code_dropout)
        self.encoder_kind = encoder_kind
        if encoder_kind == "melgru":
            # Mimics the synth's VariationalEncoder front-end (melspec -> downsample -> GRU -> linear)
            # to test whether the mel+GRU path can extract the cliff-grade code the conv encoder can.
            import torchaudio
            self.mel = torchaudio.transforms.MelSpectrogram(common.FS, n_mels=128)
            self.mel_norm = nn.LayerNorm(128)
            self.gru = nn.GRU(128, 128, batch_first=True)
            self.gru_out = nn.Linear(128, code_dim)
            self.encoder = None
        else:
            n_down = int(round(math.log2(down)))
            enc = []; c = 1
            for _ in range(n_down):
                enc += [nn.Conv1d(c, enc_ch, 5, stride=2, padding=2), nn.GELU()]; c = enc_ch
            enc += [nn.Conv1d(enc_ch, code_dim, 1)]
            self.encoder = nn.Sequential(*enc)
        self.down, self.code_dim = down, code_dim
        self.inp = nn.Conv1d(1 + code_dim, dec_ch, 1)
        self.convs = nn.ModuleList(); self.res = nn.ModuleList()
        for i in range(dec_layers):
            d = 2 ** (i % 8)
            self.convs.append(nn.Conv1d(dec_ch, dec_ch, dec_kernel, dilation=d, padding=d * (dec_kernel - 1) // 2))
            self.res.append(nn.Conv1d(dec_ch, dec_ch, 1))
        self.out = nn.Conv1d(dec_ch, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.use_spec = use_spec
        self.spec = SpectralGainNet(spec_nfft, spec_hop, spec_ch, spec_layers) if use_spec else None
        self._last_code = None

    def encode(self, real):
        if self.encoder_kind == "melgru":
            M = self.mel(real.squeeze(1))                                   # [B, 128, T_mel]
            T_code = real.shape[-1] // self.down
            M = F.interpolate(M, size=T_code, mode="linear", align_corners=False)
            h = self.mel_norm(M.permute(0, 2, 1))
            h, _ = self.gru(h)
            code = self.gru_out(h).permute(0, 2, 1)                          # [B, code_dim, T_code]
        else:
            code = self.encoder(real)
        if self.code_smooth > 1:
            k = self.code_smooth
            w = torch.ones(code.shape[1], 1, k, device=code.device, dtype=code.dtype) / k
            code = F.conv1d(F.pad(code, (k - 1, 0)), w, groups=code.shape[1])   # causal MA, as in _smooth_latents
        if self.code_noise > 0.0:
            code = code + self.code_noise * torch.randn_like(code) * code.std().detach().clamp_min(1e-6)
        return code

    def forward(self, rough, real):
        code = self.encode(real)
        if self.training and self.code_dropout > 0.0:
            keep = (torch.rand(code.shape[0], 1, 1, device=code.device) >= self.code_dropout).to(code.dtype)
            code = code * keep
        self._last_code = code
        code_up = F.interpolate(code, size=rough.shape[-1], mode="nearest")
        h = self.inp(torch.cat([rough, code_up], 1))
        for c, r in zip(self.convs, self.res):
            h = h + r(F.gelu(c(h)))
        y = rough + self.out(h)
        if self.spec is not None:
            y = self.spec(y)
        return y


class SpecMaskRefiner(nn.Module):
    """
    Structurally rough-dependent refiner: output = iSTFT(mag_rough * bounded_gain, PHASE_ROUGH).
    The code can only steer a bounded per-bin gain on the ROUGH's spectrum — so zero rough gives
    silence, and any spectral bend applied to the rough propagates to the output by construction.
    Encoder mirrors ResidualCodec's (same 'encoder.*' key layout, so init_from/freeze_encoder work).
    """
    needs_real = True

    def __init__(self, code_dim=4, down=32, enc_ch=32, n_fft=1024, hop=256,
                 ch=96, layers=8, cycle=4, max_gain_db=15.0, code_dropout=0.0):
        super().__init__()
        n_down = int(round(math.log2(down)))
        enc = []; c = 1
        for _ in range(n_down):
            enc += [nn.Conv1d(c, enc_ch, 5, stride=2, padding=2), nn.GELU()]; c = enc_ch
        enc += [nn.Conv1d(enc_ch, code_dim, 1)]
        self.encoder = nn.Sequential(*enc)
        self.code_dim, self.down = code_dim, down
        self.code_dropout = float(code_dropout)
        self.n_fft, self.hop = n_fft, hop
        Fb = n_fft // 2 + 1
        self.inp = nn.Conv1d(Fb + code_dim, ch, 1)
        self.blocks = nn.ModuleList([
            nn.Conv1d(ch, ch, 3, dilation=2 ** (i % cycle), padding=2 ** (i % cycle)) for i in range(layers)
        ])
        self.out = nn.Conv1d(ch, Fb, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self.Fb = Fb
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0   # dB -> ln-gain bound
        self._last_code = None

    def forward(self, rough, real):
        code = self.encoder(real)
        if self.training and self.code_dropout > 0.0:
            keep = (torch.rand(code.shape[0], 1, 1, device=code.device) >= self.code_dropout).to(code.dtype)
            code = code * keep
        self._last_code = code
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)                                # phase is the ROUGH's, always
        cframes = F.interpolate(code, size=mag.shape[-1], mode="nearest")
        h = self.inp(torch.cat([torch.log1p(mag), cframes], dim=1))
        for b in self.blocks:
            h = h + F.gelu(b(h))
        gain = torch.exp(torch.tanh(self.out(h)) * self.max_gain_ln)     # bounded multiplicative gain
        y = torch.istft(torch.polar(mag * gain, ph), self.n_fft, self.hop, window=self.win,
                        length=rough.shape[-1])
        return y.unsqueeze(1)


class MaskPlusResidual(nn.Module):
    """
    Structural middle ground: output = mask(rough) + energy-capped additive residual.
      - mask branch: bounded per-bin gain on the ROUGH's spectrum, rough's phase (bends propagate)
      - residual branch: code-conditioned TCN, but its RMS is HARD-CAPPED at budget*RMS(rough)
        per sample — the architectural dial the loss cannot optimize away.
    Encoder mirrors ResidualCodec ('encoder.*' keys -> init_from/freeze_encoder work).
    """
    needs_real = True

    def __init__(self, code_dim=4, down=32, enc_ch=32, n_fft=1024, hop=256,
                 mask_ch=96, mask_layers=8, max_gain_db=15.0,
                 res_ch=64, res_layers=10, res_kernel=7, res_cycle=8,
                 budget=0.25, code_dropout=0.0, causal=False, lookahead=0):
        # causal=True: left-padded convs in BOTH branches (streaming/nn~-ready; the offline-trained
        # centered-padding weights cannot be re-plumbed, so streaming needs this retrain).
        # lookahead (samples, multiple of hop): with causal convs, the OUTPUT at time t may use
        # input up to t+lookahead — implemented by shifting gain/residual application, so the
        # streaming module can hide it inside its fixed delay. Output is `lookahead` shorter.
        super().__init__()
        self.causal = causal
        self.lookahead = int(lookahead)
        n_down = int(round(math.log2(down)))
        enc = []; c = 1
        for _ in range(n_down):
            enc += [nn.Conv1d(c, enc_ch, 5, stride=2, padding=2), nn.GELU()]; c = enc_ch
        enc += [nn.Conv1d(enc_ch, code_dim, 1)]
        self.encoder = nn.Sequential(*enc)
        self.code_dim, self.down = code_dim, down
        self.code_dropout = float(code_dropout)
        self.budget = float(budget)
        self._last_code = None

        # mask branch
        self.n_fft, self.hop = n_fft, hop
        Fb = n_fft // 2 + 1
        self.m_inp = nn.Conv1d(Fb + code_dim, mask_ch, 1)
        self.m_trims = []
        mb = []
        for i in range(mask_layers):
            d = 2 ** (i % 4)
            if causal:
                self.m_trims.append(2 * d)
                mb.append(nn.Conv1d(mask_ch, mask_ch, 3, dilation=d, padding=2 * d))
            else:
                self.m_trims.append(0)
                mb.append(nn.Conv1d(mask_ch, mask_ch, 3, dilation=d, padding=d))
        self.m_blocks = nn.ModuleList(mb)
        self.m_out = nn.Conv1d(mask_ch, Fb, 1)
        nn.init.zeros_(self.m_out.weight); nn.init.zeros_(self.m_out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self.Fb = Fb
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0

        # residual branch (code-driven additive, energy-capped)
        self.r_inp = nn.Conv1d(1 + code_dim, res_ch, 1)
        self.r_convs = nn.ModuleList(); self.r_res = nn.ModuleList(); self.r_trims = []
        for i in range(res_layers):
            d = 2 ** (i % res_cycle)
            if causal:
                pad = d * (res_kernel - 1)
                self.r_trims.append(pad)
                self.r_convs.append(nn.Conv1d(res_ch, res_ch, res_kernel, dilation=d, padding=pad))
            else:
                self.r_trims.append(0)
                self.r_convs.append(nn.Conv1d(res_ch, res_ch, res_kernel, dilation=d, padding=d * (res_kernel - 1) // 2))
            self.r_res.append(nn.Conv1d(res_ch, res_ch, 1))
        self.r_out = nn.Conv1d(res_ch, 1, 1)
        nn.init.zeros_(self.r_out.weight); nn.init.zeros_(self.r_out.bias)

    def forward(self, rough, real):
        code = self.encoder(real)
        if self.training and self.code_dropout > 0.0:
            keep = (torch.rand(code.shape[0], 1, 1, device=code.device) >= self.code_dropout).to(code.dtype)
            code = code * keep
        self._last_code = code

        # mask branch on rough's spectrum / phase
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        cframes = F.interpolate(code, size=mag.shape[-1], mode="nearest")
        h = self.m_inp(torch.cat([torch.log1p(mag), cframes], dim=1))
        for b, t in zip(self.m_blocks, self.m_trims):
            v = b(h)
            if t > 0:
                v = v[..., :-t]
            h = h + F.gelu(v)
        gain = torch.exp(torch.tanh(self.m_out(h)) * self.max_gain_ln)
        self._last_gain = gain
        la_f = self.lookahead // self.hop
        if la_f > 0:
            # causal gains with lookahead: gain computed at frame f+la_f shapes frame f
            y_mask = torch.istft(torch.polar(mag[..., :-la_f] * gain[..., la_f:], ph[..., :-la_f]),
                                 self.n_fft, self.hop, window=self.win,
                                 length=rough.shape[-1] - self.lookahead).unsqueeze(1)
        else:
            y_mask = torch.istft(torch.polar(mag * gain, ph), self.n_fft, self.hop, window=self.win,
                                 length=rough.shape[-1]).unsqueeze(1)

        # residual branch, RMS hard-capped relative to the rough
        cu = F.interpolate(code, size=rough.shape[-1], mode="nearest")
        r = self.r_inp(torch.cat([rough, cu], dim=1))
        for conv, res, t in zip(self.r_convs, self.r_res, self.r_trims):
            v = conv(r)
            if t > 0:
                v = v[..., :-t]
            r = r + res(F.gelu(v))
        r = self.r_out(r)
        # clamp INSIDE the sqrt: sqrt'(0) = inf, and r is exactly 0 at init (zero-init head)
        rough_rms = rough.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        r_rms = r.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        cap = self.budget * rough_rms
        r = r * torch.minimum(torch.ones_like(r_rms), cap / r_rms)

        if self.lookahead > 0:
            # residual at t+lookahead serves output time t
            r = r[..., self.lookahead:]
        return y_mask + r




class SpecTransform(nn.Module):
    """
    STRUCTURAL FX post-net: output = iSTFT( g * |R| , angle(R) + dphi ), both heads predicted from
    [log-mag(rough), controls] per frame. No generation path: zero rough => silence, and every bend
    of the rough propagates by construction. Causal frame convs with optional lookahead (frames).
    """
    needs_cond = True

    def __init__(self, cond_dim=4, n_fft=1024, hop=256, ch=96, layers=8, cycle=4,
                 max_gain_db=18.0, phase_cap=1.57, lookahead_frames=3,
                 n_fft2=0, hop2=64, ch2=64, layers2=6,
                 gain_slew_target=True):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        Fb = n_fft // 2 + 1
        self.Fb = Fb
        self.cond_dim = cond_dim
        self.la_f = int(lookahead_frames)
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0
        self.phase_cap = float(phase_cap)
        self.inp = nn.Conv1d(Fb + cond_dim, ch, 1)
        self.blocks = nn.ModuleList(); self.trims = []
        for i in range(layers):
            d = 2 ** (i % cycle)
            self.trims.append(2 * d)                      # causal: left-pad, trim right
            self.blocks.append(nn.Conv1d(ch, ch, 3, dilation=d, padding=2 * d))
        self.out = nn.Conv1d(ch, 2 * Fb, 1)               # gain + phase heads
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        # optional fine-resolution second stage (transient-grade gain grid)
        self.n_fft2, self.hop2 = n_fft2, hop2
        if n_fft2 > 0:
            Fb2 = n_fft2 // 2 + 1
            self.Fb2 = Fb2
            self.inp2 = nn.Conv1d(Fb2 + cond_dim, ch2, 1)
            self.blocks2 = nn.ModuleList(); self.trims2 = []
            for i in range(layers2):
                d = 2 ** (i % cycle)
                self.trims2.append(2 * d)
                self.blocks2.append(nn.Conv1d(ch2, ch2, 3, dilation=d, padding=2 * d))
            self.out2 = nn.Conv1d(ch2, 2 * Fb2, 1)
            nn.init.zeros_(self.out2.weight); nn.init.zeros_(self.out2.bias)
            self.register_buffer("win2", torch.hann_window(n_fft2))
        self._last_gain = None

    def _stage2(self, x, cond):
        X = torch.stft(x.squeeze(1), self.n_fft2, self.hop2, window=self.win2, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        cf = F.interpolate(cond, size=mag.shape[-1], mode="nearest")
        h = self.inp2(torch.cat([torch.log1p(mag), cf], dim=1))
        for b, t in zip(self.blocks2, self.trims2):
            v = b(h)
            if t > 0:
                v = v[..., :-t]
            h = h + F.gelu(v)
        o = self.out2(h)
        g = torch.exp(torch.tanh(o[:, :self.Fb2]) * self.max_gain_ln)
        dp = torch.tanh(o[:, self.Fb2:]) * self.phase_cap
        y = torch.istft(torch.polar(mag * g, ph + dp), self.n_fft2, self.hop2,
                        window=self.win2, length=x.shape[-1])
        return y.unsqueeze(1)

    def forward(self, rough, cond):
        # rough [B,1,T]; cond [B,cond_dim,T_ctl]
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)                 # [B, Fb, F_t]
        cf = F.interpolate(cond, size=mag.shape[-1], mode="nearest")
        h = self.inp(torch.cat([torch.log1p(mag), cf], dim=1))
        for b, t in zip(self.blocks, self.trims):
            v = b(h)
            if t > 0:
                v = v[..., :-t]
            h = h + F.gelu(v)
        o = self.out(h)
        gain = torch.exp(torch.tanh(o[:, :self.Fb]) * self.max_gain_ln)
        dphi = torch.tanh(o[:, self.Fb:]) * self.phase_cap
        self._last_gain = gain
        if self.la_f > 0:
            # lookahead: params from frame f+la_f transform frame f (output la_f*hop shorter)
            y = torch.istft(torch.polar(mag[..., :-self.la_f] * gain[..., self.la_f:],
                                        ph[..., :-self.la_f] + dphi[..., self.la_f:]),
                            self.n_fft, self.hop, window=self.win,
                            length=rough.shape[-1] - self.la_f * self.hop)
        else:
            y = torch.istft(torch.polar(mag * gain, ph + dphi), self.n_fft, self.hop,
                            window=self.win, length=rough.shape[-1])
        y = y.unsqueeze(1)
        if self.n_fft2 > 0:
            y = self._stage2(y, cond)
        return y



class StreamFX(nn.Module):
    """Trains the EXACT streaming SpecTransform computation (causal framing, cold-start state) so
    train == deploy with no framing mismatch. Output is total_delay shorter; trainer trims target."""
    needs_cond = True

    def __init__(self, cond_dim=4, ch=96, layers=8, ch2=64, layers2=6, max_gain_db=18.0,
                 phase_cap=1.57, la_f=3):
        super().__init__()
        from cli.streaming_postnet import StreamingSpecTransform
        self.mod = StreamingSpecTransform(None, cond_dim=cond_dim, ch=ch, layers=layers,
                                          ch2=ch2, layers2=layers2, max_gain_db=max_gain_db,
                                          phase_cap=phase_cap, la_f=la_f)

    @property
    def _last_gain(self):
        return self.mod._last_gain

    def forward(self, rough, cond):
        return self.mod.train_forward(rough, cond)



class _CondStack(nn.Module):
    """Dilated conv stack over STFT frames with FiLM conditioning from controls; predicts a per-bin
    complex ratio mask (default) or gain+phase. Non-causal (research proxy for the ceiling)."""
    def __init__(self, Fb, cond_dim, ch, layers, cycle, complex_mask, max_gain_db, phase_cap, film, dropout=0.0):
        super().__init__()
        self.Fb = Fb; self.complex_mask = complex_mask; self.film = film
        self.drop = nn.Dropout(float(dropout))
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0
        self.phase_cap = float(phase_cap)
        self.inp = nn.Conv1d(Fb + (0 if film else cond_dim), ch, 1)
        self.blocks = nn.ModuleList()
        for i in range(layers):
            d = 2 ** (i % cycle)
            self.blocks.append(nn.Conv1d(ch, ch, 3, dilation=d, padding=d))
        if film:
            self.film_mlp = nn.ModuleList([nn.Conv1d(cond_dim, 2 * ch, 1) for _ in range(layers)])
        out_ch = 2 * Fb
        self.out = nn.Conv1d(ch, out_ch, 1)
        nn.init.zeros_(self.out.weight)
        if complex_mask:
            # init to identity mask (real=1, imag=0): bias real part to 1 via a fixed offset in forward
            nn.init.zeros_(self.out.bias)
        else:
            nn.init.zeros_(self.out.bias)

    def forward(self, mag, ph, cf):
        h = self.inp(torch.log1p(mag) if self.film else torch.cat([torch.log1p(mag), cf], 1))
        for i, b in enumerate(self.blocks):
            v = b(h)
            if self.film:
                gb = self.film_mlp[i](cf)
                g, bta = gb[:, :gb.shape[1]//2], gb[:, gb.shape[1]//2:]
                v = v * (1 + torch.tanh(g)) + bta
            h = h + self.drop(F.gelu(v))
        o = self.out(h)
        if self.complex_mask:
            mr = o[:, :self.Fb] + 1.0            # identity at init
            mi = o[:, self.Fb:]
            R = torch.polar(mag, ph)
            out = R * torch.complex(mr, mi)
            return out.abs(), torch.angle(out)
        else:
            g = torch.exp(torch.tanh(o[:, :self.Fb]) * self.max_gain_ln)
            dp = torch.tanh(o[:, self.Fb:]) * self.phase_cap
            return mag * g, ph + dp


class SpecTransformX(nn.Module):
    """Research FX transform: multi-resolution complex-ratio-mask chain with FiLM + iterative passes.
    Strictly a transform of the rough (out_spec = mask * rough_spec at every stage); zero rough =>
    silence. Non-causal centered frames (ceiling proxy). Slow control code only."""
    needs_cond = True
    def __init__(self, cond_dim=4, resolutions=(1024, 256), hops=None, ch=128, layers=8, cycle=4,
                 complex_mask=True, max_gain_db=24.0, phase_cap=3.14, film=True, passes=1,
                 gl_iters=0, gl_res=1024, dropout=0.0):
        super().__init__()
        self.res = list(resolutions)
        self.hops = hops if hops is not None else [n // 4 for n in self.res]
        self.passes = int(passes)
        self.gl_iters = int(gl_iters)
        self.gl_res = int(gl_res); self.gl_hop = int(gl_res) // 4
        self.register_buffer("gl_win", torch.hann_window(int(gl_res)))
        self.stacks = nn.ModuleList()
        self.wins = []
        for k, n in enumerate(self.res):
            Fb = n // 2 + 1
            self.stacks.append(_CondStack(Fb, cond_dim, ch, layers, cycle, complex_mask, max_gain_db, phase_cap, film, dropout))
            self.register_buffer(f"win{k}", torch.hann_window(n))
            self.wins.append(f"win{k}")
        self._last_gain = None

    def _one_stage(self, x, cond, k):
        n, hop = self.res[k], self.hops[k]
        win = getattr(self, self.wins[k])
        X = torch.stft(x.squeeze(1), n, hop, window=win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        cf = F.interpolate(cond, size=mag.shape[-1], mode="nearest")
        nm, np_ = self.stacks[k](mag, ph, cf)
        if k == 0:
            self._last_gain = nm / mag.clamp_min(1e-6)
        y = torch.istft(torch.polar(nm, np_), n, hop, window=win, length=x.shape[-1])
        return y.unsqueeze(1)

    def _gl(self, y):
        # keep the current magnitude at gl_res, evolve phase toward STFT-consistency
        L = y.shape[-1]
        spec = torch.stft(y.squeeze(1), self.gl_res, self.gl_hop, window=self.gl_win, return_complex=True)
        mag = spec.abs()
        for _ in range(self.gl_iters):
            yy = torch.istft(spec, self.gl_res, self.gl_hop, window=self.gl_win, length=L)
            spec = torch.stft(yy, self.gl_res, self.gl_hop, window=self.gl_win, return_complex=True)
            spec = torch.polar(mag, spec.angle())
        return torch.istft(spec, self.gl_res, self.gl_hop, window=self.gl_win, length=L).unsqueeze(1)

    def forward(self, rough, cond):
        y = rough
        for _ in range(self.passes):
            for k in range(len(self.res)):
                y = self._one_stage(y, cond, k)
        if self.gl_iters > 0:
            y = self._gl(y)
        return y



class SpecGL(nn.Module):
    """Magnitude mask on the rough + Griffin-Lim consistency (phase derived, not regressed).
    out = iSTFT(GL_K( predicted_mag , start=rough_phase )). Strictly transform-of-rough:
    predicted_mag = gain(rough,control) * |R|, zero rough => zero mag => silence. Trained with
    MRSTFT end-to-end so the magnitude adapts to be GL-consistent. FiLM conditioning."""
    needs_cond = True
    def __init__(self, cond_dim=4, n_fft=1024, hop=256, ch=160, layers=10, cycle=4,
                 max_gain_db=24.0, film=True, gl_iters=6, aux_res=(2048, 256)):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.Fb = n_fft // 2 + 1
        self.gl_iters = int(gl_iters)
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0
        self.stack = _CondStack(self.Fb, cond_dim, ch, layers, cycle, False, max_gain_db, 0.0, film)
        self.register_buffer("win", torch.hann_window(n_fft))
        self._last_gain = None

    def forward(self, rough, cond):
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        cf = F.interpolate(cond, size=mag.shape[-1], mode="nearest")
        new_mag, _ = self.stack(mag, ph, cf)
        self._last_gain = new_mag / mag.clamp_min(1e-6)
        spec = torch.polar(new_mag, ph)
        L = rough.shape[-1]
        for _ in range(self.gl_iters):
            y = torch.istft(spec, self.n_fft, self.hop, window=self.win, length=L)
            spec = torch.stft(y, self.n_fft, self.hop, window=self.win, return_complex=True)
            spec = torch.polar(new_mag, spec.angle())
        y = torch.istft(spec, self.n_fft, self.hop, window=self.win, length=L)
        return y.unsqueeze(1)



class SpecUNet2D(nn.Module):
    """2D U-Net over the rough's log-magnitude spectrogram (proper time-frequency inductive bias),
    conditioned on control. Predicts a bounded per-bin gain mask applied to the rough magnitude;
    phase = rough phase (+ optional Griffin-Lim consistency). Strictly transform-of-rough:
    out_mag = gain * |R|, zero rough => silence. Trained with MRSTFT."""
    needs_cond = True
    def __init__(self, cond_dim=4, n_fft=1024, hop=256, base=32, depth=4, max_gain_db=24.0,
                 gl_iters=0):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.Fb = n_fft // 2 + 1
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0
        self.gl_iters = int(gl_iters)
        chs = [base * (2 ** i) for i in range(depth + 1)]
        self.enc = nn.ModuleList(); self.down = nn.ModuleList()
        prev = 1 + cond_dim
        for i in range(depth):
            self.enc.append(nn.Conv2d(prev, chs[i], 3, padding=1))
            self.down.append(nn.Conv2d(chs[i], chs[i], 4, stride=2, padding=1))
            prev = chs[i]
        self.mid = nn.Conv2d(prev, chs[depth], 3, padding=1)
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        prev = chs[depth]
        for i in reversed(range(depth)):
            self.up.append(nn.ConvTranspose2d(prev, chs[i], 4, stride=2, padding=1))
            self.dec.append(nn.Conv2d(chs[i] * 2, chs[i], 3, padding=1))
            prev = chs[i]
        self.out = nn.Conv2d(prev, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self._last_gain = None

    def forward(self, rough, cond):
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)                 # [B, F, T]
        B, Fq, Tt = mag.shape
        cf = F.interpolate(cond, size=Tt, mode="nearest")  # [B, cond, T]
        cf = cf.unsqueeze(2).expand(B, cond.shape[1], Fq, Tt)
        h = torch.cat([torch.log1p(mag).unsqueeze(1), cf], dim=1)   # [B, 1+cond, F, T]
        skips = []
        for e, d in zip(self.enc, self.down):
            h = F.gelu(e(h)); skips.append(h); h = F.gelu(d(h))
        h = F.gelu(self.mid(h))
        for u, dec, s in zip(self.up, self.dec, reversed(skips)):
            h = F.gelu(u(h))
            if h.shape[-2:] != s.shape[-2:]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = F.gelu(dec(torch.cat([h, s], 1)))
        g = torch.exp(torch.tanh(self.out(h)[:, 0]) * self.max_gain_ln)   # [B, F, T]
        if g.shape[-2:] != mag.shape[-2:]:
            g = F.interpolate(g.unsqueeze(1), size=mag.shape[-2:], mode="nearest")[:, 0]
        new_mag = mag * g
        self._last_gain = g
        L = rough.shape[-1]
        spec = torch.polar(new_mag, ph)
        for _ in range(self.gl_iters):
            y = torch.istft(spec, self.n_fft, self.hop, window=self.win, length=L)
            spec = torch.stft(y, self.n_fft, self.hop, window=self.win, return_complex=True)
            spec = torch.polar(new_mag, spec.angle())
        y = torch.istft(spec, self.n_fft, self.hop, window=self.win, length=L)
        return y.unsqueeze(1)



class SpecGLMag(nn.Module):
    """THE sub-0.5 architecture: predict multi-resolution gain masks on the rough (=predicted
    magnitudes, faithful: zero rough => zero mag => silence), then multi-resolution Griffin-Lim to
    synthesize a consistent-phase waveform. Whole game is MAGNITUDE accuracy; GL handles phase.
    Oracle floor (perfect magnitude) ~0.20. Trained end-to-end with MRSTFT (partial-gradient GL for
    memory: early iters detached, final iter carries gradient to the magnitude)."""
    needs_cond = True
    def __init__(self, cond_dim=4, resolutions=(2048, 512, 128), ch=128, layers=8, cycle=4,
                 max_gain_db=30.0, film=True, gl_iters=8, gl_iters_infer=40, dropout=0.0):
        super().__init__()
        self.res = list(resolutions)
        self.hops = [n // 4 for n in self.res]
        self.gl_iters = int(gl_iters)
        self.gl_iters_infer = int(gl_iters_infer)
        self.stacks = nn.ModuleList()
        self.wins = []
        for k, n in enumerate(self.res):
            Fb = n // 2 + 1
            self.stacks.append(_CondStack(Fb, cond_dim, ch, layers, cycle, False, max_gain_db, 0.0, film, dropout))
            self.register_buffer(f"gw{k}", torch.hann_window(n))
            self.wins.append(f"gw{k}")
        self._last_gain = None

    def _pred_mags(self, rough, cond):
        mags = []
        for k, n in enumerate(self.res):
            h = self.hops[k]; win = getattr(self, self.wins[k])
            X = torch.stft(rough.squeeze(1), n, h, window=win, return_complex=True)
            mag, ph = X.abs(), torch.angle(X)
            cf = F.interpolate(cond, size=mag.shape[-1], mode="nearest")
            nm, _ = self.stacks[k](mag, ph, cf)          # gain mask -> predicted magnitude
            if k == 0:
                self._last_gain = nm / mag.clamp_min(1e-6)
            mags.append(nm)
        return mags

    def _gl(self, rough, mags, iters, grad_last):
        L = rough.shape[-1]
        y = rough
        for it in range(iters):
            last = grad_last and (it == iters - 1)
            for k, n in enumerate(self.res):
                h = self.hops[k]; win = getattr(self, self.wins[k])
                m = mags[k] if last else mags[k].detach()
                if last:
                    spec = torch.stft(y.squeeze(1), n, h, window=win, return_complex=True)
                    y = torch.istft(torch.polar(m, spec.angle()), n, h, window=win, length=L).unsqueeze(1)
                else:
                    with torch.no_grad():
                        spec = torch.stft(y.squeeze(1), n, h, window=win, return_complex=True)
                        y = torch.istft(torch.polar(m, spec.angle()), n, h, window=win, length=L).unsqueeze(1)
        return y

    def forward(self, rough, cond):
        mags = self._pred_mags(rough, cond)
        if self.training:
            # cheap fully-differentiable projection: predicted magnitude + rough phase at each res,
            # averaged. MRSTFT on this is magnitude-dominated -> clean magnitude gradient.
            L = rough.shape[-1]
            ys = []
            for k, n in enumerate(self.res):
                h = self.hops[k]; win = getattr(self, self.wins[k])
                ph = torch.angle(torch.stft(rough.squeeze(1), n, h, window=win, return_complex=True))
                ys.append(torch.istft(torch.polar(mags[k], ph), n, h, window=win, length=L).unsqueeze(1))
            return sum(ys) / len(ys)
        return self._gl(rough, mags, self.gl_iters_infer, grad_last=False)



class SpecFormer(nn.Module):
    """Transformer-based transform: STFT frames as tokens, self-attention over the full sequence
    (global receptive field, far more expressive than local convs), conditioned on control via
    token-wise FiLM. Predicts a per-bin complex ratio mask on the rough. Tests whether a
    fundamentally different, high-capacity architecture beats the conv floor."""
    needs_cond = True
    def __init__(self, cond_dim=4, n_fft=1024, hop=256, d_model=256, nhead=8, layers=6,
                 max_gain_db=24.0):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.Fb = n_fft // 2 + 1
        self.max_gain_ln = float(max_gain_db) * math.log(10.0) / 20.0
        self.inp = nn.Linear(self.Fb + cond_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, 2048, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4,
                                         batch_first=True, activation="gelu", norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(d_model, 2 * self.Fb)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("win", torch.hann_window(n_fft))
        self._last_gain = None

    def forward(self, rough, cond):
        X = torch.stft(rough.squeeze(1), self.n_fft, self.hop, window=self.win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)                      # [B, Fb, T]
        T = mag.shape[-1]
        cf = F.interpolate(cond, size=T, mode="nearest")       # [B, cond, T]
        tok = torch.cat([torch.log1p(mag), cf], dim=1).transpose(1, 2)   # [B, T, Fb+cond]
        h = self.inp(tok) + self.pos[:, :T]
        h = self.tf(h)
        o = self.out(h).transpose(1, 2)                        # [B, 2Fb, T]
        mr = o[:, :self.Fb] + 1.0
        mi = o[:, self.Fb:]
        R = torch.polar(mag, ph)
        out = R * torch.complex(mr, mi)
        self._last_gain = out.abs() / mag.clamp_min(1e-6)
        y = torch.istft(out, self.n_fft, self.hop, window=self.win, length=rough.shape[-1])
        return y.unsqueeze(1)

ARCHS = {"specformer": SpecFormer, "specglmag": SpecGLMag, "specunet2d": SpecUNet2D, "specgl": SpecGL, "spectransformx": SpecTransformX, "streamfx": StreamFX, "spectransform": SpecTransform, "tcn": ResidualTCN, "spec": SpectralGainNet, "unet": WaveUNet, "combo": Combo,
         "codec": ResidualCodec, "specmask": SpecMaskRefiner, "maskres": MaskPlusResidual}


_TRAINER_KEYS = ("name", "arch", "loss", "steps", "lr", "batch", "seed", "iters", "ema", "aug", "code_l2",
                 "gan", "g_warmup", "ndf", "d_lr", "w_gen", "w_fm", "w_rec", "d_every", "subset", "data",
                 "init_from", "freeze_encoder", "anchor_w", "gain_slew_w", "bend_aug_p")


def get_cache(cfg):
    if cfg.get("data") == "conddense":
        return common.load_cache_cond_dense()     # 6-tuple, overlapping windows
    if cfg.get("data") == "cond":
        return common.load_cache_cond()          # 6-tuple (rr, rl, rc, er, el, ec)
    return common.load_cache_v3() if cfg.get("data") == "v3" else common.load_cache()


@torch.no_grad()
def texture_distance(a, b, batch=32):
    """
    Unpaired realism proxy: distance between set-level texture statistics (log-mel band means,
    stds and flux) of two audio sets [N,1,T]. Lower = distributions more alike.
    """
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(common.FS, n_fft=1024, hop_length=256, n_mels=64).to(DEV)

    def stats(xs):
        acc = None; n = 0
        for i in range(0, xs.shape[0], batch):
            M = torch.log1p(mel(xs[i:i + batch].to(DEV).squeeze(1)))     # [B, mels, T]
            mu = M.mean(dim=2); sd = M.std(dim=2)
            fl = (M[..., 1:] - M[..., :-1]).abs().mean(dim=2)
            v = torch.cat([mu, sd, fl], dim=1)                            # [B, 3*mels]
            acc = v.sum(0) if acc is None else acc + v.sum(0); n += v.shape[0]
        return acc / n
    return float((stats(a) - stats(b)).abs().mean())


def build(cfg):
    kw = {k: v for k, v in cfg.items() if k not in _TRAINER_KEYS}
    return ARCHS[cfg["arch"]](**kw)


# ----------------------------------------------------------------------------- loss


def _bend_pair(x, y, roll, stretch, limit_frac=0.0, n_fft=2048, hop=512):
    """Apply the same STFT-bin remap bend (roll/stretch) to both tensors [B,1,T]."""
    win = torch.hann_window(n_fft, device=x.device)
    def bend(a):
        X = torch.stft(a.squeeze(1), n_fft, hop, window=win, return_complex=True)
        mag, ph = X.abs(), torch.angle(X)
        Nb = mag.shape[1]
        idx = torch.arange(Nb, device=a.device, dtype=torch.float32)
        def gather(mm, srcm, wrap):
            s = srcm % Nb if wrap else srcm.clamp(0, Nb - 1)
            i0 = s.floor().long().clamp(0, Nb - 1)            # fp remainder can equal Nb -> clamp
            frac = (s - i0.float()).view(1, Nb, 1)
            i1 = ((i0 + 1) % Nb) if wrap else (i0 + 1).clamp(max=Nb - 1)
            i1 = i1.clamp(0, Nb - 1)
            return mm.index_select(1, i0) * (1 - frac) + mm.index_select(1, i1) * frac
        if stretch != 0.0:
            mag = gather(mag, idx / (2.0 ** stretch), False)
        if roll != 0.0:
            mag = gather(mag, idx - roll * Nb, True)
        out = torch.istft(torch.polar(mag, ph), n_fft, hop, window=win, length=a.shape[-1])
        return out.unsqueeze(1)
    xb, yb = bend(x), bend(y)
    if limit_frac > 0.0:
        # component-limiting: keep only the loudest bins per frame (like the NBN limit bend)
        w2 = torch.hann_window(n_fft, device=x.device)
        def lim(a):
            X = torch.stft(a.squeeze(1), n_fft, hop, window=w2, return_complex=True)
            mag = X.abs()
            Nbb = mag.shape[1]
            k = int(Nbb * (1.0 - limit_frac))
            k = min(max(k, 1), Nbb)
            thr = mag.kthvalue(k, dim=1, keepdim=True).values
            keep = (mag >= thr).float()
            out = torch.istft(X * keep, n_fft, hop, window=w2, length=a.shape[-1])
            return out.unsqueeze(1)
        xb, yb = lim(xb), lim(yb)
    return xb, yb

def _si_sdr(y, t, eps=1e-8):
    y = y - y.mean(-1, keepdim=True); t = t - t.mean(-1, keepdim=True)
    alpha = (y * t).sum(-1, keepdim=True) / (t.pow(2).sum(-1, keepdim=True) + eps)
    proj = alpha * t
    ratio = proj.pow(2).sum(-1) / ((y - proj).pow(2).sum(-1) + eps)
    return 10 * torch.log10(ratio + eps)   # [B,1]


_CWINS = {}
def _cstft_loss(y, t, ffts=(2048, 1024, 512, 256), eps=1e-7):
    """Multi-resolution COMPLEX STFT loss (phase-sensitive): L1 on real+imag + log-mag."""
    yv, tv = y.squeeze(1), t.squeeze(1)
    tot = 0.0
    for n in ffts:
        hop = n // 4
        if n not in _CWINS:
            _CWINS[n] = torch.hann_window(n, device=y.device)
        w = _CWINS[n].to(y.device)
        Y = torch.stft(yv, n, hop, window=w, return_complex=True)
        T = torch.stft(tv, n, hop, window=w, return_complex=True)
        tot = tot + (Y.real - T.real).abs().mean() + (Y.imag - T.imag).abs().mean()
        tot = tot + (torch.log1p(Y.abs()) - torch.log1p(T.abs())).abs().mean()
    return tot / len(ffts)


def make_loss(name):
    mr = common.mrstft()
    def loss_fn(y, t):
        base = mr(y.float(), t.float())
        if name == "mrstft":
            return base
        if name == "mrstft+l1":
            return base + 0.1 * (y - t).abs().mean()
        if name == "mrstft+l1h":
            return base + 0.5 * (y - t).abs().mean()
        if name == "mrstft+l2":
            return base + 1.0 * F.mse_loss(y, t)
        if name == "l1":
            return (y - t).abs().mean()
        if name == "sisdr":
            return -_si_sdr(y, t).mean()
        if name == "mrstft+sisdr":
            return base - 0.05 * _si_sdr(y, t).mean()
        if name == "cstft":
            return _cstft_loss(y, t)
        if name == "mrstft+cstft":
            return base + _cstft_loss(y, t)
        if name == "cstft+sisdr":
            return _cstft_loss(y, t) - 0.05 * _si_sdr(y, t).mean()
        if name == "full_phase":
            return base + _cstft_loss(y, t) - 0.05 * _si_sdr(y, t).mean() + 0.3 * (y - t).abs().mean()
        raise ValueError(name)
    return loss_fn


# ----------------------------------------------------------------------------- train
def train(cfg):
    torch.manual_seed(cfg.get("seed", 0))
    cache = get_cache(cfg)
    rcond = econd = None
    if len(cache) == 6:
        rr, rl, rcond, er, el, econd = cache
        rcond = rcond.to(DEV)
    else:
        rr, rl, er, el = cache
    sub = int(cfg.get("subset", 0))            # >0: overfit probe on a fixed train subset
    if sub > 0:
        rr, rl = rr[:sub], rl[:sub]
    rr, rl = rr.to(DEV), rl.to(DEV)
    model = build(cfg).to(DEV)
    # co-adaptation discriminator: warm-start encoder from a finished run and optionally freeze it
    if cfg.get("init_from"):
        ck = torch.load(cfg["init_from"], map_location="cpu")
        enc_sd = {k: v for k, v in ck["state"].items() if k.startswith("encoder.")}
        missing, unexpected = model.load_state_dict(enc_sd, strict=False)
        print(f"  init_from {cfg['init_from']}: loaded {len(enc_sd)} encoder keys", flush=True)
        if cfg.get("freeze_encoder"):
            for p in model.encoder.parameters():
                p.requires_grad_(False)
            print("  encoder FROZEN", flush=True)
    steps = int(cfg.get("steps", 2500)); lr = float(cfg.get("lr", 3e-4)); batch = int(cfg.get("batch", 16))
    iters = int(cfg.get("iters", 1))                      # apply refiner iters times (iterative refinement)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = make_loss(cfg.get("loss", "mrstft"))
    _best_ev = [1e9]                                      # best eval so far (periodic checkpoint)
    ema_decay = float(cfg.get("ema", 0.0))               # 0 disables; e.g. 0.999
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema_decay > 0 else None
    needs_real = bool(getattr(model, "needs_real", False))
    needs_cond = bool(getattr(model, "needs_cond", False))
    code_l2 = float(cfg.get("code_l2", 0.0))

    # Adversarial sharpening (post-net GAN): MRSTFT anchor + hinge + feature matching, following the
    # repo's proven synth-GAN recipe (ddsp/ddsp.py training_step), with the base frozen.
    gan = bool(cfg.get("gan", False))
    disc = None
    if gan:
        from ddsp.discriminator import Discriminator
        num_D, disc_layers, ds_factor = 3, 3, 4
        disc = Discriminator(num_D, int(cfg.get("ndf", 16)), disc_layers, ds_factor).to(DEV)
        opt_d = torch.optim.Adam(disc.parameters(), lr=float(cfg.get("d_lr", 1e-4)), betas=(0.5, 0.9))
        g_warmup = int(cfg.get("g_warmup", 3000))
        w_gen = float(cfg.get("w_gen", 0.1)); w_fm = float(cfg.get("w_fm", 2.0))
        w_rec = float(cfg.get("w_rec", 1.0)); d_every = int(cfg.get("d_every", 1))
        fm_wt = (4.0 / (disc_layers + 1)) * (1.0 / num_D)

    def refine(r, t=None, c=None):
        if needs_cond:
            return model(r, c)                            # FX transform: (rough, controls)
        if needs_real:
            return model(r, t)                            # codec: sees the target to encode a residual code
        out = r
        for _ in range(iters):
            out = model(out)
        return out

    def eval_cond():
        model.eval(); tot = 0.0; n = 0
        mr = common.mrstft()
        with torch.no_grad():
            for i in range(0, er.shape[0], 16):
                r = er[i:i+16].to(DEV); t = el[i:i+16].to(DEV); c = econd[i:i+16].to(DEV)
                y = model(r, c)
                L = min(y.shape[-1], t.shape[-1])
                tot += float(mr(y[..., :L].float(), t[..., :L].float())) * r.shape[0]; n += r.shape[0]
        model.train()
        return tot / n

    aug = bool(cfg.get("aug", False))
    base = common.eval_metric(None, er, el)
    N = rr.shape[0]; t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch,), device=DEV)
        x, y = rr[idx], rl[idx]
        cb = rcond[idx] if rcond is not None else None
        if rcond is not None and aug:
            sgn = (torch.randint(0, 2, (x.shape[0], 1, 1), device=DEV).float() * 2 - 1)
            x = x * sgn; y = y * sgn                                  # polarity flip (cond-safe)
            if float(torch.rand(1)) < 0.5:
                x = x + torch.randn_like(x) * (0.003 * float(torch.rand(1)))  # input noise
        bend_p = float(cfg.get("bend_aug_p", 0.0))
        if bend_p > 0.0 and float(torch.rand(1)) < bend_p:
            _roll = float(torch.rand(1)) * 0.4
            _str = (float(torch.rand(1)) - 0.5) * 2.0
            x, y = _bend_pair(x, y, _roll, _str, 0.0)   # limit-aug disabled (CUDA-assert source)
        if aug and rcond is None:                                          # matched gain + circular shift on BOTH -> more data
            g = torch.empty(x.shape[0], 1, 1, device=DEV).uniform_(0.3, 1.2)
            x = x * g; y = y * g
            sh = int(torch.randint(0, x.shape[-1], (1,)).item())
            x = torch.roll(x, sh, dims=-1); y = torch.roll(y, sh, dims=-1)
        pred = refine(x, y, cb)
        if pred.shape[-1] < y.shape[-1]:
            y = y[..., :pred.shape[-1]]
            x = x[..., :pred.shape[-1]]
        rec = loss_fn(pred, y)
        if code_l2 > 0 and getattr(model, "_last_code", None) is not None:
            rec = rec + code_l2 * model._last_code.pow(2).mean()
        # rough-anchor: "stay close to your input rough" prior — the bend-preservation dial.
        anchor_w = float(cfg.get("anchor_w", 0.0))
        if anchor_w > 0.0:
            rec = rec + anchor_w * make_loss("mrstft")(pred, x)
        # gain-slew penalty: tame frame-to-frame mask-gain jumps (causal nets click on
        # quasi-stationary input without this)
        slew_w = float(cfg.get("gain_slew_w", 0.0))
        g = getattr(model, "_last_gain", None)
        if slew_w > 0.0 and g is not None:
            rec = rec + slew_w * (g[..., 1:] - g[..., :-1]).abs().mean()
        loss = rec
        if gan and step > g_warmup:
            # D update (hinge)
            if step % d_every == 0:
                pf = disc(pred.detach().float()); pr = disc(y.float())
                ld = sum(F.relu(1 + o[-1]).mean() for o in pf) + sum(F.relu(1 - o[-1]).mean() for o in pr)
                opt_d.zero_grad(); ld.backward(); opt_d.step()
            # G update: anchor + adversarial + feature matching
            pf = disc(pred.float()); pr = disc(y.float())
            adv = sum(-(o[-1].mean()) for o in pf)
            fm = sum(F.l1_loss(pf[i][j], pr[i][j].detach()) for i in range(len(pf)) for j in range(len(pf[i]) - 1))
            loss = w_rec * rec + w_gen * adv + w_fm * fm_wt * fm
        opt.zero_grad()
        if not torch.isfinite(loss):
            continue                                          # skip degenerate batch (no NaN propagation)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(ema_decay).add_(v.detach(), alpha=1 - ema_decay)
                    else:
                        ema[k].copy_(v)
        if step % max(1, steps // 5) == 0 or step == steps:
            if needs_cond:
                ev = eval_cond()
            else:
                model.eval(); ev = common.eval_metric(refine, er, el); model.train()
            print(f"  step {step:5d} train {float(loss):.4f} eval {ev:.4f} base {base:.4f} "
                  f"{'CRACK' if ev < base else '(+%.3f)' % (ev - base)} {time.time()-t0:.0f}s", flush=True)
            if ev < _best_ev[0]:
                _best_ev[0] = ev
                import os as _os
                _os.makedirs(_os.path.join(HERE, "runs"), exist_ok=True)
                torch.save({"cfg": cfg, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "eval": ev},
                           _os.path.join(HERE, "runs", cfg["name"] + "_ckpt.pt"))
    if ema is not None:                                  # adopt EMA weights (usually better on eval)
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        _evalf = eval_cond if needs_cond else (lambda: common.eval_metric(refine, er, el))
        model.load_state_dict(ema)
        model.eval(); ev_ema = _evalf()
        model.eval(); model.load_state_dict(raw); ev_raw = _evalf()
        if ev_ema <= ev_raw:
            model.load_state_dict(ema); final = ev_ema
            print(f"  [EMA adopted] ema {ev_ema:.4f} <= raw {ev_raw:.4f}", flush=True)
        else:
            final = ev_raw
            print(f"  [EMA rejected] raw {ev_raw:.4f} < ema {ev_ema:.4f}", flush=True)
    else:
        model.eval()
        final = eval_cond() if needs_cond else common.eval_metric(refine, er, el)
    return model, final, base, time.time() - t0


def _load_best():
    if os.path.exists(BEST_JSON):
        return json.load(open(BEST_JSON))["eval"]
    return 1e9


def run_queue():
    common.load_cache()
    done = set()
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            try:
                done.add(json.loads(line)["name"])
            except Exception:
                pass
    best = _load_best()
    print(f"current best eval = {best:.4f} | baseline 0.9045", flush=True)
    if not os.path.exists(QUEUE):
        print("no queue"); return
    for line in open(QUEUE):
        line = line.strip()
        if not line:
            continue
        cfg = json.loads(line)
        if cfg["name"] in done:
            print(f"skip {cfg['name']} (done)", flush=True); continue
        print(f"\n=== {cfg['name']} :: {cfg} ===", flush=True)
        try:
            model, final, base, dt = train(cfg)
        except Exception as e:
            print(f"FAIL {cfg['name']}: {type(e).__name__}: {e}", flush=True)
            with open(RESULTS, "a") as f:
                f.write(json.dumps({"name": cfg["name"], "cfg": cfg, "error": str(e)}) + "\n")
            continue
        nparams = sum(p.numel() for p in model.parameters())
        rate = None
        if cfg.get("arch") == "codec":
            rate = cfg.get("code_dim", 8) / cfg.get("down", 64)   # code values per audio sample

        # unpaired realism proxy: texture-stat distance of refined-set vs real-set (and rough as ref)
        cache_q = get_cache(cfg)
        if len(cache_q) == 6:
            rr_, rl_, rc_, er, el, ec_ = cache_q
        else:
            rr_, rl_, er, el = cache_q
            rc_ = ec_ = None
        needs_real = bool(getattr(model, "needs_real", False))
        needs_cond_q = bool(getattr(model, "needs_cond", False))
        with torch.no_grad():
            refs = []
            for i in range(0, er.shape[0], 16):
                r = er[i:i + 16].to(DEV); t = el[i:i + 16].to(DEV)
                if needs_cond_q:
                    y_ = model(r, ec_[i:i + 16].to(DEV))
                elif needs_real:
                    y_ = model(r, t)
                else:
                    y_ = model(r)
                if y_.shape[-1] < t.shape[-1]:
                    y_ = F.pad(y_, (0, t.shape[-1] - y_.shape[-1]))
                refs.append(y_.cpu())
            refined = torch.cat(refs, 0)
        tex_refined = texture_distance(refined, el)
        tex_rough = texture_distance(er, el)

        # seen-material reconstruction (replay quality): MRSTFT on a fixed slice of TRAIN windows.
        # For this single-artist instrument the prior replays dataset-like material, so this is the
        # operative quality metric; `eval` above stays the honest unseen-span floor.
        if needs_cond_q:
            def _seen_refine(r, t, _c=rc_):
                return model(r, _c[:r.shape[0]].to(DEV))
        else:
            def _seen_refine(r, t):
                return model(r, t) if needs_real else model(r)
        eval_seen = common.eval_metric(_seen_refine, rr_[:90], rl_[:90])
        seen_base = common.eval_metric(None, rr_[:90], rl_[:90])

        os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
        torch.save({"cfg": cfg, "state": model.state_dict(), "eval": final},
                   os.path.join(HERE, "runs", f"{cfg['name']}.pt"))

        rec = {"name": cfg["name"], "cfg": cfg, "eval": final, "base": base,
               "gain_pct": (base - final) / base * 100, "params": nparams, "sec": dt, "code_rate": rate,
               "tex_refined": tex_refined, "tex_rough": tex_rough,
               "eval_seen": eval_seen, "seen_base": seen_base}
        with open(RESULTS, "a") as f:
            f.write(json.dumps(rec) + "\n")
        star = ""
        if final < best:
            best = final
            json.dump({"eval": final, "cfg": cfg, "params": nparams}, open(BEST_JSON, "w"))
            torch.save({"cfg": cfg, "state": model.state_dict(), "eval": final}, BEST_PT)
            star = "  <<< NEW BEST"
        print(f"RESULT {cfg['name']}: eval={final:.4f} base={base:.4f} gain={(base-final)/base*100:+.1f}% "
              f"seen={eval_seen:.4f} (base {seen_base:.4f}) tex={tex_refined:.4f} (rough {tex_rough:.4f}) "
              f"params={nparams/1e3:.1f}K{star}", flush=True)
    print(f"\nqueue done. best eval = {best:.4f}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run_queue()
    else:
        print("usage: python -m experiments.postnet.lab run")
