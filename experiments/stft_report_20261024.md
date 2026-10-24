# Spectral synth night: STFT magnitudes + rebuilt phase (2026-10-24, 02:30–10:00)

**Goal:** replace PLAUD's random-phase noise bands with a synth whose decoder predicts STFT magnitudes. The phase is
rebuilt from those magnitudes, never learned. The aim was results far better than the factory model at equal
training time, plus streaming in nn~ with ≤ 30 ms latency and bends that still work. Everything is on the local
`experimental` branch (nothing pushed); the journal is `experiments/journal.md`.

## Verdict

PENDING

## What was built

- **`ddsp/synths/stft_synth.py` (`StftSynth`)**
  - **Decoder output:** one frame of 513 bin magnitudes (1024-point Hann window, hop 256 at 48 kHz) per control frame.
  - **Synthesis:** phase from the magnitudes, then an inverse STFT with overlap-add (1–4% of real time on one CPU core).
  - **Phase, vectorised RTPGHI (real-time phase gradient heap integration, Průša & Holighaus 2017):**
    - The heap version goes bin by bin, so it can't run inside training.
    - Instead, spectral peaks integrate their phase in time, and every other bin locks to its nearest peak along
      frequency.
    - On the original magnitudes it gets within a few tenths of a dB of the heap version.
  - **Hybrid phase (the playback mode):**
    - The decoder can't predict the random fine structure of noise, so its magnitudes come out smooth. Smooth
      magnitudes locked together buzz at the frame rate: +5 dB of envelope modulation at 187.5 Hz.
    - Hybrid keeps coherent phase only where the magnitude rises locally by 3 dB (an onset, held over the 3 frames
      that overlap it) or on a tonal peak (8 dB above its surroundings).
    - Every other bin gets random phase, scaled up by √(n_fft/hop) because random phases overlap-add incoherently, and
      by 1.201 because the log-magnitude loss learns the median of a noisy bin, not its RMS.
  - **Bends:** the factory's band bends (roll, stretch, warp, limiting) work on the bin vector at control rate. The
    phase is recomputed after the bend, so attacks stay coherent when bent.
  - **Coherence knob:** the Shape (`waveshaping`) knob sets the share of random phase, from crisp to diffuse. Its level
    stays within ~1 dB across the knob, using an exact gain model.
  - **Training:** an auxiliary loss on the predicted magnitudes against the target STFT (log-L1 + spectral
    convergence), plus the factory MRSTFT loss on audio rendered with gradient-free phase.
- **Controls:** loudness and centroid on 1024/256 windows, the synth's own frames (factory: 2048/512); no latent
  smoothing. Everything else as the factory recipe: the same data, two latents, decoder, MRSTFT loss and 2-hour
  budget.
- **Export:**
  - New flags: `cli.export --no_prior` and `--synth_set _phase_mode=3,_median_gain=1.2011`.
  - Fixed the `encode()` latent delay: the formula was half a frame off. Factory exports are unchanged (still 14);
    1024/256/256 is now an exact 3.

PENDING sections: results per set, export/latency, recommendations.
