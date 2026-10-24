# PLAUD spectral synth: what we learned (session of 2026-10-23/24)

A self-contained summary for discussion. PLAUD is a DDSP-style neural synth used as an nn~ / plugin instrument. An
encoder turns audio into a few controls (loudness, spectral centroid, 2 learned latents). A GRU decoder turns the
controls into synth parameters, and a differentiable synth renders audio. It must stay real-time on CPU, streamable
and "bendable": its parameters are interpretable enough to warp live (spectral stretch/roll/warp, partial limiting,
a coherence knob).

All work is on the local git branch `experimental`, which is never pushed. The detailed record is in
`experiments/journal.md` and `experiments/stft_report_20261024.md`.

## 1. Starting point

- **Factory synth.** The shipped synth is filtered noise bands (`BendableNoiseBandSynth`). After many experiments
  (losses, adversarial training, style embeddings, a hi-res noise synth), the conclusion was that noise bands are a
  hard wall. Random-phase noise bands can't make sharp attacks or real partials, and they sound "mushy".
- **Rollback.** The code was rolled back to the factory state (v2). A phase oracle, with no training, showed that
  coherent phase is worth having.
  - The test took the original's STFT magnitudes and resynthesised them with random phase versus RTPGHI phase.
  - Coherent phase won clearly on attack (2.94 → 0.07), envelope and spectral balance.
  - Correction: the first version overstated the gain, because its random-phase take was 6 dB too quiet. Random-phase
    overlap-add keeps only hop/n_fft of the power.

## 2. The new synth: StftSynth (magnitude decoder + rebuilt phase)

- **Design.**
  - The decoder predicts per-frame STFT bin magnitudes: 1024-point FFT, hop 256, 48 kHz, so 513 bins.
  - Phase is never learned. A vectorised, phase-locked RTPGHI (phase-gradient heuristic integration, with a Gaussian
    approximation of Hann) rebuilds it from the magnitudes, then an iSTFT with overlap-add renders the audio.
  - It streams with a carried overlap tail. The synth's own latency is n_fft/2.
- **Training.**
  - Loss: MRSTFT on the rendered audio, with phase held fixed and no gradient through it, plus an aux magnitude loss
    (log-L1 + spectral convergence) against the target's STFT.
  - Recipe "stft_sharp": features at 1024/256, no latent smoothing, decoder stride 1, gradient clipping 1.0. Otherwise
    the factory recipe.
- **Hybrid phase (the playback trick).**
  - Locked phase everywhere on the decoder's smooth magnitudes buzzes at the frame rate, about +5 dB.
  - So playback uses coherent (locked) phase only where it matters: onsets (a local rise over 3 dB, held 3 frames)
    and tonal peaks (over 8 dB above the surround). Every other bin gets random phase, with gain √(n_fft/hop).
  - A median gain of 1.1 on the random bins compensates for the log loss fitting the Rayleigh median rather than the
    RMS.
  - Training uses locked phase; hybrid is applied only at playback. Hybrid in training was slower and worse.
  - Export flag: `--synth_set _phase_mode=3,_median_gain=1.1`.
- **Bends carry over.**
  - Stretch, roll and warp act on the bin vector, with phase recomputed after the bend.
  - The coherence knob scrambles phase, with an exact level correction.
- **Gotchas found.**
  - Drone diverged into silence twice. Fixed with a floored spectral-convergence denominator and gradient clipping.
  - The encode() latent delay in export was off by one frame.
  - Detached shell "waiters" survived unseen and fired duplicate training runs.

## 3. Results at equal wall-clock (2 h each, against factory epoch 160)

The metrics are from `experiments/metrics/aligned.py`, lower is better. attack is the attack-smear error; env20 is
the envelope error in 20 bands; hf20 is the high-band error; ltas is the long-term spectrum error. Values are means
over passages p00–p03.

| set | model | attack | tail_cut | env20 | hf20 | floor | ltas |
|---|---|---|---|---|---|---|---|
| percussion | factory | 5.03 | 1.23 | 5.52 | 3.52 | 0.25 | 3.86 |
| percussion | spectral 1024 | 0.21 | 0.90 | 3.73 | 1.66 | 0.12 | 1.96 |
| harbour | factory | 0.96 | 2.43 | 5.48 | 5.37 | 0.29 | 6.77 |
| harbour | spectral | 0.59 | 1.41 | 3.98 | 2.65 | 0.46 | 2.77 |
| drone | factory | 0.53 | 2.90 | 5.52 | 5.04 | 0.66 | 9.18 |
| drone | spectral | 0.26 | 0.86 | 3.66 | 3.60 | 0.83 | 7.20 |

- **Epochs.** The 2-hour spectral runs reached 121–141 epochs, fewer than factory's 160, while sharing the GPU.
- **Streaming.** On one CPU thread with 2048 buffers, about 1.5% + 5% of real time. In-to-out delay is 23–27 ms
  (factory 38.7 ms).
- **512/128 variant.** It brings the delay to 12.8 ms and still beats factory on percussion, with somewhat duller
  highs.

**Blind listening (user, scores out of 100):**

| set | spectral | factory | passages won | notes |
|---|---|---|---|---|
| percussion | 88 (512 variant: 84) | 57.5 | 4/4 | |
| harbour | 61 | 28 | 4/4 | |
| drone | 52 | 41 | 3/4 | |
| bent (percussion stretched down) | 59.5 | 55 | 2/4 | factory clicked and had high-frequency junk |

This was the first bench in the project where the ear agreed with the metrics. The remaining weak spot is drone's
tonal content: "none of them reconstructs the tonal part sufficiently well".

## 4. Adversarial fine-tuning of drone: did nothing, and why

- **Setup.** Starting from the 2-hour drone checkpoint: hinge discriminator + feature matching at weight 0.01, the
  discriminator warmed up first, plus a plain-continuation control.
- **Verdict:** "it seems like it did nothing".
- **Cause.** ReduceLROnPlateau, stepped per batch with patience 15000 steps, had decayed the generator LR to 1e-5 and
  then 1e-7 during the fine-tune. The adversarial term was also only ~0.03 against a reconstruction loss of ~1.0.
  Lesson: check the LR in the checkpoint before fine-tuning.
- **Retry.** Weights ×10 and LR reset to 1e-4 in the copied checkpoint. The metrics moved slightly both ways, and the
  user heard "it didn't help much".
- **Structural limit.** The adversarial gradient can only reshape magnitudes, since phase is rebuilt without
  gradient. And the discriminator hears locked-phase training audio, not the hybrid playback.

## 5. The drone tonality problem: diagnosis

- **User's observation.**
  - Passages 2 and 4 (p01, p03) sound fine, and they live in a higher range.
  - Passages 1 and 3 (p00, p02) "sound like broadband noise with a hint of harmony while the original is quite
    harmonic".
  - The user suspected low frequencies, maybe phase.
- **Analysis.** p00/p02 hold their energy under 500 Hz, in partials 10–100 Hz apart (94/185/196 Hz…). p01/p03 sit at
  500–2000 Hz, with well-separated partials 40–50 dB above the floor. At 1024 points the bins are 46.9 Hz wide and the
  Hann main lobe ~4 bins. The low partials can't be resolved, so the tonal-peak detector doesn't fire and the phase
  rebuild can't make them coherent: they come out as noise bands.
- **New metric, tonal20** (`experiments/tonal/tonal.py`).
  - On a fine spectrogram (16384-point, 2.9 Hz bins), measure each original peak's contrast over its local floor (20th
    percentile over ±45 Hz). Compare it with the reconstruction's best contrast within ±2 bins.
  - Score: the energy-weighted mean deficit, with both contrasts capped at 20 dB.
  - The cap matters. Uncapped, p03's 40 dB partials reproduced at 20 dB scored as badly as p00's noise, though p03
    sounds tonal.
  - Capped, it matches the ear: spectral synth p00 8.6, p01 1.0, p02 7.5, p03 1.5 dB. Factory p00 is 4.9, and the user
    rated factory above the spectral synth there.
- **Oracle test** (`experiments/tonal/oracle.py`): the original's own magnitudes through StftSynth, no training.

  | take (tonal20 in dB) | p00 | p01 | p02 | p03 |
  |---|---|---|---|---|
  | 1024 hybrid (current playback) | 6.6 | 0.5 | 6.4 | 0.8 |
  | 1024 all bins locked | 4.0 | 0.3 | 5.4 | 0.6 |
  | 1024 random phase | 10.7 | 10.7 | 10.4 | 10.5 |
  | 2048 hybrid | 3.6 | 0.0 | 3.3 | 0.0 |
  | 2048 hybrid, tonal threshold 2 dB | 1.4 | 0.0 | 1.6 | 0.0 |
  | 2048 locked | 0.8 | 0.0 | 0.9 | 0.0 |
  | 4096 locked | 0.1 | 0.0 | 0.1 | 0.0 |

  **Key insight:** even perfect magnitudes lose most of the tonality at 1024. The model's loss is mostly a ceiling set
  by the synth's frame size and phase rebuild, not by the decoder or the training. That's why longer training and
  adversarial losses couldn't fix it.
- **Other sets on the oracle.** 2048 with the 2 dB threshold is as good as 1024 or better on percussion and harbour
  too. Percussion attack 0.10 vs 0.09, env20 1.43 vs 2.24. So 2048 isn't necessarily drone-only.

## 6. The fix in progress: a 2048-point synth

- **Recipe "stft_sharp2048".** Synth at 2048/256 (1025 bins); features, encoder and latents unchanged.
- **Short test (25 min).** At epoch 40, tonal20 was:

  | model (playback) | p00 | p01 | p02 | p03 |
  |---|---|---|---|---|
  | 1024 | 9.9 | 1.2 | 8.9 | 1.5 |
  | 2048 | 8.9 | 0.6 | 6.1 | 0.2 |
  | 2048, 2 dB threshold | 5.6 | 0.6 | 5.4 | 0.2 |

  So playback should lower the tonal threshold at 2048.
- **Three 20-minute fine-tune variants.** The aim was to sharpen the decoder's low peaks, now the gap to the oracle.

  | variant (tonal20 at 2 dB) | p00 | p01 | p02 | p03 | floor |
  |---|---|---|---|---|---|
  | control | 4.8 | 0.6 | 4.5 | 0.1 | 0.92 |
  | log-frequency (per-octave) weighting of the magnitude loss | 4.5 | 0.7 | 5.1 | 0.2 | 0.67 |
  | extra MRSTFT scales 8191/4099 | 4.9 | 0.7 | 5.1 | 0.3 | 0.90 |

  None was clearly better. The 2048 synth and training time do the work. Side find: the MRSTFT constructor ignored the
  configured fft_sizes. Fixed; every existing config used the default list anyway.
- **At about 45 min (epoch 64)** against the 1024 model at 2 h:
  - tonal20 p00/p02: 4.8/4.5 vs 8.6/7.5. p00 now matches factory; factory is still better on p02 (2.9).
  - p01/p03 stayed as good or better.
  - Behind: hf20 5.03 vs 3.60, floor 0.92 vs 0.83. Both were still improving with training.
- **Compute.**
  - Streaming: 1.5% + 6.1% of real time, against 1.5% + 5.0% for 1024. Barely different.
  - Delay: ~10.7 ms more (n_fft/2), so ~34–38 ms in total, about factory's.
- **Buzz metric is unreliable on drone.** Envelope modulation at the 187.5 Hz frame rate swings −20…+16 dB per passage.
  The original p00 reads +6.8 itself (partials spaced near the frame rate), and the 1024 model's p03 (rated 76) reads
  +10. Ears decide it.
- **Running now.** The control is continuing to 2 hours in total (`drone_sampled_stft_sharp2048`, done ~16:41). It
  will be scored at several playback thresholds, then a two-take blind bench: 1024 at epoch 121 vs 2048.

## 7. Open questions worth discussing

1. **Multi-resolution synthesis.** A 4096-point layer below ~600 Hz and 1024 above would give near-oracle lows
   (4096 locked: 0.1 dB) and keep sharp attacks. The costs are more complexity and ~43 ms of delay on the low layer. Is
   it worth it, or is 2048 enough?
2. **Mel output.** It doesn't help: resolution comes from the window length, not the bin spacing. It would also blur
   the 500–2000 Hz partials that are fine now, and mel-to-linear inversion smears peaks before phase is rebuilt. Its
   useful idea, per-octave loss weighting, was tested and was neutral-to-slightly-positive (it improved the floor).
3. **Should 2048 become the default for every set?** The oracle says it doesn't hurt percussion or harbour. Neither
   has been trained at 2048 yet.
4. **Playback tonal threshold.** At 2048, 2 dB beats the 1024-tuned 8 dB. Should it be a user-facing "tonal vs noisy"
   knob, alongside the coherence knob?
5. **Phase-aware training.** The discriminator and the losses hear locked-phase audio, while playback is hybrid.
   Matching them might help the adversarial route, but hybrid in training was previously slower and worse.
6. **Remaining gap.** At 2048 the decoder's low peaks are still ~3 dB of tonal20 short of the oracle. Ideas include
   more training, sharper-peak losses, and explicit sinusoidal components for strong low partials (a hybrid
   sines + STFT synth).
7. **Evaluation.** tonal20 is validated on only 4 rated passages. It needs more ears before being trusted as an
   optimisation target.
