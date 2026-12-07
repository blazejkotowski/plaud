# PLAUD reconstruction research journal

Goal (2026-10-23 night): better perceptual reconstruction on percussion, harbour, drone_sampled; one universal
training recipe. Synthesis stays a sum of noise bands (NoiseBandNet family); modifications allowed.
Judge: `experiments/metrics/aligned.py`, env20 + tail_cut + floor (82% of the user's rating pairs,
`experiments/metrics/ratings/`). attack, tail_long: diagnostics only (anti-correlated with ratings).
A loss trained on a measure flatters that measure (env runs vs env20).

Baseline: factory percussion_nosilence e160. Percussion bench means (8 passages, dB, lower is better):
env20 5.61, tail_cut 1.45, floor 0.70, ltas 4.05. Rated 45/100.

## Before the night (2026-10-22)

| idea | test | result | verdict |
|---|---|---|---|
| style embeddings per 16 s passage (oracle) / k-means clusters | full runs | no gain over baseline; k12 dropped | dead |
| 4 latents (lat4) | full run | tiny gain, rated 42 vs 45 | not worth the extra lane |
| DynamicRangeLoss (range + floor statistics) | full runs | metric loved it, ears: cut drum tails (rated ~22) | dead: not time-aligned |
| KL beta | logs | effective weight 1e-7, irrelevant | dead |
| EnvelopeLoss 0.1 (time-aligned band envelopes, 20/100 ms) + MRSTFT | full run `env` | e100: env20 4.04, tail_cut 1.63, floor 0.39; rated 47 (best, narrowly) | keep; attacks still the top complaint |
| ideal-control fit (`experiments/transients/oracle_fit.py`) | fixed vs random noise | fixed noise ~perfect; random noise gets 2/3 of the way to the model's error | mush = narrow bands' random envelopes |
| int8 noise bands | measured | white quantisation floor = hiss on dark material | fix: noise_bits 16 (ear-confirmed) |
| stepped band amplitudes | measured | zipper hiss 1-3 kHz | fix: ramp (linear) |
| 250/500 flattened band-limited bands (syn250) | ideal fit: sounds good (user); trained run | trained e100 rated 12: mushy, hiss, raised floor | synth fine, decoder can't drive it with MRSTFT only -> retry with EnvelopeLoss |
| decoder temporal stride 4 | ideal fit | no cost once noise is random | keep |
| loudness feature | read code | librosa rms 2048/512: attacks spread over ~43 ms, frames ~20 ms early | a control can't be sharper than this -> onset feature |

## Night (2026-10-23)

### 01:30 transient synth (transenv)
Idea: a second, small noise-band synth (24 wide flattened bands, int16, ramps) whose amplitudes the decoder shapes
and an onset feature gates at full control rate (after the decoder's stride). Onset feature (`OnsetExtractor`):
dB of a 256-sample window every 128 samples, rise over the previous 4 frames minus 3 dB, /24 dB, held with a 30 ms
decay. On percussion it fires on 68% of librosa's onsets (+-5 ms), active in 21% of frames.
Smoke test: trains, finite losses. Run: slot A after env (~02:00).

### 01:40 training render memory
The ramp doubled the training render, which stored [batch, bands, samples] tensors (OOM next to another run).
Rewritten as a per-frame bmm: same output (2e-7), 5x less memory, 3x faster. All new runs use it.

### Queue
- slot A: env (ends ~02:00) -> transenv
- slot B: syn250 (ends ~02:00) -> clean1000env (1000 bands, int16 + ramp, EnvelopeLoss)
- ~06:00: the winner on harbour and drone_sampled (universality)

### 01:35 checks while waiting
- Loudness feature timing: librosa rms frames (2048 window, 512 hop, center=False) interpolated as if centred put
  each frame ~768 samples (16 ms) early, spread over 43 ms. The onset feature peaks on time (+0 ms, 30 ms decay).
  A centred, shorter loudness would change every model's features and the plugin's analysis: recipe-level, later.
- Ideal-control fit with the transient bank (24 wide bands) added to 1000 int16+ramp bands, 6 s, stride 4:
  identical result (env20 2.95/3.24 either way); the fitter, started from the original's band levels, never uses the
  bank. The bank's value is where a decoder can't predict narrow-band noise, so only training can judge it.
  (1000 int16+ramp bands with ideal controls: env20 ~3.0, tail_cut 0.85-1.7, floor ~0.)

### Queue (~/night.sh, from ~02:00, five in parallel)
transenv, clean1000env, syn500env (percussion); clean1000env (harbour, drone_sampled). PLANC after all.
- Export: encode() computes only rms / spectral_centroid live and compensates the loudness lead by delaying the
  latents (enc_delay). A model with the onset feature exports only with --no_control_stats (encode() then gives zero
  features); if transenv wins, encode() needs a streaming onset (causal window + the same delay trick).

### 02:00 what "soft attacks" means
Tested onset measures against the rating tag "soft attacks" (37 of 64 takes): level rise at onsets, all bands /
>4 kHz / 1-4 kHz, 5 ms and 2.7 ms smoothing, and a punch contrast (0-10 ms vs 30-60 ms after the onset). None
separates tagged from untagged takes (best: 1-4 kHz rise, p=0.13, rating rho +0.30). Level-based attack measures
don't capture the complaint; most takes carry the tag (all are softer than the original). Judging stays
env20 + tail_cut + floor; the transient runs will be judged by ear on attacks.

### 01:50 flattened bands without retraining (re-render of the factory models, 4 passages per set)
Same trained models, noise bands re-baked flattened (8 alternating passes, clean stopband, int16), each band rescaled
to the old band's RMS; flat16lin adds linear ramps.

| set | take | env20 | tail_cut | floor | hf20 |
|---|---|---|---|---|---|
| harbour | factory | 5.48 | 2.43 | 0.29 | 5.37 |
| harbour | flat16lin | **4.91** | 2.22 | 0.64 | **2.89** |
| drone | factory | 5.52 | 2.90 | 0.66 | 5.04 |
| drone | flat16lin | **4.84** | 2.57 | 0.99 | 5.71 |
| percussion | factory | 5.52 | 1.23 | 0.25 | 3.52 |
| percussion | flat16lin | **5.16** | 1.10 | 0.53 | 3.50 |

env20 and tail_cut better everywhere, floor +0.3-0.4 dB (narrow bands' random dips are gone and the model never
learned to compensate). Supports the user's "phasy" = narrow-band swirl. Needs ears; a re-export-only option.
-> harbour and drone universality runs switched from clean1000env to flat1000env (flattened 1000 bands, int16,
ramps, EnvelopeLoss) so the decoder can learn the floor.

### 01:55 finished: env, syn250 (percussion)
env plateaus from e100 (env20 4.03-4.04, tail_cut 1.61, floor 0.39-0.52): a recipe can be judged at e80-e100.
syn250 e160: env20 5.66, tail_cut 2.12, floor 1.12 (rated worst at e100) -> 250 flattened bands with MRSTFT alone:
dead; syn500env tests the wide-band synth with EnvelopeLoss.

### Runs now (6 in parallel)
percussion: transenv, clean1000env (its control), syn500env, flat1000env; harbour, drone_sampled: flat1000env.

### 02:00 re-export option
`cli/export.py --rebake_noise flat16lin|int16lin` (ddsp/synths/rebake.py): re-bakes a trained model's bands
(RMS-matched) and turns on ramps. Factory percussion exported to scratch with flat16lin: works, streams seamlessly
(block-boundary jumps = normal sample steps), 332 MB vs 200 MB (int16 1000 bands). Factory files untouched.

### 02:30 GPU limit: four runs
Each run takes ~5 GB, so the GPU holds four; transenv and the drone run hit out-of-memory. Stopped percussion
clean1000env and syn500env at e20 (folders *.stopped_e20) for transenv (attacks, the top complaint) and drone
flat1000env (universality). Now: percussion flat1000env + transenv, harbour + drone flat1000env.
Evaluation moved to CPU (`eval_passages.py --device cpu`) so it can't push a training run over.
harbour flat1000env e20: env20 3.88 vs factory 5.13, tail_cut 1.48 vs 2.60, floor 1.43 vs 0.55, ltas 12.8 vs 6.4.
Percussion e20 (judge = z-sum, lower better): flat1000env env20 4.27, tail_cut 1.31 (best of all takes), floor 2.39,
ltas 6.35; syn500env 4.21 / 1.48 / 2.20 / 6.17; clean1000env 4.78 / 2.33 / 0.84 / 4.83 (~ env e20: the int16+ramp
fix doesn't change learning). Flattened bands: best envelopes/tails early, floor and fine spectrum poor -> watch e40.

### 02:50 partial flattening (flatten_power)
Plain bands: envelope p10 -9.4 dB (deep random dips); fully flattened after 8 band-limiting passes: -2.8 dB;
power 0.3: -5.4 dB. Re-render of the factory models with power 0.3 (half16lin) lands midway on every measure
(e.g. harbour env20 5.03 vs 4.91 flat / 5.48 plain, floor 0.57 vs 0.64 / 0.29): the env20 gain and the floor rise
scale together, no free lunch. The floor rise of flattened bands is partly the measure (a band without dips has a
higher 10th percentile at the same level) and partly audible (syn250's "hiss/noise floor" tags): ears decide.

### 03:00 harbour flat1000env e40
env20 3.62 (factory 5.13), tail_cut 1.18 (2.60), floor 1.89 (0.55; rising from 1.43 at e20), ltas 10.3 (6.4).
Long-term spectrum vs original, p00-p03: flat1000env is 6-9 dB too quiet from 250 Hz up (factory: 3-4 dB in the
mids), with the floor too loud -> compressed dynamics, a form of mush. Watch e60-e100; if it doesn't close, the
flattened bands need a training fix (level, or the floor), not just more epochs.

### 03:25 checkpoints
| set | take | env20 | tail_cut | floor | ltas |
|---|---|---|---|---|---|
| percussion | env e160 (finished) | 4.02 | 1.60 | 0.43 | 3.66 |
| percussion | flat1000env e40 | **3.85** | 1.35 | 1.68 | 6.31 |
| percussion | transenv e20 | 4.80 | 1.62 | 1.79 | **3.84** |
| percussion | factory | 5.61 | 1.45 | 0.70 | 4.05 |
| drone | flat1000env e20 | 5.05 | 1.01 | 3.39 | 12.40 |
| drone | factory | 5.73 | 2.75 | 0.77 | 9.53 |
Flattened bands: best envelopes and tails on every set, but floor and fine spectrum poor so far (consistent, not
one run). transenv: transient synth used but quiet at e20 (-14 dB under the body in the 20 ms after onsets; +6 dB
above its own average there, so the onset gate works).

### 03:40 a suspect for the flattened floor: gain
The bake normalises all bands by the loudest sample; flattened bands have lower peaks, so each comes out exactly
+5.1 dB louder per unit amplitude than a plain band. The decoder starts ~5 dB too loud and must learn a different
level map. `match_plain_gain` normalises by the plain peak (0.00 dB vs plain); experiment flatg1000env ready for the
second round if flat1000env's floor hasn't closed by e60.

### 04:15 e40/e60 and a pivot
| set | take | env20 | tail_cut | floor | ltas |
|---|---|---|---|---|---|
| percussion | flat1000env e60 | **3.61** | **1.19** | 1.77 | 5.53 |
| percussion | transenv e40 | 4.31 | 1.64 | 1.06 | **3.52** |
| percussion | env e40 / e160 | 4.39 / 4.02 | 1.94 / 1.60 | 0.63 / 0.43 | 4.30 / 3.66 |
| harbour | flat1000env e60 | 3.53 | 0.93 | 2.19 (rising) | 9.34 |
| drone | flat1000env e40 | 4.52 | 0.91 | 3.64 (rising) | 13.53 |
Flattened bands: best envelopes and tails everywhere, but the floor doesn't close (rises on harbour and drone) and
the fine spectrum stays off: not a recipe as is (the floor is audible per the ratings). transenv e40 slightly ahead
of env at e40, best fine spectrum of all.
Pivot: percussion flat1000env -> flatg1000env (gain-matched flattened bands: tests the gain suspect); harbour
flat1000env -> clean1000env (the safe recipe off percussion). Drone flat1000env and transenv continue.
Stopped folders: *.flat1000env.stopped_e60.

### 04:30 correction: what the flattened runs' floor and ltas scores mean
Level per octave, reconstruction minus original, in the original's quietest / loudest 20% of frames (8 passages):
- percussion quiet frames: flat1000env e60 within ~1 dB in every octave (env e100 similar). Factory: +37 dB above
  16 kHz in quiet frames (the int8 + zipper hiss), +22 dB in loud frames; every new run fixed it.
- loud frames: flat1000env within ~2 dB (percussion and harbour).
So the flattened runs are NOT quieter overall (the 03:00 note was wrong: mean dB differences over 6 Hz bins exaggerate
fine-structure mismatch) and their quiet moments are not louder. Their floor score comes from bands that no longer
dip within themselves (the 10th percentile of each 20 ms band level), their ltas from less peaky fine spectra.
Both may or may not be audible -> the bench must include a flattened take. flatg1000env still tests the gain.

### 05:30 checkpoints
| set | take | judge | env20 | tail_cut | floor | ltas |
|---|---|---|---|---|---|---|
| percussion | flat1000env e60 | -1.50 | 3.61 | 1.19 | 1.77 | 5.53 |
| percussion | env e160 | -1.35 | 4.02 | 1.60 | 0.43 | 3.66 |
| percussion | transenv e60 | -0.62 | 4.13 | 1.60 | 1.08 | 3.38 |
| percussion | flatg1000env e20 | 1.03 | 4.25 | 1.52 | 2.30 | 7.10 |
| percussion | factory | 1.70 | 5.61 | 1.45 | 0.70 | 4.05 |
| harbour | flat1000env e60 | -0.94 | 3.53 | 0.93 | 2.19 | 9.34 |
| harbour | clean1000env e20 | -0.11 | 4.34 | 1.47 | 1.00 | 7.91 |
| harbour | factory | 1.96 | 5.13 | 2.60 | 0.55 | 6.43 |
| drone | flat1000env e60 | -1.07 | 4.37 | 1.14 | 2.93 | 12.10 |
| drone | factory | 1.24 | 5.73 | 2.75 | 0.77 | 9.53 |
flatg1000env e20 ~ flat1000env e20: the gain was not the floor's cause (consistent with 04:30). Stopped
(*.stopped_e20); slot -> drone clean1000env, so the safe recipe (plain bands + EnvelopeLoss + int16 + ramps) is
tested on all three sets. Runs: percussion transenv, drone flat1000env, harbour + drone clean1000env.

### 05:50 transenv and nn~
Full export needs a prior on transenv's 5 controls (the factory prior has 4: "Wrong number of output channels for
method prior") - hours of training, not tonight. Tested the new parts instead: TorchScript of the decoder with the
gate (identical to Python), gate on exactly the 24 transient params, onset lane at 0 silences the bank, scripted
transient synth streamed in 4 blocks identical to the whole render. Export bug fixed on the way: export rebuilds an
unnamed control space, so the gate column is now kept in the hparams (older checkpoints fall back to the last
feature, which is the onset in transenv). For the plugin: train a prior with the onset as a control, and add a
streaming onset to encode().

### 06:00 transenv wins percussion; universality test
| set | take | judge | env20 | tail_cut | floor | hf20 | ltas |
|---|---|---|---|---|---|---|---|
| percussion | **transenv e100** | -1.91 | 3.94 | 1.39 | 0.57 | 2.61 | 3.13 |
| percussion | flat1000env e60 | -1.28 | 3.61 | 1.19 | 1.77 | 2.98 | 5.53 |
| percussion | env e160 | -1.21 | 4.02 | 1.60 | 0.43 | 2.84 | 3.66 |
| percussion | factory | 1.85 | 5.61 | 1.45 | 0.70 | 3.67 | 4.05 |
| harbour | clean1000env e40 | -0.79 | 4.09 | 1.18 | 1.22 | 2.82 | 6.01 |
| harbour | factory | | 5.13 | 2.60 | 0.55 | 4.34 | 6.43 |
| drone | flat1000env e100 | -1.64 | 3.89 | 0.93 | 2.74 | 3.77 | 11.23 |
| drone | factory | 1.53 | 5.73 | 2.75 | 0.77 | 4.83 | 9.53 |
transenv e100 beats env and the factory model on every measure (first take with tail_cut and floor both better
than the factory model). Candidate universal recipe = transenv. Stopped percussion transenv and drone flat1000env
at e100 (*.stopped_e100); started transenv on harbour and drone (their clean1000env runs are the exact controls:
same recipe without the transient bank). A first drone attempt hit OOM while harbour built its feature cache
(the cache build briefly takes ~11 GB); retried, all four train.

### 06:20 is it the bank or the feature?
transenv's transient bank got relatively quieter with training: -11 dB under the body synth in the 20 ms after
onsets at e20, -14 dB at e100 (4 passages). The win may come mostly from the onset feature as a decoder input (a
2.7 ms timing control next to the 43 ms loudness) rather than from the extra synth. Ablation `onsetenv` (transenv
without the bank and gate) queued on percussion: ~/swap_onset.sh stops harbour clean1000env at e60 (enough for a
matched-epoch comparison with harbour transenv) and starts onsetenv in its slot.

### 07:20 harbour and drone
| set | take | judge | env20 | tail_cut | floor | hf20 | ltas |
|---|---|---|---|---|---|---|---|
| harbour | flat1000env e60 | -0.94 | 3.53 | 0.93 | 2.19 | 2.75 | 9.34 |
| harbour | clean1000env e60 | -0.82 | 4.07 | 1.06 | 1.40 | 2.55 | **5.61** |
| harbour | transenv e20 | 0.53 | 4.29 | 1.68 | 1.03 | 3.53 | 6.49 |
| harbour | factory | 2.62 | 5.13 | 2.60 | 0.55 | 4.34 | 6.43 |
| drone | flat1000env e100 | -1.94 | 3.89 | 0.93 | 2.74 | 3.77 | 11.23 |
| drone | clean1000env e40 | -0.62 | 4.72 | 0.94 | 2.99 | 4.71 | 10.17 |
| drone | transenv e20 | 0.45 | 5.15 | 1.34 | 2.63 | 5.66 | 11.11 |
| drone | factory | 1.91 | 5.73 | 2.75 | 0.77 | 4.83 | 9.53 |
Harbour clean1000env e60: better than the factory model on everything but the floor, fine spectrum included.
Drone: every new run (plain bands too) has a raised floor (~2.6-3.0 vs 0.77) and worse fine spectrum -> a drone
problem of the envelope-loss recipe, not of flattening. Open.
Drone quiet/loud frames per octave (recon - original, 8 passages): clean1000env e40 and flat1000env e100 within ~3 dB
in quiet frames, so their floor score is again mostly missing within-band dips, not louder quiet moments. The factory
drone model: +9.6 dB above 16 kHz in quiet frames, +16 dB in loud frames (the int8/zipper hiss); new runs fix it,
slightly dark at the very top (-3 to -6 dB). The floor measure overstates the new runs' floor on tonal sets: the
ratings set (percussion) didn't contain this case. Ears decide.

### 08:15 last evaluations: bank or feature, answered
| set | take | judge | env20 | tail_cut | floor | hf20 | ltas |
|---|---|---|---|---|---|---|---|
| percussion | onsetenv e20 | 1.46 | 4.59 | 1.83 | 1.30 | 3.87 | 4.44 |
| percussion | transenv e20 | 1.60 | 4.80 | 1.62 | 1.79 | 4.09 | 3.84 |
| percussion | onsetenv e40 | -0.28 | 4.32 | 1.58 | 0.84 | 3.30 | 4.12 |
| percussion | transenv e40 | 0.04 | 4.31 | 1.64 | 1.06 | 3.16 | 3.52 |
| percussion | env e40 | 0.52 | 4.39 | 1.94 | 0.63 | 3.37 | 4.30 |
| harbour | clean1000env e40 | -0.76 | 4.09 | 1.18 | 1.22 | 2.82 | 6.01 |
| harbour | transenv e40 | -0.42 | 4.12 | 1.19 | 1.35 | 3.21 | 5.34 |
| drone | clean1000env e40 | -0.56 | 4.72 | 0.94 | 2.99 | 4.71 | 10.17 |
| drone | transenv e40 | -0.01 | 4.81 | 1.17 | 3.04 | 4.95 | 10.47 |
| drone | clean1000env e60 | -0.84 | 4.56 | 1.17 | 2.51 | 4.13 | 9.69 |
At matched epochs the onset feature alone (onsetenv) is at least as good as onset feature + transient bank
(transenv) on percussion, and both beat the envelope-loss-only run (env) at e40. On harbour and drone the transient
bank costs a little (judge +0.3 / +0.55 at e40) with no gain. Verdict: keep the onset feature, drop the transient
bank. transenv's only remaining edge is ltas on percussion (3.52 vs 4.12): ears decide on the bench.
Bench published (blind, 4 passages per set): factory, factory re-rendered (flat16lin), and the night's best runs.
Runs still training past 09:00: percussion onsetenv (for a matched e100 against transenv e100), drone clean1000env;
harbour/drone transenv have their verdict and can be stopped. ~/night_planc.sh restarts PLANC when all have ended.

### Morning verdict (user, by ear)
None of the takes is a meaningful improvement over the factory model. The judge measure (env20 + tail_cut + floor)
ranked the night's runs well ahead of factory, so it does not transfer from the percussion ratings to these changes:
a loss trained on a measure flattered it (EnvelopeLoss vs env20/tail_cut). Decision: back to factory settings.

### 09:10 high-resolution run (user request)
The factory controls change every 10.7 ms (rf 128, decoder stride 4) and come from a loudness feature over a 43 ms
window (librosa rms 2048/512): a likely cause of the soft attacks. hr_percussion_hires: 512/128 feature window, rf 64,
decoder stride 2 (a decoder output every 2.7 ms), latent smoothing kept at 344 ms. hr_percussion_base: the factory
recipe unchanged. Both from scratch, side by side, 2 h wall clock each (the factory synth's own training time,
03:21-05:19 on 10-20). experiments/hires/run.sh; results in experiments/styles/results/percussion/hr_*.
09:40: fresh baseline stopped (at e20). The shipped factory synth trained alone on the GPU for 2 h (10-20
03:21-05:19, no overlapping run), so it is the equal-time baseline; hr_percussion_hires now has the GPU to itself
(it shared it for its first ~25 min).
09:35: restarted as oracle-style high-res (user): rf 32 (0.67 ms), decoder stride 1, latent smoothing 1, feature
window 256 / hop 32 (shorter would ripple at a kick's pitch). The rf 64 run (stopped at ~e10) is parked as
hr_percussion_hires_rf64. The encoder's mel analysis is unchanged (torchaudio default 400 / hop 200 samples).

### 11:40 high-res result (rf 32, no smoothing, 2 h alone, ~104 epochs) vs factory (2 h alone, 160 epochs)
| take | env20 | env100 | tail_cut | floor | attack | tail_long | hf20 | ltas |
|---|---|---|---|---|---|---|---|---|
| factory e160 | 5.61 | 4.64 | 1.45 | 0.70 | 3.98 | 4.18 | 3.67 | 4.05 |
| hr_hires e90 | 5.42 | 4.47 | 2.40 | 0.92 | 0.59 | 0.16 | 3.27 | 3.42 |
| hr_hires last | 5.62 | 4.67 | 2.71 | 0.69 | 0.69 | 0.19 | 3.41 | 3.49 |
Attack error down ~6x and tail_long ~25x, finer spectrum a bit better, envelope (env20) unchanged, tails cut more
(tail_cut +1.0-1.3). Judge level with factory. Attack is already 1.5 at e10 and 1.0 at e30 (factory 3.98 at e160), so most of the gain
is the resolution; it keeps improving to ~0.6 by e70-e90. Blind bench: factory vs hi-res last vs hi-res e90. Export not yet tested at rf 32.
User verdict (bench): high-res is clearly better than factory, but still not perfect. First change of the series
that is audible.

### 15:40 DDSP-SFX clicks (ClickSynth) on high-res percussion: the decoder silences them
ClickSynth (TMS / DDSP-SFX: one impulse per 256 samples, learned position and 16-band log colour, via inverse DCT)
next to the 1000 bands, onset feature as input. Ungated: clicks at -70 to -83 dB under the noise at e40 (val loss
0.672 vs 0.682 for plain high-res at e10: no real difference). Gated (onset feature multiplies only the click amplitude):
-86 to -93 dB at e10; the decoder's click amplitude is ~1e-3 at most while the onset feature is fine (active 20% of
the time, reaches 1). So it's the loss, not the gate: a magnitude MRSTFT doesn't reward coherence; the high-res noise
bands already make the attack's energy envelope, so a click is only extra energy to cancel. DDSP-SFX's baseline
(100 bands, 10 ms frames, 16 kHz) couldn't make sharp attacks at all, so there the clicks had a job. Both runs stopped,
PLANC restarted. Checkpoints: hr_percussion_hires_click_{ungated,gated}.

## 2026-10-24 phase oracle (no training)

Question: is coherent phase worth a magnitude-decoder + phase-reconstruction synth? Original STFT magnitude resynthesised
with random phase (about the noise-band ceiling) vs RTPGHI phase (experiments/phase_oracle). Means over p00-p03:

| set | take | attack | tail_cut | env20 | ltas |
|---|---|---|---|---|---|
| percussion | factory e160 | 5.03 | 1.23 | 5.52 | 3.86 |
| percussion | orig mag, random phase | 2.85 | 6.03 | 6.71 | 5.64 |
| percussion | orig mag, RTPGHI 1024/256 | 0.02 | 0.41 | 1.47 | 1.18 |
| percussion | orig mag, RTPGHI 512/128 no lookahead | 0.03 | 0.66 | 2.00 | 1.59 |
| percussion | factory re-phased with RTPGHI | 4.97 | 1.37 | 5.88 | 3.56 |

Harbour and drone show the same pattern (scores.json). Even the true magnitude played with random phase scores worse than the
factory model on env20 and tail_cut; with RTPGHI phase it is near-transparent, at 11 ms latency as well. Re-phasing the
factory output doesn't help: its magnitudes are already smeared. So the ceiling of a random-phase synth is low, and a
magnitude decoder + RTPGHI has a much higher one; whether a decoder can reach it is the open question. Bench:
https://claude.ai/code/artifact/9ddb398d-5c07-46e9-95d3-c5b7ed3df637

## 2026-10-24 night: StftSynth (goal: magnitude decoder + RTPGHI phase, far better than factory by 10:00)

- `ddsp/synths/stft_synth.py`: the decoder gives 513 bin magnitudes per 256-sample frame. Phase is rebuilt by a
  vectorised phase-locked RTPGHI: peaks integrate in time, other bins lock to their nearest peak through the
  frequency direction, no lookahead. Then iSTFT overlap-add. Oracle (original magnitudes in, p00-p03): percussion
  attack 0.05, env20 1.87, ltas 1.58 (heap RTPGHI 0.02 / 1.47 / 1.18); harbour env20 2.20; drone env20 1.37. An
  'anchor' mode (onset frames locked to the loudest bin) gave no gain. ~1% of real time on one CPU core.
- Streams: TorchScript ok; block-by-block equals offline shifted by n_fft/2 (max diff 4e-3, from the random phase of
  quiet bins). The phase is wrapped every frame (float32 over long sessions). Bends (roll/stretch/warp/limit) on the
  bins; waveshaping = coherence knob (share of random phase).
- Training: aux loss on the predicted magnitudes (log L1 + spectral convergence against the target STFT) + the
  factory MRSTFT on the rendered audio (phase without gradient). Runs (2 h each, side by side, PLANC stopped 02:43):
  percussion_stft (factory features 2048/512, latent smoothing 65 = the factory's 0.34 s) and percussion_stft_sharp
  (features 1024/256, no latent smoothing). The first run of percussion_stft hit CUDA OOM at startup (PLANC's memory
  not yet freed); restarted 02:45:50. Both run ~45 s/epoch, as the factory synth alone.
- e10: stft attack 6.10 / env20 10.23; stft_sharp attack 1.84 / env20 6.35 (factory e160: 5.03 / 5.52).
- Export: `cli.export --no_prior` (new flag, FakePrior) to test a synth with no prior trained. encode() streaming had
  the latents one frame late at 1024/256/256: the delay formula missed half a frame (fixed; factory exports keep 14).
  Streamed sharp e10: 25 ms in->out (factory 38.7 ms), encode 1.2% + decode 3.7% of real time at 2048-sample buffers
  (factory 1.7% + 4.0%), attack 0.74 streamed vs 0.59 offline; streamed tail_cut 3.06 vs 1.02 offline (open).
- e20 sharp: attack 1.10, env20 5.99. e40 sharp: attack 0.40, tail_cut 1.32, env20 5.55, hf20 2.42, ltas 4.05. Two
  problems seen in the spectrograms and per-band errors: (1) the hiss floor (~-70 dB, magnitudes ~1e-5) is missing,
  below the magnitude loss's log epsilon 1e-5; (2) the decoder predicts smooth magnitudes (it can't know the random
  fine structure of noise), and phase-locked smooth magnitudes buzz at the frame rate: +5.4 dB of envelope
  modulation at 187.5 Hz (originals and factory ~0). Also a ~2 dB level deficit per band: log-L1 fits the median of
  Rayleigh-distributed noise magnitudes, below their RMS.
- Fix for (2), at playback only (phase is not learned), mode 'hybrid': coherent phase where the magnitude rises
  locally by 3 dB (an onset, held for the 3 frames that overlap it) or on a tonal peak (8 dB over its surround, with
  its main lobe); random phase elsewhere, x sqrt(n_fft / hop) for the incoherent overlap-add. Same e40 model, hybrid:
  attack 0.53, tail_cut 0.92, env20 4.10, hf20 1.99, ltas 2.55, buzz +0.1 dB. Better than factory on everything.
- CORRECTION to the phase oracle (2026-10-24 entry above): its random-phase take was 6 dB too quiet (random phases
  overlap-add incoherently: hop / n_fft of the power), which inflated its env20 / tail_cut. Level-corrected oracle,
  1024/256, p00-p03: percussion random attack 2.94, env20 3.90, tail_cut 0.57; hybrid 0.07 / 2.22 / 0.56; harbour
  random 0.62 / 3.46, hybrid 0.33 / 2.59; drone random 0.35 / 3.05 / ltas 8.87, hybrid 0.11 / 1.57 / 5.11. Coherent
  phase still wins clearly on attacks, env20 and ltas, but by less than the first table said.
- Runs: percussion_stft stopped at e20 (factory features: attack 3.64 at e20, the features limit it; answered).
  percussion_stft_sharp_eps (locked, eps 1e-7) stopped at start: replaced by percussion_stft_hybrid (sharp features,
  eps 1e-7, hybrid phase in training too), 03:27-05:27. Coherence knob gain: exact sin(pi a)/(pi a) model, level
  within ~1 dB over the knob.
- 03:45: percussion_stft_hybrid e20 (hybrid in training, eps 1e-7): attack 1.14, tail_cut 3.54, env20 5.09, hf20 4.75
  -- behind percussion_stft_sharp e20 played back hybrid (1.16 / 1.77 / 4.61 / 3.26). Sharp e60 + hybrid playback:
  attack 0.26, tail_cut 0.81, tail_long 0.22, env20 3.85, hf20 1.68, floor 0.15, ltas 2.15 -- every percussion target
  met at e60 (factory e160: 5.03 / 1.23 / 5.37 / 5.52 / 3.52 / 0.25 / 3.86).
- Export with `--synth_set _phase_mode=3` (hybrid playback on the locked-trained model): streams, ~27 ms in->out,
  encode 1.2% + decode 4.0% of real time at 2048-sample buffers. Streamed p01: attack 1.10, tail_cut 0.92, env20 3.98
  (offline 0.34 / 0.70 / 3.77; factory offline 2.77 / 1.54 / 5.59).
- 04:03: percussion_stft_hybrid e40: attack 0.52, tail_cut 1.57, env20 4.31, hf20 2.28, ltas 2.94 vs sharp e40 with
  hybrid playback 0.46 / 0.91 / 4.06 / 1.97 / 2.57, and ~15% slower per epoch: stopped. Recipe for harbour and drone:
  stft_sharp (locked phase in training, eps 1e-5), hybrid at playback/export. harbour_stft_sharp 04:04-06:04; drone
  queued after percussion_stft_sharp ends (~04:44).
- Sharp + hybrid playback by epoch: tail_cut 0.81 (e60) -> 1.22 (e80) -> 1.60 (e100) while floor -> 0.01 and attack ->
  0.19. Not shorter tails: decays 1-2 dB too quiet at every level, growing as the fit sharpens (factory's tails are
  -2.5 dB at loud levels and +20 dB at quiet ones: smeared, which tail_long counts, tail_cut doesn't). Cause: the
  log-L1 magnitude loss fits the median of a noisy bin's magnitude, 1.59 dB under its RMS for Rayleigh magnitudes.
  StftSynth median_gain: random-phase bins x1.2011 (sqrt(1 / ln 2)); coherent bins untouched. e100 hybrid + median:
  attack 0.27, tail_cut 1.05, tail_long 0.20, env20 3.83, hf20 1.80, floor 0.18, ltas 2.11; weighted band bias -1.62 ->
  -0.67 dB. Playback setting from here: `_phase_mode=3,_median_gain=1.2011`.
- 04:45 percussion_stft_sharp done (~145 epochs in 2 h beside another run; factory 160 alone). Hybrid + median
  playback, p00-p03: e120 0.28 / 0.60 / 0.43 / 3.74 (attack / tail_cut / tail_long / env20); last: attack 0.27,
  tail_cut 0.69, tail_long 0.34, env20 3.74, dyncorr 0.08, hf20 1.60, floor 0.42, ltas 1.92, buzz -0.3 dB, band bias
  -0.19 dB. Factory e160: 5.03 / 1.23 / 5.37 / 5.52 / 0.14 / 3.52 / 0.25 / 3.86. All percussion targets met; floor is
  the one measure where factory is better (0.25).
- Export of the final percussion model (`--synth_set _phase_mode=3,_median_gain=1.2011`, FakePrior): streams at 1.2%
  (encode) + 4.0% (decode) of real time, 1 CPU thread, 2048-sample buffers. Bends through the nn~ attributes:
  spectral_stretch -0.415 -> centroid 4435 -> 3649 Hz; roll 0.1 -> 6688 Hz; limit 0.9 -> 3483 Hz; waveshaping
  (coherence) 0.5 -> level within 0.1 dB. In->out delay 24-27 ms (theory 768 features + 512 synth = 26.7 ms; factory
  38.7 ms by the same estimate). Streamed p01 at the best alignment: attack 0.36, env20 3.80 (offline 0.21 / 3.75); the
  attack score moves ~0.7 per 1.3 ms of misalignment, so the earlier 'streamed attack worse' readings were alignment.
- 05:29 drone_sampled_stft_sharp diverged: val_loss 41502 at epoch 3 (val MRSTFT 2.98), recovered to 1.58, then climbed
  to ~3.1 and stayed: e40 output ~42 dB too quiet (silent). Cause: the aux loss's spectral convergence divided by the
  target's norm, ~0 on near-silent batches; the spike pushed the decoder into silence, where _scaled_sigmoid has no
  gradient. Fix: denominator floored at a -80 dB magnitude per bin (silent target: aux 14.6, bounded). Percussion and
  harbour trained with the old term without incident (smooth val curves). Drone restarted 05:30 with the fix (old run
  kept as *_diverged). percussion_stft_sharp_log dropped for time; percussion_stft_sharp512 (latency) queued after
  harbour (~06:05-08:05).
- 05:05 harbour e60, hybrid + median: attack 0.65, tail_cut 1.48, tail_long 0.33, env20 4.20, dyncorr 0.49, hf20 1.99,
  floor 0.68, ltas 2.45 (factory 0.96 / 2.43 / 0.57 / 5.48 / 0.59 / 5.37 / 0.29 / 6.77).
- 05:47 the restarted drone (SC fix) showed a train spike (max recons 246 at e9) and the same val turn-up at e10 as the
  diverged run (which stepped down at e11 / e17 / e24 into silence). Not only the aux SC: single-batch spikes on drone's
  near-silent stretches (MRSTFT's own SC has no floor either). Added opt-in gradient-norm clipping to the plain DDSP
  step (`model.grad_clip`, default 0 = unchanged for every existing config; the adversarial step already clipped at
  1.0) and set grad_clip 1.0 in the StftSynth configs from make_configs. Drone restarted 05:48 (attempt 2 kept as
  *_diverged2).
- Mishap: two of my earlier queue waiters (thought dead) were alive and both started percussion_stft_sharp512 at 05:30
  when drone stopped, into the same directory. One killed at 05:48; the survivor (started 05:30, ends ~07:30) overwrites
  the shared checkpoints from here on, so its e10 is unreliable but its later checkpoints and last.ckpt are its own.
  05:30-06:05 three runs shared the GPU (harbour's last half hour, 512, drone).
- 06:05-06:19 three stray copies of the dropped percussion_stft_sharp_log run (the same "dead" waiters, waiting on
  harbour) trained beside 512 and drone; all three killed at 06:19 (dir kept as *_log_aborted). So 512 and drone lost
  GPU share 05:30-06:19 (3-5 trainings at once). All waiter processes now accounted for.
- 06:35 harbour final (last, 2 h): with median gain 1.2011: attack 0.64, tail_cut 1.09, tail_long 0.49, env20 3.97,
  dyncorr 0.48, hf20 2.42, floor 0.82, ltas 2.54 -- floor 0.53 dB worse than factory (0.29), over the goal's 0.5.
  The median gain trades floor against the rest (it lifts the quiet moments too): harbour last, gain 1.0 / 1.1 / 1.2011:
  floor 0.22 / 0.46 / 0.82, env20 4.07 / 3.98 / 3.97, ltas 3.14 / 2.77 / 2.54, tail_cut 1.84 / 1.41 / 1.09. Percussion
  last with 1.1: attack 0.21, tail_cut 0.90, tail_long 0.18, env20 3.73, dyncorr 0.07, hf20 1.66, floor 0.12, ltas 1.96
  -- better than factory on every measure, floor included. Playback setting from here: median gain 1.1 (1.2011 is
  the pure-noise Rayleigh value; 1.1 picked on percussion + harbour, so drone is the held-out check).
- 07:32 percussion_stft_sharp512 (512/128, features 512/128; 05:30-07:30, ~73 epochs, shared the GPU with 2-5 runs):
  last, hybrid + median 1.1: attack 0.11, tail_cut 0.80, tail_long 0.13, env20 3.94, dyncorr 0.08, hf20 1.55, floor
  0.09, ltas 2.60 -- better than factory on every measure, at about half the epochs of the 1024 run. Export streams at
  1.4% + 5.5% of real time (2048 buffers), 2.8% + 9.3% at 512; in->out 12.8 ms (theory 3 x 128 + 256 = 640 samples =
  13.3 ms; factory 38.7). Streamed p01 at the attack-optimal alignment: attack 0.06, env20 4.31 (offline 0.08 / 3.73).
  (last.ckpt = the surviving process, epoch 72; last-v1/best-v1 are the killed duplicate's, epoch 6.)
- 06:52 drone e40 (clipped run), hybrid + 1.1: attack 0.33, tail_cut 0.79, tail_long 0.15, env20 3.81, dyncorr 0.40,
  hf20 4.36, floor 1.19, ltas 8.14 (factory 0.53 / 2.90 / 0.11 / 5.52 / 0.56 / 5.04 / 0.66 / 9.18). Floor 1.06 with
  median gain 1.0 too: the model's quiet moments are too loud, not the playback gain.
- 07:50 drone final (2 h, clipped), hybrid + 1.1: attack 0.26, tail_cut 0.86, tail_long 0.09, env20 3.66, dyncorr
  0.37, hf20 3.60, floor 0.83, ltas 7.20 (factory 0.53 / 2.90 / 0.11 / 5.52 / 0.56 / 5.04 / 0.66 / 9.18): targets met
  on the held-out set; oracle ltas ceiling 5.11. Open: buzz +1.9 / +2.3 dB at 187.5 Hz (originals 0.2 / -0.1). Not
  the random bins (pure random phase: 0.0, but ltas 9.18), not the thresholds (onset 6 dB / tonal 12 dB: unchanged),
  not magnitude wobble (one-pole smoothing except on rises, 0.5 / 0.7: buzz +1.9..+3.0, env20 worse; reverted).
  Suspect: biased partial frequency from the Gaussian log-slope estimate on smooth decoder peaks.
- 07:50 PLANC restarted (GPU idle; it resumed drone_ambient). Bench v2 with drone and the 512 take:
  https://claude.ai/code/artifact/b5086a71-6167-4dd3-b8ef-e58bc29e9f61. Report: experiments/stft_report_20261024.md.
- 08:15 peak_freq=1 (peaks advance at the parabola-interpolated frequency; off by default): drone buzz +0.9 / +2.7 dB
  (was +1.9 / +2.3), env20 3.63, ltas 7.12; percussion env20 3.71, buzz +0.6 / +1.1 (was +0.3 / -0.9). Inconclusive
  against the measure's ~1 dB spread on originals; left off.
- Listening verdict (user, blind, seed 89517, not revealed early), mean score /100:
  percussion 1024 88.0, 512 84.0, factory 57.5 (spectral 1024 first on all 4; 512 "dull highs" on p02);
  harbour 61.3 vs 28.3 (won 4/4, but p01/p02 still tagged "mushy"; p00 86);
  drone 52.3 vs 40.8 (won 3/4; lost p00 "wrong timbre", note: neither reconstructs the tonal part);
  bent 59.5 vs 55.3 (won p00/p01 where factory clicked; lost p02/p03, untagged). bent/p00 note "take A has super
  high frequency" = factory (A/B recovered from the seed). First bench where the ear agrees with aligned.py.
  Weak spots: tonal drone content, harbour mush on 2 of 4 passages, bent p02/p03.
- 11:06 Drone fine-tune (user: "train the drone a bit longer and maybe add the adversarial factor cautiously ... as
  fine tuning"). Both resume a copy of stft_drone_sampled_stft_sharp/last.ckpt (epoch 121, G LR already 1e-5) for
  1.5 h more, side by side, PLANC held:
  drone_sampled_stft_sharp_ft = plain continuation (control); drone_sampled_stft_sharp_adv = hinge D + feature
  matching at 0.01 (research_styles weights), D from epoch 121, G from 126, D updated every 2nd step. The
  adversarial gradient reaches magnitudes only (phase is rebuilt under no_grad); D sees locked-phase audio, not the
  hybrid playback, so it may push magnitudes to hide locked-phase buzz that hybrid wouldn't have.
- 12:25 User on the blind pre/post bench (epoch 121 vs adversarial e170): "it seems like it did nothing ... either the
  weight is too small or the lr is too small". Indeed adv_g + fm was ~0.03 against recons ~1.0, at G LR 1e-5.
  Queued (experiments/stft/queue_adv10.sh, after the first fine-tunes stop at ~12:36): two 1 h runs from the final
  adversarial checkpoint (warm D), gen and fm weights 0.1 (x10): adv10 at G LR 1e-5, adv10lr at G LR 1e-4 (rewritten
  in the copied checkpoint's optimizer and plateau state). Same pre/post bench after.
  User: "just decide one ... learning rate should be fine to try" -> only adv10lr (weights 0.1, G LR 1e-4), 1 h.
- 13:38 adv10lr done (epoch 240; ~13 min lost to the previous run.sh's parallel CPU evals at load 219, killed). Val
  loss settled 1.08 -> 1.05 (pre-fine-tune 0.99). Hybrid scores vs epoch 121: tail_cut 0.62 (0.86), env20 3.54 (3.66),
  hf20 3.19 (3.60), ltas 7.19 (7.20), but floor 1.03 (0.83) and tail_long 0.23 (0.09); buzz +1.7/+2.5 dB. The first
  adversarial run had decayed to G LR 1e-6 at step ~59.9k and 1e-7 at ~74.9k (per-step plateau), hence "did nothing".
  Bench v2 (pre vs adv10lr, fresh ratings key): https://claude.ai/code/artifact/c88c758d-4a1c-4d48-93f7-698bace7d97d

## 2026-10-24 afternoon: drone tonality (autonomous; user away)
- User on the x10 adversarial A/B: "didn't help much ... passage 2 and 4 are very much fine ... much higher frequency
  range. Passages 1 and 3 sounds like broadband noise with a hint of harmony while the original is quite harmonic ...
  something related to low frequencies, but maybe it also has to do with phases". Asked for a metric for it, optimise
  against it while keeping p01/p03 as they are, short tests before long training.
- Analysis: p00/p02 hold their energy under 500 Hz in partials 10-100 Hz apart (94/185/196 Hz ...); p01/p03 sit at
  500-2000 Hz with partials 40-50 dB above the floor. At 1024 the bins are 46.9 Hz wide.
- Metric experiments/tonal/tonal.py, tonal20: fine-spectrogram (16384) peak contrast deficit at the original's peaks,
  capped at 20 dB. Uncapped it did not separate good from bad passages; capped it matches the ear: spectral synth p00
  8.6, p01 1.0, p02 7.5, p03 1.5; factory p00 4.9 (rated higher there).
- Oracle (experiments/tonal/oracle.py; the original's own magnitudes through StftSynth), tonal20 p00..p03:
  1024 hybrid 6.6 0.5 6.4 0.8; 1024 locked 4.0 0.3 5.4 0.6; 1024 random 10.7 all; 2048 hybrid 3.6 0.0 3.3 0.0;
  2048 locked 0.8 0.0 0.9 0.0; 4096 locked 0.1 0.0 0.1 0.0; 2048 hybrid with the tonal threshold at 2 dB 1.4 0.0 1.6
  0.0 (4 dB: 1.8 1.7). So most of the model's loss is the 1024 synth itself, phase rebuild included, not the decoder:
  no loss or adversarial term can fix it. 1024 hybrid with a 4 dB threshold only reaches 4.8 / 5.6.
- 14:04 short test: recipe stft_sharp2048 (synth 2048/256, features as before), drone, 25 min
  (drone_sampled_stft_sharp2048q). Baseline: the 1024 run's e20 hybrid: tonal20 p00..p03 10.7 2.2 7.7 1.8.
- 14:30 2048 short test done (48 epochs in 25 min, alone). tonal20 p00..p03 at equal epochs, hybrid playback:
  e40 1024 9.9 1.2 8.9 1.5 vs 2048 8.9 0.6 6.1 0.2; 2048 with the tonal threshold at 2 dB (_tonal=0.23) 5.6 0.6 5.4
  0.2, 4 dB 6.6 5.4. Buzz none (2048 -0.1 / -3.1 dB vs 1024 -1.4 / +0.7). Floor 1.5 vs 1.2. Oracle 2048 at 2 dB is
  1.4 / 1.6, so the decoder's low peaks are now the gap. Oracle on percussion/harbour (SET=...): 2048 at 2 dB is as good
  as 1024 hybrid or better there too (percussion attack 0.10 vs 0.09, env20 1.43 vs 2.24).
- 14:47 three 20 min fine-tunes from 2048q last.ckpt (epoch 48), side by side: _c control, _log (mag_weighting log),
  _long (+ MRSTFT 8191/4099). _long first failed: DDSP._construct_mrstft_loss ignored its fft_sizes (hard-coded default
  list; every existing config passes that same list, so the fix changes none of them). Fixed, _long relaunched 1 min
  later. The first run.sh wrapper was SIGKILLed (its TERM trap would restart PLANC under _long);
  experiments/tonal/after_2048ft.sh restarts PLANC and scores when all three end. run.sh: NO_EVAL=1 skips its evals.
- 15:25 short tests (20 min each from 2048q epoch 48), tonal20 p00..p03 at the 2 dB threshold: control 4.8 0.6 4.5 0.1
  (floor 0.92), log weighting 4.5 0.7 5.1 0.2 (floor 0.67), + MRSTFT 8191/4099 4.9 0.7 5.1 0.3 (floor 0.90). No loss
  change clearly better: the 2048 synth and training time do the work. Buzz on drone is unreliable: per passage it
  swings -20..+16 dB, the original p00 itself reads +6.8 (partials ~94/187 Hz apart beat at the frame rate) and the
  1024 model's p03, rated 76, +10. Ears decide it.
- Compute: exported 2048q streams at 1.5% + 6.1% of real time on one thread with 2048 buffers (1024 model 1.5% + 5.0%,
  same load); delay +10.7 ms (synth latency n_fft/2).
- 15:26 the control continued to a 2 h total (drone_sampled_stft_sharp2048, from 2048q_c epoch 64, 45 min elapsed);
  after_2048.sh scores it at ~16:41. Then a pre/post blind bench (1024 e121 vs 2048).

### 2026-10-24 17:05: 2048 drone run, 2 h total (epoch 213), scored

tonal20 p00–p03 (lower is better) plus the aligned metrics, with the hybrid playback `_median_gain=1.1` and these thresholds:

| take | p00 | p01 | p02 | p03 | env20 | hf20 | floor | ltas |
|---|---|---|---|---|---|---|---|---|
| 1024 e121, hybrid (the bench baseline) | 8.6 | 1.0 | 7.5 | 1.5 | 3.66 | 3.60 | 0.83 | 7.20 |
| 2048 e213, hybrid 8 dB | 6.25 | 0.43 | 5.82 | 0.13 | 3.09 | 3.14 | 0.98 | 5.54 |
| 2048 e213, hybrid 2 dB (`_tonal=0.23`) | 4.20 | 0.31 | 4.77 | 0.09 | 3.06 | 3.15 | 0.97 | 5.78 |
| 2048 e213, hybrid 1 dB | 4.06 | 0.30 | 4.55 | 0.11 | 3.07 | 3.18 | 0.95 | 5.96 |
| 2048 e213, locked | 3.14 | 0.20 | 3.59 | 0.08 | 3.49 | 3.40 | 0.90 | 7.12 |

- The 2 dB threshold halves p00's gap and cuts p02's by more than a third. p01 and p03 also improved. env20, hf20 and ltas
  are all better than 1024; floor is slightly worse (0.97 vs 0.83).
- Fully locked phase scores best on tonal20 but loses on env20 and ltas.
- I picked 2048 with the 2 dB threshold for the bench. Blind bench `stft-drone-2048-2026-10-24` (spec
  `experiments/stft/bench_2048_spec.json`): https://claude.ai/code/artifact/aa6087d0-ab30-479b-b832-2fc4eff9d7aa.
  Waiting on the user's ratings.
- PLANC queue restarted at the end of the run (planc_queue.sh running).

### 2026-10-24 evening: the 2048 drone sounds "phasy" — diagnosis

The user's verdict on the 1024-vs-2048 bench: 2048 is "significantly better but very phasy".

- **Mask flicker ruled out.** At 2048 with the 2 dB threshold, about 80% of the loud energy is coherent, and only 3% of
  it flips between coherent and random phase from one frame to the next (16% at 1024 with 8 dB).
- **STFT inconsistency ruled out.** The original's magnitudes, rebuilt and re-analysed, are more consistent at 2048
  than at 1024.
- **Partial frequency vs the original** (`experiments/tonal/ifsplit.py`): at the original's peaks, the recon's
  instantaneous-frequency error, split into a slow offset (over ~0.1 s) and fast warble, RMS Hz:

  | take | p00 offset / warble | p01 | p02 | p03 |
  |---|---|---|---|---|
  | oracle 1024 hybrid | 6.3 / 11.3 | 3.1 / 3.8 | 7.2 / 11.5 | 5.3 / 6.5 |
  | oracle 2048 hybrid 2 dB | 2.8 / 3.3 | 1.2 / 1.2 | 3.9 / 4.4 | 3.4 / 2.9 |
  | model 1024 hybrid | 8.3 / 14.7 | 7.1 / 6.8 | 9.6 / 14.0 | 8.6 / 8.3 |
  | model 2048 hybrid 2 dB | 9.3 / 8.0 | 3.7 / 3.6 | 8.9 / 9.4 | 6.2 / 5.6 |

  The phase rebuild itself is clean at 2048. The model's partials sit ~9 Hz off and drift slowly, which reads as a
  chorus or phaser now that they are no longer buried in noise.
- **Playback fixes tried, none moved it:**
  - Causal smoothing of the phase advance at 0.5, 0.75 and 0.9 left the offset and warble unchanged (reverted).
  - Parabolic peak frequency (`_peak_freq=1`) and fully locked phase made no difference either.
- **The decoder's magnitudes are not jittery** (`experiments/tonal/magdiag.py` on `eval_passages --dump-mag`). They are
  steadier than the original's (frame-to-frame jitter 1.3 vs 2.4 dB on p00), and the anchor peak hops less (12% vs 18%).
  So the error is where the decoder puts its peaks, i.e. the frequency of the partials, not frame-to-frame noise.
- **Conclusion:** no cheap playback fix. The fix belongs in training, with a loss that sees peak frequency. A log-L1 on
  23 Hz bins barely penalises a peak half a bin off.
- **Ear check on labelled probes (user):** only the 2048 model sounds phasy. Slow drift (even at 20 Hz), fast warble,
  vertical phase loss and the flanger all sound different, and the phase rebuild on the original's magnitudes is not phasy.
  So the pitch-drift diagnosis above is wrong. Next, the same decoder magnitudes played with the original's phase,
  random phase, hybrid 8/1 dB and fully locked, to split magnitudes from phase
  (https://claude.ai/code/artifact/28fd6ca0-1315-4de4-a5e8-d6a7210824b9).

### 2026-10-24 evening: phasiness is in the magnitudes; first fixes (user away 19:40–22:10)

- **User's ratings on the same decoder magnitudes under different phase:**
  - Original's phase: "a bit better, still phasy".
  - Random phase: noisy, unrecognisable.
  - Hybrid: 8 dB is phasy but clearly better than 1 dB; fully locked is very phasy.
  - The original's magnitudes through our phase are best.
  - So the cause is in the magnitudes, and phase locking amplifies it.
- **Decoder magnitudes are too smooth in time where it matters.** Frame-to-frame jitter (RMS of the 2nd difference of
  log magnitude, loud bins) on passages 1 and 3 is about half the original's in every band (p00: 1.3 vs 2.4 dB). On
  passages 2 and 4 the decoder already matches or exceeds the original. A fixed playback rule can't fit both.
  `texture.py` on output audio doesn't separate the clips (phase artefacts add fluctuation back), so I'm using the
  magnitude jitter (`magdiag.py`) instead.
- **Probes for the ear** (`smooth_probe.py`, `reinject.py`):
  - The original's magnitudes smoothed over 3 frames, which matches the decoder's jitter (1.48 dB), and over 5 frames.
  - Decoder magnitudes plus 1.1 dB of one-pole (0.5) log-normal fluctuation, at the 2 dB and 8 dB thresholds.
- **`StftSynth.tex_loss_weight`** (off by default): L1 between each loud bin's mean |Δt log magnitude|, prediction vs
  target.
- **Short tests, 45 min from 2048 e213, LR reset 1e-6 → 1e-4** (`queue_phasy.sh`). The table shows decoder jitter
  p00/p01/p02 (orig 2.40/0.65/2.47), tonal20 at 2 dB for p00/p02, then env20, hf20 and floor:

  | run | jitter | tonal20 | env20 | hf20 | floor |
  |---|---|---|---|---|---|
  | before (e213) | 1.32/0.86/1.61 | 4.20/4.77 | 3.06 | 3.15 | 0.97 |
  | A control | 1.30/0.81/1.55 | 4.38/4.41 | 2.98 | 3.25 | 1.32 |
  | B texture 1.0 | 2.73/1.26/2.33 | 5.91/5.71 | 3.42 | 4.52 | 0.91 |
  | C adversarial 0.1 | 1.46/0.86/1.73 | 4.58/4.06 | 3.01 | 3.04 | 1.46 |

  - Only B moves the jitter. It overshoots p00 and p01, and it costs tonal20 and hf20.
  - I started weights 0.3 and 0.5 (`queue_phasy2.sh`, 21:20–22:05), scored by `after_phasy2.sh`.
  - Listening page: https://claude.ai/code/artifact/28fd6ca0-1315-4de4-a5e8-d6a7210824b9

### Phasiness: texture-loss weights 0.3 / 0.5 (2026-10-24, 22:05)

Same 45-min fine-tune from e213 as A/B/C, tex_loss_weight 0.3 and 0.5. Decoder jitter p00/p01/p02/p03 (orig 2.40/0.65/2.47/1.66),
tonal20 p00/p02 at 2 dB, env20, hf20, floor:

| run | jitter | tonal20 | env20 | hf20 | floor |
|---|---|---|---|---|---|
| e213 | 1.32/0.86/1.61/1.90 | 4.20/4.77 | 3.06 | 3.15 | 0.97 |
| A control | 1.30/0.81/1.55/- | 4.38/4.41 | 2.98 | 3.25 | 1.32 |
| tex 0.3 | 1.97/1.12/1.91/2.01 | 3.97/4.92 | 2.96 | 3.20 | 1.15 |
| tex 0.5 | 2.49/1.20/2.06/2.05 | 4.94/4.82 | 3.11 | 3.60 | 0.90 |
| tex 1.0 (B) | 2.73/1.26/2.33/- | 5.91/5.71 | 3.42 | 4.52 | 0.91 |

Jitter scales with the weight; 0.3 recovers about 60% of the p00 deficit at no cost in tonal20/env20/hf20; 0.5 reaches the
original on p00 at a hf20 cost. p01 (the smooth passage) roughens with any weight (0.86 -> 1.1-1.2 vs orig 0.65): the loss
matches the batch average texture, not per passage. Clips (t2, t8) on the labelled page v5; awaiting the user's ear.

### Phasiness: ear says texture loss not enough; new suspect = partials smeared in frequency (2026-10-24, 23:00)

User: smoothed original (sm3) "a bit phasy but not the level" of the 2048 model; texture 0.5 at 8 dB "still doesn't
solve it, and introduces noisy artefacts", though it removed some phasiness. So time smoothness is only part of it.

peakshape.py (local maxima within 30 dB of the frame max; median -6 dB width, contrast to the deepest bin within +-8):

| passage | ear | width orig -> e213 (tex 0.5) | contrast orig -> e213 (tex 0.5), dB |
|---|---|---|---|
| p00 | phasy | 3 -> 4 (6) | 23.1 -> 13.0 (11.7) |
| p01 | fine | 2 -> 2 | 47.0 -> 40.2 |
| p02 | phasy | 3 -> 8 (8) | 23.3 -> 11.5 (12.4) |
| p03 | fine | 2 -> 2 | 54.0 -> 50.6 |

The first measure that separates the phasy passages from the fine ones: on p00/p02 the decoder's partials are wider and
the valleys between them half as deep (regression to the mean in frequency, closely spaced low partials). The texture
loss leaves it (or widens p00). Probes (sharpen_probe.py): blur0.8_t8 = original power-smoothed over 0.8 bins (contrast
13/14 dB, matches the decoder); sharp2_t2 = e213 mags with valleys expanded x2 below the +-8-bin max (contrast 27/28 dB on
p00/p02). Compare page (original, 1024, 2048 e213 t2, texture 0.5 t8, blur, sharp):
https://claude.ai/code/artifact/722ca2e2-0fdb-41f1-8108-8ca589ff877e

### "Phasy" redefined by the user: "heavy synthetic block" vs the original's "a bit more airy" (2026-10-24, 23:15)

Blur (0.8 bins) "just sounds more noisy", not like the model; so frequency smearing is not it either. User's own words:
the 2048 model "sounds like a heavy synthetic block as compared to the original drone that is a bit more airy".
Both mono (not stereo width). Per octave, e213 t2 vs original (p00 / p02): above 2 kHz -2.0/-3.7/-4.7 dB on p00
(-1.5/-0.7/-2.3 on p02); within-band spectral flatness at 60-125 Hz 0.31 vs 0.75 (p00), 0.56 vs 0.70 (p02): the
original's low drone is noise-like narrowband, the model's is cleaner tones. airy_probe.py splices at 500 Hz
(lo_orig, hi_orig) and an oracle EQ to the original's long-term spectrum (eq), all at 2 dB; on the compare page v3.
User: only hi_orig (model < 500 Hz, original above) is "a clear improvement"; lo_orig and eq are not. So the heaviness
is above 500 Hz and not static balance. airy_probe2.py, all keeping the model below 500 Hz: mid_orig (original at
500-2000 only), top_orig (original above 2 kHz only), env_orig (original's third-octave band levels per frame on the
model's fine structure), fine_orig (the model's band levels on the original's fine structure). Compare page v4.
User: the range is 2 kHz+ (top_orig) and the property is the fine detail (fine_orig), not the band levels over time.
finestats.py on the magnitudes, 2-16 kHz, normalised by the third-octave band level (orig / e213 mags): p00 spread 7.5 /
4.1 dB, frame corr 0.83 / 0.99, bin corr 0.53 / 0.77; p02 6.0 / 2.4, 0.72 / 0.98, 0.36 / 0.76; p01, p03 (fine, tonal up
there) close. The decoder's detail above 2 kHz is a frozen, smooth mean. Long-term spectrum, broadband modulation and
envelope kurtosis do not separate airy from heavy. On the rendered audio the random phase restores spread and frame
correlation, but the neighbouring-bin correlation stays low: p00 original 0.53, fine_orig (airy) 0.51, e213 0.40,
env_orig (heavy) 0.41; p02 0.36 / 0.35 / 0.33 / 0.33 (small). Random phase per frame over 8 overlapping frames is
finer-grained than real noise.
noise_detail.py: the bins hybrid would randomise, above 2 kHz, take the complex STFT of real white noise (unit RMS)
times the decoder's magnitude and median_gain; level unchanged. Output bin corr 0.57 / 0.49 (overshoots), spread
9.0 / 7.3. Compare page v5: original, e213, fine_orig (target), noise detail; all four passages.
User: noise_detail "didn't change much"; asks whether the loss is too flat / the lows take over training. Loss split on
e213 vs the original (dumped mags, per band; the aux loss is log-L1 with mag_eps 1e-5 + spectral convergence, plus
MRSTFT on the audio): spectral convergence is 64 / 87% from 0-500 Hz on p00 / p02, 3 / 0.2% from 2-8 kHz, 0% above;
and 15 / 55% of the 2-8 kHz target bins sit under mag_eps (69 / 92% under 10x), 96-100% above 8 kHz. So the log-L1
term, the only one that weights the highs, is floored there: their detail costs it nothing. Decoder output (2 sigmoid^2.3
+ 1e-18) can go far lower, so the floor is the loss's alone. Short tests launched 23:30 (45 min from e213, LR 1e-4,
PLANC held): _eps6, _eps7 (mag_eps 1e-6 / 1e-7, nothing else changed); scored by after_eps.sh incl. finestats.
Result (00:15): mag_eps 1e-6 / 1e-7 change nothing above 2 kHz. finestats p00 / p02 (orig 7.5 / 6.0 dB spread, frame
corr 0.83 / 0.72, peaks 4.9 / 2.9%): eps6 4.0 / 2.2, 0.99 / 0.98, 2.1 / 0.1%; eps7 3.8 / 2.1, 0.99 / 0.99, 2.1 / 0.1%;
and the earlier ftc / adv / tex runs are the same (3.6-4.4 / 2.4-2.5, 0.96-0.99, 2.0-2.4 / 0.1-0.2%). tonal20 eps6 t2
4.00 / 4.33 (e213 4.20 / 4.77), hf20 3.25, floor 1.02 - no harm, no gain. So the loss floor and band weighting are not
what keeps the detail frozen: whatever the loss, the decoder plays the same high-band pattern every frame. Reading: the
per-frame detail above 2 kHz (narrow peaks the original has and the model lacks: 2.9% vs 0.1% on p02) is not
predictable from what the decoder is given (loudness, centroid, 2 latents), so any per-bin regression loss returns its
average; random detail (noise_detail.py) is not the right kind either.
User: "shouldn't we just weight the stft bins in the stft loss?" Weighting a per-bin loss changes the decoder's answer
only if the lows crowd the highs out of its capacity; if the detail is unpredictable from its inputs, the per-bin
optimum is the average at any weight. Cheap to settle: StftSynth gains hf_boost / hf_hz (bins above hf_hz weigh more in
both aux terms, renormalised; off by default) and sc_whiten (spectral convergence on the spectrum divided by the
target's long-term level, smoothed over 17 bins, floored 60 dB under its maximum; off by default). Scripts. Short tests
from e213, 45 min, launched 02:24: _hfw4 (hf_boost 4) and _scw (sc_whiten 1); scored by after_hfw.sh.
User (going to sleep): next test is many latents, for a clear answer. drone_sampled_stft_sharp2048_lat128 and _lat16:
the 2048 recipe from scratch (the e213 control was the same recipe throughout: 2048q, 2048q_c, 2048), latents 2 ->
128 / 16, stopped at 213 epochs (4 h cap). Smoke test (4 min, 3 epochs, shared GPU): trains, val_loss 1.67, encoder head
256 = 2 x 128. Queued behind the hfw tests (queue_lat.sh), scored by after_lat.sh (t2, t8, mags, finestats).
Result (02:10 CET; the clocks went back at 03:00 CEST): _hfw4 changes nothing (finestats p00 / p02: spread 4.3 / 2.4 dB,
frame corr 0.99 / 0.98, peaks 2.3 / 0.2%; tonal20 t2 4.04 / 4.66, hf20 3.13). _scw went silent (tonal20 20, mags NaN): a
muted batch (RandomMute) has zero level and the whitened SC divided by it. Fixed in StftSynth: level floored at -80 dB
and the weights normalised to mean 1, so a muted batch gives exactly the plain SC (checked: 9.432 vs 9.446 muted, 2.526
vs 2.527 noise; e213 p00 / p02 0.473 / 0.336 vs 0.618 / 0.480; scripts). Rerun _scw2 queued after the latent runs
(queue_scw2.sh, scores into ~/stft_scw2.log).
Latent runs: ~33 epochs/h each side by side, so the 4 h cap stops them near epoch 130; compare with the control's own
e129 checkpoint (stft_drone_sampled_stft_sharp2048/e129.ckpt) as well as e213.

### 2026-10-25 06:15 CET — heavy-vs-airy: 128 latents don't free the detail
- lat128 / lat16 (from scratch, 213 epochs, done 05:33). All latents active (experiments/tonal/active_latents.py: KL 5.6-7.6
  nats per dim per frame, total 12 / 118 / 670 nats/frame for 2 / 16 / 128), so the decoder really gets 64x the information.
- finestats above 2 kHz, p00 / p02, lat128 vs 2-latent e213: frame corr 0.99/0.98 vs 0.99/0.98 (orig 0.83/0.72), spread
  3.8/2.4 vs ~4/2.3 dB (orig 7.5/6.0), peaks 2.4/0.2 vs ~2.2/0.2% (orig 4.9/2.9). lat16 the same. Unchanged.
- tonal20 t2 p00-p03: lat128 3.59 0.23 3.71 0.06, lat16 3.70 0.12 3.29 0.04 (e130 control 4.42 0.54 4.50 0.14): somewhat
  better peaks and envelopes (env20 2.57 vs 3.49), the fine detail not.
- Reading: not a latent-count bottleneck. Caveat: the encoder sees a torchaudio MelSpectrogram (n_fft 400, ~9 ms, linear
  power + LayerNorm), where the 2-8 kHz band of the drone is numerically tiny and far coarser than the 23 Hz bins: the
  detail may simply not reach the encoder. Otherwise it is the deterministic decoder averaging (regression to the mean).
- Page: Phasiness Check v6 (orig, 2, 16, 128 latents). scw2 (whitened SC) training since 05:34.
- 06:20 scw2 (whitened SC, fixed, 45 min from e213): trains cleanly, but the detail above 2 kHz is unchanged (p00/p02 frame corr
  0.99/0.99, spread 3.9/2.3 dB, peaks 2.3/0.1%); tonal20 t2 4.59 0.31 4.57 0.30, worse on p03; buzz 2-4 kHz +7.9 dB. Drop it.
  PLANC restarted 06:20.

### 2026-10-25 09:50 CET — heavy-vs-airy: encoder input test
- Hypothesis left after lat128: the encoder never sees the detail. Its input is torchaudio MelSpectrogram (n_fft 400,
  linear power, LayerNorm): on the drone everything above 2 kHz is numerically tiny and far coarser than the 23 Hz bins.
- New `model.encoder_input` (VariationalEncoder input_kind): 'mel' (default, bit-identical to before, old checkpoints
  load), 'logmel' (log mel, n_fft 2048, hop 256) or 'logstft' (log |STFT| of all 1025 bins). VariationalEncoder.spectrum()
  is shared with cli/export.py's streaming encode(); export's encoder context grows to the 2048 window.
- Smoke (2 epochs each): both train, passages finite and non-silent; both export (--no_prior) and stream like nn~
  (stream_test, buffers 512-4096: logmel 3.7+9.4%, logstft 9.3+10.7% of real time at 512, output finite).
- Full runs: enclogmel / enclogstft (lat16 recipe, 16 latents, from scratch, 130 epochs) since 09:51, queue_enc.sh
  scores them against lat16 e129 (~/stft_enc.log).
- 11:52 enclogmel / enclogstft done (130 epochs). The encoder sees the detail now, all 16 latents active (KL 119 / 94
  nats/frame), and the detail above 2 kHz is still frozen: p00/p02 frame corr 1.00/0.99 (lat16 e130 0.99/0.98, orig
  0.83/0.72), spread 4.0/2.4 and 4.2/2.5 dB (orig 7.5/6.0), peaks 2.3/0.3 and 3.0/0.2% (orig 4.9/2.9). tonal20 t2 better
  on p02: logmel 3.29 0.18 2.40 0.07, logstft 3.52 0.43 2.50 0.06 (lat16 3.70 0.12 3.29 0.04).
- So neither the latent count nor what the encoder sees: the decoder averages the detail. Reference for "how structured
  is the original": white noise through the same STFT gives spread 5.5 dB, frame corr 0.67, bin corr 0.30, peaks 1.6%;
  the original (p00 7.5 / 0.83 / 0.53 / 4.9%) is sharper, peakier and steadier than noise: drifting high partials. This
  is why STFT-noise detail (noise_detail.py) didn't help by ear while the original's detail (fine_orig) did.
- Next (12:32): a discriminator on the detail (ddsp/losses/mag_detail_disc.py, model.mag_adv, off by default): the
  predicted 2-8 kHz magnitudes minus their local level (+-8 bins), 2D conv, hinge + feature matching, its own update
  each step through the D optimizer. Short tests from e213, 15 min: madv1 (gen 0.1, fm 0.5), madv2 (gen 0.5, fm 2.0).
- 12:48 madv short tests done (scored ~13:10; I missed it until 19:28, my waiter grepped for progress lines that
  SYNTH_NO_PBAR never prints). The first thing that moves the detail. p00/p02 vs e213 (orig):
  | | spread dB | frame corr | peaks % | tonal20 t2 p00-p03 | hf20 |
  | e213 | ~4 / 2.3 | 0.99 / 0.98 | 2.2 / 0.2 | 4.42 0.54 4.50 0.14 (e130) | 3.28 |
  | madv1 (0.1, fm 0.5) | 8.5 / 9.2 (7.5 / 6.0) | 0.95 / 0.96 (0.83 / 0.72) | 3.1 / 2.8 (4.9 / 2.9) | 5.15 0.39 4.22 0.19 | 6.68 |
  | madv2 (0.5, fm 2.0) | 11.4 / 11.3 | 0.91 / 0.92 | 4.6 / 4.5 | 9.24 6.88 5.67 0.89 | 13.10 |
  madv1 overshoots the spread (valleys too deep) and doubles hf20; madv2 breaks the sound (p01 tonal 6.88). Page v7.
- 19:35 next: madv05l (gen 0.05, fm 0.5) and madv1l (0.1, fm 0.5), 45 min each from e213.
- 19:45 User on madv (page v7): "it's not good at all, it just adds a modulated high frequency signal to the mix, it
  doesn't have much to do with the reconstructed audio". An unconditional detail D invents texture. madv05l / madv1l
  stopped at ~19:40 (PLANC restarted). Direction dropped.
- Harmonic check (librosa pyin, 30-600 Hz): p00 / p02, the heavy passages, are unpitched (voiced 0% / 1%), so their
  high partials are not harmonics of a fundamental; an f0 input would not help there.
- CORRECTION: finestats on the rendered audio (not the decoder's magnitudes), 2-8 kHz... 2-16 kHz:
  | | p00 spread / frame / bin / peaks | p02 |
  | orig | 7.5 / 0.83 / 0.53 / 4.9% | 6.0 / 0.72 / 0.36 / 2.9% |
  | e213 final_t2 | 7.0 / 0.83 / 0.40 / 4.5% | 6.1 / 0.75 / 0.33 / 2.8% |
  | factory model | 6.5 / 0.77 / 0.42 / 3.3% | 5.8 / 0.71 / 0.34 / 2.3% |
  | fine_orig (airy) | 7.8 / 0.83 / 0.51 / 5.0% | 6.4 / 0.74 / 0.35 / 3.3% |
  Playback's random phase restores the statistics; only p00's bin corr separates heavy from airy, p02 nothing. The
  "frozen detail" on the magnitudes that steered lat / enc / madv is not what is heard. Stop steering by it.
- Page v8: original, e213, factory model, splice (e213 < 2 kHz, factory above; experiments/tonal/splice_factory.py).
- 20:10 User: "none of it sounds good but still our stft model is best if I needed to choose" (factory / splice out).
- airy_features.py: features on the rendered audio, 2-8 kHz, against the user's verdicts (airy: orig, ref, hi_orig,
  top_orig, fine_orig; heavy: e213, eq, lo_orig, mid_orig, env_orig, noise). Only comod separates on both passages:
  neighbouring 1/6-octave band envelopes, correlation at 2-32 Hz. p00 airy -0.07..0.12, heavy 0.47..0.56; p02 airy
  -0.17..0.07, heavy 0.17..0.37. The model's high band moves as one block, the original's narrow regions independently
  (the user's word: "block"). Caveats: e213 is also comodulated on p01/p03 (0.33/0.30), which the user calls fine;
  madv1 (rejected) has p00 comod 0.10. Across models: lat16/128, enclogstft, scw2 0.16-0.58, factory 0.13-0.46.
- shimmer_probe.py: e213 mags x a random log-gain field above 2 kHz (1/6-octave smooth, 2-32 Hz), band levels restored.
  s2 (2 dB): p00-p03 comod 0.05 0.19 -0.02 0.15, mod_mid 21.5 21.9 22.5 24.3; s3: -0.08 0.09 -0.14 0.07, mod_mid
  23.8 23.9 24.3 25.5 (orig comod 0.04 0.05 0.07 0.07, mod_mid 23.7 21.3 22.7 26.2). Page v9: orig, e213, s2, s3.
- 20:20 User on shimmer: "doesn't sound airier at all". Comod ruled out. User: "think stronger about it."
- Detail stability (decoder vs original, normalised detail 2-8 kHz): the share of the original's detail that is a fixed
  pattern (time mean) is 61 / 69% on p01 / p03 (the fine passages; model matches it, corr 0.82 / 0.80) but 40 / 16% on
  p00 / p02 (p02 renews within 50 ms: lag corr 0.26); the model plays the time mean there (corr 0.82 / 0.67 with it, 0.57
  / 0.29 with the original). This is why passages 2 / 4 are fine and 1 / 3 heavy.
- Spectrograms (scratchpad spec_p00/p02.png): the model (and the noise probe, more so) lays a dense comb of thin steady
  lines over 2-8 kHz where the original is diffuse noise (p02) or diffuse noise plus a few pulsing partials (p00).
- combdepth.py (rendered audio, 2 s time-mean spectrum minus local mean, 2-8 kHz): p02 airy 2.30-2.45 dB, heavy
  2.98-8.35 (shimmer 2.98, noise 5.58, madv1 8.35): separates every judged clip. p00 overlaps (real partials dominate).
  e213 with fully random phase: p02 1.67, so the comb is made at playback: hybrid at 2 dB locks the decoder's small
  static ripples above 2 kHz into steady sinusoids.
- StftSynth tonal_hi_db / tonal_hi_hz (off by default, scriptable, settable as _tonal_hi): above 2 kHz only peaks that
  far above their surround lock. tonal_hi_probe.py from e213 mags (comb p00-p03; orig 5.63 11.84 2.30 8.82):
  2 dB 5.65 12.47 3.40 9.11 (= e213) | 4 dB 5.23 12.40 2.13 9.03 | 6 dB 4.92 12.33 1.73 8.90 | 10 dB 4.27 12.16 1.69 8.68.
  6 dB raises p02's 2-8 kHz level 1.2 dB (more random-phase gain); the page clips are level-matched to e213 above 2 kHz.
  Page v11: orig, e213, 4 dB, 6 dB.

### 2026-10-25 20:45 CET — restart: reproduce the failure first (user: "something inherently misguided about seeking
### the over 2 kHz fixes ... forget airy, phasy, blocky, heavy ... passage 1 and 3 are not sounding good at all ... I
### want to hear something you generated to reproduce this problem")
- tonal_hi (4 / 6 dB): "useless". The whole 2 kHz line of work is dropped.
- Full-band log spectrograms (results/full_spec.png): p00 / p02 originals are stacks of steady partials from ~50 Hz
  with most energy at 62-1000 Hz; the model smears the low partials into a noisy band, a few lines survive, p02's 60 Hz
  comes and goes. p01 / p03 carry their energy in a few separated partials at 500-2000 Hz, which the model gets right.
- partials.py (rendered audio, 8192-point, per octave: energy share / % of it in partial bins):
  p00 orig 250-500 32% / 91, model 65 (oracle = original mags through our phase 79); p02 orig 125-250 37% / 94, model 56
  (oracle 74); p01 / p03 energy at 500-2000 Hz, 100% partials in orig, model and oracle. (The 2 kHz+ bands hold 0-2% of
  p00 / p02's energy.)
- condmean_probe.py: the original, each frame replaced by the mean power of the 32 frames of the same passage with the
  nearest decoder inputs (log rms, centroid, e213 latent means), hybrid 2 dB. No model involved. p00 250-500 66% (model
  65), p02 125-250 65% (model 56); p01 / p03 ~100% like the model. Spectrograms (results/condmean_spec.png) look like the
  model's on p00 / p02 (smeared low partials, intermittent 60 Hz on p02). Reading: on p00 / p02 the low partials'
  fine structure changes in ways the decoder's inputs don't determine, so any regression outputs a blur, and the
  playback turns a blurred spectrum into noise. Page v12: original, model, reproduction. Awaiting the ear.
- 21:10 User on the reproduction: "yeah this is roughly correct". The failure is reproduced without the model.
- Mechanism (results: low_zoom / p00_zoom spectrograms; spacing from a 32768-point time-mean spectrum, partials within
  40 dB of the loudest): energy-weighted median gap between neighbouring partials p00 12 Hz, p02 13 Hz vs p01 34, p03 31;
  energy in partials < 23 Hz from a neighbour p00 75%, p02 91% vs p01 31%, p03 11%. p00 has pairs 2-3 Hz apart
  (139.2/141.4, 224.1/226.3, 131.1/134.0), pulsing. The 2048 analysis (23 Hz bins, Hann lobe +-47 Hz) leaves these
  unresolved: their bins beat, the decoder's inputs can't predict the beating, so it (or any regression) outputs the
  average, and the playback renders an averaged cluster as noise.
- Resolution test, model-free (condmean_probe.py K=32 same N; and the oracle = original mags through hybrid at N), share
  of the main octave's energy in partial bins (partials.py):
  | | 2048 | 4096 | 8192 | orig |
  | p02 125-250 oracle / repro | 74 / 65 | 92 / 94 | 96 / 96 | 94 |
  | p00 250-500 oracle / repro | 79 / 66 | 87 / 64 | 92 / 85 | 91 |
  | p00 125-250 repro | 92 | 66 | 51 | 88 |   (the 2-3 Hz pairs: 185/196 Hz smear at 8192)
  p01 / p03 ~100% throughout. Hybrid level falls with N (repro -0.7 / -1.8 / -3.9 dB on p00): gain calibrated for 2048.
- Measure caveat: partials.py (energy-weighted) disagrees with the earlier splice verdicts: lo_orig (orig < 500 Hz) scores
  as clean as ref, hi_orig like the model, while the user heard hi_orig as the improvement. The ear weighs 0.5-5 kHz far
  more than 60-250 Hz, and p00's dense partials run up to ~3 kHz; the measure needs a perceptual weighting and must be
  checked against every judged clip before use.
- Page v13: original, reproduction at 2048 / 4096 / 8192 (level-matched to the original).
- 21:40 User on the resolution ladder: "maybe it is a bit better, but it's not really fixing the problem fully".
- partial_motion.py (20 strongest partials, 16384-point, level RMS around a 4 s average / share at 1-10 Hz):
  orig p00 4.71 / 34%, p02 4.47 / 28%; model 6.41 / 45, 6.73 / 57 (jitter: unresolved neighbours leak in); oracle 8192
  5.07, 5.36 (~orig); repro 8192 2.37, 2.06 (static). Two faults: jitter at 2048, static once averaged.
- sinebank_probe.py: 461 / 269 / 199 / 139 partials (p00-p03, 65536-point peaks, carrying 89 / 61 / 94 / 79% of the
  energy). Averaged amplitudes with the true frequencies: motion still 2.42 / 2.18, so beating of close pairs is not the
  motion. Partials with their true slow amplitude (1.37 s demod), constant phase: 3.98 / 3.91 (true phase 4.03 / 3.96):
  the motion is each partial's own slow level change, not pitch. Averaging over the inputs removes 7.4 / 5.2 dB RMS of
  it on p00 / p02 (half its power below 0.12 / 0.31 Hz); p01's top partials keep theirs (6.58 vs 6.71: they follow the
  loudness).
- swell_probe.py: same sine bank + same residual (2048 conditional mean), amplitudes avg / true / random (avg x an
  independent Gaussian log-swell per partial with the removed swell's RMS and spectrum). Motion p00 / p02: avg 2.34 /
  2.08, true 4.49 / 3.96, random 4.95 / 4.51, orig 4.71 / 4.47. Page v14: original, model, static, true, random
  (level-matched to the original).
- 22:10 User on static / true / random sine banks: "actually all 3 sound good". The slow swells don't matter; the
  decoder's inputs carry enough. What any model can know (levels averaged over the inputs) sounds right when each
  partial is a sine at its own frequency. The fault is the representation: 2048 bins can't hold partials 2-30 Hz apart,
  and the playback can't rebuild them from the blur. partial_motion.py was misleading (static is fine): dropped.
- Metric. linefidelity.py (line purity) and presence.py (prominence) both failed p03, heard as fine. Per partial on
  p03 (results/lines.png): the model has both main partials (1080 / 1050 Hz, 99% of the weight) 4-5 Hz off (6-8 cents)
  and 3-6 dB low, with wide skirts; on p00 / p02 whole partials are gone (p02 131 / 147 / 175 Hz, 196 Hz 18 dB low; p00
  162 / 185 Hz) into a noise plateau. partial_deficit.py: per original partial, dB the render is short at its loudest
  within +-10 cents (cap 20), A-weighted mean:
  | | p00 | p02 | p01 | p03 |
  | model | 8.4 | 9.7 | 3.8 | 3.9 |
  | sine banks static / true / random | 0.2 / 0.3 / 1.6 | 0.4 / 0.5 / 1.1 | 0.9 / 0.9 / 3.2 | 0.4 / 0.4 / 1.3 |
  | repro 2048 / 4096 / 8192 | 8.9 / 6.7 / 6.8 | 7.0 / 1.5 / 2.4 | 0.9 / 0.8 / 1.1 | 8.6 / 0.2 / 5.5 |
  | ref 2048 / 8192 | 3.2 / 0.4 | 4.1 / 0.2 | 0.4 / 0.1 | 5.5 / 0.0 |
  | lat16 / lat128 / enclogstft | 8.0 / 8.9 / 8.0 | 9.0 / 8.7 / 9.7 | 1.9 / 2.3 / 4.2 | 3.3 / 4.2 / 5.5 |
  | madv1 / factory | 10.9 / 15.3 | 14.4 / 17.7 | 4.8 / 10.6 | 4.2 / 16.6 |
  Fine <~4 dB, bad >~7. Caveats: the +-10 cents tolerance was chosen after seeing p03; the airy-era splice verdicts
  partly disagree (top_orig 8.2 / 9.8 was heard as "airy", lo_orig 4.8 / 6.7 was not called an improvement).
- Data: drone_sampled = 34 sampled-instrument drones (organ, strings, glass, psaltery, harmonica), 79 min. Partials sit
  on A440 12-TET pitches and harmonics; the close pairs are detuned unison voices. 24 random 16 s segments: the
  partials carrying 90% of each segment's energy fall on 98 distinct 10-cent groups.
- gridbank_probe.py: the static sine bank with every partial snapped to a fixed grid (5 cents: 1834 oscillators
  30 Hz-6 kHz; 10 cents: 917); deficit 0.8 / 0.4 / 0.2 / 0.6 and 0.5 / 0.4 / 0.2 / 0.1. Page v15: original, model, exact
  sine bank, grid 10 c, grid 5 c.
- 22:30 User on the grid sine banks: "it's kinda fine but I'm pretty sure that more noisy sounds won't really work with
  this idea". split_probe.py, model-free on harbour_stft_sharp / percussion_stft_sharp passages (1024, hybrid 1.1):
  stft = the set's own averaged STFT; split = drone-style partials (65536 peaks, 1.37 s demod) as sines with the same
  averaged levels + the rest through the averaged STFT; level-matched.
  - percussion: partials take 35-48% of the energy; split smears every hit: 5 ms envelope corr 0.96-0.97 -> 0.61-0.68,
    onset corr ~0.6 -> ~0.2. Caveat: the 1.37 s analysis window is the probe's, a trained bank could move per frame,
    but its training target / loss faces the same time-frequency tension.
  - harbour: neutral on envelopes (p01 0.38 -> 0.26 the exception), and it restores the low hum the STFT path loses,
    the drone's failure again: p03 tonal % 31-62 / 125-250 / 250-500 Hz orig 37 / 41 / 51, stft 1 / 13 / 9, split 31 / 28 / 47.
  Reading: a partials component helps steady tonal content (drone, harbour hum) and hurts transients if it takes them;
  not a universal representation as built.

### 2026-10-25 23:00 CET — option 2: one universal synth, proof on drone AND percussion first (user)
- universal_fit.py, model-free: oscillators on a 10-cent grid (30 Hz-6 kHz, 917, fixed random phases, levels per frame,
  linear between) + StftSynth 1024 / 256 hybrid (median gain 1.1). Parameters fitted by Adam (600 steps, lr 0.05 cosine)
  to the original under log-L1 + SC at 32768 / 8192 / 2048 / 512 / 128 (hop n / 4). CPU, ~0.5 s a step.
- Free fit then averaged over the decoder inputs: drone p02 deficit 4.9 -> 12.7 (averaging destroys the frame-level
  coordination). Tied fit (each frame's parameters ARE the power mean over its 32 nearest-input frames, so it is the
  best a model with these inputs can do with this synth and loss): drone p02 3.8, oscillators 96% of the energy, and a
  fresh phase draw keeps the loss (0.429).
- All 8 passages, tied (universal_score.py; deficit dB / 5 ms envelope corr / onset corr):
  | drone | p00 | p01 | p02 | p03 |
  | current model | 8.4 .52 .03 | 3.8 .96 .07 | 9.7 .53 .08 | 3.9 .78 .27 |
  | universal tied | 2.1 .89 .75 | 4.3 .96 .17 | 3.1 .97 .93 | 11.1 .79 .43 |
  | percussion | p00 | p01 | p02 | p03 |
  | current model | - .96 .47 | 8.6 .97 .55 | - .97 .60 | - .96 .52 |
  | universal tied | - .98 .65 | 9.6 .97 .58 | - .96 .56 | - .96 .59 |
  Oscillators carry 98 / 24 / 97 / 30% (drone), 10 / 23 / 25 / 10% (percussion). Percussion has 0-1 steady partials
  per passage: the hits are kept at least as well as the current model. Drone p00 / p02 fixed by the metric, p01 held,
  p03 regressed: its 1050 / 1080 Hz partials stayed in the STFT part, whose hybrid playback locks tonal peaks.
- Rerun with the STFT part's tonal locking off (tonal_db 100; onsets keep coherent phase) so steady tones can only
  come from the oscillators.
- 23:30 No tonal locking in the STFT part (TONAL_DB=100), tied, all 8 (deficit / envelope / onset):
  | drone | 2.2 .91 .77 | 1.1 .96 .14 | 1.0 .95 .88 | 4.6 .66 .40 |   (current 8.4 / 3.8 / 9.7 / 3.9)
  | percussion | - .98 .78 | 7.4 .97 .60 | - .97 .56 | - .97 .64 |   (current env .96-.97, onsets .47-.60)
  Oscillators carry 100 / 78 / 100 / 82% (drone), 79 / 59 / 58 / 38% (percussion: they take the drum tones; hits stay
  sharp by the numbers). Drone p03 envelope corr dropped (.66 vs .78). Page v16: drone and percussion, original /
  current model / universal (fitted, level-matched).

### 2026-10-26 00:30 CET — the universal synth in ddsp, and what the network needs to take the oscillator path
- User on page v16 (the fitted proof): "it sounds great, I would love it if we could figure out this solution"; and
  the right question: the proof is a fit, so the challenge is whether a trained model goes the oscillator path.
- ddsp/synths/sine_bank_synth.py SineBankSynth: the proof's bank (918 oscillators, 10 cents, 30 Hz-6 kHz; equal to
  universal_fit.Bank to 2e-7 up to its cos phase), levels per frame, linear between; one rotation per oscillator per
  frame times a fixed [2K, hop] cos/sin table (two matmuls a frame). Streaming keeps phase (float64), last levels and a
  delay line: stream_delay 512 = the StftSynth 1024's latency, step onset lands 513 samples late vs offline; output is
  chunk-size invariant (8e-7); scripted streaming costs 0.9% of real time on one thread. Training draws new start
  phases per chunk. Bends map each oscillator to a source frequency as StftSynth does on bins (stretch +1 octave:
  95 -> 188 Hz); limit_components via the StftSynth's mask, now a shared function (limit_mask).
- ddsp/losses/log_sc_loss.py LogSCLoss: the proof's loss (log-L1 + SC, 32768 / 8192 / 2048 / 512 / 128, window-sum
  units, per-chunk eps, batch SC with a floor). StftSynth.aux_loss returns 0 when its weights are 0.
- configs/research_stft/{drone_sampled,percussion}_stft_univ.yaml: SineBankSynth + StftSynth 1024 hybrid, tonal_db 100,
  median gain 1.1, no magnitude loss, LogSCLoss only. experiments/stft/seed_univ.py seeds from the trained StftSynth
  model (trunk kept; oscillator rows silent, 1e-4 each; STFT rows from the old head, a 2048 head every other bin
  +3 dB for noise per bin); Adam state kept except the head; LR 1e-4; timer reset.
- Smokes, drone, 3 min (~9 epochs) on the idle GPU (experiments/stft/univ_split.py: oscillators' energy share):
  | seed | osc share p00-p03 | deficit p00-p03 |
  | STFT at its level | 0.0% all | 15.1 17.5 16.6 15.7 |
  | STFT -10 dB | 0.0% (STFT grew back +6.5 dB) | - |
  | STFT -20 dB | 0.0% | - |
  | STFT -40 dB | 24 / 3 / 3 / 48% | 10.6 16.5 15.9 8.7 |
  Every oscillator went to silence unless the STFT part started nearly silent. Why the fit worked and the network
  doesn't: where the STFT part plays a partial's energy as random-phase noise, a quieter oscillator changes the mix's
  magnitude only to second order, under phase noise; the fit moves each frame's level on its own, the network must
  learn when each oscillator plays (W h + b, zero-init) from that weak signal, and the valleys' consistent "too loud"
  wins.
- Fix, as the STFT recipe's own magnitude loss: SineBankSynth.aux_loss, a tonal loss. The oscillators alone vs the
  target, log-L1 on the target's spectral peaks (6 dB over the +-7-bin mean, within 50 dB of the frame max, 32768 and
  8192 points), each peak matched by the loudest oscillator output within +-5 cents (the grid is up to half a step
  off). Unit test: two partials, gradients push the right oscillators up; right levels 5.6 -> 0.28.
  | tonal loss, 3 min | osc share | deficit | 5 ms env corr |
  | STFT at its level | 99.8 / 88.8 / 99.9 / 99.9% | 1.4 1.2 1.0 0.1 | .38 .93 .41 .53 |
  | STFT -20 dB | 99.8 / 87.2 / 100 / 99.9% | 1.3 1.4 2.5 1.6 | .35 .92 .46 .51 |
  (current model 8.4 3.8 9.7 3.9, env .52 .96 .53 .78; the tied proof 2.2 1.1 1.0 4.6.) The partials are back after
  3 min; the slow envelope lags (100 ms corr .86-.95 vs the model's .98; level within 1 dB, 5 ms flutter as the
  original's).
- Export (--no_prior) and stream_test on the 3 min checkpoint: decode 10.2% / 6.7% / 5.1% / 4.3% of real time at
  buffers 512-4096 (one thread, + encode 2.8% at 512), finite, level within 0.01 dB of offline.
- PLANC had been idle since 2026-10-25 20:04: the madv2 queue's release() started planc_queue.sh from a
  harness-tracked shell and it died with it (machine_halls got SIGTERM at 19:29, no restart in planc_queue.log).
  release() now starts it with setsid and checks it is alive.
- 01:08 Short test: queue_univ.sh, drone and percussion seeded at the STFT's own level with the tonal loss, 20 min side
  by side, then passages, split, scores, export + stream test.
- 01:28 Short test done (20 min, ~36 epochs each; PLANC restarted 01:28 in its own session, alive). Oscillators carry
  99.9 / 91.4 / 100 / 100% (drone), 74 / 62 / 49 / 53% (percussion). universal_score.py now also prints the 100 ms
  envelope corr (deficit / 5 ms env / 100 ms env / onset):
  | drone | p00 | p01 | p02 | p03 |
  | current model | 8.4 .52 .98 .03 | 3.8 .96 .98 .07 | 9.7 .53 .98 .08 | 3.9 .78 .99 .27 |
  | univ 20 min | 0.9 .43 .95 .05 | 0.6 .93 .95 .03 | 1.1 .44 .96 .05 | 1.0 .50 .95 .03 |
  | percussion | | | | |
  | current model | - .96 1.00 .47 | 8.6 .97 1.00 .55 | - .97 .99 .60 | - .96 .99 .52 |
  | univ 20 min | - .95 .99 .54 | 0.0 .96 1.00 .56 | - .96 1.00 .55 | - .95 .99 .52 |
  Export + stream test pass for both (decode 10.5% of real time at 512, finite). Stage 1 status: drone deficit passes;
  drone 100 ms envelope fails (0.95-0.96 vs 0.98-0.99, criterion within 0.03); percussion 5 ms envelope 0.01 under on
  every passage, onsets p02 .55 vs .60.
- Envelope diagnosis (drone, 20 min): checkpoints at 5 / 11 / 20 min give 100 ms corr .90-.96 / .94-.97 / .95-.96, a
  plateau. Re-rendering the same levels with 4 oscillator phase seeds: corr .94-.97, 1 s-detrended wobble 0.6-1.7 dB
  as the original's, so not beating. No lag (best lag 0-40 ms), level slope 0.88-1.12, range as the original's: the
  level trajectory is simply less tightly tracked. Nothing in the loss looks at 20-100 ms band envelopes directly.
- 01:41 queue_cont.sh (continue_from.py: the 20 min checkpoints, timer reset): EnvelopeLoss (20 / 100 ms band
  envelopes, the criterion's own scale) added to LogSCLoss: drone 0.1 (_env) and 0.3 (_env3), percussion 0.1 (_env);
  20 min side by side. Page v18: the 20 min trained models replace the fitted proof (level-matched +0.6 to +1.8 dB).
- 02:05 EnvelopeLoss continuations (20 min each; deficit / 5 ms / 100 ms / onset):
  | drone | p00 | p01 | p02 | p03 |
  | current model | 8.4 .52 .98 .03 | 3.8 .96 .98 .07 | 9.7 .53 .98 .08 | 3.9 .78 .99 .27 |
  | _env (0.1) | 1.1 .42 .92 .06 | 0.7 .94 .96 .01 | 0.8 .45 .98 .05 | 0.0 .47 .97 .03 |
  | _env3 (0.3) | 0.9 .43 .96 .05 | 0.8 .96 .98 .02 | 1.0 .48 .98 .06 | 0.0 .45 .97 .01 |
  | percussion | | | | |
  | current model | - .96 1.00 .47 | 8.6 .97 1.00 .55 | - .97 .99 .60 | - .96 .99 .52 |
  | _env (0.1) | - .97 1.00 .62 | 0.0 .97 1.00 .55 | - .97 1.00 .60 | - .96 .99 .55 |
  Both pass the Stage 1 numbers: drone _env3 (100 ms within 0.02), percussion _env (5 ms env and onsets >= the model
  on every passage). Oscillators: drone 84-100%, percussion 70-95%. The drone's 5 ms envelope corr (.43-.48 on
  p00 / p02 / p03 vs the model's .52 / .53 / .78) is not a criterion but stays open.
- experiments/tonal/tonal_excess.py (new; not yet checked by ear): render peaks above the original's level within
  +-10 cents, 8192-point frames, energy-weighted dB, all frames / quiet frames (tails). Percussion: model 0.6 / 0.4 /
  1.5 / 1.6, univ 20 min 0.7 / 0.2 / 0.3 / 0.6, _env 0.5 / 0.7 / 0.4 / 0.3 (tails 0.4-1.4 vs the model's 0.7-2.2):
  no added ringing by this measure. Drone _env3 2.6 / 1.3 / 1.1 / 1.0 vs the model's 2.8 / 0.9 / 2.7 / 0.8.
- 02:11 Long runs (queue_cont.sh): drone_sampled_stft_univ_long (from _env3, EnvelopeLoss 0.3) and
  percussion_stft_univ_long (from _env, 0.1), 2 h side by side, checkpoints every 5 epochs. Page v19: the passing
  short-test models.
- The proof's drone 5 ms envelope corr (.91 / .95 on p00 / p02) re-rendered from its tied levels with fresh
  oscillator phases (Bank seeds 1-3): .38-.39 / .41-.44, the trained model's range (.43 / .48). The fit had matched the
  original's beating with the phases it was fitted with; no model gets those at runtime. On the dense drones the 5 ms
  envelope corr measures beating phase, not a fault; p03 (.45 vs the model's .78, less dense) stays open.
- Next set prepared: configs/research_stft/harbour_stft_univ.yaml (seed from harbour_stft_sharp, tonal loss + EnvelopeLoss
  0.3 from the start, 20 min); universal_score.py knows harbour (current model deficit 9.9 / 10.4 / 9.7 / 15.9 dB, 100 ms
  env .92 / .91 / .98 / .98). queue_univ.sh generalised (harbour seed, EXPORT=1 eval_univ.sh per run); after.sh starts it
  when the long runs have scored.
- 02:21-02:35 three CPU passage evals (all threads) next to the long runs stalled training (5 epochs in 15 min vs 5 per
  3 min): curve_univ.sh (learning curve of a run's checkpoints) now runs one job at 2 threads, which keeps the 3 min
  pace. Also: these logs have no Epoch lines (SYNTH_NO_PBAR), time progress from checkpoint mtimes.
- Long runs so far (to e304 / e234): drone deficit 0.0-1.9 everywhere, 100 ms env p00 swings .92-.95 between
  checkpoints (p01-p03 .96-.99); percussion passes at every checkpoint (5 ms .96-.97, onsets .51-.62).
- Streaming decode cost split (eager, buffer 512, 1 thread): oscillators 1.3%, StftSynth 3.7%, decoder 5.5%.
- After the long runs (after.sh -> queue_cont.sh, which can now also seed: RUN=seed:SRC.ckpt): harbour_stft_univ
  (seeded) and drone_sampled_stft_univ_env10 (EnvelopeLoss 1.0, from the long run), 20 min side by side.
- 04:12 Long runs done (2 h, to e456 / e396); every 5th-epoch checkpoint scored (curve_univ.sh). Last checkpoints:
  drone 0.9 .43 .95 .07 | 0.3 .96 .99 .01 | 1.2 .41 .98 .04 | 0.0 .53 .98 .06 (passes); percussion
  - .97 1.00 .60 | 0.0 .97 1.00 .55 | - .97 1.00 .59 | - .96 1.00 .55 (p02 onsets .59 vs .60, misses by .01).
  The checkpoint-to-checkpoint spread (drone p00 100 ms .93-.96, percussion onsets +-.03) is as large as the margins.
- Stage 1 picks (every measured criterion passes):
  | drone e449 | 1.2 .43 .96 .06 | 0.4 .96 .99 .01 | 2.0 .44 .98 .05 | 0.0 .53 .98 .06 |  (model .98 .98 .98 .99 at 100 ms)
  | percussion e394 | - .97 1.00 .59 | 0.0 .97 1.00 .56 | - .97 1.00 .60 | - .96 .99 .54 |  (model 5 ms .96 .97 .97 .96, onsets .47 .55 .60 .52)
  Exports (cli.export --no_prior, experiments/stft/results/*_univ_long/*_e449.ts / _e394.ts) stream like nn~: decode
  12.7-12.9% / 8.0-8.2% / 5.8-5.9% / 4.7-4.9% of real time at 512-4096 (1 thread, with two trainings running), finite.
  Tonal excess: percussion e394 0.6 / 0.4 / 0.3 / 0.3 dB (model 0.6 / 0.4 / 1.5 / 1.6), drone e449 2.1 / 1.2 / 0.9 /
  0.8 (model 2.8 / 0.9 / 2.7 / 0.8). Page v20: these two checkpoints, level-matched. Ear pending.
- 04:13 Stage 2 started: harbour_stft_univ (seeded) and drone_sampled_stft_univ_env10 (EnvelopeLoss 1.0), 20 min.
- 04:35 Stage 2 short tests (20 min):
  | drone _env10 (EnvelopeLoss 1.0) | 1.2 .43 .96 .06 | 0.4 .96 .99 .01 | 1.7 .41 .98 .03 | 0.0 .56 .98 .07 |  no gain over 0.3: keep 0.3
  | harbour current model | 9.9 .64 .92 .21 | 10.4 .46 .91 .08 | 9.7 .80 .98 .14 | 15.9 .69 .98 .08 |
  | harbour_stft_univ | 0.0 .59 .92 .11 | 3.0 .43 .94 .12 | 4.3 .68 .97 .09 | 0.7 .70 .99 .08 |
  Harbour: partials / hum back (deficit 0.0-4.3 vs 9.7-15.9), 100 ms envelope as good, tonal excess lower (2.1-4.1 vs
  4.6-6.7 dB); 5 ms envelope lower on p00-p02 and p00 onsets .11 vs .21; 5 ms flutter amount as the original's
  (random fine envelope, as on the drone). Oscillators 40 / 99 / 95 / 100%: they take harbour's water noise.
- SineBankSynth tonal_median (new, default off): tonal-loss peaks judged against the +-7-bin median. Peaks per frame
  (32768 / 8192 points): pure tone 1 / 1 in every mode; white noise 41 / 8 at the default (6 dB over the mean), 20 / 3 at
  median 10 dB, 1 / 0 at median 15 dB, with the tone still caught.
- 04:36 harbour_stft_univ_med (fresh seed, median 15 dB) vs harbour_stft_univ_cont (the plain run + 20 min), 20 min.
- 05:00 Harbour A/B (20 min): _med (median 15 dB peaks, fresh) 0.0 .59 .92 .12 | 2.6 .42 .91 .12 | 1.5 .71 .96 .09 |
  0.4 .70 .99 .09; _cont (plain + 20 min) 0.0 .60 .94 .09 | 3.1 .44 .94 .12 | 1.9 .71 .96 .10 | 0.0 .70 1.00 .08.
  Oscillators still 37-99% (p01 99%) with median peaks: the tonal loss isn't what sends the water noise to the
  oscillators; the mixed loss does. No metric gain, the option stays off.
- 05:03 EnvelopeLoss with a 5 ms term (smooth_ms 5 / 20 / 100), 20 min: harbour_stft_univ_env5 (from _cont),
  drone_sampled_stft_univ_env5 (from the long run). Target: 5 ms envelope / onsets on harbour p00-p02, drone p03.
- 05:25 5 ms term (20 min): harbour _env5 0.0 .65 .91 .14 | 3.4 .48 .91 .14 | 4.5 .69 .97 .09 | 0.6 .71 .99 .09 (5 ms now
  >= the StftSynth model on p00 / p01 / p03, p02 .69 vs .80; p00 onsets .14 vs _cont .09, model .21). Drone _env5
  1.8 .44 .92 .07 | 0.3 .97 .99 .01 | 1.5 .46 .98 .06 | 0.0 .58 .98 .09: p03 5 ms .53 -> .58 but p00 100 ms .96 -> .92
  (fails the criterion): drone stays at the long run's e449.
- 05:28 harbour_stft_univ_long (1 h from _env5) and percussion_stft_univ_env5 (5 ms term, 20 min from e394).
  queue_cont.sh takes RUN=ckpt:PATH for an exact checkpoint.
- 05:50 percussion_stft_univ_env5 (5 ms term, 20 min from e394): - .97 1.00 .59 | 0.0 .97 1.00 .54 | - .97 1.00 .57 |
  - .96 1.00 .55, tonal excess unchanged: no gain (p02 onsets .60 -> .57); percussion stays at e394.
- 06:30 harbour_stft_univ_long (1 h, 5 ms term), every checkpoint scored: a plateau; 5 ms p02 .69-.72 vs the model's
  .80, the gap in the loud 200-1000 Hz band (band-passed 5 ms env corr .69 vs .77; 1-4 kHz .76 vs .80, 4-16 kHz .74
  vs .71). Pick e349: 0.0 .67 .93 .15 | 3.2 .49 .91 .15 | 2.2 .72 .97 .09 | 0.4 .70 .99 .09 (model 9.9 .64 .92 .21 |
  10.4 .46 .91 .08 | 9.7 .80 .98 .14 | 15.9 .69 .98 .08); tonal excess 3.5 / 3.4 / 3.5 / 2.5 vs 5.8 / 4.6 / 5.1 / 6.7;
  exports and streams (decode 10.7% at 512, finite). Page v21: current-model clips re-encoded level-matched (they
  weren't: +0.2 to +1.2 dB); v22: harbour section (original / current model / universal e349).
- 06:32 harbour_stft_univ_env5w1 (EnvelopeLoss 1.0 at 5 / 20 / 100 ms), 20 min from the long run.
- 06:55 harbour_stft_univ_env5w1 (EnvelopeLoss 1.0): 0.0 .64 .92 .14 | 3.8 .46 .91 .12 | 1.6 .72 .97 .09 | 0.1 .70 .99 .09:
  no gain; loss weights are not the lever for harbour p02's fine envelope.
- SineBankSynth tonal_off_weight (new, default 0): the tonal loss's off-peak half, oscillators pushed down where the
  target has no peak (beyond the peak's lobe and +-5 cents) by how far they exceed -10 dB under it. Unit test (tone +
  noise): tone oscillator still pushed up (-2.0), 1 kHz noise oscillator now pushed down (+0.4; 0.0 without).
- 06:57 harbour_stft_univ_off (from the long run) and percussion_stft_univ_off (from e394), off-peak term 1.0, 20 min.
- 07:15 Off-peak term 1.0 (20 min): harbour 0.0 .66 .93 .15 | 3.6 .48 .92 .14 | 1.9 .72 .96 .10 | 0.1 .70 .99 .08,
  oscillators 47 / 99 / 89 / 99% (from 37-99%); percussion - .97 1.00 .60 | 0.0 .97 1.00 .54 | - .96 .99 .58 | - .96 .99 .55.
  No shift in the split and no metric change: harbour p01 / p03 are dense peaks at 32768 points, not noise to the
  detector. Off by default; harbour stays at e349. Loss-side tweaks on harbour are at a plateau (5 ms p02 .72).
- 07:18 From-scratch short tests (final recipe, random init, 20 min): drone_sampled_stft_univ_scratch,
  percussion_stft_univ_scratch. The other sound sets have no StftSynth model to seed from.
- 07:40 From scratch, 20 min: drone 2.8 .30 .94 -.01 | 1.0 .95 .98 .03 | 5.2 .41 .97 .06 | 5.1 .66 .98 .12 (oscillators
  87-100%); percussion - .96 1.00 .58 | 0.7 .96 .99 .55 | - .96 .99 .60 | - .95 .99 .52, oscillators 96-99% (the STFT
  part barely starts from random init), tonal excess 0.2-0.6 dB (no added ringing). The recipe trains from scratch.
- 07:41 2 h continuations: drone_sampled_stft_univ_scratch_long, percussion_stft_univ_scratch_long.
- Machine halls prepared (no StftSynth model): 4 eval passages (make_subsets.py --sizes 64 ->
  /mnt/mariadata/datasets/research/datasize/machine_halls), the factory model rendered on them as the reference
  (experiments/stft/results/machine_halls_factory/last; deficit 10.1 / 13.5 / 16.3 / 10.7 dB, 100 ms env .97 / .65 /
  .53 / .95). machine_halls_stft_univ_scratch (final recipe from scratch, EnvelopeLoss 0.3, 20 min) queued after the
  from-scratch long runs (after.sh -> queue_new.sh).
- 08:40 From-scratch 2 h runs, at ~55-60 min: drone e109 1.9 .35 .95 -.02 | 0.3 .96 .99 .04 | 2.5 .38 .96 .04 | 0.3 .57
  .98 .13 (passes the Stage 1 numbers; fine envelope p00 .35 vs the seeded e449's .43, p03 .57 vs .53); percussion
  e119 - .97 1.00 .62 | 0.0 .97 1.00 .58 | - .97 .99 .62 | - .96 1.00 .56: onsets above the seeded e394 on every
  passage. The recipe does not need a trained StftSynth model.
- 09:30 User on the page (v22): "I think it sounds great tbh. Let's commit it." (everything is on experimental.)
  Bends, streamed like nn~ (buffer 2048, 1 thread) on the three exports (drone e449 / percussion e394 / harbour e349),
  all finite; spectral centroid ratio vs no bend: stretch +1 oct 1.94 / 1.84 / 1.41, -1 oct 0.49 / 0.47 / 0.56; warp +1
  0.20 / 2.15 / 0.43 (-6 / -10 / -2.5 dB; percussion goes up while the formula moves content down: open); roll 0.1
  moves up; limit 0.9 thins at level; waveshaping 0.5 no level / centroid change (only the STFT part's coherence).
  Warp explained: +1 maps f -> f^2 / (fs/2), all content moves down and the lows go to ~DC (a 60 Hz kick to 0.15 Hz); percussion's energy is low, so what survives is brighter: centroid up (oscillators 260 -> 436 Hz, STFT 487 -> 2882 Hz, both parts alike), the StftSynth's own formula. Not a bug.
- 09:42 From-scratch 2 h runs, final (last): drone 2.0 .36 .94 -.02 | 0.3 .96 .99 .03 | 2.6 .36 .94 .03 | 0.3 .59 .98 .14
  (Stage 1 deficit, 100 ms .94 on p00 / p02 vs e449's .96 / .98); percussion - .97 1.00 .61 | 0.0 .97 1.00 .58 | - .97
  1.00 .61 | - .96 1.00 .57, onsets above e394 on every passage. Not exported yet. machine_halls short test cancelled
  (the user moved the goal to the prior).

## 2026-10-26 Flow prior over the controls (PLANC-style) + bends on both halves of the universal synth

User: "I think you can switch the goal to the PLANC-style prior." The idea: PLANC's rectified-flow prior
(planc/prior/flow_prior.py) over what decode() takes (loudness, centroid, 2 latents; 187.5 Hz), replacing the
LatentCompressor + AR-token chain.
- Control rate test (experiments/prior_flow/decimate.sh; eval_passages.py --ctl-decimate K [--ctl-only]: the decoder's
  inputs averaged over K frames and interpolated back), universal drone e449 / percussion e394, scores per passage:
  drone, all controls K2 deficit 12.1 / 1.4 / 12.0 / 2.2 dB (K1 1.2 / 0.4 / 2.0 / 0.0), 100 ms env p00 .96 -> .82; latents
  only: the same (12.0 / 1.4 / 12.1 / 2.4); features only: no change up to K4. Percussion onsets K1 .59 .56 .60 .54, all
  K2 .49 .46 .50 .43, features only K2 .54 .47 .53 .44, latents only K2 .55 .52 .58 .54. So the drone's partials live in
  the latents' fast motion (cache: 75% of the latent variance above 16 Hz, 25-28% above 64 Hz) and the hits in the
  features: the prior has to generate the full 187.5 Hz. (PLANC worked at 47 Hz on a 256-dim latent.)
- ddsp/prior/flow_prior.py (FlowPrior: 16 dilated FiLM conv blocks, dilations 1..128 twice, receptive field 2041 frames
  = 10.9 s, 256 channels, 8.8M params; style VAE (mean+std pooling, style_dim 2 = the XY pad, free bits); null style for
  CFG; sample() clamps a prefix on the flow path, the stream's continuation). experiments/prior_flow/: build_cache.py
  (per-file control trajectories, mean latents smoothed as in training: drone 34 files 79 min, percussion 38 files 76
  min), train_flow.py (random windows of 512 frames, last 5% of each file for validation, cosine LR, time limit),
  render.py (16 s passages generated as a stream: 512-frame windows, 256 clamped; --real decodes real windows),
  stats.py (control std / step std / modulation spectrum vs real; audio onset rate, loudness spread, flux), queue.sh.
- 09:45 drone_f1, percussion_f1: 20 min side by side (PLANC held).
- Bends on both halves (user: "the bends need to affect both synths, so harmonising for example, rolling"): roll /
  stretch / warp / limit already did; harmonise reached neither (only BendableNoiseBandSynth had it), waveshaping only
  the STFT part. New: stft_synth.Harmoniser (the noise bands' note snapping for any set of components), used on
  StftSynth's bins and SineBankSynth's oscillators; SineBankSynth waveshaping = per-frame level scatter |sqrt(1-w) +
  sqrt(w) g| (each sine a narrow noise band at 1; StftSynth's coherence knob); DDSP._synthesize tonal_balance (user: "a
  bend that allows to modify the balance between the tonal and noisy part"): -1 noisy synths only .. +1 tonal only,
  loudness kept from 0.3 s smoothed energies, at most +20 dB; export attribute tonal_balance.
  Drone e449 p00 offline (rms dB / median flatness 60 Hz-5 kHz / share of energy on C Eb F G Bb): base -26.7 .016 .51;
  harmonise 1, focus .7: -26.8 .0003 .94; tonal +1: -26.7 .013; -0.5: -26.7 .021; noisy -1 at the first +12 dB cap -43.8
  (the drone's noise part sits ~17 dB under), cap raised to +20 dB.
- Export: tonal_balance first failed to script (comprehension ifs; a loop variable named like _synthesize's own
  `synth`), fixed. Harmonise first cost decode 32% of real time at buffer 512 (33 index_adds per call); now one
  precomputed [N, N] matrix product (same output, max diff 2e-7): 14.6% (drone) / 15.1% (percussion) vs 10.6 / 10.9%
  unbent. Streamed (bend_stream.sh, re-exported e449 / e394): tonal_balance -1 / +1 / 0.5, harmonise, waveshaping 0.6 all
  finite; decode 11.4-11.6% at 512 except harmonise. Drone tonal_balance -1 is still 9 dB under the unbent level at
  the +20 dB cap (the drone's noise part sits ~29 dB under its oscillators); percussion -1 within 2.3 dB.
- 10:05 drone_f1 / percussion_f1 (20 min, 25.5k steps, 8.8M params): overfit, val best at 5k (drone .477) / 4-7k
  (percussion .618), then rising (.522 / .686) while train mse falls to .36. Stats vs real (16 s, 4 passages; best.pt, 48
  Euler steps): percussion control std log2 -0.16 / -0.20 / -0.11 / -0.36, modulation spectrum within ~0.03 per band,
  onsets 7.2/s vs 9.2, loudness spread 9.0 vs 10.6 dB; drone latents under-move: share above 16 Hz 0.35 / 0.29 vs 0.71 /
  0.57 real, the drone's partials' carrier (control-rate test). 48 steps > 12 steps on std / step size; best > last on
  onset rate for the drone (1.1 vs 2.0-2.8/s, real 1.8: hmm, last is closer). Page v23: bends section + flow prior
  section (best, 48 steps), the universal reconstructions below.
- 10:07 drone_c128, percussion_c128 (128 channels, 3.0M params), drone_lr1e4 (lr 1e-4), 20 min.
- 10:27 Round 2, 20 min: drone_c128 / percussion_c128 (3.0M params) and drone_lr1e4: val mse floors ~.47 (drone) /
  .63 (percussion) for every variant (the flow loss's irreducible part); c128 overfits later, lr 1e-4 doesn't in 20 min.
  Stats close to round 1: percussion_c128 onsets 8.2/s (real 9.2), modulation within ~0.08 per band; drone latents
  still under-move above 16 Hz.
- Is the latents' fast motion structure or texture? (randphase.sh; eval_passages.py --ctl-randphase HZ: the phases of
  the latents' motion above HZ randomised, magnitude spectrum kept.) Drone deficit: above 64 Hz 1.8 / 0.4 / 1.5 / 0.0
  (as K1), above 16 Hz 4.2 / 0.7 / 3.9 / 0.4, above 4 Hz 4.2 / 1.4 / 3.9 / 0.0, vs 12 dB when decimated. Percussion onsets
  above 64 Hz .56 .57 .57 .55 (K1 .59 .56 .60 .54), above 16 Hz .32-.50. Mostly texture: the energy of the fast motion
  matters more than its waveform. 
- Sampling (drone_lr1e4): 12 -> 48 Euler steps raises every std / step size (96 = 48); streamed generation puts too
  much of the latents' variance below 1 Hz (dim 2 .31 vs .15 real; one-shot .25); temperature 1.3 matches the latents'
  modulation spectrum (above 16 Hz .40 / .28 vs .39 / .32) but overshoots step size (+0.9 log2); 1.15 in between
  (std +0.8 / +0.2 log2 on the latents, step +0.6). Page: drone generated at T 1.0 and 1.15 (48 steps) for the ear.
- 10:31 (old goal, Stage 2) percussion_stft_univ_scratch_long/last-v1 exported + streamed: decode 10.7% at 512, finite;
  tonal excess 0.5 / 0.2 / 0.5 / 0.2 dB (e394 0.6 / 0.4 / 0.3 / 0.3): no added ringing, onsets .61 / .58 / .61 / .57
  (e394 .59 / .56 / .60 / .54). But oscillators carry 96-98% of the energy (the STFT part barely starts from random
  init), so tonal_balance -1 leaves almost nothing on it: e394 (seeded, STFT part playing the noise) stays the model
  for the bends.
- 10:31 drone_lr1e4_long / percussion_lr1e4_long: flow prior, lr 1e-4, 60 min (PLANC held).
- Streaming cost (FlowPrior.sample with a clamped prefix, CPU, 1 thread): 256 channels (8.8M) 602 ms per 256 new frames
  (1.37 s) at 12 steps = 44% of real time; 128 channels 13% (26% at 24 steps); 64 channels 4.5% (9%). Smaller windows
  cost more per frame (128-frame window, 32 new: 64 ch 21%). One Euler step of the 64-channel field on a 512-frame
  window is ~5 ms, so an export can pipeline the ODE: one step every few nn~ calls on the next chunk while the finished
  one plays (latency one chunk), no spike above a 512-sample buffer. 10:36 drone_c64 / percussion_c64 (64 channels, lr
  1e-4, 20 min) next to the 1 h runs.

## 2026-10-26 Goal: PLANC-style flow prior (user's /goal, replacing the universal-synth goal)
Stage 1: generated passages sound like the set, control/audio stats close to real, long passages without seams.
Stage 2: streaming nn~ "prior" export with the PriorDiscreteWrapper inlets, <= ~15% CPU at buffer 512, other sets.
- ddsp/prior/flow_stream.py FlowPriorWrapper: chunks of `hop` new frames, each a context+hop window with the past
  clamped; the ODE pipelined (the next chunk integrated a few Euler steps per call while the finished one plays,
  latency one chunk; first chunk at reset). Inlets LFO 1-4 (inert), Style X/Y (onto the 5-95% range of held-out windows'
  styles), Temperature, CFG, Smoothing (one-pole on the features), Reseed (rising edge: next chunk without the past).
  experiments/prior_flow/stream_flow.py: the wrapper TorchScripted, called per buffer on 1 thread, decoded offline.
  Cost, 64-channel field, hop 128 / context 256 / 12 steps, buffer 512 (2 frames per call): mean 1.08 ms per call =
  10% of real time, one step (~4 ms) every ~5 calls, worst steady call 4.4 ms (41% of a buffer); one 205 ms call right
  after loading (TorchScript warm-up) and the priming chunk at reset. 256 channels: 69%, too heavy.
- 64 channels (1.27M params, lr 1e-4, 20 min) is as good as 256: percussion at 48 steps std -0.19 / -0.17 / -0.19 /
  -0.24 log2, onsets 7.4/s, spread 9.4 dB; drone the same latent shortfall as every size (not capacity).
  Streamed through FlowPriorWrapper (hop 128, buffer 512): 12 steps 7.2% of real time, 24 steps 13.9%, stats like
  offline (percussion 24 steps: std -0.12..-0.26, onsets 7.8/s, spread 9.1 dB). Seams: frame-step at chunk starts /
  inside, per dim (loudness, centroid, z0, z1): drone 4.1 / 6.2 / 1.2 / 1.5, percussion 5.9 / 3.2 / 1.7 / 1.7 (offline
  windows of 256 alike: 2.5-5.0): the clamped prefix alone doesn't join the features.
- FlowPrior prefix_cond: the field gets [x_t, known * mask, mask]; training draws a prefix of T/8..7T/8 frames for 75% of
  windows (given exactly in x_t) and puts the loss on the other frames only. Wrapper and sample() feed the past that way.
  Smoke: streams, 11.7% of real time at 12 steps. Short tests drone_pc / percussion_pc (64 ch, lr 1e-4, 20 min).
- 11:18 drone_pc / percussion_pc (prefix-conditioned, 64 ch, 20 min): seams streamed 3.7 / 3.4 (drone) - no better than
  the clamp alone - and the drone's controls too smooth (step -1.1..-1.7 log2, loudness mean -0.68 std). Not the fix.
  Seam metric sanity: real controls and one-shot generations ~1.0 at any hop; offline 512/256 windows 2.2-3.0: the
  chunking, not the wrapper.
- Overlap crossfade (render.py --xfade L; FlowPriorWrapper xfade, default 16): each chunk also regenerates the last L
  frames of the previous one (held back, unplayed; the clamp covers context - L) and the two are crossfaded linearly.
  drone_c64 offline 384/256, 24 steps, seam ratio L 0 / 8 / 16 / 32: 3.4 / 1.4 / 1.18 / 1.12 (loudness), steps across
  the joining region vs elsewhere 2.5 / 1.25 / 1.02 / 0.9 (latents 0.8: two independent fast textures averaged).
  Streamed (wrapper, 64 ch, 24 steps, buffer 512): seams drone 1.30 / 1.13 / 0.91 / 1.00, percussion 1.09 / 1.03 / 1.02 /
  1.02; 13.9% of real time; stats as before (percussion std -0.11..-0.29 log2, onsets 8.0/s vs 9.2, spread 8.9 vs 10.6
  dB). Page v26: streamed passages added to the flow section.
- nn~ export: cli/export.py --flow_prior CKPT [--flow_steps 24] registers "prior" from FlowPriorWrapper (build_wrapper
  in flow_stream.py) with the discrete prior's style layout: LFO 1-4, Style X, Style Y, Temperature, Style CFG,
  Smoothing, Reseed Trigger -> the decode inputs (features + latents). The wrapper is batched (nn_tilde's test call is
  batch 4) and reset after registration. experiments/prior_flow/stream_export.py: prior -> decode one buffer at a time,
  1 thread, pad moved at 8 s. drone e449 + drone_c64 / percussion e394 + percussion_c64 (results/*_flow.ts): buffer 512
  prior 14.1% + decode 10.3%, worst call 6.7 / 5.6 ms (62 / 52% of a buffer); 1024 13.8 + 6.6%; 2048 13.5 + 4.9%; all
  finite. Page v27: the export's own output for both.
- 11:31 1 h runs (8.8M, lr 1e-4): overfit (val drone .47 -> .53, percussion .71 -> .73), stats no better than 20 min
  64-channel ones (drone latents above 16 Hz still .27 / .20 vs .39 / .32). The 20 min 64-channel models stay.
- texture_fill.py (noise high-passed at 16 Hz added to the latents to match real power above 16 Hz): latents' step gap
  halves, but the audio gets noisier: energy in spectral peaks (60 Hz-5 kHz, 6 dB over the +-7-bin mean) real .46,
  streamed .40, filled .38; median flatness .012 / .017 / .028. Rejected: the fast motion's waveform does matter to the
  peaks after all (randphase kept each dimension's own spectrum shape; white high-passed noise doesn't). Offline 48 steps
  .34, T 1.15 .37: the streamed 24-step crossfaded output is the most tonal of the generations.
- 11:53 harbour_c64 (cache from harbour e349, 23 files 74 min; 64 ch, lr 1e-4, 20 min): streamed seams 1.10 / 1.15 /
  1.00 / 1.12, 13.8% of real time. Stats vs real: loudness mean -0.83 real std (quieter), onsets 6.3/s vs 4.0, flux 59.9
  vs 46.3, latents' share above 16 Hz .49 / .47 vs .67 / .64. Caveat for every set: the styles come from held-out
  windows (the last 5% of each file: fades and endings), the real reference from training windows. Page: harbour added.
- Interface brief for the plugin designer: Claude Docs "PLAUD flow-prior models: interface brief". Zip of the two exports
  in ~/Downloads/plaud_flow_prior_2026-10-26.zip.
- harbour_flow.ts exported (e349 + harbour_c64): buffer 512 prior 14.6% + decode 11.4%, one worst call 14.0 ms (132%
  of a buffer; measured while stats renders were running), 1024: 13.9 + 7.0%, finite. Added to the Downloads zip with
  the interface brief as Markdown.
- Style source check (stream_flow.py --style-split train vs val, 4 passages each): harbour loudness mean -0.69 vs -0.83
  real std, onsets 1.7 vs 6.3/s (real 4.0), flux 45 vs 60 (real 46); drone / percussion shift differently per sample.
  Four styles per run are too few to separate style choice from the model: the next stats use more passages.
- harbour_flow.ts re-measured on an idle CPU: buffer 512 prior 14.0% + decode 10.0%, worst call 5.6 ms (52%).
- Stats on 16 passages (stats16.sh; streamed 64 ch, 24 steps; styles from held-out vs training windows):
  drone loudness / centroid / z0 / z1 std log2 -0.10 / -0.31 / -0.59 / -0.34 (val), mean shifts within 0.25 real std,
  onsets 2.6 / 2.1 vs 2.6, flux 46.7 / 44.4 vs 43.0; percussion std -0.12..-0.24, onsets 7.8 / 7.4 vs 8.4, spread 8.8 vs
  10.4 dB; harbour loudness mean -0.62 (val styles) vs -0.12 (train styles), onsets 5.2 / 4.0 vs 8.1, spread 3.4 / 2.9
  vs 2.9 dB. Seams 1.0-1.3 everywhere. The held-out windows (each file's last 5%) skew styles toward endings: the pad's
  range now comes from training windows (flow_stream.build_wrapper). Common shortfall: the latents' motion above 16 Hz,
  generated .37-.48 of their variance vs .49-.65 real, every set.
- Re-exported drone / percussion / harbour _flow.ts with the new pad range: buffer 512 prior 14.0-14.1% + decode
  10.0-10.2%, worst call 5.6-6.1 ms, finite; zip in ~/Downloads updated.
- Pad range fix: the discrete prior's Style X/Y inlets are [0, 1] (style_xy in [0,1]^2, cli/export.py _style_vec); the
  flow wrapper took [-1, 1], so a device built for the discrete pad would only have reached centre-to-corner. Now
  [0, 1] -> style lo + (x, y) * (hi - lo). stream_flow.py / stream_export.py and the brief follow.
- Flow terrain (cli/terrain.py render_flow_terrain, called by cli.export --flow_prior unless --no_emit_terrain): the
  discrete terrain's JSON keys and PNG; 12x12 pad points generated (8 s, 24 steps, seed per cell), decoded and measured
  with the same six features; "styles" = each training file's mean window style on the pad (34 / 38 / 23), elevation
  peaks there; generation.prior = "flow" marks flow models. Percussion map: noisiness and percussiveness rise toward
  the lower left where most files sit; loudness / onset grids patchier (one render per cell). Re-exported the three
  (prior 14.0-14.1% + decode 10.1% at 512, worst 5.7 ms, finite); zip and brief (Markdown + doc) updated.
- 12:45 drone_pe (latents pre-emphasised a=0.9 before standardising, 64 ch, 20 min; render.py undoes it), 16 passages
  chunked 384/256 + 16-frame crossfade, 24 steps, vs drone_c64: latents' share above 16 Hz worse (.12+.09 / .12+.09 vs
  c64 .23+.16 / .22+.16, real .27+.22 / .30+.22; the inverse filter lifts the slow drift), centroid mean +0.72 real std,
  onsets 1.4 vs 1.8 (real 2.6); but the audio is more tonal: energy in peaks .48 (real .48, c64 .41), flatness .018 (real
  .007, c64 .021). Mixed; for the ear, not adopted. (tonality.py: the peak / flatness measure as a script.)
- User: "we should expose ODE steps as well as clock dividing". Attributes on the export (the 10-inlet layout kept):
  ode_steps (1-64, taken at the next chunk), clock_div (hold the generated controls N frames, clock across calls),
  clock_div_mode (0 all, 1 features only); set_options on every prior wrapper (no-op but on the flow one). Offline test
  (clockdiv.py, streamed drone): holding generated controls does not cost tonality (peaks .43-.47 vs .40), unlike
  decimating real ones. Export checks: ode_steps 12 -> prior 7.5% at 512 (24: 14.4%); clock_div 4 changes each control
  every 4th frame (9 of 39), mode 1 only the features. Page v29: clock-divide clips. Re-exported the three models,
  zip + brief (Markdown, doc) updated.
- User: "I think we want all the controls to be clock-divided, clearly." clock_div now always holds every control;
  clock_div_mode removed (attribute and wrapper option). Re-exported the three (prior 14.1-14.2% + decode 10.1% at 512
  with clock_div 8, worst 5.7-5.8 ms, finite); clock_div 4 changes all four controls every 4th frame. Zip, brief
  (Markdown, doc) updated.

## 2026-10-26 Factory set with the universal synth + flow prior (user's /goal, order: machine_halls, underground,
## contact_structure, drone_ambient, jukebox_jazz; drone_sampled / percussion / harbour already trained)
- Packed the three finished models: ~/Downloads/plaud_univ_flow/01_drone_sampled.zip, 02_percussion.zip, 03_harbour.zip
  (export, JSON, terrain PNG, README with scores / CPU / issues, credits). They are MONO (trained before the stereo
  factory4 data came into it); the five new ones are STEREO as configs/factory4 (n_channels 2, factory_stereo data).
- factory4's stereo models were never trained here (no training/stereo): the reference for each set is its mono factory
  model (factory1-3 config, noise-band synth, hop 128), rendered on the set's 4 eval passages
  (experiments/factory_univ/ref_render.sh; excerpts from make_subsets.py --sizes 64, stereo paths in
  experiments/factory_univ/excerpts/).
- Pipeline in experiments/factory_univ/: make_config.py (configs/factory_univ/NN_set[_long].yaml from the from-scratch
  recipe, 20 min / 2 h, silence regulariser off + RandomMute 0.1 as factory4), train.sh (PLANC held), curve.sh (render every
  checkpoint, universal_score.py with SET:orig=..., tonal_excess.py), flow.sh (cache, 20 min flow, 16 real / streamed
  passages, stats / seams / tonality), export.sh (--flow_prior, stream_export.py), pack.sh. continue_from.py takes
  CONFIG_DIR / CONFIG_STEM / OUT_DIR env; universal_score.py scores sets outside its table.
- 12:50 machine_halls short test (04_machine_halls, stereo, 20 min); stereo trains at ~2.5 epochs/min.
- 13:11 machine_halls short test (stereo, 20 min, e49), vs the factory model (mono, noise bands) on 4 passages, deficit dB
  / 5 ms env / 100 ms env / onset: factory 8.5 .69 .97 .06 | 13.1 .29 .65 .03 | 14.6 .22 .53 .04 | 9.8 .73 .95 .15; e49
  1.5 .59 .89 .04 | 1.6 .41 .72 .14 | 1.2 .18 .63 .04 | 3.1 .76 .97 .17. Partials far better, tonal excess lower (4.7 / 2.8 /
  1.3 / 2.8 vs 5.5 / 4.4 / 5.8 / 3.5 dB); the 100 ms envelope trails the factory model on passage 1 (.89 vs .97), better on 2-3.
  jukebox_jazz excerpts: one of make_subsets' four was a 12.7 s file (shorter than 16 s); replaced by the next valid one.
  curve.sh had a zsh bug ("$set_:orig" read as a modifier): braces.
- 15:30 machine_halls 2 h continuation (04_machine_halls_long, from the short test's last.ckpt).
- 15:24 underground short test (05_underground, stereo, 20 min) started next to the machine_halls long run (PLANC stays
  held by the long run; train.sh with NO_HOLD=1 so the short test's end does not restart it).
- 15:46 underground short test (e29, ran at ~1.5 epochs/min next to the machine_halls run), vs the mono factory model, deficit
  dB / 5 ms / 100 ms / onset: factory 13.8 .22 .64 .01 | 13.8 .44 .89 .00 | 8.3 .76 .78 .03 | 15.6 .74 .98 .02; e29 0.0 .23 .68
  .07 | 0.0 .50 .91 .05 | 14.1 .97 .99 .14 | 12.0 .78 .99 .01. Better everywhere but the deficit of passage 3 (14.1 vs 8.3 dB);
  tonal excess 6.3 / 4.6 / 2.9 / 4.1 vs 7.5 / 5.3 / 5.2 / 5.0 dB. 2 h continuation (05_underground_long) started; watch
  passage 3's partials.

## 2026-10-26 16:50 Fixes asked by the user: Shape on both halves, Smoothing on the latents; all exports redone
- User: "make the shape knob waveshape the tonal component sines from sinewave to squarewave, like in the previous
  implementation, maintaining the perceived loudness. Also on the STFT part it barely does anything. The smoothing knob
  doesn't seem to affect the generated latent trajectories ... Re-export all trained models".
- SineBankSynth Shape: the old waveshaper (lerp(sin, tanh(g sin), w), g = 20 w / (1 - w), RMS-compensated) played from its
  Fourier series: odd harmonics 1-9 as (oscillator, harmonic) pairs (4259 pairs, harmonics only below 0.45 fs), one matrix
  product over all pairs, weights from the shaped period, normalised to the power of a unit sine. The level-scatter I had
  put there before (narrow noise bands) is gone. Single oscillator at 440 Hz: RMS 0.3538 plain vs 0.3536 at w = 1, third
  harmonic / fundamental .07 / .17 / .26 / .31 at w .2 / .5 / .8 / 1 (a square: .33). Decode 11% -> 16.6% of real time at
  buffer 512 while w > 0 (extra 9 MB of tables in the .ts: 30.5 MB).
- StftSynth Shape: the phase scramble is removed (it was nearly inaudible and up to 1.84x too loud at hits); now a
  level-compensated saturation of the output (u = y / (3 e), e the block RMS linear between frames, lerp(u, tanh(g u), w), block
  RMS brought back; stationary noise: ratios 0.992-1.006; hybrid hit test: level 0.98-1.07, peak .64 -> .21, share of
  energy > 6 kHz .46 -> .56 at w = 1).
- Through the exports (stream_test, buffer 512): drone level 0.00 / 0.00 / -0.01 / -0.01 dB at Shape 0 / .3 / .6 / 1, centroid
  516 / 544 / 635 / 775 Hz; percussion level 0.00 / +.11 / +.15 / +.03 dB, centroid 387 / 392 / 457 / 592 Hz.
- Smoothing: FlowPriorWrapper's one-pole now runs on all D controls. drone export, mean |step| per control (loudness,
  centroid, z0, z1) at smoothing 0 / .5 / .9 / .95: z0 .459 / .150 / .026 / .013, z1 .345 / .119 / .020 / .010 (loudness
  .0227 -> .0023).
- Re-exported drone / percussion / harbour (prior 14.2% + decode 10.4-10.5% at 512, worst 5.7-6.1 ms; 1024 / 2048 fine, all
  finite); ~/Downloads/plaud_univ_flow/01-03 and plaud_flow_prior_2026-10-26.zip repacked; brief (Markdown, doc) updated.
  machine_halls / underground (2 h runs going, started on the old code: the change is export-side only, ws = 0 in training)
  will be exported with the fixes.
- 17:20 User: "expose [antirep] as another inlet". FlowPriorWrapper inlet 11, Repetition (0..1), appended after Reseed so the
  other ten keep their positions (the export's labels, in_channels 11 via prior_in_channels). PLANC's anti-stasis: the chunk
  after the clamped past is pushed away from the context's mean, blk + 0.35 rep (blk - cbar), before it is rolled into the
  context so it compounds (first chunk: its own mean). drone_c64, 4 x 90 s streamed, log2(gen / real) of control std
  (loudness, centroid, z0, z1) / step: rep 0 -.23 -.11 -.58 -.29 / -.42 -.12 -.34 -.62; rep .5 -.02 -.09 -.37 -.17 / -.15
  +.14 +.06 -.27; rep 1 +.16 -.08 -.12 -.02 / +.09 +.38 +.48 +.11. Energy in spectral peaks .44 / .43 / .40 (real .48), seams
  unchanged (1.0-1.15). 10-s segment statistics show no slow settling at all in 90 s (the context is 1.4 s), so on this
  flow the knob mostly restores the lost motion. Re-exported drone / percussion / harbour (prior 14.3% + decode 10.5-10.8%
  at 512, worst 5.7-5.8 ms, finite), zips and brief (Markdown, doc) updated.
- 17:24 / 17:47 machine_halls_long and underground_long finished (2 h each, PLANC restarted 17:24); the GPU then sat idle until
  18:50 (I was on the Shape / Smoothing / Repetition fixes) - noted. 18:50 contact_structure + drone_ambient short tests started.
- 19:00 machine_halls_long vs the factory model (deficit / 5 ms / 100 ms / onset), e224: 1.9 .68 .96 .08 | 0.9 .49 .79 .19 | 1.1 .24
  .69 .05 | 3.9 .79 .97 .26 (factory 8.5 .69 .97 .06 | 13.1 .29 .65 .03 | 14.6 .22 .53 .04 | 9.8 .73 .95 .15); unchanged since e124.
  Tonal excess 3.7 / 2.4 / 1.4 / 2.1 vs 5.5 / 4.4 / 5.8 / 3.5 dB. Picked e224; flow prior started (flow.sh, NO_HOLD: the two
  short tests hold PLANC).
- 19:05 underground_long vs the factory model, e209: 0.0 .27 .69 .08 | 0.0 .52 .90 .07 | 10.5 .98 .99 .16 | 12.6 .79 .99 .04 (factory 13.8
  .22 .64 .01 | 13.8 .44 .89 .00 | 8.3 .76 .78 .03 | 15.6 .74 .98 .02): all better except passage 3's partial deficit (10.5 vs
  8.3 dB; 14.1 at the short test); tonal excess 6.8 / 3.7 / 0.3 / 3.2 vs 7.5 / 5.3 / 5.2 / 5.0. Picked e209, flow prior started
  (known issue for the README). Status table given to the user: 01-03 zipped; 04 flow training; 05 flow starting; 06, 07 short
  tests; 08 not started.
- 20:05 (status check) contact_structure / drone_ambient short tests ended 19:13 (PLANC restarted), machine_halls / underground flow
  priors done; the GPU idle until 20:06 (I had not queued the next runs: noted). Started: contact_structure_long, drone_ambient_long
  (continuations of the short tests, 2 h) and the jukebox_jazz short test (20 min), side by side, PLANC held.
- 20:25 machine_halls and underground exported (stereo; buffer 512 prior 14.4-14.5% + decode 13.4-13.5%, worst 6.2-7.8 ms, finite at
  1024 / 2048; measured with 3 trainings running) and zipped: ~/Downloads/plaud_univ_flow/04_machine_halls.zip, 05_underground.zip.
  Flow checks (16 streamed passages): machine_halls onsets 5.3/s (real 5.8), seams 1.0, loudness spread 2.6 vs 5.9 dB;
  underground onsets 4.8/s (4.9), seams 1.0-1.07. Stereo decode costs ~13.5% (mono ~10.5%): prior + decode ~28% at 512, a bit over the
  goal's ~25% (noted in the READMEs). contact_structure_long / drone_ambient_long run from scratch (continue_from failed on the paths,
  the short tests had only reached e14: CPU scoring and flow trainings next to them slowed them).
- 23:36 contact_structure_long / drone_ambient_long ended 22:05 (from scratch, 2 h; the GPU idle until 23:40: noted again - the queue
  needs the next jobs started when one ends). Scores vs the factory model (deficit / 5 ms / 100 ms / onset): contact_structure e169
  nan .95 .98 .61 | nan .60 .88 .16 | 2.8 .78 .95 .40 | nan .76 .98 .35 (factory nan .88 .94 .38 | nan .50 .91 .04 | 12.6 .18 .49 .08 | nan .52
  .92 .18), tonal excess 2.0 / 1.4 / 2.4 / 1.9 vs 12.2 / 3.6 / 3.4 / 2.5: better everywhere. drone_ambient e159 4.1 .20 .63 .02 | 4.7 .64
  .87 .10 | 2.8 .40 .69 .09 | 5.7 .48 .86 .06 (factory 10.9 .37 .71 .03 | 16.9 .69 .96 .01 | 13.2 .48 .83 .00 | 14.6 .52 .80 .02):
  partials much better, 5 ms / 100 ms envelope behind on passages 1-3 (README issue), tonal excess 3.9 / 1.1 / 4.3 / 1.7 vs 6.4 / 9.3 /
  10.1 / 6.0. Flow priors started for both; jukebox_jazz_long (2 h from the short test, e13) started 23:38 (continue_from had
  failed before only from the zsh word-splitting of `set -- $s`).
- 09:15 (27 Oct) idle again from 00:00 (06 / 07 flow done) and 01:37 (jukebox_jazz_long done): nothing runs between my turns, so the queue
  only advances when I am called. contact_structure flow: onsets 7.7/s (real 8.9), seams 1.14-1.15 (loudness, centroid); drone_ambient
  flow: onsets 6.7/s (7.4), loudness spread 3.1 dB (4.6), energy in peaks .30 (real .41). jukebox_jazz_long e194 vs the factory model
  (deficit / 5 ms / 100 ms / onset): nan .70 .91 .13 | 0.1 .86 .96 .20 | 3.9 .85 .94 .24 | 9.6 .75 .91 .05 (factory nan .64 .89 .06 | 0.1 .78 .93
  .06 | 2.8 .72 .88 .01 | 14.7 .66 .90 .02); tonal excess 3.1 / 1.0 / 1.0 / 3.5 vs 11.7 / 11.8 / 12.4 / 12.5 dB. Picked e194; flow started.
- 10:57 (27 Oct) contact_structure, drone_ambient and jukebox_jazz exported and zipped (06-08): re-measured on a quiet machine, buffer 512
  prior 14.2-14.4% + decode 12.9-13.2%, worst call 6.0-6.2 ms, finite at 1024 / 2048 (the 12-16 ms worst calls first seen came with
  an export, scoring and a flow training running). jukebox_jazz flow: onsets 1.3/s (real 1.6), seams 1.0-1.13; render.py --real now
  uses every window of a file (split "all"): jukebox's files are ~28 s, the 16 s real windows had no room beside the held-out tail.
  All eight factory models are packed in ~/Downloads/plaud_univ_flow/ (01-08). Not done: the listening-page clips for 04-08.

## 2026-12-07 Spectral roll by index on the oscillators; one bend range for roll, warp, Shape, harmonise
- Bug: SineBankSynth rolled in Hz, wrapping at fs / 2 (24 kHz) on a 30 Hz-6 kHz bank: the spectrum squeezed upward
  on a log axis (100 Hz -> 2.5 kHz, 1 kHz -> 3.4 kHz at roll 0.1), what passed 6 kHz was lost and nothing wrapped back at
  the bottom. Now roll turns the bank by oscillator index, as StftSynth and the noise-band synth always did: output k
  reads (k - roll K) mod K, linear between neighbours (stft_synth.bend_in_range); roll 1 = one turn (918 oscillators,
  ~7.6 octaves).
- Bend range: bend_range_lo / bend_range_hi (Hz, default 0 / fs/2), added last to forward / _synthesize, nn~
  attributes with get_ / set_. Oscillators [searchsorted(lo), searchsorted(hi, right)); bins ceil(lo / bin_hz) ..
  floor(hi / bin_hz). Warp, then roll, map the range onto itself (warp: u' = u^(1 / 2^warp) on the position in the
  range, edges fixed; same sign as before: > 0 darker). Shape on the oscillators and harmonise are blended by a mask (1
  inside, ramped over 6 oscillators inside each interior edge; 2 bins for the noise part's harmonise), which moves across
  the call's frames when the range changes while streaming. Per-oscillator Shape: each oscillator's harmonic weights
  are (1 - m) e_1 + m b, normalised to unit power; only the range's oscillators play harmonics h > 1 (pairs and table
  rows cached per range). The noise part's Shape (output saturation, time domain) is left global: no clean way to limit
  it to a band. Stretch unchanged (no range), on its way out of the plugin's interface.
- Bit for bit: with every bend at 0, and with stretch / Shape / harmonise / limit at the default range, SineBankSynth and
  StftSynth give the pre-change output (24 renders, offline and streamed; the default range takes the old code paths).
- tests/test_sine_bank_bends.py (5 tests): roll / warp / range positions as in the brief (100 -> 559 / 8.2; range
  329..727, 400 -> 599.5 / 360.1, bins 5..42, bin 20 -> 39), warp edges / order / identity, Shape in range = plain sines
  outside + whole-bank Shape inside, level held on the ramp, harmonise outside unchanged, 10 s streamed sweeps (roll,
  warp, edge 100 Hz -> 3 kHz at Shape 0.8) finite and click-free. Click measure: the loudest 5 ms block's energy above
  14 kHz over the mean (test oscillators < 1.3 kHz). The second-difference measure tried first missed even a hard edge;
  this one shows it (1.4e-4 without the edge glide vs 1.7e-8 with it, static renders 1.7e-8). Roll / warp sweeps ~1e-7
  (-69 dB): the levels read change each call. Repo suite: 25 pass; test_prior_exporter / test_prior_integration fail as
  before the change (IndexError in prior/lmdb_cache.py).
- All eight factory flow models hold SineBankSynth + StftSynth; re-exported (experiments/factory_univ/reexport_v2.sh:
  drone e449 / percussion e394 / harbour e349 + research flow priors, factory_univ e224 / e209 / e169 / e159 / e194 +
  <set>_c64; --no_prior --flow_prior as before) to experiments/factory_univ/export_v2/. bend_check.py: 20 s of the old
  export's prior decoded by old and new at buffer 512: max |diff| 0 on all eight; the checks above through each export's
  own synths all pass. Stream check 512: prior 14.0-14.6% + decode 10.0-10.1% (mono) / 12.5-13.0% (stereo), worst call
  5.5-8.4 ms; 1024 / 2048 as before; finite.
- Bend cost, decode at 512 with roll .3, warp .5, Shape .8, harmonise 1: mono 9% off -> 18-19% with a 200 Hz-2 kHz range,
  19-20% whole; stereo 12% -> 24% / 27%. Shape alone 13-18% in the range vs 15-22% whole.
- Packed: ~/Downloads/plaud_univ_flow_v2/ (pack_v2.sh, READMEs with an update paragraph, CHANGES.txt), zipped as
  ~/plaud_univ_flow_v2.zip. The plugin and the Max for Live device are not on this machine: not checked.
