# Night report, 2026-10-22/23

Bench: https://claude.ai/code/artifact/e040d217-5184-4c54-80dc-722fa2240052 (blind; factory, factory re-rendered, best runs).
Judge = z(env20) + z(tail_cut) + z(floor) per passage (aligned.py, lower is better). Details: experiments/journal.md.

## What improved
| set | factory judge | best run | judge | env20 (factory -> best) | tail_cut |
|---|---|---|---|---|---|
| percussion | 1.87 | transenv e100 | -2.05 | 5.61 -> 3.94 | 1.45 -> 1.39 |
| harbour | 2.80 | flat1000env e60 / clean1000env e60 | -0.93 / -0.79 | 5.13 -> 3.53 / 4.07 | 2.60 -> 0.93 / 1.06 |
| drone | 2.23 | flat1000env e100 / clean1000env e60 | -2.03 / -0.84 | 5.73 -> 3.89 / 4.56 | 2.75 -> 0.93 / 1.17 |

1. Hiss: 16-bit noise bands + linear amplitude ramps remove the int8 floor and zipper noise (factory drone: +10-16 dB
   above 16 kHz; new runs within ~3 dB). Works without retraining: `cli/export.py --rebake_noise flat16lin|int16lin`
   improves env20 on all three factory models (streams in nn~, 332 MB vs 200 MB).
2. Envelope loss (time-aligned 20/100 ms band envelopes, weight 0.1, 40 dB soft cap): the biggest single gain on
   env20 and tail_cut on every set, no tail cutting (unlike the range loss).
3. Onset feature (256-sample rise detector, 2.7 ms timing next to the 43 ms loudness): sharper attacks on percussion;
   the onset feature alone matches feature + transient bank at matched epochs.
4. Flattened bands (constant-envelope noise): best env20 and tail_cut everywhere; less "phasy".

## What failed and why
- Transient synth bank: learned to stay quiet (-14 dB under the body after onsets); the gain was the onset feature.
  Slightly worse on harbour/drone.
- Range / adversarial losses: cut drum tails; the EnCodec distance did not track ears.
- Fewer bands (250/500): audible floor and hiss.
- Gain-matched flattened bands (flatg): no floor change.
- Open: flattened and new runs score worse on floor/ltas, mostly missing within-band dips (quiet frames are within
  1-3 dB). The floor measure was validated on percussion only, so the bench must decide. Drone fine spectrum is still
  the weakest point.

## Recommended recipe
1000 bands, 16-bit noise, linear ramps; MRSTFT + EnvelopeLoss 0.1; loudness + centroid + onset feature + 2 latents;
no transient bank. Flattened vs plain bands: pick on the bench (flattened wins on the metric; the floor question is open).
For current factory models: re-export with `--rebake_noise flat16lin` (no retraining).
Before shipping: the onset feature needs the encoder/prior export path (the borrowed prior has 4 vs 5 channels).
