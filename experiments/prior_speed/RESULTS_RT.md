# harmsworth realtime retrain (root-cause fix)

## Problem recap

The harmsworth prior could not run realtime in nn~ even after shrinking it. Root
cause was **not the prior size** — it was the **token rate**, set by the DDSP synth's
`resampling_factor`. The original synth used `resampling_factor=32` → 1500 Hz control
rate → 93.75 tokens/s → **10.7 ms/token** budget. The trains model that runs fine
sits at ~23 tokens/s (**42.7 ms** budget). The AR prior has no KV cache, so per-token
cost is fixed by the network; only a bigger budget (lower token rate) fixes it.

## Fix

Retrain harmsworth end-to-end at a 4x lower token rate, matching the trains budget
but keeping a finer control rate:

```
resampling_factor 128  -> control rate 375 Hz   (trains: 187.5)
compressor comp 16     -> token rate  23.4 / s   (== trains)
budget                 -> 42.7 ms / token
```

At this budget the **full-capacity prior** (d_model 256, 4 layers) is realtime at
max_len 128, so we keep accuracy instead of shrinking the net. Configs:
`configs/harmsworth_rt.yaml` (codebook 64) and `configs/harmsworth_rt_cb256.yaml`.

## Results (comparable metrics)

| metric | original harmsworth | harmsworth_rt **cb64** | harmsworth_rt **cb256** | trains_adv (ref) |
|---|---|---|---|---|
| resampling_factor | 32 | 128 | 128 | 256 |
| control rate | 1500 Hz | 375 Hz | 375 Hz | 187.5 Hz |
| compression | 16 | 16 | 16 | 8 |
| token rate | 93.75/s | 23.4/s | 23.4/s | 23.4/s |
| budget / token | 10.7 ms | 42.7 ms | 42.7 ms | 42.7 ms |
| **synth recons_loss (train)** | 0.600 | 0.641 | 0.641 | — |
| **synth val_loss** | 0.689 | 0.701 | 0.701 | 0.680 |
| synth val/MRSTFT (per-channel diag) | 0.796 | 0.803 | 0.803 | 0.744 |
| **compressor recon (train/val)** | 0.0074 / 0.009 | 0.0133 / 0.019 | **0.0112 / 0.0155** | — |
| codebook (size × n) | 64×4 | 64×4 | 256×4 | 512×4 |
| compressor perplexity | ~58/64 | ~59/64 | ~207/256 | — |
| **prior token acc (30k steps)** | 0.95 | **0.992** | **0.992** | — |
| prior params | 3.24M | 3.24M | 3.49M | 1.52M |
| **prior rtf_full (1 thread)** | **0.70 ❌** | **6.15 ✅** | **5.72 ✅** | 6.4 |
| prior rtf_full (4 threads) | 2.3 | 17.4 | 16.6 | — |
| worst-case AR step (1 thr) | 14.8 ms | 6.9 ms | 7.5 ms | 6.7 ms |

## Takeaways

- **Realtime: solved.** Both rt models have ~6x single-thread headroom, matching the
  trains model that works for you (where the earlier len96 patch, at 2.0x, failed).
- **Synth reconstruction nearly preserved**: objective val_loss 0.701 vs 0.689
  (recons_loss 0.641 vs 0.600) — slightly worse from the 4x coarser control, not a
  major regression. (Earlier drafts quoted val/MRSTFT ~0.80, a per-channel-folded
  diagnostic that inflates the number; the optimized loss is val_loss/recons_loss.)
- **Prior accuracy improved** (0.95 → 0.992): fewer, smoother tokens are easier to model.
- **Only regression: compressor control-curve fidelity** (recon 2x looser at cb64), the
  expected cost of carrying 4x less control bitrate at the realtime token rate. Raising
  the codebook to 256 recovers ~16-18% of that at no accuracy cost and negligible RTF
  cost → **cb256 is the recommended model**; cb64 is the leaner fallback.

## Exported models

- `models/harmsworth_rt_cb256.ts` — **recommended** (best control fidelity, realtime)
- `models/harmsworth_rt_cb64.ts` — leaner fallback (slightly looser control, realtime)

Both use the converged 30k-step prior (`last.ckpt`, staged as `best_acc.ckpt` for
export because val_acc here is on a single sequence and its `best_acc` checkpoint is a
useless early-epoch fluke).

## Further fidelity headroom (not yet tried)

The control-curve reconstruction is the only thing below the original. The 42.7 ms
budget leaves lots of room to spend on richer tokens if needed: lower compression to 8
(token rate 46.9/s, budget 21.3 ms — prior still ~3x realtime), more codebooks, or
larger compressed_dim. Worth doing only if cb256's control fidelity sounds insufficient.
