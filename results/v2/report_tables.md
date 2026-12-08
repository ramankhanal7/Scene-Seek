# Generated result tables

Regenerate with `scripts/progress_v2.py` then `scripts/report_assets.py`.

## Data

| Split | Queries | Videos | Missing videos |
|---|---:|---:|---:|
| train | 6003 | 5902 | 0 |
| select | 532 | 518 | 0 |
| report | 683 | 680 | 0 |
| final | 1550 | 1519 | 0 |

Feature parity on 103 sample videos: mean cosine 0.943, nearest segment is the same 65.0%, within one segment 81.2%.

## Milestone 0 diagnostics (pilot test split, 21 queries)

| Model | R1@0.5 true | wrong query | zeroed query | shuffled | score corr. true vs wrong | top window at boundary |
|---|---:|---:|---:|---:|---:|---:|
| Frozen CLIP | 47.6 | 14.3 | 9.5 | 47.6 | 0.053 | 9.5% |
| Pilot context-free | 9.5 | 9.5 | 9.5 | 9.5 | 1.000 | 9.5% |
| Pilot temporal | 14.3 | 9.5 | 14.3 | 9.5 | 0.999 | 81.0% |
| Temporal, retrained, zero padding | 14.3 | 9.5 | 14.3 | 9.5 | 0.999 | 81.0% |
| Temporal, retrained, replicate padding | 14.3 | 14.3 | 14.3 | 9.5 | 1.000 | 14.3% |

Validation BCE: constant predictor 0.5898, pilot context-free 0.5921, pilot temporal 0.5901.

Overfit 8 training queries: BCE 0.741 -> 9.23e-06; R1@0.5 on those queries 62.5%.

## Report split results (held-out, source-disjoint)

Queries: 683. Mean ± std over seeds. Decoder settings chosen on the separate select split.

| Milestone | Method | Decoder | R1@0.5 | R1@0.7 | mAP@[0.5:0.95] | Seeds |
|---|---|---|---:|---:|---:|---:|
| baseline | Whole video | fixed 14 s | 11.6 | 8.5 | 7.9 | 1 |
| baseline | Center window | fixed 14 s | 6.7 | 1.6 | 1.3 | 1 |
| baseline | Random window | fixed 14 s | 6.6 | 1.5 | 1.2 | 1 |
| baseline | Frozen CLIP (fixed) | fixed 14 s | 44.9 | 21.7 | 19.8 | 1 |
| baseline | Frozen CLIP (multi-length) | multi-length | 25.9 | 15.5 | 16.2 | 1 |
| baseline | Frozen CLIP (threshold, tuned) | threshold (tuned) | 49.2 | 36.5 | 32.5 | 1 |
| 1 | Pilot context-free, full data | fixed 14 s | 31.7 ± 0.2 | 14.3 ± 0.5 | 13.6 ± 0.0 | 3 |
| 1 | Pilot context-free, full data | threshold (tuned) | 37.2 ± 1.4 | 26.4 ± 1.2 | 25.8 ± 0.9 | 3 |
| 1 | Pilot context-free, full data | multi-length | 15.9 ± 0.8 | 9.3 ± 0.2 | 8.8 ± 0.1 | 3 |
| 1 | Pilot temporal, full data | fixed 14 s | 28.2 ± 3.6 | 12.4 ± 1.6 | 12.0 ± 1.5 | 3 |
| 1 | Pilot temporal, full data | threshold (tuned) | 39.3 ± 2.8 | 26.6 ± 2.5 | 24.4 ± 2.4 | 3 |
| 1 | Pilot temporal, full data | multi-length | 19.7 ± 2.2 | 10.2 ± 1.4 | 9.0 ± 1.2 | 3 |
| 1 | Pilot temporal, full data, replicate pad | fixed 14 s | 31.3 ± 0.3 | 13.6 ± 0.5 | 13.0 ± 0.4 | 3 |
| 1 | Pilot temporal, full data, replicate pad | threshold (tuned) | 42.9 ± 1.3 | 29.2 ± 1.8 | 26.1 ± 1.0 | 3 |
| 1 | Pilot temporal, full data, replicate pad | multi-length | 22.3 ± 1.1 | 12.2 ± 0.1 | 10.2 ± 0.4 | 3 |
| 2 | CLIP-residual, BCE only | fixed 14 s | 43.7 ± 0.4 | 19.9 ± 0.3 | 19.1 ± 0.2 | 3 |
| 2 | CLIP-residual, BCE only | threshold (tuned) | 54.6 ± 0.9 | 39.5 ± 1.3 | 33.9 ± 0.6 | 3 |
| 2 | CLIP-residual, BCE only | multi-length | 32.0 ± 2.6 | 18.3 ± 1.0 | 16.6 ± 1.0 | 3 |
| 2 | CLIP-residual + ranking (ours) | fixed 14 s | 43.4 ± 0.6 | 20.0 ± 0.7 | 18.8 ± 0.4 | 3 |
| 2 | CLIP-residual + ranking (ours) | threshold (tuned) | 53.5 ± 2.7 | 38.2 ± 1.9 | 32.6 ± 1.4 | 3 |
| 2 | CLIP-residual + ranking (ours) | multi-length | 38.3 ± 2.8 | 21.7 ± 2.4 | 19.4 ± 1.5 | 3 |
| 3 | Ours, context-free | fixed 14 s | 44.9 ± 0.6 | 21.0 ± 0.8 | 19.4 ± 0.3 | 3 |
| 3 | Ours, context-free | threshold (tuned) | 47.9 ± 3.6 | 35.8 ± 2.7 | 31.7 ± 1.8 | 3 |
| 3 | Ours, context-free | multi-length | 22.3 ± 1.6 | 12.7 ± 2.2 | 11.8 ± 1.8 | 3 |
| 3 | Ours, no CLIP term | fixed 14 s | 43.3 ± 0.2 | 20.3 ± 0.9 | 18.8 ± 0.2 | 3 |
| 3 | Ours, no CLIP term | threshold (tuned) | 52.5 ± 1.2 | 36.9 ± 1.4 | 31.0 ± 1.0 | 3 |
| 3 | Ours, no CLIP term | multi-length | 35.7 ± 3.5 | 20.5 ± 2.2 | 18.0 ± 1.5 | 3 |
| 3 | Ours + SlowFast motion | fixed 14 s | 46.3 ± 0.5 | 22.4 ± 0.1 | 19.9 ± 0.2 | 3 |
| 3 | Ours + SlowFast motion | threshold (tuned) | 54.4 ± 2.1 | 38.4 ± 2.0 | 32.8 ± 1.1 | 3 |
| 3 | Ours + SlowFast motion | multi-length | 33.1 ± 2.5 | 18.6 ± 1.7 | 16.9 ± 1.4 | 3 |

## Report split diagnostics

| Method | R1@0.5 true | wrong query | zeroed | shuffled | top window at boundary (answers) |
|---|---:|---:|---:|---:|---:|
| Frozen CLIP (fixed) | 44.9 | 10.0 | 10.2 | 44.9 | 7.9% (36.2%) |
| Pilot context-free, full data | 31.7 | 13.9 | 12.6 | 31.7 | 9.3% (36.2%) |
| Pilot temporal, full data | 28.2 | 14.7 | 12.3 | 22.9 | 10.3% (36.2%) |
| Pilot temporal, full data, replicate pad | 31.3 | 14.3 | 12.9 | 23.4 | 15.3% (36.2%) |
| CLIP-residual, BCE only | 43.7 | 12.6 | 15.1 | 43.9 | 13.6% (36.2%) |
| CLIP-residual + ranking (ours) | 43.4 | 12.7 | 12.6 | 41.5 | 14.9% (36.2%) |
| Ours, context-free | 44.9 | 11.8 | 10.3 | 44.9 | 10.1% (36.2%) |
| Ours, no CLIP term | 43.3 | 12.5 | 12.0 | 34.5 | 16.1% (36.2%) |
| Ours + SlowFast motion | 46.3 | 12.9 | 13.1 | 40.8 | 14.5% (36.2%) |

## Milestone 4: decoders (report split, settings tuned on select)

| Method | fixed 14 s R1@0.5 / mAP | threshold (tuned) R1@0.5 / mAP | multi-length R1@0.5 / mAP | excess-mass (tuned) R1@0.5 / mAP |
|---|---:|---:|---:|---:|
| Frozen CLIP | 44.9 / 19.8 | 49.2 / 32.5 | 25.9 / 16.2 | 56.7 / 36.3 |
| Pilot context-free, full data | 31.7 / 13.6 | 31.9 / 21.9 | 15.9 / 8.8 | 42.4 / 27.0 |
| Pilot temporal, full data | 28.2 / 12.0 | 39.9 / 24.7 | 19.7 / 9.0 | 39.8 / 24.9 |
| Pilot temporal, full data, replicate pad | 31.3 / 13.0 | 43.0 / 26.5 | 22.3 / 10.2 | 42.6 / 26.6 |
| CLIP-residual, BCE only | 43.7 / 19.1 | 55.0 / 33.9 | 32.0 / 16.6 | 57.1 / 36.4 |
| CLIP-residual + ranking (ours) | 43.4 / 18.8 | 53.8 / 32.8 | 38.3 / 19.4 | 56.1 / 35.8 |
| Ours, context-free | 44.9 / 19.4 | 50.7 / 33.3 | 22.3 / 11.8 | 57.9 / 37.4 |
| Ours, no CLIP term | 43.3 / 18.8 | 52.1 / 30.9 | 35.7 / 18.0 | 56.2 / 34.8 |
| Ours + SlowFast motion | 46.3 / 19.9 | 55.0 / 32.9 | 33.1 / 16.9 | 58.0 / 37.1 |

## Figures

- Milestone 0 query sensitivity: `results/v2/figures/m0_query_sensitivity.png`
- Milestone 0 boundary picks: `results/v2/figures/m0_boundary_picks.png`
- main_comparison.png: `results/v2/figures/main_comparison.png`
- main_comparison_multi.png: `results/v2/figures/main_comparison_multi.png`
- main_comparison_threshold.png: `results/v2/figures/main_comparison_threshold.png`
- Milestone 3 ablations (R1@0.5, fixed decoder): `results/v2/figures/ablations.png`
- Decoder comparison: `results/v2/figures/decoders.png`
- Training curves: `results/v2/figures/training_curves.png`
