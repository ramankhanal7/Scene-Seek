# Held-out pilot results

Queries: 21. Source videos: 20. Video limit: all eligible sample videos.
Percentages below are on the fixed held-out sample split, not the official QVHighlights test set.

| Method | R1@0.5 | R1@0.7 | mAP 0.5:0.95 |
|---|---:|---:|---:|
| whole_video | 4.76 | 0.00 | 1.43 |
| center_window | 4.76 | 0.00 | 0.95 |
| random_window | 4.76 | 0.00 | 0.95 |
| clip_fixed | 47.62 | 33.33 | 24.76 |
| mlp_threshold | 0.00 | 0.00 | 0.00 |
| mlp_fixed | 9.52 | 4.76 | 6.27 |
| tcn_threshold | 0.00 | 0.00 | 0.00 |
| tcn_fixed | 14.29 | 4.76 | 9.89 |

## Split counts

| Split | Queries | Source videos |
|---|---:|---:|
| train | 64 | 61 |
| validation | 20 | 20 |
| test | 21 | 20 |

Excluded for incompatible video timing: 2 queries.
Fixed-window duration: 14.00 seconds, learned from training labels only.

Checkpoint selection used validation loss only. Test data did not select models, thresholds, or window size.
The fixed-window size is the median ground-truth moment length from training queries only.
Threshold and fixed decoders are reported separately without selecting a winner to tune on test.
Raw timing records separate text encoding, prediction, decoding, and original feature extraction.
This small single-seed pilot does not establish statistical significance.
