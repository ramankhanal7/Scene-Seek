# Reproducing held-out evaluation

The evaluation reserves source videos before training. Excerpts from the same
YouTube source cannot appear across train, validation, and test. The split is
approximately 60%/20%/20% of sources, deterministic with seed 17. These are local
subsets of QVHighlights **training annotations**, not the official benchmark test
split. The 128-video archive sample is a convenience sample, not a random sample
of the full benchmark.

## Run

Use Python 3.12 with the project's requirements and FFmpeg/FFprobe on PATH.
Download the public inputs and CLIP weights using the setup described in README.
For an existing local setup:

```sh
.venv/bin/python scripts/train.py --retrain
.venv/bin/python scripts/evaluate.py
.venv/bin/python -m unittest discover -s tests -v
```

The first command changes local checkpoints to use the held-out protocol. Older
checkpoints without split provenance cannot be evaluated as held-out results.
Checkpoint selection uses validation BCE, never test metrics. Fixed-window length
is the median annotated moment length from training queries only. Threshold 0.5,
NMS IoU 0.5, at most three proposals, 2-second segments, and seed 17 are fixed
before viewing test results. Both decoders are reported without using test data
to select a configuration. CLIP remains frozen.

`--max-videos N` on training selects a deterministic smaller pilot. Use
`--retrain` when changing this option. `--device mps` or `--device cuda` can
accelerate CLIP extraction on supported machines; the small learned heads run
on CPU. Defaults are CPU. The split manifest lists timing-incompatible query
exclusions; these are excluded before training and evaluation.

If system FFmpeg is unavailable, the optional `static-ffmpeg==3.0` package can
provide project-local binaries. After installing it into the venv, run either
script through this wrapper, changing `sys.argv` and the path as needed:

```sh
.venv/bin/python - <<'PY'
import static_ffmpeg, runpy, sys
static_ffmpeg.add_paths()
sys.argv = ['scripts/evaluate.py']
runpy.run_path('scripts/evaluate.py', run_name='__main__')
PY
```

## Outputs

`results/heldout/REPORT.md` and `summary.csv` contain comparison tables for:

- Whole video, centered window, and deterministic random window.
- Frozen CLIP similarity with fixed-window decoding.
- Context-free head, threshold and fixed-window decoding.
- Temporal head, threshold and fixed-window decoding.

R1@0.5 and R1@0.7 measure whether the highest-ranked interval overlaps any
annotated moment at the specified temporal IoU threshold. mAP averages query AP
at thresholds 0.50, 0.55, ..., 0.95. AP performs one-to-one matching and uses at
most ten confidence-ranked proposals; this demo produces at most three. Queries
with no predictions receive zero recall and AP. All summary rates are percentages;
mean top-1 IoU is a fraction. Invalid or missing query predictions fail validation.

Per-query JSON records retain predictions, ground truth, and failures. The
provenance file records the exact split, checkpoints, encoder configuration,
annotation checksums, script checksums, and base Git revision. Current local source
changes are identified by the recorded script checksums rather than the base Git
revision alone. Model files, videos, and cached features remain ignored by Git;
result tables and provenance can be shared.

Timing logs separate query text encoding, head inference, decoding, and original
video feature extraction. Cached feature access is not fresh indexing latency.
This is a single-seed, small-sample experiment; differences do not establish
statistical significance, and further model changes need a fresh final evaluation
set to preserve an untouched final assessment.

## Metric verification

`results/verification/official_metric_parity.json` records a comparison against
the public QVHighlights evaluator on 100 synthetic queries, including multiple
ground-truth intervals and multiple ranked predictions. The fixture and expected
reference values are saved in `tests/fixtures/official_metrics.json`, so regression
tests need no downloads or scikit-learn. Empty predictions, duplicates, malformed
intervals, and source-disjointness are tested separately.

Reference: https://github.com/jayleicn/moment_detr/tree/main/standalone_eval
