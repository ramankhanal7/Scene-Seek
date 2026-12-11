# Scene Seek v2: changes since the status report

This is a running log of the model work that followed the status report of October 23. For each change it records what we did, why we did it, and how it relates to the original proposal and the status report. It is the technical change log for the code submission. All milestones are finished. Result numbers live in `results/v2/` (tables in `results/v2/report_tables.md`, figures in `results/v2/figures/`). The write-up and every number quoted for the report are in `../Final Report Updates.md`, so this file does not repeat them.

## Why we changed course

The status report found that frozen CLIP beat both of our learned heads on the 21 held-out queries: 47.6% R1@0.5 for CLIP, 14.3% for the temporal model and 9.5% for the context-free model. At threshold 0.5, neither head returned any interval. The status report said we would next compare an existing architecture (such as Moment-DETR) and a VLM.

We revised that plan. Our contribution stays **our own model**. Existing architectures become reference rows only, and we take their published numbers rather than re-running them. A review of the code then found the cause of the gap:

- **The pilot heads learned nothing beyond the base rate.** Predicting the constant 0.31 for every segment gives a validation BCE of 0.5898. The selected checkpoints scored 0.5901 (TCN, epoch 3) and 0.5921 (MLP, epoch 5). Checkpoints were chosen by validation loss, so near-constant early epochs won.
- **They were trained on 64 queries.** The QVHighlights training release has 7,218. The demo's 128-video sample also served as the training set.
- **The 512→32 projections discard CLIP's matching signal.** With 64 queries, the head cannot learn that signal back.
- **The TCN's top window touched the start or end of the video on 17 of 21 test queries.** CLIP's did so on 2 of 21. Nearly every video is exactly 150 seconds long, so zero padding gives the model a reliable position cue. Real answers touch a boundary on 37% of training queries.

## Milestones and changes

### Milestone 0: diagnostics on the pilot models

`scripts/diagnose_pilot.py` writes `results/v2/milestone0_diagnostics.json`. It covers:

- **Validation BCE compared with a constant predictor.** Tests whether the heads learned anything at all.
- **Query sensitivity.** Swaps in a query from a different video, or zeroes the query. A model that reads the query should lose accuracy and pick different windows.
- **Segment shuffle.** A model that uses temporal order should get worse when the segments are shuffled.
- **Boundary pick rate.** Measures this for CLIP, MLP and TCN, then retrains the TCN with the same recipe using zero padding and replicate padding.
- **Overfitting 8 queries.** Confirms the network can memorise a tiny batch, which separates a capacity problem from a data and objective problem.

Code changes: `RelevanceModel` gets an optional `padding` argument. The default (`'zeros'`) reproduces the status-report model exactly, and the existing checkpoints still load.

*Relation to the proposal:* Week 4 said "temporal model that beats context-free baseline. If not, investigate the issue." This milestone is that investigation.

Results: `results/v2/milestone0_diagnostics.json`; figures `m0_query_sensitivity.png`, `m0_boundary_picks.png`.

### Milestone 1: full training data from the official features

- `scripts/prepare_official.py` packs the official pre-extracted QVHighlights features: CLIP and SlowFast, 2-second clips, from the Moment-DETR release `moment_detr_features.tar.gz`. It encodes all queries with our own frozen CLIP text encoder.
- **Data source.** The official Google Drive link in the Moment-DETR README has expired. We use a third-party copy on Hugging Face (`dpaul06/QVHighlights_preprocessed`, same file name and size, about 8.1 GB). Jared approved this on December 8. The feature parity check below verifies it against our own CLIP features, and the report must cite it as a mirror.
- **New splits** (`src/scene_seek/qvh.py`). All splits are source-disjoint and deterministic with seed 17. The pilot's 21 test and 20 validation sources never enter training.
  - `train`: about 85% of training-release sources, 6,003 queries.
  - `select`: about 7.5%. Used only to choose checkpoints and decoder settings.
  - `report`: about 7.5%, plus the pilot validation and test sources. Every milestone table and figure uses this split.
  - `final`: the official QVHighlights **val** split, 1,550 labelled queries. It was used once, on December 8, by `scripts/evaluate_final.py --confirm`, after all models were frozen (`results/v2/final_official_val.json`). It must not be used again.
- **Feature parity check.** Compares the official CLIP features with our own pipeline on the sample videos, because the demo indexes videos with our own pipeline.
- **Checkpoint selection now uses retrieval mAP on `select`.** Validation loss is still logged.
- The pilot MLP and TCN are retrained unchanged on the full data (`pilot_mlp_full`, `pilot_tcn_full`, `pilot_tcn_full_replicate`). This isolates the effect of data scale.

*Relation to the proposal:* the Week 1 plan was to "download QVHighlights and confirm raw videos and pre-extracted CLIP/SlowFast features load". The status report said we extract our own features instead. We now use the pre-extracted features for training and evaluation and keep our own pipeline for the demo. The proposal's Week 10 plan was to evaluate on the "held-out QVHighlights val split". `final` is that split, which also makes our numbers comparable to published results. The status-report limitation that "these are small-sample results, not official QVHighlights test scores" no longer applies to the final table.

Results: `results/v2/data_report.json` (split sizes, feature parity), `results/v2/runs/pilot_*`.

### Milestone 2: a CLIP-residual model and a ranking objective

`ResidualRelevanceModel` in `src/scene_seek/models.py` computes:

```
logit = a · cos(CLIP segment, CLIP query) + b + learned correction
```

- The correction comes from width-128 normalised projections. They fuse video, query, their product and the CLIP similarity, then pass through query-conditioned (FiLM) dilated temporal blocks with replicate padding.
- The correction head starts at zero, so the untrained model ranks exactly like frozen CLIP. A unit test checks this. Training can only help if the learned part adds something, and "correction off" is a clean ablation.

`src/scene_seek/losses.py` defines the training objective:

- Foreground BCE, as before.
- A **within-video ranking loss**: every relevant segment should outscore every irrelevant segment of the same video for the same query.
- **Mismatched-query negatives**: each video is paired with a query from another video. Those scores should be low, and lower than the true query's scores on the true moment. This forces the model to use the query. The review suggested "hard negatives with similar objects but different actions", but QVHighlights has no labels for those. Almost every video has exactly one query (7,218 queries across 7,100 videos), so the negatives come from other videos.

Experiments: `residual_bce` (BCE only) and `residual_rank` (BCE, ranking and mismatch), each run with 3 seeds.

*Relation to the proposal:* the proposal's model was to "combine the query encoding with each segment's encoded features and learn to predict whether the segment belongs to the queried event", with a TCN that has "query conditioning at every position". This is still that model. What changed is that it keeps CLIP's similarity signal and learns a correction on top of it, and it trains for ranking rather than foreground probability alone.

Results: `results/v2/runs/residual_*`; figure `main_comparison*.png`.

### Milestone 3: ablations (does each part help?)

- `residual_rank_context_free`: kernel-1 blocks, no temporal context. This is the proposal's central ablation, "looking at each segment separately without considering what happens before or after it".
- `residual_rank_no_clip_term`: drops the CLIP similarity term.
- `residual_rank_slowfast`: adds the official SlowFast motion features. The proposal argued that neighbouring frames are needed to tell apart actions that look alike in single frames, and this tests that directly.

Results: `results/v2/runs/residual_rank_*`; figure `ablations.png`.

### Milestone 4: variable-length decoding

Two variable-length decoders were added in `src/scene_seek/decoding.py`:

- **`decode_excess` (excess-mass).** This is the best decoder for every model and the demo default. Each segment counts as (score − τ) × width, with τ = mean + k·std of that video's scores. The decoder takes the interval with the largest total excess, then applies NMS. k is chosen on `select`.
- **`decode_multi`.** It slides windows of 4, 8, 14, 24, 40 and 70 seconds. Each window is scored as the mean score inside it minus a contrast weight times the mean score outside it. The contrast is chosen on `select`. The threshold for threshold decoding is now also chosen on `select`, which fixes the status report's issue that "both learned models returned no intervals at the initial 0.5 probability threshold". Fixed-window decoding (14 s) is kept as a comparison. Ground-truth moments range from 2 to 54 seconds (10th to 90th percentile, median 16), so a single window cannot fit them.

*Relation to the proposal:* the proposal (Week 4) planned to compare decoding strategies such as threshold-and-merge and top-k proposals, and the status report listed "score calibration and threshold selection using validation data". Learned start/end boundary heads are a stretch goal.

Results: `results/v2/milestone4_decoding.json`; figure `decoders.png`. `scripts/decode_v2.py` tunes the parameters on `select` and scores `report`.

### Demo (December 8)

- **The demo now runs our temporal model** (updated December 9; it first shipped with the context-free variant).
  - It loads `residual_bce`, seed 18: the temporal CLIP-residual model trained with BCE.
  - `scripts/select_demo_model.py` chose it as the best temporal, CLIP-only checkpoint by excess-mass mAP on `select`. The candidates were `residual_bce`, `residual_rank` and `residual_rank_no_clip_term`, all seeds. The scores of every candidate are recorded in `demo_model.json`.
  - The context-free and SlowFast variants remain ablations only.
- **Why CLIP-only:** the demo has no SlowFast extractor. Latency, qualitative examples and the screenshots outside the repo were re-run with this model on December 9. The decision is documented in `../Final Report Updates.md`.
- **Shipped with the code.** The checkpoint (1.7 MB) and its decoder settings are in `assets/demo_v2/`, so a fresh clone runs without the feature download or v2 training. If the checkpoint is missing or its sha256 does not match, the demo falls back to CLIP and the old model with a warning.
- **Methods shown:** our model, frozen CLIP, and the status-report temporal model (`checkpoints/tcn.pt`, trained by the original setup).
- **Decoders:** excess-mass (the default), threshold-and-merge, and fixed windows.
- **Decoder settings:** for our model and CLIP they were tuned on `select`. The old model's settings are borrowed: k from the v2 pilot heads, plus its original threshold of 0.5 and 14 s window. They were not tuned for that checkpoint, and the UI says so.
- **FFmpeg:** if FFmpeg is not on PATH, the demo tries the optional `static-ffmpeg` binaries.
- **Latency:** `scripts/latency_v2.py` writes `results/v2/latency.json`.
- **Qualitative examples:** `scripts/qualitative_v2.py` writes `results/v2/qualitative.md`. It uses the 49 demo clips from the `report` split.

### UI and reel builder (December 9–11)

**The model is unchanged.** `models.py`, `encoding.py`, `decoding.py`, the demo checkpoint and `/api/predict` (its behaviour and its labels) were not touched. Everything below is interface and plumbing around the same predictions.

- **Interface:** `ui/` is now plain JavaScript modules in `ui/js/`, with no build step.
  - The Search view has a video picker with held-out clips first, a relevance curve with match bands, trim handles, and the annotated moment for held-out clips. Compare methods replaces the method tabs; the method names are unchanged.
  - The Reel view has a saved, reorderable storyboard, a preview player, export, script mode with Swap, and single-clip download.
- **Server plumbing** (`src/scene_seek/demo.py`, plus `export.py` and `my_videos.py`):

  | Endpoint or change | What it does |
  |---|---|
  | Static files | Any file under `ui/`, with a path check, an extension allowlist (`.html .js .css .svg .ico`) and fixed content types. This replaces the three-file whitelist. |
  | `GET /api/videos` | Adds display name, duration, size, source, the held-out flag and, for the 49 held-out clips only, their annotated queries and windows (from `results/v2/qualitative.json`), plus the tuned thresholds. Lengths are cached in `data/catalog_cache.json`. |
  | `GET /thumb/<vid>.jpg?t=<s>` | A 320 px frame from FFmpeg, cached in `data/thumbs/`. At most 3 FFmpeg processes run at once. |
  | `POST /api/export`, `GET /export/<id>.mp4` | `src/scene_seek/export.py` joins the requested shots with FFmpeg: frame-accurate cuts or fade through black, normalized to 30 fps, 48 kHz stereo and a 16:9 frame. The only request values that reach FFmpeg are numbers; file paths come from the catalog. Exports have their own lock (a second export gets 409, and searches keep working). Files go to `data/exports/`, which keeps the 10 newest. `?download=1` names the file. |
  | `data/my_videos/` | `src/scene_seek/my_videos.py`: at startup, videos in this folder are converted once to a browser-safe MP4 and added to the catalog as `my-<12 hex of the file's sha256>`. Files that can't be used are skipped with a warning. |
  | `POST /api/upload` | The same registration for a browser upload (up to 300 MB and 10 minutes). It is streamed to disk under a server-chosen name. |

- **Choosing between videos (`scripts/cross_video_v2.py` → `results/v2/cross_video.json`):**
  - **Method:** for each of the 49 held-out demo clips' annotated queries, all 49 clips are ranked, and the result is whether the annotated clip comes first. The rules for the two decisions below were fixed in the script's docstring before it ran.
  - **Our model's confidence** (mean probability inside its top interval): video R@1 42.9%, R@3 73.5%, median rank 2, corpus moment R1@0.5 24.5%.
  - **CLIP** (mean cosine inside its top interval): 55.1%, 73.5%, rank 1, 30.6%. Chance is 2.0% (R@1) and 6.1% (R@3).
  - **Decision 1:** our model is more than 5 points below CLIP, so script mode ranks candidates by CLIP's mean cosine inside our model's interval, and our model still sets start and end. That ranking measured R@1 61.2% (30 of 49), R@3 81.6%, corpus moment R1@0.5 32.7%.
  - **Decision 2:** the weak-match flag was dropped. Correct clips passed the tuned threshold less often than the best wrong clip (87.8% vs 98.0%).
  - **Caveats:** generic queries make this a lower bound, the library is small, and the decisions were made on these same 49 clips.
- **Tests:**
  - `tests/test_export.py` covers request validation and the FFmpeg command. Its integration test exports 3 shots from 2 videos and checks length (7.0 s), size, audio/video sync (within 0.1 s) and that each shot is the requested one, in order, by comparing frames with the sources.
  - `tests/test_ui_server.py` covers path traversal, the thumbnail and export routes, the held-out catalog, your own videos and uploads.

### Provenance

`scripts/provenance_v2.py` writes `checkpoints/v2/MANIFEST.json`. It records the following for each checkpoint:

- sha256, experiment, seed and selected epoch.
- Its stored config, and whether that config still equals `EXPERIMENTS`. All 24 checkpoints match.
- The matching `results/v2/runs/.../summary.json` and its sha256.

For the data and code it records:

- sha256 of the sorted query-id list for each split, and a check that the packed cache holds exactly those ids.
- sha256 of every packed feature file, and the feature mirror URL.
- The git commit.
- Whether each training-code file is unchanged since the first checkpoint was written.

Limits:

- No commit hash was stored at training time. Commit 7e18eff was made about 20 minutes after the last checkpoint. The training files' modification times show they did not change after training started.
- The one exception is `experiment.py`. During training it gained the excess-mass option in `decode_all`. Checkpoint selection uses fixed-window decoding, which that edit did not touch.
- The feature archive was streamed and never kept, so its own hash is unknown. The packed cache is hashed instead.

`tests/test_provenance.py` checks the configs and the manifest hashes. It skips on a fresh clone that has no checkpoints.

### Negative sampling check

`mismatched_query` uses `query.roll(1, 0)`, so each training item is paired with the previous query in its shuffled batch of 32. The rates below were measured over one exact seed-17 epoch (6,003 pairs) and 20 further shuffled epochs (120,060 pairs).

| Check | Result |
|---|---|
| Same video | 0 in the seed-17 epoch; 2 of 120,060 overall (0.002%). Only 101 of 5,902 training videos have a second query. |
| Same source video (a different 150 s clip of the same YouTube video) | 0.05% |
| Near-duplicate query (CLIP text cosine > 0.9) | 0.006% |
| CLIP text cosine > 0.8 | 0.46% |
| Leakage | None. Negatives come only from the current training batch. `train` shares no videos or sources with `select`, `report` or `final`. |

These false-negative rates are negligible, so the loss code was left unchanged and nothing was retrained.

## How to reproduce

```sh
# 0. Diagnostics on the existing pilot models (needs only the sample videos)
.venv/bin/python scripts/diagnose_pilot.py
# 1. Download moment_detr_features.tar.gz (about 8 GB; the Hugging Face mirror above) to data/official/.
#    No need to extract it: features are packed straight from the tarball (about 3.4 GB result).
.venv/bin/python scripts/prepare_official.py --tar data/official/moment_detr_features.tar.gz --device mps
.venv/bin/python scripts/baselines_v2.py
.venv/bin/python scripts/train_v2.py --milestone 1
.venv/bin/python scripts/train_v2.py --milestone 2
.venv/bin/python scripts/train_v2.py --milestone 3
.venv/bin/python scripts/decode_v2.py           # milestone 4: decoder tuning on select, scored on report
.venv/bin/python scripts/progress_v2.py
.venv/bin/python scripts/report_assets.py       # tables and figures
.venv/bin/python scripts/provenance_v2.py       # checkpoints/v2/MANIFEST.json
.venv/bin/python scripts/select_demo_model.py   # assets/demo_v2 (the demo model)
.venv/bin/python scripts/latency_v2.py
.venv/bin/python scripts/qualitative_v2.py
.venv/bin/python scripts/cross_video_v2.py      # choosing between videos for script mode
# Done once on December 8, after freezing all models. Do not run again:
# .venv/bin/python scripts/evaluate_final.py --confirm
.venv/bin/python -m unittest discover -s tests -v
```

## Status

Done:
- Milestones 0–4.
- The one-time official val evaluation.
- Published reference rows, checked against the papers.
- Feature parity.
- Latency.
- Qualitative examples.
- The demo on the v2 model.
- The provenance manifest.
- The negative-sampling check.
- The UI and reel builder: multi-description assembly across videos with Swap, MP4 export, single-clip download and your own videos (see "UI and reel builder" above).

The write-up, with all numbers, is `../Final Report Updates.md`.

Cut (the report should say so):
- The user study.
- The team-recorded clip set; demo sample clips are used instead.
- The segment-length and receptive-field ablations.
- Live SlowFast extraction in the demo (future work).
