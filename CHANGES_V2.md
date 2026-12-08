# Scene Seek v2: changes since the status report

This is a running log of the model work that followed the status report of October 23. For each change it records what we did, why we did it, and how it relates to the original proposal and the status report. It ends with a list of what still has to go into the final report. Result numbers are filled in as each milestone finishes. Until then they are marked _pending_.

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

Results: _pending_

### Milestone 1: full training data from the official features

- `scripts/prepare_official.py` packs the official pre-extracted QVHighlights features: CLIP and SlowFast, 2-second clips, from the Moment-DETR release `moment_detr_features.tar.gz`. It encodes all queries with our own frozen CLIP text encoder.
- **Data source.** The official Google Drive link in the Moment-DETR README has expired. We use a third-party copy on Hugging Face (`dpaul06/QVHighlights_preprocessed`, same file name and size, about 8.1 GB). Jared approved this on December 8. The feature parity check below verifies it against our own CLIP features, and the report must cite it as a mirror.
- **New splits** (`src/scene_seek/qvh.py`). All splits are source-disjoint and deterministic with seed 17. The pilot's 21 test and 20 validation sources never enter training.
  - `train`: about 85% of training-release sources, roughly 6,100 queries.
  - `select`: about 7.5%. Used only to choose checkpoints and decoder settings.
  - `report`: about 7.5%, plus the pilot validation and test sources. Every milestone chart on the results page uses this split.
  - `final`: the official QVHighlights **val** split, 1,549 labelled queries. It is used once, by `scripts/evaluate_final.py --confirm`, after the model is frozen.
- **Feature parity check.** Compares the official CLIP features with our own pipeline on the sample videos, because the demo indexes videos with our own pipeline.
- **Checkpoint selection now uses retrieval mAP on `select`.** Validation loss is still logged.
- The pilot MLP and TCN are retrained unchanged on the full data (`pilot_mlp_full`, `pilot_tcn_full`, `pilot_tcn_full_replicate`). This isolates the effect of data scale.

*Relation to the proposal:* the Week 1 plan was to "download QVHighlights and confirm raw videos and pre-extracted CLIP/SlowFast features load". The status report said we extract our own features instead. We now use the pre-extracted features for training and evaluation and keep our own pipeline for the demo. The proposal's Week 10 plan was to evaluate on the "held-out QVHighlights val split". `final` is that split, which also makes our numbers comparable to published results. The status-report limitation that "these are small-sample results, not official QVHighlights test scores" no longer applies to the final table.

Results: _pending_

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

Results: _pending_

### Milestone 3: ablations (does each part help?)

- `residual_rank_context_free`: kernel-1 blocks, no temporal context. This is the proposal's central ablation, "looking at each segment separately without considering what happens before or after it".
- `residual_rank_no_clip_term`: drops the CLIP similarity term.
- `residual_rank_slowfast`: adds the official SlowFast motion features. The proposal argued that neighbouring frames are needed to tell apart actions that look alike in single frames, and this tests that directly.

Results: _pending_

### Milestone 4: variable-length decoding

`decode_multi` in `src/scene_seek/decoding.py` slides windows of 4, 8, 14, 24, 40 and 70 seconds. Each window is scored as the mean score inside it minus a contrast weight times the mean score outside it. The contrast is chosen on `select`. The threshold for threshold decoding is now also chosen on `select`, which fixes the status report's issue that "both learned models returned no intervals at the initial 0.5 probability threshold". Fixed-window decoding (14 s) is kept as a comparison. Ground-truth moments range from 2 to 54 seconds (10th to 90th percentile, median 16), so a single window cannot fit them.

*Relation to the proposal:* the proposal (Week 4) planned to compare decoding strategies such as threshold-and-merge and top-k proposals, and the status report listed "score calibration and threshold selection using validation data". Learned start/end boundary heads are a stretch goal.

Results: _pending_

## How to reproduce

```sh
# 0. Diagnostics on the existing pilot models (needs only the sample videos)
.venv/bin/python scripts/diagnose_pilot.py
# 1. Download moment_detr_features.tar.gz (Moment-DETR README, about 8 GB) to data/official/.
#    No need to extract it: features are packed straight from the tarball (about 3 GB result).
.venv/bin/python scripts/prepare_official.py --tar data/official/moment_detr_features.tar.gz --device mps
.venv/bin/python scripts/baselines_v2.py
.venv/bin/python scripts/train_v2.py --milestone 1
.venv/bin/python scripts/train_v2.py --milestone 2
.venv/bin/python scripts/train_v2.py --milestone 3
.venv/bin/python scripts/progress_v2.py   # writes results/v2/progress.json for the results page
# Once, after freezing the model:
.venv/bin/python scripts/evaluate_final.py --experiments <names> --confirm
.venv/bin/python -m unittest discover -s tests -v
```

## Still to add for the final report

- [ ] Milestone 0–4 tables and plots, from `results/v2/progress.json`.
- [ ] Final table on official QVHighlights val: trivial baselines, frozen CLIP, the pilot heads trained on full data, our v2 model, and its ablations (context-free, no CLIP term, SlowFast), as mean ± std over 3 seeds.
- [ ] Published reference rows (Moment-DETR, QD-DETR) on QVHighlights val, cited and marked as not run by us.
- [ ] Feature parity numbers (official compared with our CLIP features), and what they mean for the demo.
- [ ] Ablations the proposal promised that are not yet done: segment length (1, 2, 4 s; needs our own feature pipeline) and receptive field and dilation depth. Either run them or say explicitly that they were cut.
- [ ] Latency: indexing time compared with query time, reported separately as the proposal says. The timing logs already exist in `results/heldout/`.
- [ ] Our own recorded and annotated clip set (the proposal targets 25–30 clips) and the user study (about 10 participants): run them in reduced form, or state that they were cut.
- [ ] The demo should use the v2 model. The interface still loads the pilot heads.
- [ ] A limitations section: frozen CLIP and SlowFast encoders, a single dataset, and no learned boundary heads unless we add them.
