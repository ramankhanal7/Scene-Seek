# Qualitative examples (demo pipeline on demo sample clips)

**Setup.** We have no team-recorded videos, so these use the demo's sample clips. We kept the 49 sample clips whose source video is in the held-out **report** split. Those clips are never used for training or tuning, and none are from official val. Each clip is 150 s long and has one annotated query.

Every clip goes through the demo pipeline as a user would run it:
- Features: the demo's own CLIP extraction.
- Our model: the demo model, **temporal and CLIP-only** (`assets/demo_v2/residual_bce_s18.pt`).
- Baseline: frozen CLIP.
- Decoding: excess-mass for both methods, with k tuned on select.

Each figure shows:
- Both score curves, each rescaled to 0–1.
- Each method's top interval.
- The annotated interval, shaded.
- Frames from the centre of the annotation, of our interval and of CLIP's interval.

Examples are picked by fixed rules in `scripts/qualitative_v2.py`, not by hand:
- **Success:** ours IoU ≥ 0.7 and CLIP IoU ≥ 0.5.
- **Wins each way:** the winner's IoU ≥ 0.5 and the gap is ≥ 0.2; the largest gaps are picked.
- **Failure:** both IoUs < 0.3.

**All 49 clips, top-1 interval:**

| Method | R1@0.5 | Mean IoU |
|---|---|---|
| Our model | 53.1% | 0.53 |
| Frozen CLIP | 53.1% | 0.52 |

Ours is better on 17 clips and CLIP is better on 17 (by more than 0.05 IoU). With 49 clips this is a tie. That matches official val, where the two are about level under excess-mass decoding.

The earlier context-free demo model scored 59.2% vs. 53.1% on the same clips. That gap is within what 49 clips can resolve, so it says nothing about which design is better.

| # | Category | Query | IoU ours | IoU CLIP | What it shows |
|---|---|---|---|---|---|
| 1 | Success (both methods find it) | A man is creeping through the brush with camouflage on and a hood over his hat. | 1.00 | 0.60 | Our curve drops sharply at the end of the stalking shot, so the interval stops exactly at 30 s. CLIP stays high through a later close-up and runs to 50 s. The temporal correction gives cleaner boundaries. |
| 2 | Success (both methods find it) | Woman leaves the frame to drink in a kid. | 1.00 | 0.86 | Both methods find the moment; ours matches the annotated span exactly. |
| 3 | Success (both methods find it) | Man walks onto a motorcycle then drives away. | 1.00 | 0.76 | Both methods find the moment; our boundaries are tighter. |
| 4 | Our model beats CLIP | Hand picks the portions of his food for the plate. | 0.86 | 0.00 | The whole video is hands and food, and CLIP picks a near-identical eating shot later on. Our model keeps the annotated banana-leaf meal (IoU 0.86). With the context-free model, this same clip was a miss for both methods. |
| 5 | Our model beats CLIP | Woman in striped shirt paces around a green room. | 0.82 | 0.00 | Same clip as the earlier context-free run. Our correction pushes the off-topic shots down and leaves one block on the green room. |
| 6 | CLIP beats our model | A woman walks around an empty restaurant and talks to the waitress about it. | 0.00 | 0.94 | Our model scores the opening talking-head segment highest and misses the restaurant walk-through at the end, which CLIP ranks first. The correction over-trusts the vlogger's on-camera talking style. |
| 7 | CLIP beats our model | Woman in red top monologues with with white pillows on the couch behind her. | 0.00 | 0.86 | Our scores are near the top for almost the whole video, because the same woman is on the same couch throughout. The excess-mass threshold then picks an arbitrary early stretch. A flat curve gives the decoder nothing to work with. |
| 8 | Failure (both miss) | Man sits on a bench while a woman is talking. | 0.00 | 0.00 | Both methods fire on a later shot of the same people talking, not on the bench, as in the context-free run. |
| 9 | Failure (both miss) | two teens retrieve a cupcake two teens retrieve a cupcake from a vending machinefrom a … | 0.00 | 0.00 | Both methods pick the first visit to the cupcake machine, which is visually the same as the annotated retrieval later on. The query is duplicated text from the annotation. |
| 10 | Failure (both miss) | Vlogger is playing first person shooters. | 0.07 | 0.08 | The annotation is ten short scattered game-play bursts. Both methods pick one long block in the middle. A single-interval decoder cannot match a fragmented answer. |

![1](figures/qual_01.png)
![2](figures/qual_02.png)
![3](figures/qual_03.png)
![4](figures/qual_04.png)
![5](figures/qual_05.png)
![6](figures/qual_06.png)
![7](figures/qual_07.png)
![8](figures/qual_08.png)
![9](figures/qual_09.png)
![10](figures/qual_10.png)

**Patterns for the report:**
1. The temporal correction mostly helps in two ways: by suppressing off-topic shots, and by giving sharper drops at scene changes, which tightens boundaries (examples 1, 4 and 5).
2. It can over-trust "same person, same setting". When the subject is on screen the whole time, its curve goes flat and the decoder has nothing to work with (examples 6 and 7).
3. Some failures come from the annotations: the answer is fragmented across the video (10), or a visually identical moment elsewhere is not annotated (9). The metric scores these as zero.

Data: `results/v2/qualitative.json` has the per-clip IoUs for all 49 clips.
