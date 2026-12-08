# Qualitative examples (demo pipeline on demo sample clips)

**Setup.** We have no team-recorded videos, so these use the demo's sample clips. We kept only the 49 sample clips whose source video is in the **report** split. Those clips are held out from training and from every tuning step, and none are from official val. Each clip is 150 s long and has one annotated query. Every clip went through the demo pipeline exactly as a user would see it:
- Features: the demo's own CLIP extraction (not the packed official features).
- Our model: `residual_rank_context_free` seed 19.
- Baseline: frozen CLIP.
- Decoding: excess-mass decoding for both methods, with k tuned on select.

Each figure shows:
- Both score curves, each rescaled to 0–1.
- Each method's top interval.
- The annotated interval, shaded grey.
- Frames from the centre of the annotation, of our interval and of CLIP's interval.

Examples were picked by fixed rules (`scripts/qualitative_v2.py`), not by hand:
- **Success:** ours IoU ≥ 0.7 and CLIP IoU ≥ 0.5.
- **Wins each way:** the winner's IoU ≥ 0.5 and the gap is ≥ 0.2; the largest gaps were picked.
- **Failure:** both IoUs < 0.3.

**All 49 clips (top-1 interval):**

| Method | R1@0.5 | Mean IoU |
|---|---|---|
| Our model | 59.2% | 0.55 |
| Frozen CLIP | 53.1% | 0.52 |

Ours is better on 18 clips and CLIP is better on 14, by more than 0.05 IoU. With 49 clips this is a small sample. It is consistent with the official val result (near-level with CLIP under excess-mass decoding), not evidence of a bigger gap.

| # | Category | Query | IoU ours | IoU CLIP | What it shows |
|---|---|---|---|---|---|
| 1 | Success | Person makes food in a buffet. | 1.00 | 1.00 | A visually distinctive scene that both methods find exactly. Most of the easy cases look like this. |
| 2 | Success | A man is presenting the weather. | 1.00 | 0.93 | A weather segment inside a news clip. Both find it; our boundaries are slightly tighter. |
| 3 | Success | A woman holding a baby girl on during a Disney ride | 1.00 | 1.00 | Another clear, compositional scene recovered exactly by both. |
| 4 | Ours beats CLIP | Woman in striped shirt paces around a green room. | 0.93 | 0.00 | CLIP's raw similarity is high almost everywhere, so its best interval lands on an unrelated shot. Our correction pushes the off-topic shots near zero, leaving one clean block that matches the annotation. |
| 5 | Ours beats CLIP | An old carpenter takes care of his bedridden mother… | 0.56 | 0.17 | A long, multi-part query. CLIP picks one short peak; our curve supports a longer interval that covers more of the annotated care scenes, though it starts too early. |
| 6 | CLIP beats ours | Mother and son hold and play with a paper airplane | 0.00 | 0.60 | Our model scores a long later stretch highly: the same boy, but reading a book at a table. It picks that 75 s block and misses the airplane shots, which CLIP ranks first. The correction can over-trust scene identity over the specific object. |
| 7 | CLIP beats ours | Waters are rushing causing a waterfall and a mudslide… | 0.41 | 0.62 | Both curves agree on where the event is. Ours keeps scoring the reporter's stand-up afterwards, so its interval runs about 24 s too long. This is a boundary error, not a localisation error. |
| 8 | Failure | Man sits on a bench while a woman is talking. | 0.00 | 0.00 | Both methods fire on a later shot of the same people talking, not the bench. Neither model really grounds "sits on a bench". |
| 9 | Failure | Two women are hanging out in a restaurant together. | 0.00 | 0.00 | The video's last 15 s show the same women in the same restaurant but were not annotated. Both predictions are plausible answers scored as wrong, an annotation-coverage failure. |
| 10 | Failure | Hand picks the portions of his food for the plate. | 0.00 | 0.00 | The whole video is hands eating food, so many segments match equally. Both methods pick other, near-identical eating shots: the query is not specific enough to single out one moment. |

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
1. Our learned correction mostly helps by suppressing clearly off-topic shots (examples 4 and 5), which makes the excess-mass decoder's intervals cleaner.
2. The correction can also over-weight "same people, same setting" and miss the specific object or action (examples 6 and 8).
3. Some apparent failures are partly annotation coverage (9) or queries that are not specific (10). The benchmark metric counts these as zero.

Data: `results/v2/qualitative.json` holds the per-clip IoUs for all 49 clips.
