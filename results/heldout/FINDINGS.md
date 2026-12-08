# Findings for the status report

We implemented and ran a reproducible local evaluation on 21 held-out queries
from 20 source videos. The learned heads used 64 training queries from 61 source
videos and 20 validation queries from 20 other source videos. Source videos were
assigned before training, and two queries were excluded because raw-video timing
was incompatible with their annotations. The convenience sample comes from the
QVHighlights training release; these are not official QVHighlights test scores.

Frozen CLIP similarity with fixed windows achieved R1@0.5 of **47.62% (10/21)**,
compared with **14.29% (3/21)** for the temporal head and **9.52% (2/21)** for the
context-free head using the same fixed-window decoder. Their mAP averaged over
IoU thresholds 0.50 through 0.95 was 24.76%, 9.89%, and 6.27%, respectively.
Each trivial baseline achieved R1@0.5 of 4.76% (1/21).

At the preselected probability threshold of 0.5, both learned heads returned no
intervals on all 21 queries. These failures remain in the denominator and receive
zero recall and AP; the report does not drop them or substitute another decoder.
The fixed-window results show that the learned scores can rank some relevant
moments even though the threshold decoder produces no output.

The context-free checkpoint was selected at epoch 5 (validation BCE 0.5921), and
the temporal checkpoint at epoch 3 (0.5901). By epoch 40 validation losses had
increased to 1.0806 and 1.5339. This is consistent with overfitting or poor
calibration on this small training set, but the current experiment does not
isolate the cause. It does not support claiming that the custom temporal network
outperforms frozen CLIP. The temporal/context-free difference is one successful
query and should not be presented as statistically significant.

The 14-second fixed window was derived from the median training moment length.
It limits boundary accuracy for long events: for example, query 15 has a 58-second
ground-truth event, so even a perfectly positioned 14-second prediction cannot
reach IoU 0.5. This motivates comparing interval decoders on validation data.

Next steps are to expand training data, investigate class imbalance and score
calibration using validation data, compare an existing localization architecture
and a VLM, and evaluate subsequent choices on a fresh final set. The current
held-out split has now been inspected and should be treated as exploratory for
future model development. No thresholds were tuned on these test results.

The local metric implementation was checked against the public official
QVHighlights evaluator on 100 synthetic queries; all five reported aggregate
metrics agreed to two decimal places. Regression tests preserve the reference
fixture and also cover empty predictions, duplicate matches, invalid inputs,
and source-disjoint splitting.
