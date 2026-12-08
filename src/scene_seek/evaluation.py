"""Dependency-free moment retrieval metrics and source-disjoint splitting."""
import math
from .io import fingerprint
from .decoding import iou

PROTOCOL = 'source-disjoint-60-20-20-v1'


def source_id(vid):
    return vid.rsplit('_', 2)[0]


def partition(rows):
    sources = sorted({source_id(r['vid']) for r in rows}, key=lambda s: fingerprint(['17', s]))
    if len(sources) < 5:
        raise ValueError('At least five source videos are required for train/validation/test.')
    n = max(1, len(sources) // 5)
    assignment = {s: ('test' if i < n else 'validation' if i < 2*n else 'train')
                  for i, s in enumerate(sources)}
    return {name: [r for r in rows if assignment[source_id(r['vid'])] == name]
            for name in ('train', 'validation', 'test')}


def average_precision(predictions, truth, threshold):
    if not truth:
        raise ValueError('Ground truth must contain an interval.')
    matched = set()
    precisions, recalls = [0.], [0.]
    for rank, pred in enumerate(sorted(predictions, key=lambda x: -x[2])[:10], 1):
        order = sorted(range(len(truth)), key=lambda j: -iou(pred, truth[j]))
        for j in order:
            if j not in matched and iou(pred, truth[j]) >= threshold:
                matched.add(j)
                break
        precisions.append(len(matched)/rank)
        recalls.append(len(matched)/len(truth))
    precisions.append(0.); recalls.append(1.)
    for j in range(len(precisions)-2, -1, -1):
        precisions[j] = max(precisions[j], precisions[j+1])
    return sum((recalls[j]-recalls[j-1])*precisions[j]
               for j in range(1, len(recalls)) if recalls[j] != recalls[j-1])


def measure(predictions, rows):
    if not rows:
        raise ValueError('No evaluation queries.')
    if len({r['qid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate ground-truth query IDs.')
    if set(predictions) != {r['qid'] for r in rows}:
        raise ValueError('Prediction query IDs must exactly match ground truth.')
    details = []
    aps = []
    for r in rows:
        p = predictions[r['qid']]
        for a, b, score in p:
            if not all(math.isfinite(v) for v in (a, b, score)) or not 0 <= a < b <= r['duration']:
                raise ValueError(f'Invalid interval for query {r["qid"]}')
        p = sorted(p, key=lambda x: -x[2])
        best = max((iou(p[0], g) for g in r['relevant_windows']), default=0.) if p else 0.
        ap = [average_precision(p, r['relevant_windows'], round(.5+.05*j, 2)) for j in range(10)]
        aps.append(ap)
        details.append({'qid': r['qid'], 'vid': r['vid'], 'query': r['query'],
                        'ground_truth': r['relevant_windows'], 'predictions': p,
                        'top1_iou': best, 'no_prediction': not p})
    n = len(rows)
    summary = {'queries': n, 'R1@0.5': 100*sum(r['top1_iou'] >= .5 for r in details)/n,
               'R1@0.7': 100*sum(r['top1_iou'] >= .7 for r in details)/n,
               'mAP@0.5': 100*sum(a[0] for a in aps)/n,
               'mAP@0.75': 100*sum(a[5] for a in aps)/n,
               'mAP@[0.5:0.95]': 100*sum(sum(a) for a in aps)/(10*n),
               'mean_top1_iou': sum(r['top1_iou'] for r in details)/n,
               'no_prediction_queries': sum(r['no_prediction'] for r in details)}
    return summary, sorted(details, key=lambda r: (r['top1_iou'], r['qid']))
