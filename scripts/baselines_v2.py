"""Trivial and frozen-CLIP baselines on the `report` split (and decoder settings
chosen on `select`), so every milestone has the same reference rows."""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from scene_seek.io import ROOT, save
from scene_seek.evaluation import measure
from scene_seek.experiment import score_all, evaluate, diagnose
from train_v2 import load_split


def main():
    train, train_rows, _ = load_split('train', False)
    window = float(np.median([b-a for r in train_rows for a, b in r['relevant_windows']]))
    select, srows, sedges = load_split('select', False)
    report, rows, edges = load_split('report', False)
    out = {}
    def trivial(fn):
        return measure({r['qid']: [fn(r)] for r in rows}, rows)[0]
    out['whole_video'] = trivial(lambda r: [0., float(r['duration']), 1.])
    out['center_window'] = trivial(lambda r: [(r['duration']-min(window, r['duration']))/2, (r['duration']+min(window, r['duration']))/2, 1.])
    def rnd(r):
        w = min(window, r['duration']); s = random.Random(f"17:{r['qid']}").uniform(0, r['duration']-w)
        return [s, s+w, 1.]
    out['random_window'] = trivial(rnd)
    sel = score_all(None, select)
    rep = score_all(None, report)
    out['clip_fixed'] = evaluate(rep, edges, rows, 'fixed', window=window)[0]
    contrasts = [0., .5, 1., 1.5]
    con = max(contrasts, key=lambda c: evaluate(sel, sedges, srows, 'multi', contrast=c)[0]['mAP@[0.5:0.95]'])
    out['clip_multi'] = evaluate(rep, edges, rows, 'multi', contrast=con)[0]
    # Threshold decoding on raw cosine similarity, threshold tuned on select (fair
    # comparison with the learned heads' tuned threshold).
    allsel = np.concatenate(sel)
    thresholds = [float(np.quantile(allsel, q)) for q in np.arange(.50, .99, .02)]
    thr = max(thresholds, key=lambda th: evaluate(sel, sedges, srows, 'threshold', threshold=th)[0]['mAP@[0.5:0.95]'])
    out['clip_threshold'] = evaluate(rep, edges, rows, 'threshold', threshold=thr)[0]
    save(ROOT/'results/v2/baselines.json', {'window': window, 'report_queries': len(rows), 'clip_contrast': con, 'clip_threshold': thr,
                                            'results': out, 'clip_diagnostics': diagnose(None, report, edges, rows, window)})
    for k, v in out.items():
        print(k, round(v['R1@0.5'], 2), round(v['mAP@[0.5:0.95]'], 2))


if __name__ == '__main__':
    main()
