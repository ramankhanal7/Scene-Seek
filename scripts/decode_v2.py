"""Milestone 4: compare interval decoders for every trained model and frozen CLIP.

Re-scores the saved checkpoints (no training). Every decoder setting is tuned on
`select` and reported on `report`. Writes results/v2/milestone4_decoding.json.
Decoders: fixed 14 s window, threshold-and-merge (threshold tuned), multi-length
windows with contrast (tuned), and excess-mass intervals (k tuned).
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scene_seek.io import ROOT, read, save
from scene_seek.experiment import score_all, evaluate
from train_v2 import load_split, build, EXPERIMENTS

METRICS = ('R1@0.5', 'R1@0.7', 'mAP@[0.5:0.95]')
KS = [-.5, -.25, 0., .25, .5, .75, 1., 1.5, 2.]
CONTRASTS = [0., .5, 1., 1.5]


def tune_and_report(sel, sedges, srows, rep, redges, rrows, window):
    allsel = np.concatenate(sel)
    thresholds = sorted({float(np.quantile(allsel, q)) for q in np.arange(.5, .99, .02)})
    m = lambda sc, e, r, dec, **kw: evaluate(sc, e, r, dec, window=window, **kw)[0]
    best = lambda grid, dec, key: max(grid, key=lambda v: m(sel, sedges, srows, dec, **{key: v})['mAP@[0.5:0.95]'])
    thr = best(thresholds, 'threshold', 'threshold')
    con = best(CONTRASTS, 'multi', 'contrast')
    k = best(KS, 'excess', 'k')
    return {'fixed': m(rep, redges, rrows, 'fixed'),
            'threshold': m(rep, redges, rrows, 'threshold', threshold=thr),
            'multi': m(rep, redges, rrows, 'multi', contrast=con),
            'excess': m(rep, redges, rrows, 'excess', k=k)}, {'threshold': thr, 'contrast': con, 'k': k}


def main():
    torch.set_num_threads(4)
    base = read(ROOT/'results/v2/baselines.json')
    window = base['window']
    out = {}
    cache = {}
    def data(slow):
        if slow not in cache:
            cache[slow] = (load_split('select', slow), load_split('report', slow))
        return cache[slow]
    (sel, srows, sedges), (rep, rrows, redges) = data(False)
    res, params = tune_and_report(score_all(None, sel), sedges, srows, score_all(None, rep), redges, rrows, window)
    out['clip'] = {'seeds': [None], 'per_seed': [res], 'params': [params]}
    print('clip', {d: round(r['R1@0.5'], 1) for d, r in res.items()}, flush=True)
    for name, cfg in EXPERIMENTS.items():
        cks = sorted(c for c in (ROOT/'checkpoints/v2').glob(f'{name}_s*.pt') if re.fullmatch(rf'{name}_s\d+\.pt', c.name))
        if not cks:
            continue
        slow = cfg.get('slowfast', False)
        (sel, srows, sedges), (rep, rrows, redges) = data(slow)
        entry = {'seeds': [], 'per_seed': [], 'params': []}
        for ck in cks:
            st = torch.load(ck, map_location='cpu', weights_only=False)
            model = build(st['config'], 2304 if slow else 0); model.load_state_dict(st['model']); model.eval()
            res, params = tune_and_report(score_all(model, sel), sedges, srows, score_all(model, rep), redges, rrows, window)
            entry['seeds'].append(st['seed']); entry['per_seed'].append(res); entry['params'].append(params)
            print(name, st['seed'], {d: round(r['R1@0.5'], 1) for d, r in res.items()}, flush=True)
        out[name] = entry
    for name, e in out.items():
        e['summary'] = {d: {mt: {'mean': float(np.mean([r[d][mt] for r in e['per_seed']])),
                                 'std': float(np.std([r[d][mt] for r in e['per_seed']]))} for mt in METRICS}
                        for d in e['per_seed'][0]}
    save(ROOT/'results/v2/milestone4_decoding.json', out)


if __name__ == '__main__':
    main()
