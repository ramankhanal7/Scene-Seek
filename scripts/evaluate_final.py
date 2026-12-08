"""One-time final evaluation on the official QVHighlights val split (1,549 queries).

The proposal's Week 10 'single final run'. Uses each experiment's saved
checkpoints and the decoder settings chosen on `select`. Do not iterate on
these numbers: they are the fresh, untouched test set.

Decoders: fixed 14 s, threshold, multi-length and excess-mass. The threshold,
contrast and excess k for every model and seed (and for frozen CLIP) are the
values decode_v2.py tuned on `select` (results/v2/milestone4_decoding.json), so
nothing is tuned on the evaluation split.

`--split report` is a dry run on the report split (no --confirm needed); it should
reproduce milestone 4 and writes results/v2/dryrun_report.json instead.
"""
import argparse
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scene_seek.io import ROOT, read, save
from scene_seek.experiment import score_all, evaluate, diagnose
from train_v2 import load_split, build, EXPERIMENTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiments', nargs='+', required=True)
    p.add_argument('--confirm', action='store_true', help='Required: acknowledges this is the one final run.')
    p.add_argument('--split', default='final', choices=['final', 'report', 'select'],
                   help='final = official val (needs --confirm); report/select = dry run that reproduces milestone 4.')
    a = p.parse_args()
    if a.split == 'final' and not a.confirm:
        p.error('Pass --confirm. Run this once, after the model is frozen.')
    base = read(ROOT/'results/v2/baselines.json')
    window = base['window']
    m4 = read(ROOT/'results/v2/milestone4_decoding.json')

    def decoders(sc, edges, rows, prm, win):
        return {'fixed': evaluate(sc, edges, rows, 'fixed', window=win)[0],
                'threshold': evaluate(sc, edges, rows, 'threshold', threshold=prm['threshold'])[0],
                'multi': evaluate(sc, edges, rows, 'multi', contrast=prm['contrast'])[0],
                'excess': evaluate(sc, edges, rows, 'excess', k=prm['k'])[0]}

    out = {'split': a.split, 'decoder_params_from': 'results/v2/milestone4_decoding.json (tuned on select)', 'results': {}}
    for slow in (False, True):
        names = [n for n in a.experiments if EXPERIMENTS[n].get('slowfast', False) == slow]
        if not names and slow:
            continue
        items, rows, edges = load_split(a.split, slow)
        if not slow:
            prm = m4['clip']['params'][0]
            out['results']['clip'] = {'params': prm, **decoders(score_all(None, items), edges, rows, prm, window)}
        for name in names:
            per_seed = []
            for ck in sorted(c for c in (ROOT/'checkpoints/v2').glob(f'{name}_s*.pt') if re.fullmatch(rf'{name}_s\d+\.pt', c.name)):
                st = torch.load(ck, map_location='cpu', weights_only=False)
                prm = m4[name]['params'][m4[name]['seeds'].index(st['seed'])]
                m = build(st['config'], 2304 if slow else 0); m.load_state_dict(st['model']); m.eval()
                sc = score_all(m, items)
                per_seed.append({'seed': st['seed'], 'params': prm, **decoders(sc, edges, rows, prm, st['window'])})
            out['results'][name] = per_seed
    out['queries'] = len(rows)
    save(ROOT/('results/v2/final_official_val.json' if a.split == 'final' else f'results/v2/dryrun_{a.split}.json'), out)
    print(out)


if __name__ == '__main__':
    main()
