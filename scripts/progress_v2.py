"""Collect every milestone's results into results/v2/progress.json (feeds the results page)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from scene_seek.io import ROOT, read, save

METRICS = ('R1@0.5', 'R1@0.7', 'mAP@[0.5:0.95]')


def main():
    v2 = ROOT/'results/v2'
    out = {'pilot': read(ROOT/'results/heldout/summary.json') if (ROOT/'results/heldout/summary.json').exists() else None}
    for name in ('milestone0_diagnostics', 'baselines', 'data_report', 'milestone4_decoding', 'final_official_val'):
        if (v2/f'{name}.json').exists():
            out[name] = read(v2/f'{name}.json')
    runs = {}
    for f in sorted((v2/'runs').glob('*/seed*/summary.json')):
        s = read(f)
        runs.setdefault(s['experiment'], []).append({**s, 'history': read(f.parent/'history.json')})
    agg = {}
    for name, seeds in runs.items():
        entry = {'milestone': seeds[0]['milestone'], 'config': seeds[0]['config'], 'seeds': [s['seed'] for s in seeds],
                 'train_queries': seeds[0]['train_queries'], 'report_queries': seeds[0]['report_queries'], 'decoders': {},
                 'diagnostics': {k: float(np.mean([s['diagnostics'][k] for s in seeds])) for k in seeds[0]['diagnostics']},
                 'history': [s['history'] for s in seeds]}
        for dec in seeds[0]['results']:
            entry['decoders'][dec] = {m: {'mean': float(np.mean([s['results'][dec][m] for s in seeds])),
                                          'std': float(np.std([s['results'][dec][m] for s in seeds]))} for m in METRICS}
        agg[name] = entry
    out['experiments'] = agg
    save(v2/'progress.json', out)
    print('wrote', v2/'progress.json', 'experiments:', ', '.join(agg) or 'none')


if __name__ == '__main__':
    main()
