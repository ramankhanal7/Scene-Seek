"""Choose the model the demo uses and record its decoder settings.

The demo extracts its own CLIP ViT-B/32 features and has no SlowFast extractor,
so it uses a CLIP-only v2 model. The demo runs the temporal design (context from
neighbouring segments), so only temporal CLIP-only experiments are candidates; the
context-free and SlowFast variants stay ablations. Among the candidates (all seeds), the checkpoint
with the best excess-mass mAP on the `select` split is chosen (never official val).
Decoder settings (threshold, excess k) come from results/v2/milestone4_decoding.json,
which tuned them on `select`. Copies the chosen checkpoint (about 1.3 MB) and writes
assets/demo_v2/demo_model.json, both kept in the repository so a fresh clone runs the demo
without the 8 GB feature download or any v2 training.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from scene_seek.io import ROOT, read, save
from scene_seek.experiment import score_all, evaluate
from train_v2 import load_split, build

CANDIDATES = ('residual_bce', 'residual_rank', 'residual_rank_no_clip_term')  # temporal, CLIP-only


def main():
    m4 = read(ROOT/'results/v2/milestone4_decoding.json')
    sel, srows, sedges = load_split('select', False)
    scored = []
    for name in CANDIDATES:
        for seed, prm in zip(m4[name]['seeds'], m4[name]['params']):
            ck = ROOT/f'checkpoints/v2/{name}_s{seed}.pt'
            st = torch.load(ck, map_location='cpu', weights_only=False)
            assert st['model_config']['temporal'] and not st['config'].get('slowfast'), ck
            m = build(st['config'], 0); m.load_state_dict(st['model']); m.eval()
            s = evaluate(score_all(m, sel), sedges, srows, 'excess', k=prm['k'])[0]
            scored.append((s['mAP@[0.5:0.95]'], s['R1@0.5'], name, seed, prm))
            print(name, seed, f"select excess mAP {s['mAP@[0.5:0.95]']:.2f} R1@0.5 {s['R1@0.5']:.1f}")
    mAP, r1, name, seed, prm = max(scored, key=lambda x: (x[0], x[1]))
    pilot_k = sorted({p['k'] for n in ('pilot_tcn_full', 'pilot_tcn_full_replicate', 'pilot_mlp_full') for p in m4[n]['params']})
    dest = ROOT/'assets/demo_v2'
    dest.mkdir(parents=True, exist_ok=True)
    ck = dest/f'{name}_s{seed}.pt'
    for stale in dest.glob('*.pt'):
        if stale != ck:
            stale.unlink()  # one shipped checkpoint; earlier ones remain in git history
    shutil.copyfile(ROOT/f'checkpoints/v2/{name}_s{seed}.pt', ck)
    old = torch.load(ROOT/'checkpoints/tcn.pt', map_location='cpu', weights_only=True) if (ROOT/'checkpoints/tcn.pt').exists() else {}
    out = {'final': {'experiment': name, 'seed': seed, 'checkpoint': str(ck.relative_to(ROOT)),
                     'sha256': hashlib.sha256(ck.read_bytes()).hexdigest(),
                     'description': 'temporal, CLIP-only input: query-conditioned dilated convolutions over neighbouring 2 s segments (no SlowFast)',
                     'select_excess_mAP': mAP, 'select_excess_R1@0.5': r1, 'threshold': prm['threshold'], 'k': prm['k'],
                     'settings_source': f'threshold and k tuned for this checkpoint on select (milestone4_decoding.json)'},
           'clip': {'threshold': m4['clip']['params'][0]['threshold'], 'k': m4['clip']['params'][0]['k'],
                    'settings_source': 'tuned for frozen CLIP on select (milestone4_decoding.json)'},
           # The status-report TCN was never tuned with these decoders; settings are borrowed.
           'old_tcn': {'checkpoint': 'checkpoints/tcn.pt', 'threshold': .5,
                       'k': pilot_k[0] if len(pilot_k) == 1 else .25, 'window': old.get('window', 14.0),
                       'description': 'status-report temporal model (TCN), trained by scripts/train.py on 64 queries',
                       'settings_source': 'NOT tuned for this checkpoint: k is borrowed from the v2 pilot heads '
                                          '(MLP/TCN retrained on the full train split; all chose this k on select), '
                                          'threshold 0.5 and the fixed window are the status-report defaults'},
           'window': read(ROOT/'results/v2/baselines.json')['window'],
           'candidates': [{'experiment': n, 'seed': sd, 'select_excess_mAP': a, 'select_excess_R1@0.5': b} for a, b, n, sd, _ in scored],
           'why': 'The demo runs the temporal design and has no SlowFast extractor: best temporal CLIP-only checkpoint by select-split excess-mass mAP (ties broken by R1@0.5).'}
    save(dest/'demo_model.json', out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
