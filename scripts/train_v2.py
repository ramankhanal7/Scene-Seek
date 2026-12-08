"""Train Scene Seek v2 experiments on the full official QVHighlights train release.

Each named experiment is one row of the plan. Checkpoints are selected on the
`select` split by retrieval mAP (not loss); results are reported on the separate
`report` split. Official val (`final`) is only touched by evaluate_final.py.

  python scripts/train_v2.py --experiment residual_rank --seeds 17 18 19
  python scripts/train_v2.py --list
"""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from scene_seek.io import ROOT, save
from scene_seek import qvh
from scene_seek.models import RelevanceModel, ResidualRelevanceModel
from scene_seek.losses import objective
from scene_seek.experiment import score_all, evaluate, diagnose

EXPERIMENTS = {
    # Milestone 1: same pilot heads, 100x more data, checkpoint chosen by retrieval.
    'pilot_mlp_full': dict(milestone=1, model='pilot', kind='mlp', lr=1e-3),
    'pilot_tcn_full': dict(milestone=1, model='pilot', kind='tcn', lr=1e-3),
    'pilot_tcn_full_replicate': dict(milestone=1, model='pilot', kind='tcn', padding='replicate', lr=1e-3),
    # Milestone 2: CLIP-residual model; loss ablation.
    'residual_bce': dict(milestone=2, model='residual'),
    'residual_rank': dict(milestone=2, model='residual', rank_weight=1., mismatch_weight=1.),
    # Milestone 3: does temporal context help? does the CLIP term? does motion?
    'residual_rank_context_free': dict(milestone=3, model='residual', temporal=False, rank_weight=1., mismatch_weight=1.),
    'residual_rank_no_clip_term': dict(milestone=3, model='residual', use_similarity=False, rank_weight=1., mismatch_weight=1.),
    'residual_rank_slowfast': dict(milestone=3, model='residual', slowfast=True, rank_weight=1., mismatch_weight=1.),
}


def build(cfg, extra_dim):
    if cfg['model'] == 'pilot':
        return RelevanceModel(cfg['kind'], 32, 2, .2, cfg.get('padding', 'zeros'))
    return ResidualRelevanceModel(width=cfg.get('width', 128), layers=cfg.get('layers', 3),
                                  temporal=cfg.get('temporal', True), use_similarity=cfg.get('use_similarity', True),
                                  extra_dim=extra_dim)


def collate(items):
    v, q, t = zip(*items)
    mask = pad_sequence([torch.ones(len(x)) for x in v], batch_first=True)
    return pad_sequence(v, batch_first=True).float(), torch.stack(q), pad_sequence(t, batch_first=True), mask


def load_split(name, slowfast, limit=0):
    data = qvh.Packed(name, slowfast)
    idx = range(len(data)) if not limit else range(min(limit, len(data)))
    items = [data.item(i) for i in idx]
    rows = [data.rows[i] for i in idx]
    edges = [data.edges(i) for i in idx]
    return items, rows, edges


def run(name, cfg, seed, epochs, limit, out_root):
    torch.manual_seed(seed); np.random.seed(seed)
    slow = cfg.get('slowfast', False)
    train, train_rows, _ = load_split('train', slow, limit)
    select, select_rows, select_edges = load_split('select', slow)
    report, report_rows, report_edges = load_split('report', slow)
    window = float(np.median([b-a for r in train_rows for a, b in r['relevant_windows']]))
    model = build(cfg, 2304 if slow else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', 3e-4), weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history, best, best_state, best_epoch = [], -1., None, 0
    for epoch in range(1, epochs+1):
        model.train()
        t0 = time.time()
        order = torch.randperm(len(train)).tolist()
        parts_sum = {}
        for s in range(0, len(order), 32):
            v, q, t, m = collate([train[i] for i in order[s:s+32]])
            opt.zero_grad()
            loss, parts = objective(model, v, q, t, m, cfg.get('rank_weight', 0.), cfg.get('mismatch_weight', 0.))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            for k, x in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.)+x
        sched.step()
        model.eval()
        with torch.inference_mode():
            v, q, t, m = collate(select)
            select_bce = float(objective(model, v, q, t, m)[0])
        scores = score_all(model, select)
        summary, _ = evaluate(scores, select_edges, select_rows, 'fixed', window=window)
        steps = (len(order)+31)//32
        rec = {'epoch': epoch, 'select_bce': select_bce, 'select_mAP': summary['mAP@[0.5:0.95]'],
               'select_R1@0.5': summary['R1@0.5'], 'seconds': time.time()-t0,
               **{f'train_{k}': x/steps for k, x in parts_sum.items()}}
        history.append(rec)
        print(name, seed, json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in rec.items()}), flush=True)
        if summary['mAP@[0.5:0.95]'] > best:
            best, best_epoch = summary['mAP@[0.5:0.95]'], epoch
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    ckpt = ROOT/f'checkpoints/v2/{name}_s{seed}.pt'
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': best_state, 'experiment': name, 'config': cfg, 'seed': seed, 'window': window,
                'model_config': getattr(model, 'config', {'kind': cfg.get('kind')}),
                'selected_epoch': best_epoch, 'train_queries': len(train)}, ckpt)
    # Decoder settings are chosen on `select`, then applied unchanged to `report`.
    sel_scores = score_all(model, select)
    rep_scores = score_all(model, report)
    thresholds = [.1, .2, .3, .4, .5, .6, .7]
    best_thr = max(thresholds, key=lambda th: evaluate(sel_scores, select_edges, select_rows, 'threshold', threshold=th)[0]['mAP@[0.5:0.95]'])
    contrasts = [0., .5, 1., 1.5]
    best_con = max(contrasts, key=lambda c: evaluate(sel_scores, select_edges, select_rows, 'multi', contrast=c)[0]['mAP@[0.5:0.95]'])
    results = {
        'fixed': evaluate(rep_scores, report_edges, report_rows, 'fixed', window=window)[0],
        'threshold': evaluate(rep_scores, report_edges, report_rows, 'threshold', threshold=best_thr)[0],
        'multi': evaluate(rep_scores, report_edges, report_rows, 'multi', contrast=best_con)[0],
    }
    diag = diagnose(model, report, report_edges, report_rows, window)
    out = out_root/name/f'seed{seed}'
    save(out/'summary.json', {'experiment': name, 'milestone': cfg['milestone'], 'seed': seed, 'config': cfg,
                              'train_queries': len(train), 'report_queries': len(report), 'window': window,
                              'selected_epoch': best_epoch, 'chosen_threshold': best_thr, 'chosen_contrast': best_con,
                              'results': results, 'diagnostics': diag})
    save(out/'history.json', history)
    print(name, seed, json.dumps(results['fixed']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--experiment', nargs='*', default=[])
    p.add_argument('--milestone', type=int)
    p.add_argument('--seeds', nargs='*', type=int, default=[17, 18, 19])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--limit', type=int, default=0, help='Use only the first N training queries (smoke tests / data-scale curve).')
    p.add_argument('--tag', default='', help='Suffix for the result name, e.g. for data-scale runs.')
    p.add_argument('--list', action='store_true')
    a = p.parse_args()
    if a.list:
        for k, v in EXPERIMENTS.items():
            print(k, v)
        return
    torch.set_num_threads(4)
    names = list(a.experiment) or [k for k, v in EXPERIMENTS.items() if v['milestone'] == a.milestone]
    if not names:
        p.error('Give --experiment or --milestone')
    for name in names:
        for seed in a.seeds:
            run(name+a.tag, EXPERIMENTS[name], seed, a.epochs, a.limit, ROOT/'results/v2/runs')


if __name__ == '__main__':
    main()
