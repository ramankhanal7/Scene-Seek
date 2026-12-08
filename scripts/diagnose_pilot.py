"""Milestone 0: is the status-report model learning the query, or an artifact?

Runs on the existing pilot checkpoints and the 128 sample videos (no new data).
Writes results/v2/milestone0_diagnostics.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scene_seek.io import ROOT, read, save
from scene_seek.encoding import Encoder, load_video, aggregate_segments
from scene_seek.models import RelevanceModel
from scene_seek.losses import bce
from scene_seek.qvh import segment_targets
from scene_seek.experiment import diagnose, score_all, evaluate
from train_v2 import collate


def items_for(rows, encoder):
    items, edges = [], []
    text = encoder.text([r['query'] for r in rows])
    for r, q in zip(rows, text):
        f, t, meta = load_video(ROOT/f"data/videos/{r['vid']}.mp4")
        v, e = aggregate_segments(f, t, r['duration'], 2)
        items.append((torch.from_numpy(v), torch.from_numpy(q), torch.from_numpy(segment_targets(r['duration'], r['relevant_windows']))))
        edges.append(e)
    return items, edges


def train_pilot(train, val, kind='tcn', padding='zeros', epochs=40, seed=17):
    """Exact status-report recipe, with a choice of convolution padding."""
    torch.manual_seed(seed)
    model = RelevanceModel(kind, 32, 2, .2, padding)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    best, state = float('inf'), None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train)).tolist()
        for s in range(0, len(order), 8):
            v, q, t, m = collate([train[i] for i in order[s:s+8]])
            opt.zero_grad(); bce(model(v, q, m), t, m).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v, q, t, m = collate(val); loss = float(bce(model(v, q, m), t, m))
        if loss < best:
            best, state = loss, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model, best


def constant_bce(train, items):
    p = float(torch.cat([t for _, _, t in train]).mean())
    t = torch.cat([t for _, _, t in items])
    return float(-(t*np.log(p)+(1-t)*np.log(1-p)).mean()), p


def main():
    torch.set_num_threads(4)
    manifest = read(ROOT/'checkpoints/split_manifest.json')['splits']
    encoder = Encoder('cpu')
    train, _ = items_for(manifest['train'], encoder)
    val, val_edges = items_for(manifest['validation'], encoder)
    test, test_edges = items_for(manifest['test'], encoder)
    models = {}
    for kind in ('mlp', 'tcn'):
        st = torch.load(ROOT/f'checkpoints/{kind}.pt', map_location='cpu', weights_only=True)
        m = RelevanceModel(**st['config']).eval(); m.load_state_dict(st['model'])
        models[kind] = (m, st['window'], st['training']['best_validation_loss'])
    window = models['tcn'][1]
    out = {'about': 'Pilot (status report) models: 64 train / 20 validation / 21 test queries.', 'window': window}
    const, rate = constant_bce(train, val)
    out['validation_bce'] = {'constant_predictor': const, 'train_positive_rate': rate,
                             'mlp_checkpoint': models['mlp'][2], 'tcn_checkpoint': models['tcn'][2]}
    out['test'] = {'clip': diagnose(None, test, test_edges, manifest['test'], window)}
    for kind, (m, _, _) in models.items():
        out['test'][kind] = diagnose(m, test, test_edges, manifest['test'], window)
    # Padding: retrain the TCN with the identical recipe, only the padding differs.
    for padding in ('zeros', 'replicate'):
        m, best = train_pilot(train, val, 'tcn', padding)
        out['test'][f'tcn_retrained_{padding}_padding'] = {**diagnose(m, test, test_edges, manifest['test'], window), 'best_validation_bce': best}
    # Can the pilot head memorise 8 training queries? If not, it cannot learn at all.
    torch.manual_seed(17)
    tiny = train[:8]
    m = RelevanceModel('tcn', 32, 2, 0.)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    v, q, t, mk = collate(tiny)
    curve = []
    for step in range(600):
        opt.zero_grad(); loss = bce(m(v, q, mk), t, mk); loss.backward(); opt.step()
        if step % 50 == 0 or step == 599:
            curve.append({'step': step, 'bce': float(loss)})
    m.eval()
    tiny_rows = manifest['train'][:8]
    tiny_edges = [np.r_[np.arange(0, r['duration'], 2), r['duration']] for r in tiny_rows]
    out['overfit_8_queries'] = {'curve': curve, 'constant_bce': constant_bce(tiny, tiny)[0],
                                'R1@0.5_on_memorised': evaluate(score_all(m, tiny), tiny_edges, tiny_rows, 'fixed', window=window)[0]['R1@0.5']}
    save(ROOT/'results/v2/milestone0_diagnostics.json', out)
    import json; print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
