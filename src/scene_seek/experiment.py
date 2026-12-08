"""Shared evaluation and diagnostics for Scene Seek experiments."""
import numpy as np
import torch
from .decoding import decode, decode_multi, decode_excess
from .evaluation import measure


def predict_scores(model, visual, query, mask):
    """Probability-like scores for decoding. model=None means frozen CLIP similarity."""
    if model is None:
        v = torch.nn.functional.normalize(visual[..., :512], dim=-1)
        return (v*torch.nn.functional.normalize(query, dim=-1).unsqueeze(1)).sum(-1)
    return model(visual, query, mask).sigmoid()


def score_all(model, items, query_override=None, batch=64, permute=None):
    """items: list of (visual, query, target). Returns list of 1-D numpy score arrays."""
    out = []
    with torch.inference_mode():
        for s in range(0, len(items), batch):
            chunk = items[s:s+batch]
            for j, (v, q, _) in enumerate(chunk):
                idx = s+j
                if query_override is not None:
                    q = query_override(idx)
                v = v.float()
                vv = v
                if permute is not None:
                    perm = permute(idx, len(v))
                    vv = v[perm]
                sc = predict_scores(model, vv[None], q[None], torch.ones(1, len(v)))[0].numpy()
                if permute is not None:
                    back = np.empty_like(sc)
                    back[perm] = sc
                    sc = back
                out.append(sc)
    return out


def decode_all(scores, edges, decoder, window=14., threshold=.5, contrast=1., windows=None, k=.5):
    preds = []
    for sc, e in zip(scores, edges):
        if decoder == 'excess':
            preds.append(decode_excess(sc, e, k=k))
        elif decoder == 'multi':
            kw = {'contrast': contrast}
            if windows:
                kw['windows'] = windows
            preds.append(decode_multi(sc, e, **kw))
        else:
            preds.append(decode(sc, e, decoder, window, threshold))
    return preds


def evaluate(scores, edges, rows, decoder, **kw):
    preds = decode_all(scores, edges, decoder, **kw)
    summary, details = measure({r['qid']: p for r, p in zip(rows, preds)}, rows)
    return summary, details


def touches_boundary(interval, duration, tol=1e-6):
    return interval[0] <= tol or interval[1] >= duration-tol


def diagnose(model, items, edges, rows, window, seed=17):
    """Does the model use the query and temporal order, or an artifact?"""
    rng = np.random.default_rng(seed)
    n = len(items)
    base = score_all(model, items)
    fixed = decode_all(base, edges, 'fixed', window)
    swap_q = lambda i: items[(i+1) % n][1]
    swapped = score_all(model, items, query_override=swap_q)
    zero = score_all(model, items, query_override=lambda i: torch.zeros_like(items[i][1]))
    perms = {}
    def perm(i, length):
        if i not in perms:
            perms[i] = torch.from_numpy(rng.permutation(length))
        return perms[i]
    shuffled = score_all(model, items, permute=perm)
    r1 = lambda sc: evaluate(sc, edges, rows, 'fixed', window=window)[0]['R1@0.5']
    swapped_fixed = decode_all(swapped, edges, 'fixed', window)
    corr = [float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 1.
            for a, b in zip(base, swapped)]
    return {
        'queries': n,
        'mean_score_std_within_video': float(np.mean([np.std(s) for s in base])),
        'mean_score': float(np.mean([np.mean(s) for s in base])),
        'top1_touches_video_boundary': float(np.mean([touches_boundary(p[0], r['duration']) for p, r in zip(fixed, rows)])),
        'ground_truth_touches_boundary': float(np.mean([any(touches_boundary(w, r['duration']) for w in r['relevant_windows']) for r in rows])),
        'R1@0.5_true_query': r1(base),
        'R1@0.5_wrong_query': r1(swapped),
        'R1@0.5_zero_query': r1(zero),
        'R1@0.5_shuffled_segments': r1(shuffled),
        'top1_changes_with_wrong_query': float(np.mean([abs(a[0][0]-b[0][0]) > 1e-6 for a, b in zip(fixed, swapped_fixed)])),
        'score_corr_true_vs_wrong_query': float(np.nanmean(corr)),
    }
