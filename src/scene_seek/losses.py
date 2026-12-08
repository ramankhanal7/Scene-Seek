"""Training objectives for Scene Seek v2."""
import torch
import torch.nn.functional as F


def bce(scores, target, mask):
    values = F.binary_cross_entropy_with_logits(scores, target, reduction='none')
    return (values*mask).sum()/mask.sum()


def within_video_ranking(scores, target, mask, pos=.5):
    """Logistic pairwise loss: every relevant segment should outscore every irrelevant
    segment of the same video for the same query."""
    p = ((target >= pos) & mask.bool()).float()
    n = ((target <= 0) & mask.bool()).float()
    diff = scores.unsqueeze(2)-scores.unsqueeze(1)          # (B, T_pos, T_neg)
    weight = p.unsqueeze(2)*n.unsqueeze(1)
    count = weight.sum((1, 2))
    per = (F.softplus(-diff)*weight).sum((1, 2))/count.clamp(min=1)
    valid = count > 0
    return per[valid].mean() if valid.any() else scores.sum()*0


def mismatched_query(model, visual, query, target, mask, scores):
    """Pair each video with a query from another video. Those scores should be low,
    and lower than the true query's scores on the true moment."""
    if len(query) < 2:
        return scores.sum()*0
    wrong = model(visual, query.roll(1, 0), mask)
    zero = bce(wrong, torch.zeros_like(target), mask)
    p = ((target >= .5) & mask.bool()).float()
    margin = (F.softplus(-(scores-wrong))*p).sum()/p.sum().clamp(min=1)
    return zero+margin


def objective(model, visual, query, target, mask, rank_weight=0., mismatch_weight=0.):
    scores = model(visual, query, mask)
    parts = {'bce': bce(scores, target, mask)}
    if rank_weight:
        parts['rank'] = within_video_ranking(scores, target, mask)
    if mismatch_weight:
        parts['mismatch'] = mismatched_query(model, visual, query, target, mask, scores)
    total = parts['bce']+rank_weight*parts.get('rank', 0)+mismatch_weight*parts.get('mismatch', 0)
    return total, {k: float(v) for k, v in parts.items()}
