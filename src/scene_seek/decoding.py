def iou(a, b):
    """Interval overlap used to suppress duplicate matches."""
    overlap = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    union = a[1] - a[0] + b[1] - b[0] - overlap
    return overlap / union if union > 0 else 0.


def nms(candidates, threshold=.5, k=3):
    out = []
    for c in sorted(candidates, key=lambda c:(-c[2], c[0], c[1])):
        if all(iou(c,p)<=threshold for p in out):
            out.append(c)
        if len(out)==k:
            break
    return out

def decode(scores, edges, kind='threshold', window=10., threshold=.5, nms_threshold=.5):
    assert len(edges)==len(scores)+1
    candidates = []
    if kind == 'threshold':
        start = None
        for i in range(len(scores)+1):
            on = i < len(scores) and scores[i]>=threshold
            if on and start is None:
                start = i
            if not on and start is not None:
                weights = [edges[j+1]-edges[j] for j in range(start,i)]
                score = sum(float(scores[j])*weights[j-start] for j in range(start,i))/sum(weights)
                candidates.append([float(edges[start]), float(edges[i]),score])
                start = None
    elif kind == 'fixed':
        duration = float(edges[-1])
        width = min(window,duration)
        starts = sorted(set([float(e) for e in edges[:-1] if e+width<=duration]+[duration-width]))
        for a in starts:
            b=a+width
            weights=[max(0.,min(b,edges[j+1])-max(a,edges[j])) for j in range(len(scores))]
            score=sum(float(s)*w for s,w in zip(scores,weights))/sum(weights)
            candidates.append([a,b,score])
    else:
        raise ValueError(kind)
    return nms(candidates,nms_threshold)


DEFAULT_WINDOWS = (4., 8., 14., 24., 40., 70.)


def decode_multi(scores, edges, windows=DEFAULT_WINDOWS, contrast=1., nms_threshold=.5, k=3, stride=2.):
    """Variable-length decoding: slide several window lengths and score each window by
    mean score inside minus `contrast` x mean score outside. Contrast > 0 stops short
    peaks from always winning and lets long events compete. Settings are chosen on
    validation data only."""
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    duration = float(edges[-1])
    widths = edges[1:]-edges[:-1]
    cum = np.r_[0., np.cumsum(scores*widths)]
    cum_e = edges
    total = cum[-1]

    def integral(t):
        j = min(max(int(np.searchsorted(cum_e, t, side='right'))-1, 0), len(scores)-1)
        return cum[j]+scores[j]*(t-cum_e[j])

    candidates = []
    for w in sorted(set(min(float(w), duration) for w in windows)):
        starts = sorted(set(list(np.arange(0., duration-w+1e-9, stride))+[duration-w]))
        for a in starts:
            b = a+w
            inside = integral(b)-integral(a)
            mean_in = inside/w
            rest = duration-w
            mean_out = (total-inside)/rest if rest > 1e-9 else mean_in
            candidates.append([float(a), float(b), float(mean_in-contrast*mean_out)])
    return nms(candidates, nms_threshold, k)


def decode_excess(scores, edges, k=.5, nms_threshold=.5, top=3, max_len=None):
    """Variable-length decoding by excess mass. Each segment counts as
    (score - tau) x width, where tau = mean + k*std of this video's scores. Each
    interval [i, j) is scored by its total excess, so a window grows while it keeps
    adding above-average segments and stops when it reaches below-average ones.
    Every start/end pair on the segment grid is a candidate. The per-video tau
    makes it work for calibrated probabilities and raw CLIP cosines alike. k is
    tuned on validation data."""
    import numpy as np
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    tau = s.mean()+k*s.std()
    c = np.r_[0., np.cumsum((s-tau)*(e[1:]-e[:-1]))]
    i, j = np.triu_indices(len(e), 1)
    if max_len:
        keep = e[j]-e[i] <= max_len
        i, j = i[keep], j[keep]
    mass = c[j]-c[i]
    order = np.argsort(-mass, kind='stable')
    out = []
    for o in order:
        cand = [float(e[i[o]]), float(e[j[o]]), float(mass[o])]
        if all(iou(cand, p) <= nms_threshold for p in out):
            out.append(cand)
            if len(out) == top:
                break
    return out
