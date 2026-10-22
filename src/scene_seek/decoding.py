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
