"""Full QVHighlights data from the official pre-extracted features (Moment-DETR release).

Layout expected under data/official/ (after extracting moment_detr_features.tar.gz):
  features/clip_features/{vid}.npz      key 'features', (L, 512), 2-second clips
  features/slowfast_features/{vid}.npz  key 'features', (L, 2304)
Annotations: data/training/highlight_train_release.jsonl and
             data/official/highlight_val_release.jsonl
Queries are encoded with the project's own frozen CLIP text encoder.
The packed cache (data/official/cache/*.npy) is built once by prepare_official.py.
"""
import json
import math
from pathlib import Path
import numpy as np
import torch
from .io import ROOT, fingerprint, read
from .evaluation import source_id

OFFICIAL = ROOT/'data/official'
CACHE = OFFICIAL/'cache'
SEGMENT = 2.


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def find_feature_dir(name):
    hits = sorted(p for p in OFFICIAL.rglob(name) if p.is_dir())
    if not hits:
        raise FileNotFoundError(f'{name} not found under {OFFICIAL}. Extract moment_detr_features.tar.gz there.')
    return hits[0]


def edges_for(duration):
    return np.r_[np.arange(0, duration, SEGMENT), duration]


def segment_targets(duration, windows):
    edges = edges_for(duration)
    merged = []
    for a, b in sorted(windows):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return np.array([sum(max(0., min(b, v)-max(a, u)) for u, v in merged)/(b-a)
                     for a, b in zip(edges[:-1], edges[1:])], dtype=np.float32)


def fit_length(x, n):
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.repeat(x[-1:], n-len(x), 0)])


def official_splits(dev_fraction=.15, seed=17):
    """train / select / report from the official train release, source-disjoint.
    Sources used by the status-report pilot validation/test go to `report`, so the
    old 21 test queries are never trained on. Official val is the untouched final set."""
    train = load_jsonl(ROOT/'data/training/highlight_train_release.jsonl')
    val = load_jsonl(OFFICIAL/'highlight_val_release.jsonl')
    pilot = read(ROOT/'checkpoints/split_manifest.json')['splits'] if (ROOT/'checkpoints/split_manifest.json').exists() else {}
    reserved = {source_id(r['vid']) for k in ('validation', 'test') for r in pilot.get(k, [])}
    sources = sorted({source_id(r['vid']) for r in train} - reserved, key=lambda s: fingerprint([str(seed), 'v2', s]))
    n = int(len(sources)*dev_fraction/2)
    assign = {s: 'select' for s in sources[:n]}
    assign.update({s: 'report' for s in sources[n:2*n]})
    assign.update({s: 'report' for s in reserved})
    out = {'train': [], 'select': [], 'report': [], 'final': val}
    for r in train:
        out[assign.get(source_id(r['vid']), 'train')].append(r)
    return out


class Packed:
    """All segments of one split in a few arrays, so experiments do not touch npz files."""
    def __init__(self, split, slowfast=False):
        meta = read(CACHE/f'{split}.json')
        self.rows = meta['rows']
        self.offsets = np.array(meta['offsets'])
        self.clip = np.load(CACHE/f'{split}_clip.npy', mmap_mode='r')
        self.text = np.load(CACHE/f'{split}_text.npy')
        self.slowfast = np.load(CACHE/f'{split}_slowfast.npy', mmap_mode='r') if slowfast else None
        self.video_index = meta['video_index']

    def __len__(self):
        return len(self.rows)

    def visual(self, i):
        r = self.rows[i]
        j = self.video_index[r['vid']]
        a, b = self.offsets[j], self.offsets[j+1]
        v = np.asarray(self.clip[a:b], dtype=np.float16)
        if self.slowfast is not None:
            v = np.concatenate([v, np.asarray(self.slowfast[a:b], dtype=np.float16)], 1)
        return v  # float16 to keep the full train split in memory; cast per batch

    def item(self, i):
        r = self.rows[i]
        v = self.visual(i)
        t = segment_targets(r['duration'], r['relevant_windows']) if 'relevant_windows' in r else np.zeros(len(v), np.float32)
        n = min(len(v), len(t))
        return torch.from_numpy(v[:n]), torch.from_numpy(self.text[i].astype(np.float32)), torch.from_numpy(t[:n])

    def edges(self, i):
        return edges_for(self.rows[i]['duration'])
