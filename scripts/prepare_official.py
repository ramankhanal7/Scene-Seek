"""Pack official QVHighlights CLIP/SlowFast features and our CLIP query embeddings.

Reads the Moment-DETR feature release either extracted under data/official/ or,
to save disk, straight from the tarball without extracting it:

  python scripts/prepare_official.py --tar data/official/moment_detr_features.tar.gz

Features go straight into packed float16 arrays in data/official/cache/ (about
3 GB with SlowFast, 0.5 GB without). Afterwards the tarball can be deleted.
Also checks that the official CLIP features agree with our own feature pipeline
on the sample videos (feature parity), since the demo uses our own pipeline.
"""
import argparse
import io
import math
import re
import sys
import tarfile
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from scene_seek.io import ROOT, save, read, sha
from scene_seek import qvh

VAL_URL = 'https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/highlight_val_release.jsonl'
KINDS = {'clip_features': 'clip', 'slowfast_features': 'slowfast'}
PATTERN = re.compile(r'(?:^|/)(clip_features|slowfast_features)/([^/]+)\.npz$')


def l2(x):
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def members_from_dir(kinds):
    for kind in kinds:
        d = qvh.find_feature_dir(kind)
        for p in d.glob('*.npz'):
            yield kind, p.stem, lambda p=p: p.read_bytes()


def members_from_tar(path, kinds):
    with tarfile.open(path, mode='r|*') as tar:
        for m in tar:
            hit = PATTERN.search(m.name)
            if m.isfile() and hit and hit.group(1) in kinds:
                data = tar.extractfile(m).read()
                yield hit.group(1), hit.group(2), lambda data=data: data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--tar', type=Path, help='Read features from this tarball instead of extracted folders.')
    parser.add_argument('--skip-slowfast', action='store_true')
    args = parser.parse_args()
    qvh.OFFICIAL.mkdir(parents=True, exist_ok=True)
    qvh.CACHE.mkdir(parents=True, exist_ok=True)
    val = qvh.OFFICIAL/'highlight_val_release.jsonl'
    if not val.exists():
        urllib.request.urlretrieve(VAL_URL, val)
    kinds = ['clip_features'] if args.skip_slowfast else ['clip_features', 'slowfast_features']
    splits = qvh.official_splits()
    # Lay out every split's packed arrays before reading any feature file.
    layout, where = {}, {}
    for name, rows in splits.items():
        duration = {r['vid']: r['duration'] for r in rows}
        vids = sorted(duration)
        offsets = [0]
        for vid in vids:
            offsets.append(offsets[-1]+math.ceil(duration[vid]/qvh.SEGMENT))
        arrays = {KINDS[k]: np.lib.format.open_memmap(qvh.CACHE/f'{name}_{KINDS[k]}.npy', mode='w+', dtype=np.float16,
                                                      shape=(offsets[-1], 512 if k == 'clip_features' else 2304)) for k in kinds}
        layout[name] = {'rows': rows, 'vids': vids, 'offsets': offsets, 'arrays': arrays, 'filled': {k: set() for k in kinds}}
        for i, vid in enumerate(vids):
            where.setdefault(vid, []).append((name, i))
    source = members_from_tar(args.tar, kinds) if args.tar else members_from_dir(kinds)
    seen = 0
    for kind, vid, load in source:
        if vid not in where:
            continue
        feat = l2(np.load(io.BytesIO(load()))['features'].astype(np.float32))
        for name, i in where[vid]:
            L = layout[name]
            a, b = L['offsets'][i], L['offsets'][i+1]
            L['arrays'][KINDS[kind]][a:b] = qvh.fit_length(feat, b-a).astype(np.float16)
            L['filled'][kind].add(vid)
        seen += 1
        if seen % 1000 == 0:
            print(f'packed {seen} feature files', flush=True)
    from scene_seek.encoding import Encoder
    encoder = Encoder(args.device)
    report = {'source': str(args.tar) if args.tar else 'extracted folders', 'val_sha256': sha(val), 'splits': {}}
    for name, L in layout.items():
        for arr in L['arrays'].values():
            arr.flush()
        complete = set(L['vids'])
        for k in kinds:
            complete &= L['filled'][k]
        rows = [r for r in L['rows'] if r['vid'] in complete]
        text = np.concatenate([encoder.text([r['query'] for r in rows[i:i+256]]) for i in range(0, len(rows), 256)])
        np.save(qvh.CACHE/f'{name}_text.npy', text.astype(np.float16))
        keep = ('qid', 'vid', 'query', 'duration', 'relevant_windows')
        save(qvh.CACHE/f'{name}.json', {'rows': [{k: r[k] for k in keep if k in r} for r in rows], 'offsets': L['offsets'],
                                         'video_index': {v: i for i, v in enumerate(L['vids'])}})
        report['splits'][name] = {'queries': len(rows), 'videos': len(complete), 'missing_videos': len(L['vids'])-len(complete)}
        print(name, report['splits'][name], flush=True)
    report['feature_parity'] = parity(layout)
    save(ROOT/'results/v2/data_report.json', report)
    print(report)


def parity(layout):
    """Compare official CLIP clip features with ours on the downloaded sample videos."""
    from scene_seek.encoding import load_video, aggregate_segments
    packed = {}
    for name, L in layout.items():
        for i, vid in enumerate(L['vids']):
            if vid in L['filled']['clip_features']:
                packed[vid] = np.asarray(L['arrays']['clip'][L['offsets'][i]:L['offsets'][i+1]], dtype=np.float32)
    out = []
    for row in read(ROOT/'data/samples.json'):
        path = ROOT/f"data/videos/{row['vid']}.mp4"
        if not path.exists() or row['vid'] not in packed:
            continue
        try:
            f, t, meta = load_video(path)
        except Exception:
            continue
        ours, _ = aggregate_segments(f, t, meta['duration'], 2)
        theirs = packed[row['vid']]
        n = min(len(ours), len(theirs))
        sim = ours[:n] @ theirs[:n].T
        out.append({'diag_cosine': float(np.mean(np.diag(sim))),
                    'nearest_is_same_segment': float(np.mean(sim.argmax(1) == np.arange(n))),
                    'within_1_segment': float(np.mean(abs(sim.argmax(1)-np.arange(n)) <= 1))})
    if not out:
        return {'videos': 0}
    return {'videos': len(out), **{k: float(np.mean([o[k] for o in out])) for k in out[0]}}


if __name__ == '__main__':
    main()
