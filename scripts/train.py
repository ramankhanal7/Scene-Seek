"""Train the Scene Seek heads locally on the downloaded sample videos."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from scene_seek.io import ROOT, read, fingerprint, save, sha
from scene_seek.evaluation import partition, PROTOCOL, source_id
from scene_seek.encoding import Encoder, encode_video, aggregate_segments, probe
from scene_seek.models import RelevanceModel


def targets(edges, windows):
    merged = []
    for a, b in sorted(windows):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return torch.tensor([sum(max(0., min(b, v)-max(a, u)) for u, v in merged)/(b-a)
                         for a, b in zip(edges[:-1], edges[1:])], dtype=torch.float32)


def batch(items):
    visual, query, target = zip(*items)
    mask = pad_sequence([torch.ones(len(v)) for v in visual], batch_first=True)
    return (pad_sequence(visual, batch_first=True), torch.stack(query),
            pad_sequence(target, batch_first=True), mask)


def loss(model, items):
    v, q, target, mask = batch(items)
    scores = model(v, q, mask)
    values = torch.nn.functional.binary_cross_entropy_with_logits(scores, target, reduction='none')
    return (values*mask).sum()/mask.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--max-videos', type=int, default=0, help='Deterministic pilot subset; 0 uses all samples.')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest_path = ROOT/'checkpoints/split_manifest.json'
    reusable = False
    if manifest_path.exists():
        old = read(manifest_path)
        reusable = (old.get('protocol') == PROTOCOL and old.get('max_videos') == args.max_videos
                    and old.get('annotation_sha256') == sha(ROOT/'data/training/highlight_train_release.jsonl')
                    and old.get('sample_manifest_sha256') == sha(ROOT/'data/samples.json'))
    for kind in ('mlp', 'tcn'):
        path = ROOT/f'checkpoints/{kind}.pt'
        if not path.exists():
            reusable = False
            break
        training = torch.load(path, map_location='cpu', weights_only=True).get('training', {})
        if training.get('protocol') != PROTOCOL or not manifest_path.exists() or training.get('manifest_sha256') != sha(manifest_path):
            reusable = False
    if reusable and not args.retrain:
        print('Using existing locally trained models. Pass --retrain to train again.')
        return
    # Both heads use exactly the same manifest, including when replacing old artifacts.
    pending = ('mlp', 'tcn')
    samples = {r['vid'] for r in read(ROOT/'data/samples.json')}
    rows = [json.loads(line) for line in (ROOT/'data/training/highlight_train_release.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['vid'] in samples]
    if not rows:
        raise RuntimeError('No matching training annotations. Run setup again.')
    vids = sorted({r['vid'] for r in rows}, key=lambda v: fingerprint(['pilot', v]))
    if args.max_videos < 0:
        raise ValueError('--max-videos must be nonnegative.')
    if args.max_videos:
        vids = vids[:args.max_videos]
    rows = [r for r in rows if r['vid'] in set(vids)]
    split = partition(rows)
    assignment = {r['qid']: name for name, group in split.items() for r in group}
    encoder = Encoder(args.device)
    videos = {}
    accepted = []
    for r in rows:
        vid = r['vid']
        if abs(probe(ROOT/f'data/videos/{vid}.mp4')[0]-r['duration']) > 1:
            continue
        if vid not in videos:
            print(f'Preparing training video {len(videos)+1}: {vid}', flush=True)
            videos[vid] = encode_video(ROOT/f'data/videos/{vid}.mp4', encoder)
        features, times, meta = videos[vid]
        if abs(meta['duration']-r['duration']) > 1:
            continue
        visual, edges = aggregate_segments(features, times, r['duration'], 2)
        accepted.append((r, torch.from_numpy(visual), targets(edges, r['relevant_windows'])))
    if not accepted:
        raise RuntimeError('No videos with compatible annotation timing.')
    queries = encoder.text([r['query'] for r, _, _ in accepted])
    del encoder
    train, validation, durations = [], [], []
    for (r, visual, target), query in zip(accepted, queries):
        item = (visual, torch.from_numpy(query), target)
        if assignment[r['qid']] == 'validation':
            validation.append(item)
        elif assignment[r['qid']] == 'train':
            train.append(item)
            durations.extend(b-a for a, b in r['relevant_windows'])
    accepted_ids = {r['qid'] for r, _, _ in accepted}
    manifest = {'protocol': PROTOCOL, 'seed': 17, 'max_videos': args.max_videos,
                'annotation_sha256': sha(ROOT/'data/training/highlight_train_release.jsonl'),
                'sample_manifest_sha256': sha(ROOT/'data/samples.json'),
                'splits': {name: [r for r in group if r['qid'] in accepted_ids] for name, group in split.items()},
                'excluded_qids': [r['qid'] for r in rows if r['qid'] not in accepted_ids]}
    if not manifest['splits']['test']:
        raise RuntimeError('No held-out test queries remain.')
    save(ROOT/'checkpoints/split_manifest.json', manifest)
    if not train or not validation:
        raise RuntimeError('At least two source videos are required for training.')
    print(f'Training on {len(train)} queries; validating on {len(validation)}.', flush=True)
    window = float(np.median(durations))
    directory = ROOT/'checkpoints'
    directory.mkdir(exist_ok=True)
    for kind in pending:
        torch.manual_seed(17)
        config = dict(kind=kind, width=32, depth=2, dropout=.2)
        model = RelevanceModel(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        best, selected, selected_epoch = float('inf'), None, None
        history = []
        for epoch in range(1, 41):
            model.train()
            order = torch.randperm(len(train)).tolist()
            for offset in range(0, len(order), 8):
                optimizer.zero_grad()
                value = loss(model, [train[i] for i in order[offset:offset+8]])
                value.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val = sum(float(loss(model, validation[i:i+8]))*len(validation[i:i+8])
                          for i in range(0, len(validation), 8))/len(validation)
            history.append({'epoch':epoch, 'validation_loss':val})
            if val < best:
                selected_epoch = epoch
                best = val
                selected = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 10 == 0:
                print(f'{kind.upper()} epoch {epoch}/40 · validation loss {val:.4f}', flush=True)
        if selected is None:
            raise RuntimeError('Training did not produce a valid model.')
        path = directory/f'{kind}.pt'
        temporary = path.with_suffix('.partial')
        torch.save({'model':selected, 'config':config, 'window':window,
                    'training':{'epochs':40, 'seed':17, 'queries':len(train), 'validation_queries':len(validation), 'protocol':PROTOCOL,
                                'manifest_sha256':sha(ROOT/'checkpoints/split_manifest.json'),
                                'train_sources':sorted({source_id(r['vid']) for r in manifest['splits']['train']}),
                                'validation_sources':sorted({source_id(r['vid']) for r in manifest['splits']['validation']}),
                                'best_validation_loss':best, 'selected_epoch':selected_epoch, 'history':history}}, temporary)
        os.replace(temporary, path)
    print('Local training complete.', flush=True)


if __name__ == '__main__':
    main()
