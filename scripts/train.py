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
from scene_seek.io import ROOT, read, fingerprint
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
    args = parser.parse_args()
    torch.set_num_threads(2)
    pending = []
    for kind in ('mlp', 'tcn'):
        path = ROOT / f'checkpoints/{kind}.pt'
        if args.retrain or not path.exists() or not torch.load(path, map_location='cpu', weights_only=True).get('training'):
            pending.append(kind)
    if not pending:
        print('Using existing locally trained models. Pass --retrain to train again.')
        return
    samples = {r['vid'] for r in read(ROOT/'data/samples.json')}
    rows = [json.loads(line) for line in (ROOT/'data/training/highlight_train_release.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['vid'] in samples]
    if not rows:
        raise RuntimeError('No matching training annotations. Run setup again.')
    encoder = Encoder('cpu')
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
    # Separate source videos for validation, used only to choose a checkpoint.
    source = lambda r: r['vid'].rsplit('_', 2)[0]
    sources = sorted({source(r) for r, _, _ in accepted}, key=lambda s: fingerprint(['17', s]))
    validation_sources = set(sources[:max(1, len(sources)//5)])
    train, validation, durations = [], [], []
    for (r, visual, target), query in zip(accepted, queries):
        item = (visual, torch.from_numpy(query), target)
        if source(r) in validation_sources:
            validation.append(item)
        else:
            train.append(item)
            durations.extend(b-a for a, b in r['relevant_windows'])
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
        best, selected = float('inf'), None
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
            if val < best:
                best = val
                selected = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 10 == 0:
                print(f'{kind.upper()} epoch {epoch}/40 · validation loss {val:.4f}', flush=True)
        if selected is None:
            raise RuntimeError('Training did not produce a valid model.')
        path = directory/f'{kind}.pt'
        temporary = path.with_suffix('.partial')
        torch.save({'model':selected, 'config':config, 'window':window,
                    'training':{'epochs':40, 'seed':17, 'queries':len(train), 'validation_queries':len(validation)}}, temporary)
        os.replace(temporary, path)
    print('Local training complete.', flush=True)


if __name__ == '__main__':
    main()
