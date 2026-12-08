"""Evaluate locally trained heads and baselines on untouched source videos."""
import argparse
import csv
import io
import json
import random
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from scene_seek.io import ROOT, read, save, sha
from scene_seek.encoding import Encoder, encode_video, aggregate_segments, SPEC
from scene_seek.models import RelevanceModel
from scene_seek.decoding import decode
from scene_seek.evaluation import measure, source_id, PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path, default=ROOT/'results/heldout')
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest_path = ROOT/'checkpoints/split_manifest.json'
    manifest = read(manifest_path)
    if manifest['protocol'] != PROTOCOL:
        raise ValueError('Retrain using the held-out protocol first.')
    if sha(ROOT/'data/training/highlight_train_release.jsonl') != manifest['annotation_sha256']:
        raise ValueError('Training annotations changed since split creation.')
    if sha(ROOT/'data/samples.json') != manifest['sample_manifest_sha256']:
        raise ValueError('Sample manifest changed since training.')
    groups = manifest['splits']
    sources = {k: {source_id(r['vid']) for r in v} for k, v in groups.items()}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if sources[a] & sources[b]:
            raise ValueError('Source video leakage detected.')
    rows = sorted(groups['test'], key=lambda r: r['qid'])
    if not rows:
        raise ValueError('Empty held-out test set.')
    models, states = {}, {}
    for kind in ['mlp', 'tcn']:
        state = torch.load(ROOT/f'checkpoints/{kind}.pt', map_location='cpu', weights_only=True)
        training = state.get('training', {})
        if training.get('manifest_sha256') != sha(manifest_path):
            raise ValueError(f'{kind} checkpoint belongs to a different split; retrain both models.')
        if set(training['train_sources']) != sources['train'] or set(training['validation_sources']) != sources['validation']:
            raise ValueError('Checkpoint provenance does not match split.')
        model = RelevanceModel(**state['config']).eval()
        model.load_state_dict(state['model'])
        models[kind], states[kind] = model, state
    if states['mlp']['window'] != states['tcn']['window']:
        raise ValueError('Decoding windows disagree.')
    window = states['mlp']['window']
    encoder = Encoder(args.device)
    videos, indexing = {}, {}
    for vid in sorted({r['vid'] for r in rows}):
        print('Loading held-out video:', vid, flush=True)
        f, times, meta = encode_video(ROOT/f'data/videos/{vid}.mp4', encoder)
        indexing[vid] = {'original_feature_extraction_seconds':meta['seconds'], 'device':meta['device']}
        videos[vid] = f, times, meta
    methods = ['whole_video', 'center_window', 'random_window', 'clip_fixed',
               'mlp_threshold', 'mlp_fixed', 'tcn_threshold', 'tcn_fixed']
    predictions = {m: {} for m in methods}
    timings = []
    with torch.inference_mode():
        for r in rows:
            qid, duration = r['qid'], r['duration']
            width = min(window, duration)
            predictions['whole_video'][qid] = [[0., float(duration), 1.]]
            center = (duration-width)/2
            predictions['center_window'][qid] = [[center, center+width, 1.]]
            start = random.Random(f'17:{qid}').uniform(0, duration-width)
            predictions['random_window'][qid] = [[start, start+width, 1.]]
            f, times, meta = videos[r['vid']]
            if abs(meta['duration']-duration) > 1:
                raise ValueError('Held-out video timing differs from annotations.')
            t0 = time.perf_counter()
            query = torch.from_numpy(encoder.text([r['query']]))
            text_seconds = time.perf_counter()-t0
            v, edges = aggregate_segments(f, times, duration, 2)
            visual = torch.from_numpy(v)[None]
            mask = torch.ones(visual.shape[:2], dtype=torch.bool)
            for kind in ['clip', 'mlp', 'tcn']:
                start = time.perf_counter()
                scores = (visual[0] @ query[0]).numpy() if kind == 'clip' else models[kind](visual, query, mask).sigmoid()[0].numpy()
                forward_seconds = time.perf_counter()-start
                for decoder in (['fixed'] if kind == 'clip' else ['threshold', 'fixed']):
                    start = time.perf_counter()
                    predictions[f'{kind}_{decoder}'][qid] = decode(scores, edges, decoder, window)
                    timings.append({'qid':qid, 'method':f'{kind}_{decoder}', 'text_seconds':text_seconds,
                                    'forward_seconds':forward_seconds, 'decode_seconds':time.perf_counter()-start})
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for method in methods:
        summary, errors = measure(predictions[method], rows)
        summaries[method] = summary
        save(args.output/f'{method}_queries.json', errors)
    save(args.output/'summary.json', summaries)
    save(args.output/'query_timings.json', timings)
    save(args.output/'indexing_timings.json', indexing)
    save(args.output/'provenance.json', {'protocol':PROTOCOL, 'split_manifest':manifest,
         'split_manifest_sha256':sha(manifest_path), 'encoder':SPEC, 'device':args.device,
         'checkpoint_sha256':{k:sha(ROOT/f'checkpoints/{k}.pt') for k in models},
         'training':{k:states[k]['training'] for k in models},
         'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         'evaluation_script_sha256':sha(Path(__file__)),
         'metrics_script_sha256':sha(ROOT/'src/scene_seek/evaluation.py'),
         'training_script_sha256':sha(ROOT/'scripts/train.py'),
         'window_seconds':window, 'threshold':.5, 'nms_iou':.5, 'max_candidates':3,
         'scope':'One fixed source-disjoint sample split from QVHighlights training data. Not official benchmark test scores.'})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=['method']+list(next(iter(summaries.values()))))
    writer.writeheader()
    for method, summary in summaries.items():
        writer.writerow({'method':method, **summary})
    (args.output/'summary.csv').write_text(buffer.getvalue())
    lines = ['# Held-out pilot results', '',
             f"Queries: {len(rows)}. Source videos: {len(sources['test'])}. Video limit: {manifest['max_videos'] or 'all eligible sample videos'}.",
             'Percentages below are on the fixed held-out sample split, not the official QVHighlights test set.', '',
             '| Method | R1@0.5 | R1@0.7 | mAP 0.5:0.95 |', '|---|---:|---:|---:|']
    for method, summary in summaries.items():
        lines.append(f"| {method} | {summary['R1@0.5']:.2f} | {summary['R1@0.7']:.2f} | {summary['mAP@[0.5:0.95]']:.2f} |")
    lines += ['', '## Split counts', '', '| Split | Queries | Source videos |', '|---|---:|---:|']
    for name in ['train', 'validation', 'test']:
        lines.append(f"| {name} | {len(groups[name])} | {len(sources[name])} |")
    lines += ['', f"Excluded for incompatible video timing: {len(manifest['excluded_qids'])} queries.",
              f"Fixed-window duration: {window:.2f} seconds, learned from training labels only.", '', 'Checkpoint selection used validation loss only. Test data did not select models, thresholds, or window size.',
              'The fixed-window size is the median ground-truth moment length from training queries only.',
              'Threshold and fixed decoders are reported separately without selecting a winner to tune on test.',
              'Raw timing records separate text encoding, prediction, decoding, and original feature extraction.',
              'This small single-seed pilot does not establish statistical significance.']
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
