"""Latency of the demo pipeline and batch scoring throughput.

Measures, in the demo's own configuration (CPU, 2 torch threads):
  1. Indexing a new video: ffmpeg decode + frame extraction, CLIP preprocessing, CLIP image encoding.
  2. Answering a query on an indexed video: CLIP text encoding, model forward pass, excess-mass decoding.
  3. Batch scoring throughput on cached report-split features (queries per second).
Uses demo sample videos and the report split only (never official val).
Writes results/v2/latency.json and results/v2/figures/latency.png.
"""
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from scene_seek.io import ROOT, read, save
from scene_seek.encoding import Encoder, probe, aggregate_segments, load_video, video_cache
from scene_seek.models import ResidualRelevanceModel
from scene_seek.decoding import decode_excess
from train_v2 import load_split

N_VIDEOS = 10
N_QUERIES = 50


def stats(xs):
    xs = np.asarray(xs, dtype=float)
    return {'median': float(np.median(xs)), 'p90': float(np.percentile(xs, 90)),
            'min': float(xs.min()), 'max': float(xs.max()), 'n': int(len(xs))}


@torch.inference_mode()
def index_video(enc, path, batch_size=8):
    """Same steps as Encoder.raw_video, with each stage timed separately."""
    t0 = time.perf_counter()
    duration, width, height = probe(path)
    cmd = ['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path), '-map', '0:v:0', '-an', '-vf',
           'setpts=PTS-STARTPTS,select=gte(t\\,0.5+selected_n)', '-fps_mode', 'vfr', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', 'pipe:1']
    t = {'probe': time.perf_counter()-t0, 'decode': 0., 'preprocess': 0., 'clip_image': 0.}
    batch, vectors = [], []

    def flush():
        s = time.perf_counter()
        y = enc.model.encode_image(torch.stack(batch)).float()
        vectors.append((y/y.norm(dim=-1, keepdim=True)).numpy())
        batch.clear()
        t['clip_image'] += time.perf_counter()-s
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        while True:
            s = time.perf_counter()
            raw = proc.stdout.read(width*height*3)
            t['decode'] += time.perf_counter()-s
            if not raw:
                break
            s = time.perf_counter()
            batch.append(enc.preprocess(Image.frombytes('RGB', (width, height), raw)))
            t['preprocess'] += time.perf_counter()-s
            if len(batch) == batch_size:
                flush()
        if batch:
            flush()
        proc.wait()
    t['decode'] += t.pop('probe')
    t['total'] = time.perf_counter()-t0
    return t, duration, sum(len(v) for v in vectors)


def main():
    torch.manual_seed(0)
    spec = read(ROOT/'assets/demo_v2/demo_model.json')
    enc = Encoder('cpu')   # sets 2 threads, as in the demo
    state = torch.load(ROOT/spec['final']['checkpoint'], map_location='cpu', weights_only=True)
    model = ResidualRelevanceModel(**state['model_config']).eval()
    model.load_state_dict(state['model'])
    samples = read(ROOT/'data/samples.json')
    vids = [r['vid'] for r in samples if (ROOT/'data/videos'/f"{r['vid']}.mp4").is_file()]

    # 1. Indexing (one warm-up, then N_VIDEOS timed).
    index_video(enc, ROOT/'data/videos'/f'{vids[0]}.mp4')
    idx_rows = []
    for vid in vids[1:N_VIDEOS+1]:
        tm, dur, frames = index_video(enc, ROOT/'data/videos'/f'{vid}.mp4')
        idx_rows.append(dict(tm, vid=vid, duration=dur, frames=frames))
        print(f"index {vid}: {tm['total']:.2f}s for {dur:.0f}s video")
    per_min = [r['total']/(r['duration']/60) for r in idx_rows]

    # 2. Query latency on already-indexed sample videos, with the annotated queries.
    labels = {}
    for f in ('highlight_train_release.jsonl', 'highlight_val_release.jsonl'):
        p = ROOT/'data/training'/f
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                labels.setdefault(r['vid'], []).append(r['query'])
    pairs = []
    for vid in vids:
        if video_cache(ROOT/'data/videos'/f'{vid}.mp4')[0].exists() and vid in labels:
            pairs += [(vid, q) for q in labels[vid]]
        if len(pairs) >= N_QUERIES+5:
            break
    feats = {}
    q_rows = []
    with torch.inference_mode():
        for i, (vid, query) in enumerate(pairs[:N_QUERIES+5]):
            if vid not in feats:
                f, times, meta = load_video(ROOT/'data/videos'/f'{vid}.mp4')
                vis, edges = aggregate_segments(f, times, meta['duration'], 2)
                feats[vid] = (torch.from_numpy(vis)[None], edges)
            v, edges = feats[vid]
            s = time.perf_counter(); q = torch.from_numpy(enc.text([query])); t_text = time.perf_counter()-s
            s = time.perf_counter(); sc = model(v, q, torch.ones(v.shape[:2], dtype=torch.bool)).sigmoid()[0].numpy()
            t_fwd = time.perf_counter()-s
            s = time.perf_counter(); decode_excess(sc, edges, k=spec['final']['k']); t_dec = time.perf_counter()-s
            s = time.perf_counter(); cs = (v[0] @ q[0]).numpy(); decode_excess(cs, edges, k=spec['clip']['k'])
            t_clip = time.perf_counter()-s
            if i >= 5:   # first 5 are warm-up
                q_rows.append({'text': t_text, 'forward': t_fwd, 'decode': t_dec, 'clip_score_decode': t_clip,
                               'total': t_text+t_fwd+t_dec})
    print(f'query latency measured on {len(q_rows)} queries over {len(feats)} videos')

    # 3. Batch throughput on cached report-split features (CLIP-only inputs, like the demo model).
    items, rows, redges = load_split('report', False)
    vis = [it[0].float() for it in items]
    qs = torch.stack([it[1] for it in items])
    thr = {}
    with torch.inference_mode():
        for bs in (1, 64):
            reps = []
            for _ in range(3):
                s = time.perf_counter()
                for a in range(0, len(vis), bs):
                    v = pad_sequence(vis[a:a+bs], batch_first=True)
                    m = pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in vis[a:a+bs]], batch_first=True)
                    model(v, qs[a:a+bs], m).sigmoid()
                reps.append(len(vis)/(time.perf_counter()-s))
            thr[f'model_batch{bs}_qps'] = float(np.median(reps))
        s = time.perf_counter()
        sc = [(torch.nn.functional.normalize(v[:, :512], dim=-1) @ q).numpy() for v, q in zip(vis, qs)]
        thr['clip_similarity_qps'] = len(vis)/(time.perf_counter()-s)
        s = time.perf_counter()
        for x, e in zip(sc, redges):
            decode_excess(x, e, k=spec['clip']['k'])
        thr['excess_decode_qps'] = len(vis)/(time.perf_counter()-s)
    thr['n_queries'] = len(vis)
    print('throughput', thr)

    chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    out = {
        'hardware': {'chip': chip or platform.processor(), 'machine': platform.machine(), 'os': platform.platform(),
                     'device': 'cpu', 'torch_threads': torch.get_num_threads(), 'torch': torch.__version__,
                     'mps_available_but_unused': bool(torch.backends.mps.is_available())},
        'model': spec['final']['checkpoint'],
        'indexing': {'videos': idx_rows,
                     'seconds_per_video': stats([r['total'] for r in idx_rows]),
                     'seconds_per_minute_of_video': stats(per_min),
                     'stage_share': {k: float(sum(r[k] for r in idx_rows)/sum(r['total'] for r in idx_rows))
                                     for k in ('decode', 'preprocess', 'clip_image')}},
        'query_ms': {k: {kk: vv*1000 if kk != 'n' else vv for kk, vv in stats([r[k] for r in q_rows]).items()}
                     for k in ('text', 'forward', 'decode', 'total', 'clip_score_decode')},
        'throughput': thr,
        'notes': 'Indexing is one-time per video and cached by the demo. Query timings exclude HTTP and JSON. '
                 'Decode = ffmpeg frame extraction (time waiting on the pipe) plus ffprobe.'}
    save(ROOT/'results/v2/latency.json', out)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    stages = ['decode', 'preprocess', 'clip_image']
    names = ['Decode frames\n(ffmpeg)', 'CLIP\npreprocess', 'CLIP image\nencoder']
    vals = [np.median([r[k]/(r['duration']/60) for r in idx_rows]) for k in stages]
    a1.bar(names, vals, color=['#9aa0a6', '#9aa0a6', '#4c78a8'])
    a1.set_ylabel('seconds per minute of video')
    a1.set_title(f"Indexing (one time): {out['indexing']['seconds_per_minute_of_video']['median']:.1f} s per video-minute")
    qk = ['text', 'forward', 'decode']
    qn = ['CLIP text\nencoder', 'Our model\nforward', 'Excess-mass\ndecoding']
    a2.bar(qn, [out['query_ms'][k]['median'] for k in qk],
           yerr=[[0]*3, [out['query_ms'][k]['p90']-out['query_ms'][k]['median'] for k in qk]],
           color=['#4c78a8', '#f58518', '#54a24b'], capsize=3)
    a2.set_ylabel('milliseconds (median, bar to p90)')
    a2.set_title(f"Per query: {out['query_ms']['total']['median']:.0f} ms median")
    for ax in (a1, a2):
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"{out['hardware']['chip']}, CPU, {out['hardware']['torch_threads']} threads", fontsize=9, y=0.01, va='bottom')
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT/'results/v2/figures/latency.png', dpi=160)
    print(json.dumps({k: out[k] for k in ('hardware', 'query_ms', 'throughput')}, indent=1))
    print('per video', out['indexing']['seconds_per_video'], 'per minute', out['indexing']['seconds_per_minute_of_video'],
          out['indexing']['stage_share'])


if __name__ == '__main__':
    main()
