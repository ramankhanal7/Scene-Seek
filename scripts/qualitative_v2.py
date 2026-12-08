"""Qualitative examples: the demo pipeline on demo sample clips.

Uses only the 49 demo sample clips whose source video is in the `report` split
(held out from training and from all tuning; never official val). Each clip has one
annotated query. Runs the demo's own feature extraction, the demo model and frozen
CLIP, both decoded with excess-mass (k tuned on select), and compares the top
interval with the annotation. Picks successes, wins each way and failures by rule,
then draws one figure per example.
Writes results/v2/qualitative.json, results/v2/figures/qual_XX.png and a draft of
results/v2/qualitative.md.
"""
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from PIL import Image
from scene_seek.io import ROOT, read, save
from scene_seek import qvh
from scene_seek.encoding import Encoder, encode_video, aggregate_segments
from scene_seek.models import ResidualRelevanceModel
from scene_seek.decoding import decode_excess

FIG = ROOT/'results/v2/figures'
GREY, BLUE, ORANGE, GREEN = '#9aa0a6', '#3b6fb6', '#d9822b', '#2e8b57'


def iou(a, b):
    inter = max(0., min(a[1], b[1])-max(a[0], b[0]))
    return inter/max(1e-9, max(a[1], b[1])-min(a[0], b[0]))


def best_iou(pred, gts):
    return max(iou(pred, g) for g in gts)


def frame(video, t):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', str(video), '-frames:v', '1',
                                   '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1'])
    return Image.open(io.BytesIO(raw)).convert('RGB')


def main():
    if not shutil.which('ffmpeg'):
        import static_ffmpeg
        static_ffmpeg.add_paths()
    spec = read(ROOT/'assets/demo_v2/demo_model.json')
    st = torch.load(ROOT/spec['final']['checkpoint'], map_location='cpu', weights_only=True)
    model = ResidualRelevanceModel(**st['model_config']).eval()
    model.load_state_dict(st['model'])
    enc = Encoder('cpu')
    report = {r['vid']: r for r in qvh.official_splits()['report']}
    samples = [r['vid'] for r in read(ROOT/'data/samples.json') if r['vid'] in report]

    rows = []
    with torch.inference_mode():
        for vid in samples:
            video = ROOT/'data/videos'/f'{vid}.mp4'
            f, times, meta = encode_video(video, enc)
            vis, edges = aggregate_segments(f, times, meta['duration'], 2)
            r = report[vid]
            q = torch.from_numpy(enc.text([r['query']]))
            v = torch.from_numpy(vis)[None]
            ours = model(v, q, torch.ones(v.shape[:2], dtype=torch.bool)).sigmoid()[0].numpy()
            clip = (v[0] @ q[0]).numpy()
            po = decode_excess(ours, edges, k=spec['final']['k'])[0][:2]
            pc = decode_excess(clip, edges, k=spec['clip']['k'])[0][:2]
            gts = r['relevant_windows']
            rows.append({'vid': vid, 'qid': r['qid'], 'query': r['query'], 'duration': float(meta['duration']),
                         'truth': gts, 'ours': po, 'clip': pc, 'iou_ours': best_iou(po, gts),
                         'iou_clip': best_iou(pc, gts), 'edges': edges.tolist(),
                         'scores_ours': ours.tolist(), 'scores_clip': clip.tolist()})

    # Selection rules, applied in order without reuse.
    used, picks = set(), []

    def take(cat, cands, n):
        for r in cands:
            if n == 0:
                break
            if r['vid'] not in used:
                used.add(r['vid']); picks.append((cat, r)); n -= 1
    take('Success (both methods find it)',
         sorted([r for r in rows if r['iou_ours'] >= .7 and r['iou_clip'] >= .5], key=lambda r: -r['iou_ours']), 3)
    take('Our model beats CLIP',
         sorted([r for r in rows if r['iou_ours'] >= .5 and r['iou_ours']-r['iou_clip'] >= .2],
                key=lambda r: r['iou_clip']-r['iou_ours']), 2)
    take('CLIP beats our model',
         sorted([r for r in rows if r['iou_clip'] >= .5 and r['iou_clip']-r['iou_ours'] >= .2],
                key=lambda r: r['iou_ours']-r['iou_clip']), 2)
    take('Failure (both miss)',
         sorted([r for r in rows if r['iou_ours'] < .3 and r['iou_clip'] < .3],
                key=lambda r: r['iou_ours']+r['iou_clip']), 3)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for n, (cat, r) in enumerate(picks, 1):
        video = ROOT/'data/videos'/f"{r['vid']}.mp4"
        e = np.array(r['edges']); mid = (e[:-1]+e[1:])/2
        norm = lambda x: (np.array(x)-np.min(x))/max(1e-9, np.ptp(x))
        fig = plt.figure(figsize=(10, 5.6))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=.35, wspace=.06)
        ax = fig.add_subplot(gs[0, :])
        for a, b in r['truth']:
            ax.axvspan(a, b, color=GREY, alpha=.25, lw=0)
        ax.plot(mid, norm(r['scores_ours']), color=BLUE, lw=1.8, label='Our model')
        ax.plot(mid, norm(r['scores_clip']), color=ORANGE, lw=1.4, label='Frozen CLIP')
        ax.hlines(-.08, *r['ours'], color=BLUE, lw=6)
        ax.hlines(-.18, *r['clip'], color=ORANGE, lw=6)
        for a, b in r['truth']:
            ax.hlines(-.28, a, b, color='#444444', lw=6)
        ax.text(r['duration']+1, -.08, f"ours  IoU {r['iou_ours']:.2f}", va='center', fontsize=8, color=BLUE)
        ax.text(r['duration']+1, -.18, f"CLIP  IoU {r['iou_clip']:.2f}", va='center', fontsize=8, color=ORANGE)
        ax.text(r['duration']+1, -.28, 'annotated', va='center', fontsize=8, color='#444444')
        ax.set_xlim(0, r['duration']); ax.set_ylim(-.34, 1.05)
        ax.set_yticks([0, .5, 1]); ax.set_ylabel('score (rescaled 0–1)'); ax.set_xlabel('seconds')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper left', fontsize=8, frameon=False, ncol=2)
        q = r['query'] if len(r['query']) < 95 else r['query'][:92]+'…'
        ax.set_title(f'{n}. {cat}\n“{q}”', fontsize=10, loc='left')
        g = r['truth'][0]
        for j, (lab, t, col) in enumerate([('annotated', (g[0]+g[1])/2, '#444444'),
                                           ('ours', sum(r['ours'])/2, BLUE), ('CLIP', sum(r['clip'])/2, ORANGE)]):
            a2 = fig.add_subplot(gs[1, j])
            a2.imshow(frame(video, min(t, r['duration']-.5)))
            a2.set_xticks([]); a2.set_yticks([])
            for s in a2.spines.values():
                s.set_color(col); s.set_linewidth(2.5)
            a2.set_title(f'{lab} centre, {t:.0f}s', fontsize=8, color=col)
        fig.savefig(FIG/f'qual_{n:02d}.png', dpi=130, bbox_inches='tight')
        plt.close(fig)
        r['figure'] = f'figures/qual_{n:02d}.png'; r['category'] = cat

    agg = {'n_clips': len(rows),
           'R1@0.5_ours': float(np.mean([r['iou_ours'] >= .5 for r in rows])*100),
           'R1@0.5_clip': float(np.mean([r['iou_clip'] >= .5 for r in rows])*100),
           'mean_iou_ours': float(np.mean([r['iou_ours'] for r in rows])),
           'mean_iou_clip': float(np.mean([r['iou_clip'] for r in rows])),
           'ours_better': sum(r['iou_ours'] > r['iou_clip']+.05 for r in rows),
           'clip_better': sum(r['iou_clip'] > r['iou_ours']+.05 for r in rows)}
    save(ROOT/'results/v2/qualitative.json',
         {'aggregate': agg, 'decoder': 'excess', 'model': spec['final']['checkpoint'],
          'examples': [{k: v for k, v in r.items() if not k.startswith('scores') and k != 'edges'} for _, r in picks],
          'all': [{k: v for k, v in r.items() if not k.startswith('scores') and k != 'edges'} for r in rows]})
    print(json.dumps(agg, indent=1))
    for cat, r in picks:
        print(f"{r['figure']} | {cat} | ours {r['iou_ours']:.2f} clip {r['iou_clip']:.2f} | {r['query']}")


if __name__ == '__main__':
    main()
