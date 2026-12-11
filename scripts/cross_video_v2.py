"""Cross-video choice: does script mode pick the right video? (Step 7a)

Every other number in this repo measures finding the right part of a video you are
given. Script mode with several sources must also choose the video, and the decoder
returns intervals for every video, even ones without the moment. The demo model is
the BCE-only variant: it never trained on mismatched-query negatives ("this query is
not in this video"), so comparing its probabilities across videos is untested.

Corpus: the 49 held-out (report split) demo clips listed in results/v2/qualitative.json
-> all, each with its one annotated query. Never official val. For each of the 49
queries, every one of the 49 clips is scored with our model (sigmoid) and frozen CLIP
(cosine), decoded with decode_excess and that method's tuned k, and the top interval is
kept. Its `strength` is the length-weighted mean score inside it and its `peak` is the
highest segment inside it. Clips are ranked by strength (CLIP: by its mean cosine).

Rules, fixed before running (so the choice can't be made after seeing the numbers):
1. Script mode ranks candidates by our model's `strength`: the mean probability inside
   the decoded interval.
2. Switch the cross-video choice to CLIP's mean cosine only if our model's video R@1 is
   more than 5 points below CLIP's. Even then, our model still sets each shot's start
   and end. Report which way it went, and say the choice was made on these same 49 clips.
3. Keep the weak-match flag only if correct-video shots pass the threshold (peak >= our
   model's tuned threshold, 0.214) at least 20 points more often than wrong-video shots
   (the best-ranked wrong clip for each query). Otherwise drop the flag and rely on Swap.

Caveats: some QVHighlights queries are generic, so a "wrong" clip can be a valid match
and the numbers are a lower bound; 49 clips is a small library, and accuracy would fall
with more videos.

Loads the model exactly as the server does (Demo() from scene_seek.demo). Read-only:
writes results/v2/cross_video.json and nothing else (uncached clips are indexed into
data/features/, as the demo would).
"""
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from scene_seek.io import ROOT, read, save, sha
from scene_seek.demo import Demo
from scene_seek.decoding import decode_excess
from scene_seek.encoding import Encoder

OUT = ROOT/'results/v2/cross_video.json'
HELDOUT = ROOT/'results/v2/qualitative.json'
SWITCH_MARGIN = 5.0    # rule 2, points of video R@1
FLAG_MARGIN = 20.0     # rule 3, points of threshold pass rate
IOU_HIT = 0.5


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def inside(scores, edges, a, b):
    """Length-weighted mean and the maximum of the segments overlapping [a, b]."""
    total = weight = 0.0
    peak = float('-inf')
    for i, s in enumerate(scores):
        w = min(b, edges[i + 1]) - max(a, edges[i])
        if w > 0:
            total += float(s) * w
            weight += w
            peak = max(peak, float(s))
    return (total / weight if weight else 0.0), (peak if weight else 0.0)


def rank_of(scores, correct):
    """1-based rank of the correct clip; ties count against it."""
    mine = scores[correct]
    return 1 + sum(1 for vid, s in scores.items() if vid != correct and s >= mine)


def pct(flags):
    return 100.0 * sum(flags) / len(flags)


def summarize(name, ranks, hits, n):
    return {
        'method': name,
        'video_R@1': pct([r == 1 for r in ranks]),
        'video_R@3': pct([r <= 3 for r in ranks]),
        'median_rank': statistics.median(ranks),
        'mean_rank': statistics.fmean(ranks),
        'corpus_moment_R1@0.5': pct(hits),
        'chance_R@1': 100.0 / n,
        'chance_R@3': 300.0 / n,
    }


def main():
    started = time.perf_counter()
    demo = Demo()
    if 'final' not in demo.models:
        sys.exit('Our model is unavailable; restore assets/demo_v2 first.')
    demo.encoder = Encoder('cpu')
    spec = demo.spec
    model = demo.models['final']
    k_ours, k_clip = spec['final']['k'], spec['clip']['k']
    threshold = spec['final']['threshold']

    corpus = read(HELDOUT)['all']
    vids = [row['vid'] for row in corpus]
    missing = [v for v in vids if v not in demo.videos]
    if missing:
        sys.exit(f'{len(missing)} held-out clips are missing from data/videos (e.g. {missing[0]}); run setup first.')
    annotated = {row['vid']: row['query'] for row in corpus}
    n = len(vids)

    print(f'Loading features for {n} held-out clips (uncached clips are indexed now)...', flush=True)
    feats = {}
    with torch.inference_mode():
        for i, vid in enumerate(vids, 1):
            v, edges, duration = demo.video_features(vid)
            feats[vid] = (v, [float(e) for e in edges], float(duration))
            if i % 10 == 0:
                print(f'  {i}/{n}', flush=True)

    per_query = []
    with torch.inference_mode():
        for row in corpus:
            q = torch.from_numpy(demo.encoder.text([row['query']]))
            ours, clip = {}, {}
            for vid in vids:
                v, edges, _ = feats[vid]
                mask = torch.ones(v.shape[:2], dtype=torch.bool)
                s_ours = model(v, q, mask).sigmoid()[0].numpy()
                s_clip = (v[0] @ q[0]).numpy()
                a, b = decode_excess(s_ours, edges, k=k_ours)[0][:2]
                c, d = decode_excess(s_clip, edges, k=k_clip)[0][:2]
                strength, peak = inside(s_ours, edges, a, b)
                cos, _ = inside(s_clip, edges, c, d)
                # Diagnostic only: CLIP's cosine inside our model's interval, the score
                # script mode would rank by if rule 2 fired.
                cos_ours_interval, _ = inside(s_clip, edges, a, b)
                ours[vid] = {'interval': [a, b], 'strength': strength, 'peak': peak,
                             'clip_on_ours': cos_ours_interval}
                clip[vid] = {'interval': [c, d], 'strength': cos}
            per_query.append({'row': row, 'ours': ours, 'clip': clip})

    results = {}
    weak_correct, weak_wrong = [], []
    for method in ('ours', 'clip', 'hybrid'):
        ranks, hits, misses = [], [], []
        for item in per_query:
            row, vid = item['row'], item['row']['vid']
            if method == 'hybrid':
                scores = {v: item['ours'][v]['clip_on_ours'] for v in vids}
                interval_of = item['ours']
            else:
                scores = {v: item[method][v]['strength'] for v in vids}
                interval_of = item[method]
            rank = rank_of(scores, vid)
            ranks.append(rank)
            best_iou = max(iou(interval_of[vid]['interval'], t) for t in row['truth'])
            hits.append(rank == 1 and best_iou >= IOU_HIT)
            winner = max((v for v in vids if v != vid), key=lambda v: scores[v])
            if method == 'ours':
                weak_correct.append(item['ours'][vid]['peak'] >= threshold)
                weak_wrong.append(item['ours'][winner]['peak'] >= threshold)
            if rank > 1:
                misses.append({'query': row['query'], 'correct_vid': vid, 'correct_rank': rank,
                               'correct_score': round(scores[vid], 4),
                               'winner_vid': winner, 'winner_score': round(scores[winner], 4),
                               'winner_annotated_query': annotated[winner],
                               'winner_interval': [round(x, 3) for x in interval_of[winner]['interval']]})
        name = {'ours': 'Our model (temporal): mean probability inside its top interval',
                'clip': 'CLIP baseline: mean cosine inside its top interval',
                'hybrid': "Diagnostic: CLIP's mean cosine inside our model's top interval"}[method]
        block = summarize(name, ranks, hits, n)
        block['ranks'] = dict(zip(vids, ranks))
        block['worst_misses'] = sorted(misses, key=lambda m: -m['correct_rank'])[:5]
        results[method] = block

    ours_r1, clip_r1 = results['ours']['video_R@1'], results['clip']['video_R@1']
    switch = ours_r1 < clip_r1 - SWITCH_MARGIN
    pass_correct, pass_wrong = pct(weak_correct), pct(weak_wrong)
    keep_flag = pass_correct - pass_wrong >= FLAG_MARGIN

    out = {
        'description': 'Cross-video choice for script mode (FRONTEND_TRAILER_PLAN.md Step 7a): for each of the 49 '
                       'held-out demo clips\' annotated queries, rank all 49 clips and check whether the annotated '
                       'clip comes first.',
        'corpus': {'source': 'results/v2/qualitative.json -> all (report split, never trained or tuned on)',
                   'clips': n, 'queries': n},
        'model': {'checkpoint': spec['final']['checkpoint'], 'sha256': sha(ROOT/spec['final']['checkpoint']),
                  'experiment': spec['final'].get('experiment'), 'seed': spec['final'].get('seed')},
        'settings': {'decoder': 'excess', 'k_final': k_ours, 'k_clip': k_clip, 'weak_threshold': threshold,
                     'moment_iou': IOU_HIT, 'rank_ties': 'count against the correct clip'},
        'rules': {
            'rule_1': "Script mode ranks candidates by our model's strength: the mean probability inside the "
                      'decoded interval.',
            'rule_2': f"Switch to CLIP's mean cosine only if our model's video R@1 is more than {SWITCH_MARGIN:g} "
                      "points below CLIP's; our model still sets each shot's start and end.",
            'rule_3': f'Keep the weak-match flag only if correct-clip top intervals pass the threshold at least '
                      f"{FLAG_MARGIN:g} points more often than the best wrong clip's.",
            'fixed_before_running': True,
        },
        'metrics': {'final': results['ours'], 'clip': results['clip'],
                    'diagnostic_clip_cosine_on_our_intervals': {k: v for k, v in results['hybrid'].items()
                                                               if k != 'worst_misses'}},
        'weak_flag_check': {'threshold': threshold,
                            'correct_clip_pass_rate': pass_correct,
                            'best_wrong_clip_pass_rate': pass_wrong,
                            'difference_points': pass_correct - pass_wrong},
        'decisions': {
            'ranking_score': 'clip_mean_cosine' if switch else 'final_strength',
            'ranking_score_reason': (f"Our model's video R@1 ({ours_r1:.1f}%) is "
                                     f"{'more than' if switch else 'not more than'} {SWITCH_MARGIN:g} points below "
                                     f"CLIP's ({clip_r1:.1f}%). Decided on these same 49 clips."),
            'keep_weak_flag': keep_flag,
            'weak_flag_reason': (f'Correct clips pass the threshold {pass_correct:.1f}% of the time and the best '
                                 f'wrong clip {pass_wrong:.1f}%, a difference of {pass_correct - pass_wrong:.1f} '
                                 f"points ({'at least' if keep_flag else 'less than'} {FLAG_MARGIN:g})."),
        },
        'caveats': [
            'Some QVHighlights queries are generic ("a woman talks to the camera"), so a "wrong" clip can be a valid '
            'match. The numbers are therefore a lower bound.',
            '49 clips is a small library; accuracy would fall with more videos.',
            'The demo model is the BCE-only variant and never trained with mismatched-query (cross-video) negatives.',
            'The ranking rule and the weak-flag decision were made on these same 49 clips.',
        ],
        'elapsed_seconds': round(time.perf_counter() - started, 1),
    }
    save(OUT, out)
    for key in ('ours', 'clip', 'hybrid'):
        m = results[key]
        print(f"{m['method']}\n  video R@1 {m['video_R@1']:.1f}%  R@3 {m['video_R@3']:.1f}%  "
              f"median rank {m['median_rank']}  corpus moment R1@0.5 {m['corpus_moment_R1@0.5']:.1f}%")
    print(f'Chance: R@1 {100 / n:.1f}%, R@3 {300 / n:.1f}%')
    print(f'Weak flag: correct {pass_correct:.1f}% vs best wrong {pass_wrong:.1f}% pass the threshold')
    print('Decisions:', out['decisions']['ranking_score'], '| keep weak flag:', keep_flag)
    print(f'Wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
