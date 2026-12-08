"""Figures and markdown tables for the final report, from results/v2/progress.json.

Writes results/v2/figures/*.png and results/v2/report_tables.md. Rerun after each
milestone (after progress_v2.py). Needs matplotlib.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scene_seek.io import ROOT, read

V2 = ROOT/'results/v2'
FIG = V2/'figures'
NAMES = {'whole_video': 'Whole video', 'center_window': 'Center window', 'random_window': 'Random window',
         'clip_fixed': 'Frozen CLIP (fixed)', 'clip_multi': 'Frozen CLIP (multi-length)', 'clip_threshold': 'Frozen CLIP (threshold, tuned)',
         'pilot_mlp_full': 'Pilot context-free, full data', 'pilot_tcn_full': 'Pilot temporal, full data',
         'pilot_tcn_full_replicate': 'Pilot temporal, full data, replicate pad',
         'residual_bce': 'CLIP-residual, BCE only', 'residual_rank': 'CLIP-residual + ranking (ours)',
         'residual_rank_context_free': 'Ours, context-free', 'residual_rank_no_clip_term': 'Ours, no CLIP term',
         'residual_rank_slowfast': 'Ours + SlowFast motion'}
DEC = {'fixed': 'fixed 14 s', 'threshold': 'threshold (tuned)', 'multi': 'multi-length', 'excess': 'excess-mass (tuned)'}
NAMES_CLIP = {'clip': 'Frozen CLIP'}
GREY, BLUE, ORANGE, GREEN = '#9aa0a6', '#3b6fb6', '#d9822b', '#2e8b57'


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG/name, dpi=160)
    plt.close(fig)
    return f'results/v2/figures/{name}'


def m0_figures(m0, made, lines):
    t = m0['test']
    models = [('clip', 'Frozen CLIP'), ('mlp', 'Pilot context-free'), ('tcn', 'Pilot temporal')]
    keys = [('R1@0.5_true_query', 'true query'), ('R1@0.5_wrong_query', 'query from another video'),
            ('R1@0.5_zero_query', 'zeroed query'), ('R1@0.5_shuffled_segments', 'shuffled segments')]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = .2
    for j, (k, lab) in enumerate(keys):
        vals = [t[m].get(k, np.nan) for m, _ in models]
        ax.bar(np.arange(len(models))+(j-1.5)*w, vals, w, label=lab, color=[BLUE, ORANGE, GREY, GREEN][j])
    ax.set_xticks(range(len(models)), [n for _, n in models]); ax.set_ylabel('R1@0.5 (%)')
    ax.set_title('Milestone 0: does accuracy depend on the query? (21 pilot test queries)', fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    made.append(('Milestone 0 query sensitivity', save(fig, 'm0_query_sensitivity.png')))
    rows = [('clip', 'Frozen CLIP'), ('mlp', 'Pilot context-free'), ('tcn', 'Pilot temporal'),
            ('tcn_retrained_zeros_padding', 'Temporal, retrained, zero padding'),
            ('tcn_retrained_replicate_padding', 'Temporal, retrained, replicate padding')]
    vals = [100*t[k]['top1_touches_video_boundary'] for k, _ in rows if k in t]
    labs = [n for k, n in rows if k in t]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(labs[::-1], vals[::-1], color=GREY)
    gt = 100*t['clip'].get('ground_truth_touches_boundary', np.nan)
    ax.axvline(gt, color='k', ls='--', lw=1); ax.text(gt+1, -0.4, f'true answers: {gt:.0f}%', fontsize=8)
    ax.set_xlabel('Top-ranked window touches video start or end (%)')
    ax.set_title('Milestone 0: boundary picks and padding', fontsize=10)
    made.append(('Milestone 0 boundary picks', save(fig, 'm0_boundary_picks.png')))
    lines += ['## Milestone 0 diagnostics (pilot test split, 21 queries)', '',
              '| Model | R1@0.5 true | wrong query | zeroed query | shuffled | score corr. true vs wrong | top window at boundary |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for k, n in rows:
        d = t.get(k)
        if not d:
            continue
        f = lambda key, pct=False: '' if key not in d else (f"{100*d[key]:.1f}%" if pct else f"{d[key]:.1f}" if 'R1' in key else f"{d[key]:.3f}")
        lines.append(f"| {n} | {f('R1@0.5_true_query')} | {f('R1@0.5_wrong_query')} | {f('R1@0.5_zero_query')} | {f('R1@0.5_shuffled_segments')} | {f('score_corr_true_vs_wrong_query')} | {f('top1_touches_video_boundary', True)} |")
    vb = m0['validation_bce']
    lines += ['', f"Validation BCE: constant predictor {vb['constant_predictor']:.4f}, pilot context-free {vb['mlp_checkpoint']:.4f}, pilot temporal {vb['tcn_checkpoint']:.4f}.", '']
    of = m0.get('overfit_8_queries', {})
    if 'curve' in of:
        lines += [f"Overfit 8 training queries: BCE {of['curve'][0]['bce']:.3f} -> {of['curve'][-1]['bce']:.2e}; R1@0.5 on those queries {of['R1@0.5_on_memorised']:.1f}%.", '']


def results_table(p, lines):
    b = p.get('baselines')
    exps = p.get('experiments', {})
    if not b and not exps:
        return
    lines += ['## Report split results (held-out, source-disjoint)', '',
              f"Queries: {b['report_queries'] if b else '?'}. Mean ± std over seeds. Decoder settings chosen on the separate select split.", '',
              '| Milestone | Method | Decoder | R1@0.5 | R1@0.7 | mAP@[0.5:0.95] | Seeds |', '|---|---|---|---:|---:|---:|---:|']
    if b:
        for k, s in b['results'].items():
            dec = 'multi' if k == 'clip_multi' else 'threshold' if k == 'clip_threshold' else 'fixed'
            lines.append(f"| baseline | {NAMES.get(k, k)} | {DEC[dec]} | {s['R1@0.5']:.1f} | {s['R1@0.7']:.1f} | {s['mAP@[0.5:0.95]']:.1f} | 1 |")
    for name, e in sorted(exps.items(), key=lambda kv: kv[1]['milestone']):
        for dec, m in e['decoders'].items():
            c = lambda k: f"{m[k]['mean']:.1f} ± {m[k]['std']:.1f}"
            lines.append(f"| {e['milestone']} | {NAMES.get(name, name)} | {DEC[dec]} | {c('R1@0.5')} | {c('R1@0.7')} | {c('mAP@[0.5:0.95]')} | {len(e['seeds'])} |")
    lines.append('')
    if exps:
        lines += ['## Report split diagnostics', '', '| Method | R1@0.5 true | wrong query | zeroed | shuffled | top window at boundary (answers) |', '|---|---:|---:|---:|---:|---:|']
        diags = ([('clip_fixed', b['clip_diagnostics'])] if b and 'clip_diagnostics' in b else []) + [(n, e['diagnostics']) for n, e in exps.items()]
        for n, d in diags:
            lines.append(f"| {NAMES.get(n, n)} | {d['R1@0.5_true_query']:.1f} | {d['R1@0.5_wrong_query']:.1f} | {d['R1@0.5_zero_query']:.1f} | {d['R1@0.5_shuffled_segments']:.1f} | {100*d['top1_touches_video_boundary']:.1f}% ({100*d['ground_truth_touches_boundary']:.1f}%) |")
        lines.append('')


def comparison_figure(p, made, metric='R1@0.5', decoder='fixed', fname='main_comparison.png', title=None, only=None):
    b = p.get('baselines'); exps = p.get('experiments', {})
    if not b and not exps:
        return
    labs, vals, errs, cols = [], [], [], []
    if b and only is None:
        for k in ('whole_video', 'center_window', 'random_window', {'multi': 'clip_multi', 'threshold': 'clip_threshold'}.get(decoder, 'clip_fixed')):
            if k in b['results']:
                labs.append(NAMES[k]); vals.append(b['results'][k][metric]); errs.append(0); cols.append(GREY)
    for name, e in sorted(exps.items(), key=lambda kv: (kv[1]['milestone'], kv[0])):
        if only and name not in only:
            continue
        if decoder in e['decoders']:
            labs.append(NAMES.get(name, name)); vals.append(e['decoders'][decoder][metric]['mean'])
            errs.append(e['decoders'][decoder][metric]['std']); cols.append(ORANGE if name.startswith('pilot') else BLUE)
    if only and b:
        k = 'clip_multi' if decoder == 'multi' else 'clip_fixed'
        labs.insert(0, NAMES[k]); vals.insert(0, b['results'][k][metric]); errs.insert(0, 0); cols.insert(0, GREY)
    if not labs:
        return
    fig, ax = plt.subplots(figsize=(7, .38*len(labs)+1.2))
    y = np.arange(len(labs))[::-1]
    ax.barh(y, vals, xerr=errs, color=cols, capsize=3)
    ax.set_yticks(y, labs, fontsize=8); ax.set_xlabel(f'{metric} (%)')
    ax.set_xlim(0, max(v+e for v, e in zip(vals, errs))*1.15)
    for yi, v in zip(y, vals):
        ax.text(v+.5, yi, f'{v:.1f}', va='center', fontsize=7)
    ax.set_title(title or f'{metric} on the report split, {DEC[decoder]} decoder', fontsize=10)
    made.append((title or fname, save(fig, fname)))


def m4_section(p, made, lines):
    m4 = p.get('milestone4_decoding')
    if not m4:
        return False
    decs = ['fixed', 'threshold', 'multi', 'excess']
    lines += ['## Milestone 4: decoders (report split, settings tuned on select)', '',
              '| Method | ' + ' | '.join(f'{DEC[d]} R1@0.5 / mAP' for d in decs) + ' |', '|---|' + '---:|'*len(decs)]
    for name, e in m4.items():
        sm = e['summary']
        cell = lambda d: f"{sm[d]['R1@0.5']['mean']:.1f} / {sm[d]['mAP@[0.5:0.95]']['mean']:.1f}" if d in sm else ''
        lines.append(f"| {NAMES_CLIP.get(name, NAMES.get(name, name))} | " + ' | '.join(cell(d) for d in decs) + ' |')
    lines.append('')
    names = list(m4)
    fig, ax = plt.subplots(figsize=(8, 3.8)); w = .2
    for j, d in enumerate(decs):
        vals = [m4[n]['summary'][d]['mAP@[0.5:0.95]']['mean'] for n in names]
        errs = [m4[n]['summary'][d]['mAP@[0.5:0.95]']['std'] for n in names]
        ax.bar(np.arange(len(names))+(j-1.5)*w, vals, w, yerr=errs, capsize=2, label=DEC[d], color=[GREY, ORANGE, GREEN, BLUE][j])
    ax.set_xticks(range(len(names)), [NAMES_CLIP.get(n, NAMES.get(n, n)).replace(', ', ',\n') for n in names], fontsize=6)
    ax.set_ylabel('mAP@[0.5:0.95] (%)'); ax.legend(fontsize=7, frameon=False, ncol=4)
    ax.set_title('Milestone 4: decoder comparison on the report split', fontsize=10)
    made.append(('Decoder comparison', save(fig, 'decoders.png')))
    return True


def decoder_figure(p, made):
    exps = p.get('experiments', {}); b = p.get('baselines')
    if not exps:
        return
    names = [n for n in exps if not n.startswith('pilot')] or list(exps)
    fig, ax = plt.subplots(figsize=(7, 3.6)); w = .25
    for j, dec in enumerate(['fixed', 'threshold', 'multi']):
        vals = [exps[n]['decoders'][dec]['mAP@[0.5:0.95]']['mean'] for n in names]
        ax.bar(np.arange(len(names))+(j-1)*w, vals, w, label=DEC[dec], color=[GREY, ORANGE, BLUE][j])
    ax.set_xticks(range(len(names)), [NAMES.get(n, n).replace(', ', ',\n') for n in names], fontsize=7)
    ax.set_ylabel('mAP@[0.5:0.95] (%)'); ax.legend(fontsize=8, frameon=False)
    ax.set_title('Milestone 4: decoder comparison on the report split', fontsize=10)
    made.append(('Decoder comparison', save(fig, 'decoders.png')))


def curves_figure(p, made):
    exps = p.get('experiments', {})
    if not exps:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for name, e in exps.items():
        h = e['history']
        n = min(len(x) for x in h)
        m = np.mean([[x[i]['select_mAP'] for i in range(n)] for x in h], 0)
        ax.plot(range(1, n+1), m, label=NAMES.get(name, name))
    ax.set_xlabel('epoch'); ax.set_ylabel('select-split mAP (%)'); ax.legend(fontsize=7, frameon=False)
    ax.set_title('Training curves (mean over seeds)', fontsize=10)
    made.append(('Training curves', save(fig, 'training_curves.png')))


def main():
    p = read(V2/'progress.json')
    made, lines = [], ['# Generated result tables', '', 'Regenerate with `scripts/progress_v2.py` then `scripts/report_assets.py`.', '']
    if p.get('data_report'):
        d = p['data_report']
        lines += ['## Data', '', '| Split | Queries | Videos | Missing videos |', '|---|---:|---:|---:|']
        lines += [f"| {k} | {v['queries']} | {v['videos']} | {v['missing_videos']} |" for k, v in d['splits'].items()]
        fp = d.get('feature_parity', {})
        if fp.get('videos'):
            lines += ['', f"Feature parity on {fp['videos']} sample videos: mean cosine {fp['diag_cosine']:.3f}, nearest segment is the same {100*fp['nearest_is_same_segment']:.1f}%, within one segment {100*fp['within_1_segment']:.1f}%."]
        lines.append('')
    if p.get('milestone0_diagnostics'):
        m0_figures(p['milestone0_diagnostics'], made, lines)
    results_table(p, lines)
    comparison_figure(p, made)
    comparison_figure(p, made, 'mAP@[0.5:0.95]', 'multi', 'main_comparison_multi.png')
    comparison_figure(p, made, 'R1@0.5', 'threshold', 'main_comparison_threshold.png')
    comparison_figure(p, made, 'R1@0.5', 'fixed', 'ablations.png', 'Milestone 3 ablations (R1@0.5, fixed decoder)',
                      only={'residual_rank', 'residual_rank_context_free', 'residual_rank_no_clip_term', 'residual_rank_slowfast'})
    if not m4_section(p, made, lines):
        decoder_figure(p, made)
    curves_figure(p, made)
    lines += ['## Figures', ''] + [f'- {t}: `{f}`' for t, f in made]
    (V2/'report_tables.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
