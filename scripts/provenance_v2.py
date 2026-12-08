"""Write checkpoints/v2/MANIFEST.json: what each checkpoint was trained on and with.

Written after training, without retraining. For each v2 checkpoint it records:
- its sha256, experiment, seed, selected epoch and stored config;
- whether that config still equals EXPERIMENTS in train_v2.py;
- the matching results/v2/runs/<name>/seed<k>/summary.json and its sha256.
For the data it records:
- sha256 hashes of the sorted query-id lists of every split;
- the packed feature cache files and their sha256;
- where the features came from.
For the code it records the git commit and whether the training code changed after the checkpoints
were written. The old status-report pilot checkpoints are listed with whatever
provenance exists for them.
"""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from scene_seek.io import ROOT, read, save
from scene_seek import qvh
from train_v2 import EXPERIMENTS

TRAIN_CODE = ['scripts/train_v2.py', 'src/scene_seek/models.py', 'src/scene_seek/losses.py',
              'src/scene_seek/qvh.py', 'src/scene_seek/experiment.py', 'scripts/prepare_official.py']
MIRROR = 'https://huggingface.co/datasets/dpaul06/QVHighlights_preprocessed/resolve/main/moment_detr_features.tar.gz'


def sha(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def text_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def iso(ts):
    return datetime.datetime.fromtimestamp(ts).isoformat(timespec='seconds')


def main():
    splits = qvh.official_splits()
    split_info = {k: {'queries': len(v), 'videos': len({r['vid'] for r in v}),
                      'qid_list_sha256': text_sha(sorted(r['qid'] for r in v))} for k, v in splits.items()}
    # The packed cache must hold exactly these query ids, in some order.
    for k in splits:
        cached = read(qvh.CACHE/f'{k}.json')['rows']
        split_info[k]['cache_matches_split'] = text_sha(sorted(r['qid'] for r in cached)) == split_info[k]['qid_list_sha256']
    cache = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(qvh.CACHE.iterdir()) if p.is_file()}

    ckpts, mismatches = [], []
    times = []
    for ck in sorted((ROOT/'checkpoints/v2').glob('*.pt')):
        st = torch.load(ck, map_location='cpu', weights_only=True)
        name, seed = st['experiment'], st['seed']
        summ = ROOT/f'results/v2/runs/{name}/seed{seed}/summary.json'
        cfg_ok = st['config'] == EXPERIMENTS.get(name)
        if not cfg_ok:
            mismatches.append(ck.name)
        s = read(summ) if summ.exists() else {}
        times.append(ck.stat().st_mtime)
        ckpts.append({'file': f'checkpoints/v2/{ck.name}', 'sha256': sha(ck), 'written': iso(ck.stat().st_mtime),
                      'experiment': name, 'seed': seed, 'selected_epoch': st['selected_epoch'],
                      'config': st['config'], 'config_matches_EXPERIMENTS': cfg_ok,
                      'model_config': st['model_config'], 'train_queries': st['train_queries'],
                      'window': st['window'],
                      'features': 'CLIP + SlowFast' if st['config'].get('slowfast') else 'CLIP',
                      'summary': str(summ.relative_to(ROOT)) if summ.exists() else None,
                      'summary_sha256': sha(summ) if summ.exists() else None,
                      'summary_selected_epoch_agrees': s.get('selected_epoch') == st['selected_epoch'] if s else None})

    head = git('rev-parse', 'HEAD')
    head_time = git('log', '-1', '--format=%cI')
    dirty = git('status', '--porcelain', '--', *TRAIN_CODE)
    code = {'git_head': head, 'git_head_committed': head_time,
            'training_code_uncommitted_changes': dirty or '',
            'files': {f: {'sha256': sha(ROOT/f), 'modified': iso((ROOT/f).stat().st_mtime),
                          'unchanged_since_first_checkpoint': (ROOT/f).stat().st_mtime < min(times)}
                      for f in TRAIN_CODE},
            'first_checkpoint_written': iso(min(times)), 'last_checkpoint_written': iso(max(times)),
            'caveat': 'No commit hash was stored at training time. The git commit above was made after the '
                      'checkpoints were written. Each file is marked unchanged_since_first_checkpoint when its '
                      'modification time is older than the first checkpoint, which ties the checkpoints to this code. '
                      'src/scene_seek/experiment.py was edited during training (14:38) to add the excess-mass decoder '
                      'to decode_all for milestone 4; checkpoint selection uses fixed-window decoding, which that '
                      'edit did not change.'}

    pilot = []
    for name in ('tcn.pt', 'mlp.pt'):
        p = ROOT/'checkpoints'/name
        if p.exists():
            st = torch.load(p, map_location='cpu', weights_only=True)
            tr = st.get('training', {})
            pilot.append({'file': f'checkpoints/{name}', 'sha256': sha(p), 'written': iso(p.stat().st_mtime),
                          'config': st.get('config'), 'window': st.get('window'),
                          'training': {k: v for k, v in tr.items() if k not in ('history', 'train_sources', 'validation_sources')},
                          'train_source_count': len(tr['train_sources']) if isinstance(tr.get('train_sources'), list) else None,
                          'known': 'Trained by scripts/train.py (status report) on the pilot split in '
                                   'checkpoints/split_manifest.json (manifest_sha256 above), using our own CLIP '
                                   'features of the 128 demo samples; seed, epochs and selected epoch are stored.',
                          'unknown': 'No code version (git commit) was stored. The decoder settings the demo uses '
                                     'for it were never tuned for this checkpoint (see assets/demo_v2/demo_model.json).'})
    sm = ROOT/'checkpoints/split_manifest.json'
    out = {'created': iso(datetime.datetime.now().timestamp()),
           'data': {'splits': split_info, 'split_rule': 'qvh.official_splits(dev_fraction=.15, seed=17), source-disjoint',
                    'feature_source': {'origin': 'Moment-DETR official pre-extracted CLIP + SlowFast features (2 s clips)',
                                       'downloaded_from': MIRROR,
                                       'note': 'Third-party mirror; the official Google Drive link had expired. The '
                                               'archive was streamed and packed without being kept, so its own hash '
                                               'was not recorded. The packed cache files below are hashed instead, '
                                               'and the feature parity check is in results/v2/data_report.json.'},
                    'packed_cache': cache,
                    'val_annotations_sha256': read(ROOT/'results/v2/data_report.json').get('val_sha256'),
                    'pilot_split_manifest_sha256': sha(sm) if sm.exists() else None},
           'code': code, 'checkpoints': ckpts, 'pilot_checkpoints': pilot,
           'config_mismatches': mismatches}
    save(ROOT/'checkpoints/v2/MANIFEST.json', out)
    print(f'{len(ckpts)} v2 checkpoints, {len(pilot)} pilot; config mismatches: {mismatches or "none"}')
    print('splits:', {k: (v['queries'], v['cache_matches_split']) for k, v in split_info.items()})
    print('code:', head, head_time, 'dirty:', repr(dirty), {f: v['unchanged_since_first_checkpoint'] for f, v in code['files'].items()})


if __name__ == '__main__':
    main()
