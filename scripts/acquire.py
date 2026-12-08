"""Download the sample clips without storing the full QVHighlights archive."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import os
import tarfile
import urllib.request
from scene_seek.io import ROOT, read, sha
from range_reader import RangeReader

ARCHIVE = 'https://nlp.cs.unc.edu/data/jielei/qvh/qvhilights_videos.tar.gz'
LIMIT = 6 * 1024**3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos-only', action='store_true', help='Skip training annotations.')
    args = parser.parse_args()
    directory = ROOT / 'data/videos'
    directory.mkdir(parents=True, exist_ok=True)
    rows = read(ROOT / 'data/samples.json')
    wanted = {r['member']: r for r in rows
              if not (directory / f"{r['vid']}.mp4").exists()
              or sha(directory / f"{r['vid']}.mp4") != r['sha256']}
    if not args.videos_only:
        training = ROOT / 'data/training'
        training.mkdir(parents=True, exist_ok=True)
        for name in ('highlight_train_release.jsonl', 'LICENSE'):
            path = training / name
            if not path.exists():
                url = 'https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/' + name
                temporary = path.with_suffix('.partial')
                with urllib.request.urlopen(url, timeout=60) as source, temporary.open('wb') as output:
                    content = source.read(20 * 1024**2 + 1)
                    if len(content) > 20 * 1024**2:
                        raise RuntimeError('Training data exceeds expected size.')
                    output.write(content)
                os.replace(temporary, path)
    if not wanted:
        print(f'{len(rows)} sample videos ready.')
        return
    with urllib.request.urlopen(urllib.request.Request(ARCHIVE, method='HEAD'), timeout=60) as response:
        headers = dict(response.headers)
    raw = RangeReader(ARCHIVE, LIMIT, headers)
    try:
        with tarfile.open(fileobj=raw, mode='r|gz', bufsize=1024*1024) as archive:
            for member in archive:
                row = wanted.get(member.name)
                if row is None or not member.isfile():
                    continue
                if member.size != row['bytes']:
                    raise RuntimeError('Sample archive content changed.')
                path = directory / f"{row['vid']}.mp4"
                temporary = path.with_suffix('.partial')
                with archive.extractfile(member) as source, temporary.open('wb') as output:
                    while chunk := source.read(1024*1024):
                        output.write(chunk)
                if sha(temporary) != row['sha256']:
                    raise RuntimeError(f"Sample checksum mismatch: {row['vid']}")
                os.replace(temporary, path)
                del wanted[member.name]
                print(f'{len(rows)-len(wanted)}/{len(rows)} sample videos ready.', flush=True)
                if not wanted:
                    break
    finally:
        raw.close()
    if wanted:
        raise RuntimeError('Sample download incomplete. Rerun setup to retry.')


if __name__ == '__main__':
    main()
