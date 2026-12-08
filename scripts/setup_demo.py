"""Prepare a fresh clone for the local UI. Safe to rerun after successful stages."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
WEIGHT_URL = f'https://openaipublic.azureedge.net/clip/models/{WEIGHT_SHA}/ViT-B-32.pt'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-install', action='store_true', help='Use an already installed .venv.')
    parser.add_argument('--retrain', action='store_true', help='Train the optional status-report comparison models from scratch.')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit('Use Python 3.12 for the pinned environment: python3.12 scripts/setup_demo.py')
    if not all(shutil.which(tool) for tool in ['git', 'ffmpeg', 'ffprobe']):
        raise SystemExit('Install Git and FFmpeg (including ffprobe) and add them to PATH. See README.md.')
    env = {**os.environ, 'PYTHONPATH': ''}
    if not env.get('SSL_CERT_FILE') and Path('/etc/ssl/cert.pem').is_file():
        env['SSL_CERT_FILE'] = '/etc/ssl/cert.pem'
    python = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(ROOT / '.venv')
    def run(*args):
        subprocess.run([str(python), *args], cwd=ROOT, env=env, check=True)
    if not args.skip_install:
        run('-m', 'pip', 'install', '-r', 'requirements.txt')
    for name in ['assets', 'data/videos', 'data/features']:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    weight = ROOT / 'assets/ViT-B-32.pt'
    if not weight.exists() or digest(weight) != WEIGHT_SHA:
        print('Downloading official CLIP ViT-B/32 (338 MiB)…', flush=True)
        context = ssl.create_default_context(cafile=env.get('SSL_CERT_FILE'))
        partial = weight.with_suffix('.partial')
        with urllib.request.urlopen(WEIGHT_URL, context=context, timeout=60) as source, partial.open('wb') as out:
            total = 0
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > 400 * 1024**2:
                    raise RuntimeError('Encoder download exceeds expected size')
                out.write(chunk)
        if digest(partial) != WEIGHT_SHA:
            raise RuntimeError('CLIP checksum mismatch; incomplete file retained for diagnosis')
        os.replace(partial, weight)
    if args.retrain:
        run('scripts/acquire.py')
        run('scripts/train.py', '--retrain')
    else:
        run('scripts/acquire.py', '--videos-only')
    # Startup validation without binding a port.
    run('-c', "import sys; sys.path.insert(0,'src'); from scene_seek.demo import Demo; d=Demo(); print('Validated',len(d.videos),'sample videos.')")
    print('Ready.', flush=True)
    return python


if __name__ == '__main__':
    main()
