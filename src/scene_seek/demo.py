"""Local video search server."""
import argparse
import json
import mimetypes
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import torch
from .io import ROOT, read, sha
from .models import RelevanceModel, ResidualRelevanceModel
from .encoding import Encoder, encode_video, aggregate_segments
from .decoding import decode, decode_excess

DECODERS = {'excess': 'Excess-mass intervals', 'threshold': 'Threshold & merge', 'fixed': 'Fixed windows'}


class Demo:
    def __init__(self):
        torch.set_num_threads(2)
        self.lock = threading.Lock()
        self.videos = {}
        for row in read(ROOT / 'data/samples.json'):
            path = (ROOT / 'data/videos' / f"{row['vid']}.mp4").resolve()
            if path.is_relative_to((ROOT / 'data/videos').resolve()) and path.is_file():
                self.videos[row['vid']] = path
        self.features = {}
        self.encoder = None
        # Final v2 model and decoder settings, chosen on the select split by
        # scripts/select_demo_model.py and shipped in assets/demo_v2 (about 1.3 MB).
        spec_path = ROOT / 'assets/demo_v2/demo_model.json'
        if not spec_path.exists():
            raise RuntimeError('assets/demo_v2/demo_model.json is missing; restore it from the repository '
                               'or run scripts/select_demo_model.py.')
        self.spec = read(spec_path)
        self.window = self.spec['window']
        self.models = {}
        self.notes = []
        final_path = ROOT / self.spec['final']['checkpoint']
        if final_path.exists() and sha(final_path) == self.spec['final']['sha256']:
            state = torch.load(final_path, map_location='cpu', weights_only=True)
            final = ResidualRelevanceModel(**state['model_config']).eval()
            final.load_state_dict(state['model'])
            self.models['final'] = final
        else:
            self.notes.append(f"Our model is unavailable ({self.spec['final']['checkpoint']} is missing or does not "
                              'match its recorded checksum); showing CLIP and the old model only.')
        # The status-report temporal model, shown for contrast when its checkpoint exists.
        old = ROOT / self.spec['old_tcn']['checkpoint']
        if old.exists():
            st = torch.load(old, map_location='cpu', weights_only=True)
            c = st['config']
            model = RelevanceModel(c['kind'], c['width'], c['depth'], c['dropout']).eval()
            model.load_state_dict(st['model'])
            self.models['old_tcn'] = model
        if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
            try:  # optional fallback: bundled binaries, if the static-ffmpeg package is installed
                import static_ffmpeg
                static_ffmpeg.add_paths()
            except ImportError:
                pass
            if not shutil.which('ffprobe'):
                self.notes.append('FFmpeg is not on PATH, so videos without cached features cannot be indexed. '
                                  'Install FFmpeg (see README.md).')
        for note in self.notes:
            print('Warning:', note, flush=True)

    def catalog(self):
        return [{'vid': vid, 'video': f'/video/{vid}', 'name': path.name}
                for vid, path in self.videos.items()]

    def video_features(self, vid):
        if vid in self.features:
            return self.features[vid]
        path = self.videos[vid]
        features, times, meta = encode_video(path, self.encoder)
        visual, edges = aggregate_segments(features, times, meta['duration'], 2)
        self.features[vid] = (torch.from_numpy(visual)[None], edges, meta['duration'])
        return self.features[vid]

    def predict(self, body):
        vid = body.get('vid')
        if not isinstance(vid, str) or vid not in self.videos:
            raise ValueError('Choose an available sample video.')
        query = body.get('query')
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError('Enter a description between 1 and 500 characters.')
        query = query.strip()
        decoder = body.get('decoder', 'excess')
        if decoder not in DECODERS:
            raise ValueError('Choose excess-mass, threshold or fixed-window decoding.')
        with self.lock, torch.inference_mode():
            start = time.perf_counter()
            if self.encoder is None:
                self.encoder = Encoder('cpu')
            v, edges, duration = self.video_features(vid)
            q = torch.from_numpy(self.encoder.text([query]))
            mask = torch.ones(v.shape[:2], dtype=torch.bool)
            methods = [('clip', 'Frozen CLIP similarity', self.spec['clip'])]
            if 'final' in self.models:
                methods.insert(0, ('final', 'Our model (context-free, CLIP-only)', self.spec['final']))
            if 'old_tcn' in self.models:
                methods.append(('old_tcn', 'Status-report temporal model (decoder settings not tuned for it)',
                                self.spec['old_tcn']))
            results = []
            for kind, label, cfg in methods:
                if kind == 'clip':
                    scores = (v[0] @ q[0]).numpy()
                else:
                    scores = self.models[kind](v, q, mask).sigmoid()[0].numpy()
                if decoder == 'excess':
                    pred = decode_excess(scores, edges, k=cfg['k'])
                else:
                    pred = decode(scores, edges, decoder, cfg.get('window', self.window), cfg['threshold'])
                results.append({'id': kind, 'label': label, 'decoder': decoder, 'decoder_label': DECODERS[decoder],
                                'window': cfg.get('window', self.window), 'settings_source': cfg.get('settings_source', ''),
                                'predictions': pred, 'scores': [round(float(x), 4) for x in scores]})
            return {'vid': vid, 'query': query, 'duration': duration, 'results': results, 'window': self.window,
                    'notes': self.notes,
                    'elapsed_seconds': time.perf_counter() - start}


def byte_range(header, size):
    """Single HTTP byte range, including suffix and open-ended forms."""
    if header is None:
        return 0, size - 1, 200
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()):
        raise ValueError('Invalid range')
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    else:
        suffix = int(last)
        if suffix <= 0:
            raise ValueError('Invalid suffix')
        start, end = max(0, size - suffix), size - 1
    if start >= size or start > end:
        raise ValueError('Unsatisfiable range')
    return start, end, 206


def handler_for(demo):
    class Handler(BaseHTTPRequestHandler):
        def local_request(self):
            expected = f'127.0.0.1:{self.server.server_port}'
            allowed = {expected, f'localhost:{self.server.server_port}'}
            return self.headers.get('Host') in allowed and self.headers.get('Origin', f'http://{expected}') in {f'http://{h}' for h in allowed}

        def send_json(self, status, data):
            raw = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(raw)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self.local_request():
                return self.send_json(403, {'error': 'Local requests only.'})
            path = urlsplit(self.path).path
            if path == '/api/videos':
                return self.send_json(200, {'videos': demo.catalog()})
            if path.startswith('/video/'):
                try:
                    vid = path.removeprefix('/video/')
                    video = demo.videos[vid]
                    return self.serve_file(video, 'video/mp4', ranges=True)
                except (ValueError, KeyError):
                    return self.send_json(404, {'error': 'Video not found.'})
            files = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}
            if path not in files:
                return self.send_json(404, {'error': 'Not found.'})
            file = ROOT / 'ui' / files[path]
            return self.serve_file(file, mimetypes.guess_type(file)[0] or 'text/plain')

        def serve_file(self, path, content_type, ranges=False):
            size = path.stat().st_size
            try:
                start, end, status = byte_range(self.headers.get('Range') if ranges else None, size)
            except ValueError:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; media-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if ranges:
                self.send_header('Accept-Ranges', 'bytes')
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command == 'HEAD':
                return
            try:
                with path.open('rb') as f:
                    f.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = f.read(min(256 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Normal when the player seeks or changes source.

        def do_POST(self):
            if not self.local_request():
                return self.send_json(403, {'error': 'Local requests only.'})
            if self.path != '/api/predict':
                return self.send_json(404, {'error': 'Not found.'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('Request is too large or empty.')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('Expected a request object.')
                result = demo.predict(body)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return self.send_json(400, {'error': str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send_json(500, {'error': 'Prediction failed. Check the local server log and try again.'})
            self.send_json(200, result)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    demo = Demo()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(demo))
    print(f'Scene Seek demo: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

if __name__ == '__main__':
    main()
