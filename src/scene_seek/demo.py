"""Local video search server."""
import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import torch
from . import export as reel_export
from . import my_videos
from .io import ROOT, read, save, sha
from .models import RelevanceModel, ResidualRelevanceModel
from .encoding import Encoder, encode_video, aggregate_segments, probe
from .decoding import decode, decode_excess

DECODERS = {'excess': 'Excess-mass intervals', 'threshold': 'Threshold & merge', 'fixed': 'Fixed windows'}
# The 49 held-out report-split clips. Their annotated queries and windows are the only
# annotations the UI shows; data/training/ is never read (it is absent on a fresh clone).
HELDOUT = ROOT / 'results/v2/qualitative.json'
CATALOG_CACHE = ROOT / 'data/catalog_cache.json'
THUMBS = ROOT / 'data/thumbs'

UI_DIR = (ROOT / 'ui').resolve()
# Fixed content types. mimetypes is not used because on Windows it reads the registry,
# which some installers change, and with nosniff a wrong .js type blocks the whole UI.
STATIC_TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
                '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.ico': 'image/x-icon'}


def static_file(url_path):
    """The file under ui/ for a URL path, or None. `/` maps to ui/index.html."""
    relative = 'index.html' if url_path == '/' else unquote(url_path).lstrip('/')
    if not relative or '\x00' in relative:
        return None
    try:
        path = (UI_DIR / relative).resolve()
    except (OSError, ValueError):
        return None
    if not path.is_relative_to(UI_DIR) or path.suffix.lower() not in STATIC_TYPES or not path.is_file():
        return None
    return path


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
        self.thumb_slots = threading.Semaphore(3)  # at most 3 FFmpeg thumbnail processes at once
        # Exports have their own lock, so a running export never blocks a search.
        self.export_lock = threading.Lock()
        self.media = {}         # vid -> export.media_info(), filled on first export
        self.export_kinds = {}  # export id -> 'clip' or 'reel', for the download file name
        self.build_catalog()
        # Your own videos (Step 8): registration is serialized, uploads arrive in parallel.
        self.register_lock = threading.Lock()
        self.scan_my_videos()

    def build_catalog(self):
        """Display metadata for every video, built once at startup."""
        number = {row['vid']: i for i, row in enumerate(read(ROOT / 'data/samples.json'), 1)}
        examples = {}
        if HELDOUT.exists():
            for row in read(HELDOUT)['all']:
                examples.setdefault(row['vid'], []).append({'query': row['query'], 'truth': row['truth']})
        else:
            print('Warning: results/v2/qualitative.json is missing, so no clip is marked held-out.', flush=True)
        info = self.probe_videos()
        self.durations = {vid: float(row['duration']) for vid, row in info.items()}
        self.entries = {}
        for vid in self.videos:
            duration = self.durations.get(vid)
            # width and height let the Reel view state the export size before exporting.
            self.entries[vid] = {'vid': vid, 'video': f'/video/{vid}', 'thumb': f'/thumb/{vid}.jpg',
                                 'name': f'Clip {number[vid]:03d}',
                                 'duration': None if duration is None else round(duration, 3),
                                 'width': info.get(vid, {}).get('width'), 'height': info.get(vid, {}).get('height'),
                                 'source': 'sample', 'heldout': vid in examples, 'examples': examples.get(vid, [])}

    def probe_videos(self):
        """ffprobe duration, width and height, cached in data/catalog_cache.json by vid and file size."""
        try:
            cached = read(CATALOG_CACHE)['videos']
        except (OSError, ValueError, KeyError, TypeError):
            cached = {}
        info, todo = {}, []
        for vid, path in self.videos.items():
            size = path.stat().st_size
            hit = cached.get(vid) if isinstance(cached, dict) else None
            if isinstance(hit, dict) and hit.get('bytes') == size and isinstance(hit.get('duration'), (int, float)):
                info[vid] = hit
            else:
                todo.append((vid, path, size))
        if todo:
            print(f'Reading the length of {len(todo)} videos (only needed once)...', flush=True)

            def one(item):
                vid, path, size = item
                try:
                    duration, width, height = probe(path)
                except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
                    print(f'Warning: could not read the length of {path.name}: {exc}', flush=True)
                    return vid, None
                return vid, {'bytes': size, 'duration': duration, 'width': width, 'height': height}

            with ThreadPoolExecutor(max_workers=8) as pool:
                info.update((vid, row) for vid, row in pool.map(one, todo) if row)
            save(CATALOG_CACHE, {'version': 1, 'videos': info})
        return info

    def scan_my_videos(self):
        """S5: register every video file directly inside data/my_videos/ (not subfolders).
        Files that can't be used are skipped with a console warning."""
        folder = my_videos.MY_VIDEOS
        if not folder.is_dir():
            return
        found = []
        for path in sorted((p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')),
                           key=lambda p: p.name.lower()):
            if path.suffix.lower() not in my_videos.EXTENSIONS:
                print(f'Warning: skipping my_videos/{path.name}: not a video file '
                      f'({" ".join(my_videos.EXTENSIONS)}).', flush=True)
                continue
            try:
                found.append((path, my_videos.video_id(path)))
            except OSError as exc:
                print(f'Warning: skipping my_videos/{path.name}: {exc}', flush=True)
        pending = [path for path, vid in found if not my_videos.converted_path(vid).is_file()]
        for path, vid in found:
            if vid in self.entries:
                print(f'Warning: skipping my_videos/{path.name}: it is the same video as '
                      f'"{self.entries[vid]["name"]}".', flush=True)
                continue
            progress = f' ({pending.index(path) + 1} of {len(pending)})' if path in pending else ''
            try:
                self.register_my_video(path, vid=vid, progress=progress)
            except my_videos.NotUsable as exc:
                print(f'Warning: skipping my_videos/{path.name}: the file {exc}.', flush=True)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
                print(f'Warning: skipping my_videos/{path.name}: {exc}', flush=True)
        mine = sum(1 for e in self.entries.values() if e['source'] == 'mine')
        if mine:
            print(f'Added {mine} of your own videos from data/my_videos/.', flush=True)

    def register_my_video(self, path, name=None, vid=None, progress=''):
        """Convert one of your own videos (only the first time) and add it to the catalog.
        Returns its catalog entry. Used by the folder scan (S5) and by uploads (S6)."""
        vid = vid or my_videos.video_id(path)
        if vid in self.entries:
            return self.entries[vid]
        out = my_videos.converted_path(vid)
        if not out.is_file():
            height = my_videos.check(path)
            print(f'Preparing my_videos/{path.name}{progress}...', flush=True)
            my_videos.convert(path, out, height)
        duration, width, height = probe(out)
        if name:
            my_videos.store_name(vid, name)
        self.videos[vid] = out.resolve()
        self.durations[vid] = float(duration)
        self.entries[vid] = {'vid': vid, 'video': f'/video/{vid}', 'thumb': f'/thumb/{vid}.jpg',
                             'name': name or my_videos.stored_name(vid) or path.stem,
                             'duration': round(float(duration), 3), 'width': width, 'height': height,
                             'source': 'mine', 'heldout': False, 'examples': []}
        return self.entries[vid]

    def upload(self, stream, size, ext, name):
        """S6: save an uploaded video as data/my_videos/upload-<uuid8><ext> and register it.
        Returns its catalog entry. On failure the saved file is deleted again."""
        part, token = my_videos.receive(stream, size)
        path = my_videos.MY_VIDEOS / f'upload-{token[:8]}{ext}'
        os.replace(part, path)
        with self.register_lock:
            vid = None
            try:
                vid = my_videos.video_id(path)
                if vid in self.entries:  # the same video is already in the catalog
                    path.unlink(missing_ok=True)
                    return self.entries[vid]
                return self.register_my_video(path, name=name, vid=vid)
            except BaseException:
                path.unlink(missing_ok=True)
                if vid and vid not in self.entries:
                    my_videos.converted_path(vid).unlink(missing_ok=True)
                    (my_videos.CONVERTED / f'{vid}.json').unlink(missing_ok=True)
                raise

    def catalog(self):
        settings = {kind: {'threshold': self.spec[kind]['threshold'], 'k': self.spec[kind]['k']}
                    for kind in ('final', 'clip')}
        return {'settings': settings, 'videos': list(self.entries.values())}

    def thumbnail(self, vid, t=None):
        """A cached 320 px wide JPEG of the frame at whole second t (default: 30% in)."""
        duration = self.durations.get(vid)
        if t is None:
            t = 0.3 * duration if duration else 0
        t = round(t)
        if duration is not None:
            t = min(t, math.floor(duration - 0.5))
        t = max(0, t)
        out = THUMBS / f'{vid}_{t}.jpg'
        if out.is_file():
            return out
        with self.thumb_slots:
            if out.is_file():  # another request made it while this one waited
                return out
            THUMBS.mkdir(parents=True, exist_ok=True)
            tmp = THUMBS / f'{vid}_{t}.{uuid.uuid4().hex[:8]}.part.jpg'
            try:
                done = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t), '-i', str(self.videos[vid]),
                                       '-frames:v', '1', '-vf', 'scale=320:-2', '-q:v', '4', str(tmp)],
                                      stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
                if done.returncode or not tmp.is_file() or not tmp.stat().st_size:
                    raise RuntimeError(f'ffmpeg made no thumbnail for {vid} at {t} s: '
                                       f'{done.stderr.decode(errors="replace")[-500:]}')
                os.replace(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
        return out

    def media_info(self, vid):
        """export.media_info() for a catalog video, cached per vid."""
        if vid not in self.media:
            self.media[vid] = reel_export.media_info(self.videos[vid])
        return self.media[vid]

    def export(self, body):
        """POST /api/export: one MP4 of the requested shots (S4). Raises ValueError for a bad
        request, ExportBusy if an export is already running, ExportError if FFmpeg fails."""
        durations = {vid: self.durations.get(vid) for vid in self.videos}
        shots, transition, fade = reel_export.validate(body, durations)
        if not self.export_lock.acquire(blocking=False):
            raise ExportBusy('An export is already running.')
        try:
            try:
                infos = [self.media_info(s['vid']) for s in shots]
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration) as exc:
                print('Export failed: could not read a source video:', exc, flush=True)
                raise reel_export.ExportError('A source video could not be read. Check the local server log.') from None
            for shot in shots:
                shot['path'] = self.videos[shot['vid']]
            result = reel_export.export(shots, infos, transition, fade)
            self.export_kinds[result['id']] = 'clip' if len(shots) == 1 else 'reel'
            return result
        finally:
            self.export_lock.release()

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
                methods.insert(0, ('final', 'Our model (temporal, CLIP-only)', self.spec['final']))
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


class ExportBusy(Exception):
    """Another export is still running (HTTP 409)."""


EXPORT_NAME = re.compile(r'([0-9a-f]{32})\.mp4')
BODY_LIMITS = {'/api/predict': 4096, '/api/export': 16384}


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
            url = urlsplit(self.path)
            path = url.path
            if path == '/api/videos':
                return self.send_json(200, demo.catalog())
            if path.startswith('/video/'):
                try:
                    vid = path.removeprefix('/video/')
                    video = demo.videos[vid]
                    return self.serve_file(video, 'video/mp4', ranges=True)
                except (ValueError, KeyError):
                    return self.send_json(404, {'error': 'Video not found.'})
            if path.startswith('/thumb/'):
                vid = path.removeprefix('/thumb/').removesuffix('.jpg')
                if not path.endswith('.jpg') or vid not in demo.videos:
                    return self.send_json(404, {'error': 'Video not found.'})
                try:
                    t = parse_qs(url.query).get('t', [None])[-1]
                    t = None if t is None else float(t)
                    if t is not None and not math.isfinite(t):
                        raise ValueError
                except ValueError:
                    return self.send_json(400, {'error': 'The thumbnail time must be a number of seconds.'})
                try:
                    image = demo.thumbnail(vid, t)
                except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                    print('Thumbnail failed:', exc, flush=True)
                    return self.send_json(500, {'error': 'Could not make a thumbnail for this video.'})
                return self.serve_file(image, 'image/jpeg', cache='max-age=86400')
            if path.startswith('/export/'):
                match = EXPORT_NAME.fullmatch(path.removeprefix('/export/'))
                file = reel_export.EXPORTS / match.group(0) if match else None
                if file is None or not file.is_file():
                    return self.send_json(404, {'error': 'Export not found. Export the reel again.'})
                headers = {}
                if parse_qs(url.query).get('download', [''])[-1] == '1':
                    kind = demo.export_kinds.get(match.group(1), 'reel')
                    made = datetime.fromtimestamp(file.stat().st_mtime).strftime('%Y%m%d-%H%M')
                    headers['Content-Disposition'] = f'attachment; filename="scene-seek-{kind}-{made}.mp4"'
                return self.serve_file(file, 'video/mp4', ranges=True, headers=headers)
            file = static_file(path)
            if file is None:
                return self.send_json(404, {'error': 'Not found.'})
            return self.serve_file(file, STATIC_TYPES[file.suffix.lower()])

        def serve_file(self, path, content_type, ranges=False, cache='no-store', headers=None):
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
            self.send_header('Cache-Control', cache)
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; media-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if ranges:
                self.send_header('Accept-Ranges', 'bytes')
            for name, value in (headers or {}).items():
                self.send_header(name, value)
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
            except ConnectionError:
                pass  # Normal when the player seeks or changes source.

        def send_refusal(self, status, data):
            """Answer without reading the request body, then close gently. Closing a socket
            that still holds unread data resets the connection (on Windows especially), and
            the client can lose the answer."""
            self.close_connection = True
            self.send_json(status, data)
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(2)
                for _ in range(64):  # drop at most 4 MB of the body, or stop when the client closes
                    if not self.connection.recv(65536):
                        break
            except OSError:
                pass

        def do_POST(self):
            if not self.local_request():
                return self.send_refusal(403, {'error': 'Local requests only.'})
            if self.path == '/api/upload':
                return self.receive_upload()
            limit = BODY_LIMITS.get(self.path)
            if limit is None:
                return self.send_refusal(404, {'error': 'Not found.'})
            exporting = self.path == '/api/export'
            try:
                size = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                size = 0
            if not 0 < size <= limit:
                return self.send_refusal(400, {'error': 'Request is too large or empty.'})
            try:
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('Expected a request object.')
                result = demo.export(body) if exporting else demo.predict(body)
            except ExportBusy as exc:
                return self.send_json(409, {'error': str(exc)})
            except reel_export.ExportError as exc:
                return self.send_json(500, {'error': str(exc)})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return self.send_json(400, {'error': str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                message = 'The export failed.' if exporting else 'Prediction failed.'
                return self.send_json(500, {'error': f'{message} Check the local server log and try again.'})
            self.send_json(200, result)

        def receive_upload(self):
            """POST /api/upload (S6): raw video bytes, with Content-Type video/*, Content-Length
            and X-Filename (the URL-encoded display name)."""
            ext = my_videos.UPLOAD_TYPES.get(self.headers.get('Content-Type', '').split(';')[0].strip().lower())
            try:
                size = int(self.headers.get('Content-Length', ''))
            except ValueError:
                size = 0
            if ext is None:
                return self.send_refusal(415, {'error': 'Upload an MP4, MOV, M4V, MKV or WebM video.'})
            if size > my_videos.MAX_UPLOAD:
                return self.send_refusal(413, {'error': 'Videos can be at most 300 MB.'})
            if size <= 0:
                return self.send_refusal(411, {'error': 'The upload is empty or its size is missing.'})
            name = my_videos.display_name(unquote(self.headers.get('X-Filename', '')))
            try:
                entry = demo.upload(self.rfile, size, ext, name)
            except my_videos.NotUsable as exc:
                return self.send_json(400, {'error': f'This file {exc}.'})
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send_json(500, {'error': 'The upload failed. Check the local server log and try again.'})
            self.send_json(200, entry)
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
