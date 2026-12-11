"""The demo server's plumbing for the UI (src/scene_seek/demo.py): static files, thumbnails,
exports, the catalog, and your own videos (folder scan and uploads). The model is not
exercised here."""
import contextlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from scene_seek import demo as demo_module
from scene_seek import export as reel_export
from scene_seek import my_videos
from scene_seek.demo import Demo, handler_for
from scene_seek.io import ROOT, read

HELDOUT = ROOT/'results/v2/qualitative.json'


def have_ffmpeg():
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        try:  # the same optional fallback the demo uses
            import static_ffmpeg
            static_ffmpeg.add_paths()
        except ImportError:
            pass
    return bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))


def sample_videos_present():
    if not HELDOUT.exists():
        return False
    return all((ROOT/'data/videos'/f"{row['vid']}.mp4").is_file() for row in read(HELDOUT)['all'])


def light_demo():
    """A Demo without the model or the sample catalog: enough for the plumbing routes."""
    demo = Demo.__new__(Demo)
    demo.videos, demo.durations, demo.entries, demo.media, demo.export_kinds = {}, {}, {}, {}, {}
    demo.register_lock = threading.Lock()
    demo.export_lock = threading.Lock()
    return demo


def make_video(path, seconds=2):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc=size=320x180:rate=10:duration={seconds}',
                    '-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}', '-c:v', 'libx264',
                    '-preset', 'ultrafast', '-c:a', 'aac', '-shortest', str(path)], capture_output=True, check=True)


class Server:
    """The real request handler on a free local port."""

    def __init__(self, demo):
        quiet = type('QuietHandler', (handler_for(demo),), {'log_message': lambda self, *args: None})
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), quiet)
        self.port = self.httpd.server_port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class RouteTests(unittest.TestCase):
    """Static files, /thumb/ and /export/, with a temporary ui/ folder and export folder."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        ui = root/'ui'
        (ui/'js').mkdir(parents=True)
        (ui/'index.html').write_text('<!doctype html><title>t</title>')
        (ui/'js'/'main.js').write_text('export {};')
        (ui/'secret.py').write_text('print("source")')
        (ui/'notes.txt').write_text('notes')
        (root/'outside.html').write_text('outside ui/')
        cls.exports = root/'exports'
        cls.exports.mkdir()
        cls.export_id = 'ab' * 16
        (cls.exports/f'{cls.export_id}.mp4').write_bytes(b'\x00' * 1000)
        (cls.exports/f'{cls.export_id}.part.mp4').write_bytes(b'\x00' * 10)
        cls.patches = [mock.patch.object(demo_module, 'UI_DIR', ui.resolve()),
                       mock.patch.object(reel_export, 'EXPORTS', cls.exports)]
        for p in cls.patches:
            p.start()
        cls.server = Server(light_demo())

    @classmethod
    def tearDownClass(cls):
        cls.server.close()
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def status(self, path, **kw):
        return self.server.request('GET', path, **kw)[0]

    def test_static_files_are_served_with_fixed_types(self):
        status, headers, raw = self.server.request('GET', '/')
        self.assertEqual((status, headers['Content-Type']), (200, 'text/html; charset=utf-8'))
        status, headers, _ = self.server.request('GET', '/js/main.js')
        self.assertEqual((status, headers['Content-Type']), (200, 'text/javascript; charset=utf-8'))
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')

    def test_path_traversal_is_404(self):
        for path in ('/../outside.html', '/js/../../outside.html', '/%2e%2e/outside.html', '/js/%2e%2e/%2e%2e/outside.html',
                     '/..%2foutside.html', '/..%5coutside.html', '/js/..%5c..%5coutside.html', '/%2e%2e%2f%2e%2e%2frun.py',
                     '/ui/../run.py', '/../README.md', '/index.html%00.js'):
            with self.subTest(path=path):
                self.assertEqual(self.status(path), 404)

    def test_other_file_types_are_refused(self):
        self.assertEqual(self.status('/secret.py'), 404)
        self.assertEqual(self.status('/notes.txt'), 404)
        self.assertEqual(self.status('/missing.js'), 404)

    def test_requests_from_other_hosts_are_refused(self):
        self.assertEqual(self.status('/', headers={'Host': 'example.com'}), 403)
        self.assertEqual(self.status('/', headers={'Origin': 'http://example.com'}), 403)

    def test_oversized_or_empty_requests_get_a_readable_answer(self):
        for path, body in (('/api/export', b'{"shots": []}' + b' ' * 17000), ('/api/predict', b'x' * 5000),
                           ('/api/predict', b'')):
            with self.subTest(path=path, size=len(body)):
                status, _, raw = self.server.request('POST', path, body=body,
                                                     headers={'Content-Type': 'application/json'})
                self.assertEqual((status, json.loads(raw)['error']), (400, 'Request is too large or empty.'))

    def test_thumbnails_need_a_catalog_video(self):
        for path in ('/thumb/unknown.jpg', '/thumb/../../x.jpg', '/thumb/%2e%2e/x.jpg', '/thumb/'):
            with self.subTest(path=path):
                self.assertEqual(self.status(path), 404)

    def test_export_ids_must_be_32_hex(self):
        for name in ('abc.mp4', 'g' * 32 + '.mp4', 'AB' * 16 + '.mp4', '0' * 31 + '.mp4', '0' * 33 + '.mp4',
                     f'{self.export_id}.part.mp4', f'{self.export_id}.mp4.mp4', f'../{self.export_id}.mp4',
                     f'%2e%2e/{self.export_id}.mp4', f'{self.export_id}', 'cd' * 16 + '.mp4'):
            with self.subTest(name=name):
                self.assertEqual(self.status(f'/export/{name}'), 404)

    def test_an_export_is_served_with_ranges_and_a_download_name(self):
        status, headers, raw = self.server.request('GET', f'/export/{self.export_id}.mp4', headers={'Range': 'bytes=0-99'})
        self.assertEqual((status, len(raw), headers['Content-Range']), (206, 100, 'bytes 0-99/1000'))
        self.assertNotIn('Content-Disposition', headers)
        status, headers, _ = self.server.request('GET', f'/export/{self.export_id}.mp4?download=1')
        self.assertEqual(status, 200)
        self.assertRegex(headers['Content-Disposition'], r'^attachment; filename="scene-seek-reel-\d{8}-\d{4}\.mp4"$')


@unittest.skipUnless(sample_videos_present(), 'needs the sample videos (run setup first)')
class CatalogTests(unittest.TestCase):
    """The real Demo catalog. data/my_videos/ is swapped for an empty folder."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        empty = Path(cls.tmp.name)
        with mock.patch.object(my_videos, 'MY_VIDEOS', empty), contextlib.redirect_stdout(io.StringIO()):
            cls.demo = Demo()
        cls.catalog = cls.demo.catalog()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exactly_the_49_heldout_clips_have_examples(self):
        heldout = {row['vid'] for row in read(HELDOUT)['all']}
        videos = self.catalog['videos']
        self.assertEqual(len(videos), len(self.demo.videos))
        marked = [v for v in videos if v['heldout']]
        self.assertEqual(len(marked), 49)
        self.assertEqual({v['vid'] for v in marked}, heldout)
        for v in videos:
            with self.subTest(vid=v['vid']):
                if v['heldout']:
                    self.assertTrue(v['examples'])
                    self.assertTrue(all(e['query'] and e['truth'] for e in v['examples']))
                else:
                    self.assertEqual(v['examples'], [])
                self.assertEqual(v['source'], 'sample')
                self.assertGreater(v['duration'], 0)

    def test_settings_come_from_the_demo_model(self):
        spec = read(ROOT/'assets/demo_v2/demo_model.json')
        self.assertEqual(self.catalog['settings']['final']['threshold'], spec['final']['threshold'])
        self.assertEqual(self.catalog['settings']['clip']['k'], spec['clip']['k'])
        json.dumps(self.catalog, allow_nan=False)  # what /api/videos sends


class TempMyVideos(unittest.TestCase):
    """data/my_videos/ (and its .converted/ and .incoming/) swapped for a temporary folder."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'my_videos'
        self.folder.mkdir()
        for name, value in (('MY_VIDEOS', self.folder), ('CONVERTED', self.folder/'.converted'),
                            ('INCOMING', self.folder/'.incoming')):
            patcher = mock.patch.object(my_videos, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class MyVideoTests(TempMyVideos):
    """Your own videos from the folder (Step 8a): register_my_video and the startup scan."""

    def scan(self):
        demo = light_demo()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            demo.scan_my_videos()
        return demo, log.getvalue()

    def test_non_video_files_are_skipped_with_a_warning(self):
        (self.folder/'notes.txt').write_text('notes')
        (self.folder/'fake.mp4').write_text('not a video')
        demo, log = self.scan()
        self.assertEqual(demo.entries, {})
        self.assertIn('skipping my_videos/notes.txt', log)
        self.assertIn('skipping my_videos/fake.mp4', log)
        with self.assertRaises(my_videos.NotUsable):
            light_demo().register_my_video(self.folder/'fake.mp4')
        self.assertFalse(any(self.folder.glob('.converted/*.mp4')))

    @unittest.skipUnless(have_ffmpeg(), 'needs FFmpeg')
    def test_a_video_keeps_its_vid_after_a_rename(self):
        make_video(self.folder/'beach.mp4')
        demo, log = self.scan()
        [(vid, entry)] = demo.entries.items()
        self.assertRegex(vid, r'^my-[0-9a-f]{12}$')
        self.assertEqual((entry['name'], entry['source'], entry['heldout'], entry['examples']),
                         ('beach', 'mine', False, []))
        self.assertEqual(demo.videos[vid], my_videos.converted_path(vid).resolve())
        self.assertIn('Preparing my_videos/beach.mp4', log)
        converted = my_videos.converted_path(vid).stat().st_mtime_ns

        os.replace(self.folder/'beach.mp4', self.folder/'holiday.mp4')
        demo, log = self.scan()
        self.assertEqual(list(demo.entries), [vid])
        self.assertEqual(demo.entries[vid]['name'], 'holiday')
        self.assertNotIn('Preparing', log)  # not converted again
        self.assertEqual(my_videos.converted_path(vid).stat().st_mtime_ns, converted)


class UploadTests(TempMyVideos):
    """POST /api/upload (Step 8b) against the real handler."""

    def setUp(self):
        super().setUp()
        self.demo = light_demo()

    def post(self, data, content_type='video/mp4', length=None, name='clip.mp4'):
        server = Server(self.demo)
        try:
            headers = {'Content-Type': content_type, 'X-Filename': name}
            if length is not None:
                headers['Content-Length'] = str(length)
            status, _, raw = server.request('POST', '/api/upload', body=data, headers=headers)
        finally:
            server.close()
        return status, json.loads(raw)

    def uploads(self):
        return sorted(p.name for p in self.folder.glob('upload-*'))

    def test_oversized_upload_is_refused(self):
        status, data = self.post(b'x' * 10, length=my_videos.MAX_UPLOAD + 1)
        self.assertEqual(status, 413)
        self.assertIn('300 MB', data['error'])
        self.assertEqual(self.uploads(), [])

    def test_wrong_type_is_refused(self):
        status, data = self.post(b'hello', content_type='text/plain')
        self.assertEqual(status, 415)
        self.assertEqual(self.uploads(), [])

    def test_non_video_upload_is_rejected_and_deleted(self):
        with contextlib.redirect_stdout(io.StringIO()):
            status, data = self.post(b'this is not a video', name='trip.mp4')
        self.assertEqual(status, 400)
        self.assertIn('no video stream', data['error'])
        self.assertEqual(self.uploads(), [])
        self.assertEqual(list((self.folder/'.incoming').iterdir()), [])

    @unittest.skipUnless(have_ffmpeg(), 'needs FFmpeg')
    def test_upload_registers_the_video_once(self):
        source = Path(self.folder.parent)/'source.mp4'
        make_video(source)
        with contextlib.redirect_stdout(io.StringIO()):
            status, entry = self.post(source.read_bytes(), name='My%20trip.mov')
        self.assertEqual(status, 200)
        self.assertEqual((entry['name'], entry['source']), ('My trip', 'mine'))
        self.assertIn(entry['vid'], self.demo.videos)
        [saved] = self.uploads()
        self.assertRegex(saved, r'^upload-[0-9a-f]{8}\.mp4$')  # never the client's file name
        # The same file again reuses the video instead of keeping a second copy.
        with contextlib.redirect_stdout(io.StringIO()):
            status, again = self.post(source.read_bytes(), name='copy.mp4')
        self.assertEqual((status, again['vid']), (200, entry['vid']))
        self.assertEqual(self.uploads(), [saved])
        # After a restart the upload is found again, with its display name.
        demo = light_demo()
        with contextlib.redirect_stdout(io.StringIO()):
            demo.scan_my_videos()
        self.assertEqual(demo.entries[entry['vid']]['name'], 'My trip')


if __name__ == '__main__':
    unittest.main()
