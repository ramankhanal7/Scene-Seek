"""Reel export (src/scene_seek/export.py): request validation, the FFmpeg command, and an
end-to-end export that checks the shots come out in the requested order."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from scene_seek import export as reel_export
from scene_seek.io import ROOT

DURATIONS = {'a': 150.0, 'b': 120.0}
VIDEOS = ROOT/'data/videos'
# Two sample clips: A is the striped-shirt clip (44.1 kHz stereo, 30 fps); B is the one
# sample with 48 kHz 5.1 audio at 23.976 fps, so the test also covers normalization.
CLIP_A = VIDEOS/'CnmEkGPQvPo_510.0_660.0.mp4'
CLIP_B = VIDEOS/'ioWAoEVYaP0_60.0_210.0.mp4'


def have_ffmpeg():
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        try:  # the same optional fallback the demo uses
            import static_ffmpeg
            static_ffmpeg.add_paths()
        except ImportError:
            pass
    return bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))


def body(shots, **extra):
    return {'shots': shots, 'transition': 'cut', 'fade_seconds': 0.5, **extra}


def info(height=300, audio=True):
    return {'duration': 150.0, 'width': 534, 'height': height, 'has_audio': audio}


class ValidateTests(unittest.TestCase):
    def rejects(self, request, fragment):
        with self.assertRaises(ValueError) as caught:
            reel_export.validate(request, DURATIONS)
        self.assertIn(fragment, str(caught.exception))

    def test_accepts_and_clamps_a_slightly_late_end(self):
        shots, transition, fade = reel_export.validate(
            body([{'vid': 'a', 'start': 10, 'end': 150.04}, {'vid': 'b', 'start': 0, 'end': 5}]), DURATIONS)
        self.assertEqual(shots, [{'vid': 'a', 'start': 10.0, 'end': 150.0}, {'vid': 'b', 'start': 0.0, 'end': 5.0}])
        self.assertEqual((transition, fade), ('cut', 0.5))

    def test_unknown_vid(self):
        self.rejects(body([{'vid': 'missing', 'start': 0, 'end': 5}]), 'not available')

    def test_start_not_before_end(self):
        self.rejects(body([{'vid': 'a', 'start': 5, 'end': 5}]), 'end after it starts')
        self.rejects(body([{'vid': 'a', 'start': 9, 'end': 5}]), 'end after it starts')

    def test_end_after_the_video(self):
        self.rejects(body([{'vid': 'a', 'start': 140, 'end': 150.2}]), 'after its video ends')

    def test_non_numeric_times(self):
        for bad in ('10', None, True, float('nan'), float('inf')):
            with self.subTest(bad=bad):
                self.rejects(body([{'vid': 'a', 'start': bad, 'end': 20}]), 'start and an end time')

    def test_too_many_shots(self):
        self.rejects(body([{'vid': 'a', 'start': 0, 'end': 1}] * 31), 'at most 30 shots')

    def test_too_long(self):
        shots = [{'vid': 'a', 'start': 0, 'end': 150}, {'vid': 'a', 'start': 0, 'end': 150},
                 {'vid': 'b', 'start': 0, 'end': 1}]
        self.rejects(body(shots), 'limited to 300 s')

    def test_unknown_transition(self):
        self.rejects(body([{'vid': 'a', 'start': 0, 'end': 5}], transition='wipe'), 'Cut or Fade')

    def test_fade_out_of_range(self):
        for fade in (0.05, 1.5, '0.5'):
            with self.subTest(fade=fade):
                self.rejects(body([{'vid': 'a', 'start': 0, 'end': 5}], transition='fade', fade_seconds=fade),
                             'fade length')

    def test_too_short(self):
        self.rejects(body([{'vid': 'a', 'start': 0, 'end': 0.4}]), 'shorter than 0.5 s')

    def test_empty(self):
        self.rejects(body([]), 'at least one shot')


class BuildCommandTests(unittest.TestCase):
    def command(self, n=3, transition='cut', silent=(), fade=0.5):
        shots = [{'path': Path(f'/videos/clip{i}.mp4'), 'start': 10.0 * i, 'end': 10.0 * i + 4} for i in range(n)]
        infos = [info(audio=i not in silent) for i in range(n)]
        return reel_export.build_command(shots, infos, transition, fade, Path('/out/x.part.mp4'))

    @staticmethod
    def graph(cmd):
        return cmd[cmd.index('-filter_complex') + 1]

    def test_one_input_per_shot(self):
        cmd = self.command(3)
        self.assertEqual(cmd.count('-i'), 3)
        self.assertEqual(cmd[cmd.index('-i') - 4:cmd.index('-i') + 2],
                         ['-ss', '0.000', '-t', '4.000', '-i', str(Path('/videos/clip0.mp4'))])

    def test_concat_only_for_several_shots(self):
        self.assertIn('concat=n=3:v=1:a=1[v][a]', self.graph(self.command(3)))
        single = self.command(1)
        self.assertNotIn('concat', self.graph(single))
        self.assertEqual(single[single.index('-map'):single.index('-map') + 4], ['-map', '[v0]', '-map', '[a0]'])

    def test_fades_only_for_fade_exports(self):
        cut = self.graph(self.command(2, 'cut'))
        self.assertNotIn('fade=', cut)
        faded = self.graph(self.command(2, 'fade'))
        self.assertEqual(faded.count(',fade=t=in:st=0:d=0.500'), 2)
        self.assertEqual(faded.count(',afade=t=out:st=3.500:d=0.500'), 2)

    def test_fade_never_longer_than_a_third_of_the_shot(self):
        shots = [{'path': Path('/v.mp4'), 'start': 0.0, 'end': 1.2}]
        cmd = reel_export.build_command(shots, [info()], 'fade', 1.0, Path('/o.mp4'))
        self.assertIn('fade=t=in:st=0:d=0.400', self.graph(cmd))

    def test_silent_sources_get_a_silent_track(self):
        self.assertNotIn('anullsrc=r=48000:cl=stereo', self.command(3))
        cmd = self.command(3, silent={1})
        self.assertEqual(cmd.count('anullsrc=r=48000:cl=stereo'), 1)
        self.assertEqual(cmd.count('-i'), 4)
        self.assertIn('[3:a]asetpts', self.graph(cmd))  # shot 1 takes its audio from input 3
        self.assertNotIn('[1:a]', self.graph(cmd))

    def test_output_size(self):
        self.assertEqual(reel_export.output_size([info(300)]), (640, 360))
        self.assertEqual(reel_export.output_size([info(300), info(480)]), (854, 480))
        self.assertEqual(reel_export.output_size([info(1080)]), (1280, 720))

    def test_no_user_text_reaches_ffmpeg(self):
        hostile = "a; rm -rf / 'x' [v0]concat=n=9"
        request = body([{'vid': 'a', 'start': 1, 'end': 3, 'query': hostile, 'name': hostile},
                        {'vid': 'b', 'start': 2, 'end': 4, 'query': hostile}], title=hostile)
        shots, transition, fade = reel_export.validate(request, DURATIONS)
        for shot in shots:
            self.assertEqual(set(shot), {'vid', 'start', 'end'})
            shot['path'] = Path(f"/videos/{shot['vid']}.mp4")
        cmd = reel_export.build_command(shots, [info(), info()], transition, fade, Path('/out/x.mp4'))
        text = ' '.join(cmd)
        for piece in (hostile, 'rm -rf', "'x'", 'n=9'):
            self.assertNotIn(piece, text)
        # A vid carrying text is refused before it could reach a path.
        with self.assertRaises(ValueError):
            reel_export.validate(body([{'vid': "a'; [x]", 'start': 0, 'end': 2}]), DURATIONS)


def probe_streams(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height,duration',
                          '-of', 'csv=p=0:nk=0', str(path)], capture_output=True, text=True, check=True).stdout
    streams = {}
    for line in out.strip().splitlines():
        fields = dict(part.split('=', 1) for part in line.split(','))
        streams[fields['codec_type']] = fields
    return streams


def gray_frame(path, t):
    """A 64x36 grayscale frame at t seconds, as a list of 2,304 pixel values."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', str(path), '-frames:v', '1',
                          '-vf', 'scale=64:36,format=gray', '-f', 'rawvideo', '-'],
                         capture_output=True, check=True).stdout
    return list(raw[:64 * 36])


def distance(x, y):
    return sum((p - q) ** 2 for p, q in zip(x, y)) / len(x)


@unittest.skipUnless(have_ffmpeg() and CLIP_A.is_file() and CLIP_B.is_file(),
                     'needs FFmpeg and the sample videos (run setup first)')
class ExportIntegrationTests(unittest.TestCase):
    """The proposal's check that the exported video contains the requested clips in order."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(reel_export, 'EXPORTS', Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def export(self, shots):
        infos = [reel_export.media_info(s['path']) for s in shots]
        result = reel_export.export(shots, infos, 'cut', 0.5)
        return reel_export.EXPORTS/f"{result['id']}.mp4", result

    def test_three_shots_in_order(self):
        shots = [{'path': CLIP_A, 'start': 56.0, 'end': 58.0},   # 2 s
                 {'path': CLIP_B, 'start': 30.0, 'end': 33.0},   # 3 s, another video
                 {'path': CLIP_A, 'start': 80.0, 'end': 82.0}]   # 2 s, same video as shot 1
        out, result = self.export(shots)
        streams = probe_streams(out)
        self.assertEqual(set(streams), {'video', 'audio'})
        self.assertEqual((int(streams['video']['width']), int(streams['video']['height'])), (640, 360))
        video, audio = float(streams['video']['duration']), float(streams['audio']['duration'])
        self.assertAlmostEqual(video, 7.0, delta=0.15)
        self.assertAlmostEqual(audio, 7.0, delta=0.15)
        self.assertLessEqual(abs(video - audio), 0.1)
        self.assertEqual((result['width'], result['height']), (640, 360))

        # Order: 1 s into each shot of the output, the frame must be closest to the frame
        # 1 s into its own source shot, not to either of the other two.
        sources = [gray_frame(s['path'], s['start'] + 1) for s in shots]
        offset = 0.0
        for i, shot in enumerate(shots):
            frame = gray_frame(out, offset + 1)
            distances = [distance(frame, source) for source in sources]
            self.assertEqual(distances.index(min(distances)), i, f'shot {i + 1}: {distances}')
            offset += shot['end'] - shot['start']

    def test_single_shot_length(self):
        out, result = self.export([{'path': CLIP_A, 'start': 10.0, 'end': 12.5}])
        streams = probe_streams(out)
        self.assertAlmostEqual(float(streams['video']['duration']), 2.5, delta=0.1)
        self.assertAlmostEqual(float(streams['audio']['duration']), 2.5, delta=0.1)
        self.assertAlmostEqual(result['duration'], 2.5, delta=0.1)


if __name__ == '__main__':
    unittest.main()
