"""Reel export (Step 6 of the frontend plan): check a cut list and join its shots into one MP4.

Kept apart from the model code. The only request values that reach FFmpeg are numbers,
formatted with :.3f; file paths come from the server's own catalog. No user text is ever
part of the command, and the command is an argument list, never a shell string.
"""
import json
import math
import os
import shutil
import subprocess
import time
import uuid

from .io import ROOT

EXPORTS = ROOT / 'data/exports'
MAX_SHOTS = 30
MAX_TOTAL = 300.0      # seconds
MIN_SHOT = 0.5         # seconds
END_SLACK = 0.05       # an end this far past the video's end is clamped, not refused
FADE_RANGE = (0.1, 1.0)
KEEP = 10              # finished exports kept in data/exports/
FPS = 30


class ExportError(Exception):
    """An export that could not be made, with a message a user can act on."""


def media_info(path):
    """Duration, width, height and has_audio of a video file, from ffprobe."""
    done = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                           'stream=codec_type,width,height,duration:format=duration', '-of', 'json', str(path)],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
    data = json.loads(done.stdout)
    streams = data.get('streams', [])
    video = next(s for s in streams if s.get('codec_type') == 'video')
    duration = video.get('duration') or data['format']['duration']
    return {'duration': float(duration), 'width': int(video['width']), 'height': int(video['height']),
            'has_audio': any(s.get('codec_type') == 'audio' for s in streams)}


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(body, durations):
    """Check an export request against the catalog ({vid: duration in seconds}).

    Returns (shots, transition, fade_seconds) with every shot as {vid, start, end} and its
    end clamped to the video's length, or raises ValueError with a message a user can act on.
    """
    if not isinstance(body, dict):
        raise ValueError('Expected a request object.')
    shots = body.get('shots')
    if not isinstance(shots, list) or not shots:
        raise ValueError('Add at least one shot to the reel before exporting.')
    if len(shots) > MAX_SHOTS:
        raise ValueError(f'A reel can have at most {MAX_SHOTS} shots. Remove {len(shots) - MAX_SHOTS} and try again.')
    transition = body.get('transition', 'cut')
    if transition not in ('cut', 'fade'):
        raise ValueError('Choose Cut or Fade through black as the transition.')
    fade = body.get('fade_seconds', 0.5)
    if not _number(fade) or not FADE_RANGE[0] <= fade <= FADE_RANGE[1]:
        raise ValueError(f'The fade length must be between {FADE_RANGE[0]} and {FADE_RANGE[1]:.0f} second.')
    clean = []
    for n, shot in enumerate(shots, 1):
        if not isinstance(shot, dict):
            raise ValueError(f'Shot {n} is not a valid shot.')
        vid = shot.get('vid')
        if not isinstance(vid, str) or vid not in durations:
            raise ValueError(f'Shot {n} uses a video that is not available. Remove it and try again.')
        start, end = shot.get('start'), shot.get('end')
        if not _number(start) or not _number(end):
            raise ValueError(f'Shot {n} needs a start and an end time in seconds.')
        if not 0 <= start < end:
            raise ValueError(f'Shot {n} must start at 0 s or later and end after it starts.')
        duration = durations[vid]
        if duration is not None:
            if end > duration + END_SLACK:
                raise ValueError(f'Shot {n} ends at {end:.1f} s, after its video ends ({duration:.1f} s).')
            end = min(end, duration)
        if end - start < MIN_SHOT:
            raise ValueError(f'Shot {n} is shorter than {MIN_SHOT} s. Make it longer or remove it.')
        clean.append({'vid': vid, 'start': float(start), 'end': float(end)})
    total = sum(s['end'] - s['start'] for s in clean)
    if total > MAX_TOTAL + 1e-6:
        raise ValueError(f'The reel is {total:.1f} s long, and exports are limited to {MAX_TOTAL:.0f} s (5:00). '
                         'Trim or remove shots and try again.')
    return clean, transition, float(fade)


def output_size(infos):
    """16:9 frame: height = tallest source, clamped to [360, 720] and even (640x360 for the samples)."""
    height = min(max(max(info['height'] for info in infos), 360), 720)
    height -= height % 2
    return 2 * round(height * 8 / 9), height


def build_command(shots, infos, transition, fade, out_path):
    """The FFmpeg argument list for a reel (template in the plan's Appendix A).

    shots: [{path, start, end}]; infos: media_info() of each shot's file, in the same order.
    """
    width, height = output_size(infos)
    cmd = ['ffmpeg', '-hide_banner', '-v', 'error', '-y']
    lengths = [s['end'] - s['start'] for s in shots]
    for shot, length in zip(shots, lengths):
        # Seeking on the input side while re-encoding gives frame-accurate cuts.
        cmd += ['-ss', f"{shot['start']:.3f}", '-t', f'{length:.3f}', '-i', str(shot['path'])]
    audio_inputs = []
    extra = len(shots)
    for i, (info, length) in enumerate(zip(infos, lengths)):
        if info['has_audio']:
            audio_inputs.append(i)
        else:  # a silent source gets a silent track of the same length
            cmd += ['-f', 'lavfi', '-t', f'{length:.3f}', '-i', 'anullsrc=r=48000:cl=stereo']
            audio_inputs.append(extra)
            extra += 1
    chains = []
    for i, length in enumerate(lengths):
        video = (f'[{i}:v]setpts=PTS-STARTPTS,scale={width}:{height}:force_original_aspect_ratio=decrease,'
                 f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS},format=yuv420p')
        audio = (f'[{audio_inputs[i]}:a]asetpts=PTS-STARTPTS,aresample=48000,'
                 'aformat=sample_fmts=fltp:channel_layouts=stereo')
        if transition == 'fade':
            f = min(fade, length / 3)  # never more than a third of the shot
            out_at = length - f
            video += f',fade=t=in:st=0:d={f:.3f},fade=t=out:st={out_at:.3f}:d={f:.3f}'
            audio += f',afade=t=in:st=0:d={f:.3f},afade=t=out:st={out_at:.3f}:d={f:.3f}'
        chains += [f'{video}[v{i}]', f'{audio}[a{i}]']
    if len(shots) > 1:
        joined = ''.join(f'[v{i}][a{i}]' for i in range(len(shots)))
        chains.append(f'{joined}concat=n={len(shots)}:v=1:a=1[v][a]')
        maps = ['-map', '[v]', '-map', '[a]']
    else:
        maps = ['-map', '[v0]', '-map', '[a0]']
    cmd += ['-filter_complex', ';'.join(chains), *maps,
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
            '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(out_path)]
    return cmd


def run(cmd):
    """Run FFmpeg. On failure the details go to the server console and the client gets a generic message."""
    try:
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    except subprocess.TimeoutExpired:
        print('Export stopped: FFmpeg ran for more than 10 minutes.', flush=True)
        raise ExportError('The export took too long and was stopped. Try a shorter reel.') from None
    if done.returncode:
        tail = done.stderr.decode(errors='replace').splitlines()[-40:]
        print('Export failed. FFmpeg said:', *tail, sep='\n  ', flush=True)
        raise ExportError('The export failed. Check the local server log and try again.')


def prune(keep=KEEP):
    """Delete all but the newest `keep` finished exports. Files in use are skipped."""
    files = sorted((p for p in EXPORTS.glob('*.mp4') if not p.name.endswith('.part.mp4')),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        try:
            old.unlink()
        except OSError:
            pass  # e.g. still being downloaded; it goes next time


def export(shots, infos, transition, fade):
    """Make the MP4 in data/exports/ and describe it. shots and infos as for build_command."""
    if not shutil.which('ffmpeg'):
        raise ExportError('Exporting needs FFmpeg. Install it (see README.md) and restart the server.')
    EXPORTS.mkdir(parents=True, exist_ok=True)
    export_id = uuid.uuid4().hex
    out = EXPORTS / f'{export_id}.mp4'
    part = EXPORTS / f'{export_id}.part.mp4'  # renamed only once FFmpeg has finished
    started = time.perf_counter()
    try:
        run(build_command(shots, infos, transition, fade, part))
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    info = media_info(out)
    prune()
    return {'id': export_id, 'url': f'/export/{export_id}.mp4', 'duration': round(info['duration'], 3),
            'width': info['width'], 'height': info['height'], 'bytes': out.stat().st_size,
            'elapsed_seconds': round(elapsed, 2)}
