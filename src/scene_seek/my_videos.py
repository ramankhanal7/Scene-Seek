"""Your own videos (Step 8): files in data/my_videos/ (S5) and browser uploads (S6).

Each file is converted once into a browser-safe H.264/AAC MP4 in
data/my_videos/.converted/<vid>.mp4, where vid = "my-" + the first 12 hex digits of the
original file's SHA-256, so renaming a file keeps its vid and its cached features.
Nothing here touches the model; the demo looks videos up by vid as usual.
"""
import json
import os
import re
import subprocess
import uuid

from .io import ROOT, sha

MY_VIDEOS = ROOT / 'data/my_videos'
CONVERTED = MY_VIDEOS / '.converted'
INCOMING = MY_VIDEOS / '.incoming'
EXTENSIONS = ('.mp4', '.mov', '.m4v', '.mkv', '.webm')
MAX_SECONDS = 600                    # 10 minutes
MAX_UPLOAD = 300 * 1024 * 1024       # bytes
MAX_HEIGHT = 720
# Upload Content-Type -> file extension. The extension never comes from the client's name.
UPLOAD_TYPES = {'video/mp4': '.mp4', 'video/quicktime': '.mov', 'video/x-m4v': '.m4v',
                'video/x-matroska': '.mkv', 'video/webm': '.webm'}


class NotUsable(ValueError):
    """The file can't be used; str() completes "The file ..." / "This file ..."."""


def video_id(path):
    return 'my-' + sha(path)[:12]


def converted_path(vid):
    return CONVERTED / f'{vid}.mp4'


def _clock(seconds):
    seconds = int(seconds)
    return f'{seconds // 60}:{seconds % 60:02d}'


def check(path):
    """ffprobe the original: it must have a video stream and last at most 10 minutes.
    Returns the video stream's height."""
    try:
        out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                              'stream=codec_type,height:stream_disposition=attached_pic:format=duration',
                              '-of', 'json', str(path)],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        info = json.loads(out.stdout or b'{}') if out.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        info = {}
    videos = [s for s in info.get('streams', [])
              if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')
              and int(s.get('height') or 0) > 0]
    if not videos:
        raise NotUsable('has no video stream that FFmpeg can read')
    try:
        duration = float(info.get('format', {}).get('duration'))
    except (TypeError, ValueError):
        raise NotUsable('has no readable duration') from None
    if duration > MAX_SECONDS:
        raise NotUsable(f'is {_clock(duration)} long; videos can be at most {_clock(MAX_SECONDS)}')
    if duration < 1:
        raise NotUsable('is shorter than one second')
    return int(videos[0]['height'])


def convert(path, out, height):
    """Browser-safe MP4: H.264 yuv420p at most 720 p high, AAC stereo, fast start."""
    h = min(MAX_HEIGHT, height)
    h -= h % 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'{out.stem}.{uuid.uuid4().hex[:8]}.part.mp4')
    cmd = ['ffmpeg', '-hide_banner', '-v', 'error', '-y', '-i', str(path),
           '-map', '0:v:0', '-map', '0:a:0?', '-vf', f'scale=-2:{h},format=yuv420p',
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
           '-c:a', 'aac', '-b:a', '128k', '-ac', '2', '-movflags', '+faststart', str(tmp)]
    try:
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
        if done.returncode or not tmp.is_file() or not tmp.stat().st_size:
            lines = done.stderr.decode(errors='replace').strip().splitlines()[-20:]
            print('FFmpeg could not convert', path.name, '\n  ' + '\n  '.join(lines), flush=True)
            raise NotUsable('could not be converted (see the server log)')
        os.replace(tmp, out)
    except subprocess.TimeoutExpired:
        raise NotUsable('took too long to convert') from None
    finally:
        tmp.unlink(missing_ok=True)


def display_name(raw):
    """A safe display name from the client's (URL-decoded) file name: no folders, no
    extension, no control characters, at most 80 characters. Only ever shown as text."""
    name = re.split(r'[\\/]', raw or '')[-1]
    stem, dot, ext = name.rpartition('.')
    if dot and stem and ext.lower() in {e[1:] for e in EXTENSIONS}:
        name = stem
    name = re.sub(r'[\x00-\x1f\x7f]', '', name).strip()[:80].strip()
    return name or 'Your video'


def stored_name(vid):
    try:
        name = json.loads((CONVERTED / f'{vid}.json').read_text(encoding='utf-8')).get('name')
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and name else None


def store_name(vid, name):
    CONVERTED.mkdir(parents=True, exist_ok=True)
    (CONVERTED / f'{vid}.json').write_text(json.dumps({'name': name}), encoding='utf-8')


def receive(stream, size):
    """Stream an upload body of `size` bytes to data/my_videos/.incoming/<uuid>.part in
    1 MB chunks. Returns (part file, uuid hex). The client's file name is never used."""
    INCOMING.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    part = INCOMING / f'{token}.part'
    try:
        with part.open('wb') as f:
            remaining = size
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise NotUsable('did not arrive completely; try the upload again')
                f.write(chunk)
                remaining -= len(chunk)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return part, token
