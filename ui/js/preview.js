// Reel preview player (Step 5): plays the reel in order in the browser, with no server
// work. Two stacked <video> elements take turns: the front one plays the current shot
// while the back one waits, paused, on the first frame of the next shot. When the front
// one reaches the end of its shot they swap, and the old front starts loading the shot
// after that. The preview is approximate; the export (Step 6) is frame-accurate.
import {span, time} from './format.js';
import {reel, state} from './state.js';

const $ = id => document.getElementById(id);
const CUT_EARLY = 0.03;  // cut this close to a shot's end (about one frame at 30 fps)
const KEY_STEP = 5;      // seconds per arrow key on the reel scrubber (1 with Shift)
const players = [$('preview-a'), $('preview-b')];
// What each element holds: the shot index, whether its seek has finished, and a
// generation number so late events from an earlier load are ignored.
const slots = players.map(() => ({shot: -1, ready: false, gen: 0}));
let front = 0;            // index (in players) of the visible element
let shots = [];           // [{id, vid, name, start, end, length, offset}] in reel order
let total = 0;            // reel length, seconds
let current = 0;          // index of the shot in the front element
let position = 0;         // reel time on screen, seconds
let playing = false;
let finished = false;     // stopped after the last shot
let failed = new Set();   // shots whose video could not load; playback skips them
let visible = false;      // the Reel view is showing
let dirty = true;         // the reel changed while the view was hidden
let shotKey = '';         // which shots the player was built from
let watcher = null;       // the frame callback or animation frame watching the front element
let onShot = () => {};    // highlights the playing shot in the storyboard

// ---- Loading ---------------------------------------------------------------------------

function snapshot() {
  let offset = 0;
  shots = reel.shots.map(s => {
    const shot = {id: s.id, vid: s.vid, name: state.byVid.get(s.vid)?.name || s.vid,
                  start: s.start, end: s.end, length: s.end - s.start, offset};
    offset += shot.length;
    return shot;
  });
  total = offset;
  shotKey = JSON.stringify(shots.map(s => [s.id, s.vid, s.start, s.end]));
}

// Put shot i into element p, seeked to `at` and paused.
function load(p, i, at = shots[i].start) {
  const el = players[p], s = shots[i], slot = slots[p];
  const gen = ++slot.gen;
  slot.shot = i;
  slot.ready = false;
  el.pause();
  const seek = () => {
    if (slot.gen !== gen) return;
    el.addEventListener('seeked', () => { if (slot.gen === gen) slot.ready = true; }, {once: true});
    el.currentTime = at;
  };
  if (el.dataset.vid !== s.vid) {
    el.dataset.vid = s.vid;
    el.src = state.byVid.get(s.vid)?.video || `/video/${s.vid}`;
    el.addEventListener('loadedmetadata', seek, {once: true});
  } else if (el.readyState >= HTMLMediaElement.HAVE_METADATA) {
    seek();
  } else {
    el.addEventListener('loadedmetadata', seek, {once: true});
  }
}

function clearPlayers() {
  players.forEach((el, p) => {
    slots[p].gen++;
    slots[p].shot = -1;
    slots[p].ready = false;
    el.pause();
    el.removeAttribute('src');
    el.dataset.vid = '';
    el.load();
  });
}

// First shot at or after i (or at or before i, going back) that hasn't failed; -1 if none.
function playable(i, step = 1) {
  for (let j = i; j >= 0 && j < shots.length; j += step) if (!failed.has(j)) return j;
  return -1;
}

// Show shot i at `offset` seconds into it, in the front element.
function cue(i, offset = 0, autoplay = playing) {
  const j = playable(i);
  if (j < 0) { finish(); return; }
  if (j !== i) offset = 0;
  stopMonitor();
  finished = false;
  const s = shots[j], back = 1 - front;
  if (slots[back].shot === j && offset === 0) {
    // The next shot is already waiting on its first frame: swap.
    players[front].pause();
    front = back;
  } else {
    load(front, j, s.start + offset);
  }
  players.forEach((el, p) => el.classList.toggle('front', p === front));
  players[1 - front].pause();
  current = j;
  position = s.offset + offset;
  applyFade(s.start + offset);
  onShot(s.id);
  // Preload the next shot into the element that is now hidden.
  const next = playable(j + 1);
  if (next >= 0 && slots[1 - front].shot !== next) load(1 - front, next);
  if (autoplay) start();
  else render();
}

// ---- Playing ---------------------------------------------------------------------------

function start() {
  if (!shots.length) return;
  if (finished) { cue(0, 0, true); return; }       // play again from the start
  if (failed.has(current)) { cue(current, 0, true); return; }
  playing = true;
  $('export-video').pause();
  applyFade(players[front].currentTime);
  players[front].play().catch(err => {
    if (err.name === 'AbortError') return;          // a newer load or pause replaced this play
    playing = false;
    stopMonitor();
    render();
  });
  monitor();
  render();
}

function pause() {
  playing = false;
  stopMonitor();
  players.forEach(el => el.pause());
  applyFade(0);
  render();
}

export function pausePreview() {
  if (playing) pause();
}

function toggle() {
  if (playing) pause();
  else start();
}

function advance() {
  const next = playable(current + 1);
  if (next < 0) finish();
  else cue(next, 0, playing);
}

function finish() {
  playing = false;
  stopMonitor();
  players.forEach(el => el.pause());
  applyFade(0);
  finished = shots.length > 0;
  position = total;
  render();
}

// Watch the front element frame by frame: requestVideoFrameCallback reports the time of
// each frame shown (Chrome, Safari); elsewhere, poll currentTime every animation frame.
// timeupdate fires only about 4 times a second, too coarse to end a shot on time.
function monitor() {
  stopMonitor();
  const el = players[front];
  if (typeof el.requestVideoFrameCallback === 'function') {
    const step = (now, frame) => {
      watcher = {el, id: el.requestVideoFrameCallback(step)};
      check(frame.mediaTime);
    };
    watcher = {el, id: el.requestVideoFrameCallback(step)};
  } else {
    const step = () => {
      watcher = {raf: requestAnimationFrame(step)};
      check(el.currentTime);
    };
    watcher = {raf: requestAnimationFrame(step)};
  }
}

function stopMonitor() {
  if (watcher?.el) watcher.el.cancelVideoFrameCallback(watcher.id);
  if (watcher?.raf) cancelAnimationFrame(watcher.raf);
  watcher = null;
}

function check(t) {
  const s = shots[current];
  // Until the seek has finished, frames can still come from the old position.
  if (!s || !slots[front].ready) return;
  position = s.offset + Math.min(Math.max(t - s.start, 0), s.length);
  applyFade(t);
  renderTime();
  if (t >= s.end - CUT_EARLY) advance();
}

// Fade through black (when the export will fade): a black layer over the video, and the
// volume, ramp over the first and last F seconds of each shot. F is capped at a third of
// the shot, as in the export. Only while playing, so a paused preview shows its frame
// rather than black.
function applyFade(t) {
  const s = shots[current];
  let k = 1;
  if (s && playing && reel.transition === 'fade') {
    const f = Math.min(reel.fade_seconds, s.length / 3);
    k = Math.max(0, Math.min(1, (t - s.start) / f, (s.end - t) / f));
  }
  $('preview-fade').style.opacity = String(1 - k);
  players[front].volume = k;
}

function seekReel(t) {
  if (!shots.length) return;
  t = Math.min(Math.max(t, 0), total);
  let i = shots.findIndex(s => t < s.offset + s.length);
  if (i < 0) i = shots.length - 1;
  cue(i, Math.min(t - shots[i].offset, Math.max(shots[i].length - 0.05, 0)), playing);
}

function onError(p) {
  const i = slots[p].shot;
  if (i < 0 || failed.has(i)) return;
  players[p].dataset.vid = '';  // try the file again on the next load
  failed.add(i);
  showError(`Shot ${i + 1} (${shots[i].name}) could not be played, so the preview skips it.`);
  renderScrubber();
  if (p === front && i === current && playing) advance();
  else render();
}

function showError(message) {
  $('preview-error').textContent = message;
  $('preview-error').hidden = !message;
}

// ---- Rebuilding when the reel changes --------------------------------------------------

// Editing the reel stops playback and rebuilds the player. A change to the transition
// alone only changes the fade.
function rebuild() {
  const before = shotKey;
  const keep = shots[current]?.id;
  snapshot();
  dirty = false;
  if (shotKey === before && shots.length) {
    applyFade(shots[current] ? shots[current].start + position - shots[current].offset : 0);
    render();
    return;
  }
  pause();
  failed = new Set();
  finished = false;
  showError('');
  renderScrubber();
  for (const slot of slots) {  // shot indexes changed: forget what each element holds
    slot.gen++;
    slot.shot = -1;
    slot.ready = false;
  }
  if (!shots.length) {
    clearPlayers();
    current = 0;
    position = 0;
    onShot(null);
    render();
    return;
  }
  cue(Math.max(0, shots.findIndex(s => s.id === keep)), 0, false);
}

// ---- Rendering -------------------------------------------------------------------------

function renderTime() {
  $('preview-time').textContent = `${time(position)} / ${time(total)}`;
  const head = $('scrubber-head');
  head.style.left = `${total ? 100 * position / total : 0}%`;
  const bar = $('reel-scrubber');
  bar.setAttribute('aria-valuenow', String(Math.floor(position)));
  bar.setAttribute('aria-valuetext', `${time(position)} of ${time(total)}, shot ${current + 1} of ${shots.length}`);
}

function render() {
  const n = shots.length;
  $('preview-empty').hidden = n > 0;
  for (const id of ['preview-play', 'preview-prev', 'preview-next']) $(id).disabled = n === 0;
  $('preview-prev').disabled = n === 0 || playable(current - 1, -1) < 0;
  $('preview-next').disabled = n === 0 || playable(current + 1) < 0;
  const play = $('preview-play');
  play.setAttribute('aria-label', playing ? 'Pause' : finished ? 'Play again' : 'Play');
  play.title = playing ? 'Pause (Space)' : 'Play (Space)';
  // SVG elements have no `hidden` property, so set the attribute itself.
  $('preview-icon-play').toggleAttribute('hidden', playing);
  $('preview-icon-pause').toggleAttribute('hidden', !playing);
  const s = shots[current];
  $('preview-shot').textContent = s ? `Shot ${current + 1} of ${n} · ${s.name} · ${span(s.start, s.end)}` : '';
  $('reel-scrubber').setAttribute('aria-valuemax', String(Math.floor(total)));
  $('reel-scrubber').tabIndex = n ? 0 : -1;
  $('scrubber-head').hidden = n === 0;
  for (const [k, seg] of [...$('scrubber-segments').children].entries()) seg.classList.toggle('current', k === current && n > 0);
  renderTime();
}

function renderScrubber() {
  $('scrubber-segments').replaceChildren(...shots.map((s, k) => {
    const seg = document.createElement('span');
    seg.style.flexGrow = String(s.length);
    seg.title = `Shot ${k + 1} · ${s.name} · ${time(s.length)}`;
    if (failed.has(k)) seg.className = 'failed';
    return seg;
  }));
}

// ---- Wiring ----------------------------------------------------------------------------

// Called when the Reel view is shown; `play` starts from the first shot (the tray's Preview).
export function showPreview({play = false} = {}) {
  visible = true;
  if (dirty) rebuild();
  if (play && shots.length) cue(0, 0, true);
}

export function hidePreview() {
  visible = false;
  pause();
}

function initScrubber() {
  const bar = $('reel-scrubber');
  const timeAt = clientX => {
    const r = bar.getBoundingClientRect();
    return Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * total;
  };
  let resume = false, frame = 0, pending = 0;
  const seekSoon = t => {
    pending = t;
    position = t;
    renderTime();
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; seekReel(pending); });
  };
  bar.addEventListener('pointerdown', event => {
    if (!shots.length || event.button !== 0) return;
    resume = playing;
    if (playing) pause();
    bar.setPointerCapture(event.pointerId);
    seekSoon(timeAt(event.clientX));
  });
  bar.addEventListener('pointermove', event => {
    if (bar.hasPointerCapture(event.pointerId)) seekSoon(timeAt(event.clientX));
  });
  const release = event => {
    if (!bar.hasPointerCapture(event.pointerId)) return;
    bar.releasePointerCapture(event.pointerId);
    cancelAnimationFrame(frame);
    frame = 0;
    seekReel(pending);
    if (resume) start();
  };
  bar.addEventListener('pointerup', release);
  bar.addEventListener('pointercancel', release);
  bar.addEventListener('keydown', event => {
    if (!shots.length) return;
    const step = event.shiftKey ? 1 : KEY_STEP;
    const moves = {ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step};
    let t;
    if (Object.hasOwn(moves, event.key)) t = position + moves[event.key];
    else if (event.key === 'Home') t = 0;
    else if (event.key === 'End') t = total;
    else return;
    event.preventDefault();
    seekReel(t);
  });
}

export function initPreview({onShotChange} = {}) {
  if (onShotChange) onShot = onShotChange;
  players.forEach((el, p) => {
    el.addEventListener('error', () => onError(p));
    // A shot that runs to the very end of its video ends here rather than at a frame.
    el.addEventListener('ended', () => { if (p === front && playing) advance(); });
    // Backup for when the browser throttles frame callbacks (a hidden or background window):
    // timeupdate still fires a few times a second, so a shot never runs far past its end.
    el.addEventListener('timeupdate', () => { if (p === front && playing) check(el.currentTime); });
  });
  $('preview-play').addEventListener('click', toggle);
  $('preview-prev').addEventListener('click', () => {
    const i = playable(current - 1, -1);
    if (i >= 0) cue(i, 0, playing);
  });
  $('preview-next').addEventListener('click', () => {
    const i = playable(current + 1);
    if (i >= 0) cue(i, 0, playing);
  });
  $('preview-stage').addEventListener('click', () => { if (shots.length) toggle(); });
  initScrubber();
  // Space plays and pauses, unless a control that uses Space has focus.
  document.addEventListener('keydown', event => {
    if (!visible || event.key !== ' ' || event.defaultPrevented || event.repeat) return;
    if (event.target.closest?.('input, textarea, select, button, a, summary, dialog, [contenteditable], video[controls]')) return;
    event.preventDefault();
    if (shots.length) toggle();
  });
  reel.subscribe(() => {
    if (visible) rebuild();
    else dirty = true;
  });
  render();
}
