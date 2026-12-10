// Search view (Step 2): the current video, the query panel, the relevance timeline,
// the Compare rows and the match cards.
import {latestOnly, predict, STALE} from './api.js';
import {edgesFor, seconds, span, time} from './format.js';
import {meanScore, normalize, peakScore} from './lib/intervals.js';
import {methodCaveat, methodColor, methodName} from './methods.js';
import {openPicker} from './picker.js';
import {addToReel} from './reel.js';
import {reel, state, WEAK_FLAG} from './state.js';
import {createTimeline} from './timeline.js';

const $ = id => document.getElementById(id);
const video = $('video');
const search = latestOnly(predict);
const READY_TEXT = 'Run a description to see predicted moments here.';
const EMPTY_TEXT = 'No moment stood out. Try rewording, or change the interval method under Advanced.';
const WEAK_TIP = 'No part of this match reached the relevance level tuned for this model. The moment may not be in this video.';
let timeline = null;
let strips = [];        // compact timelines of the Compare rows
let playback = null;    // {from, to, loop, label, key} while a match plays
let frame = 0;          // requestAnimationFrame id while the video plays
let refocus = null;     // element to refocus after a search re-enables the form

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function button(className, text, label) {
  const node = el('button', className, text);
  node.type = 'button';
  if (label) node.setAttribute('aria-label', label);
  return node;
}

export function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}

function setStatus(message, busy = false) {
  $('status').textContent = message;
  $('status').classList.toggle('busy', busy);
}

function setBusy(value) {
  if (value && document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
    refocus = document.activeElement;
  }
  state.busy = value;
  for (const id of ['run', 'query', 'decoder', 'reset', 'change-video', 'compare-toggle']) $(id).disabled = value;
  for (const chip of $('try-chips').children) chip.disabled = value;
  $('run-label').textContent = value ? 'Finding moments…' : 'Find moments';
  $('results').setAttribute('aria-busy', String(value));
  if (!value && refocus) {
    if (refocus.isConnected && !refocus.disabled && document.activeElement === document.body) refocus.focus();
    refocus = null;
  }
}

// The method whose curve and match cards are shown: our model, or CLIP if our model is
// unavailable on this machine.
function shownMethod() {
  const results = state.result?.results || [];
  return results.find(r => r.id === 'final') || results.find(r => r.id === 'clip') || results[0] || null;
}

function resultEdges() {
  const r = shownMethod();
  return edgesFor(r.scores.length, state.result.duration);
}

// ---- Current video -------------------------------------------------------------------

export function selectVideo(vid) {
  const entry = state.byVid.get(vid);
  if (!entry) return;
  search.cancel();
  setBusy(false);
  setStatus('');
  showError('');
  playback = null;
  video.pause();
  state.current = entry;
  video.src = `${entry.video}#t=0.1`;
  timeline.setVideo(entry.vid, entry.thumb, entry.duration);
  renderCurrentVideo();
  renderTry();
  clearResults();
  renderPlaying();
}

function renderCurrentVideo() {
  const entry = state.current;
  $('cv-thumb').src = entry.thumb;
  $('cv-name').textContent = entry.name;
  $('cv-name').title = entry.vid;
  $('cv-duration').textContent = entry.duration ? `· ${time(entry.duration)}` : '';
  const badge = $('cv-badge');
  badge.hidden = !(entry.source === 'mine' || entry.heldout);
  badge.textContent = entry.source === 'mine' ? 'Your video' : 'Held-out';
  badge.className = `badge ${entry.source === 'mine' ? 'mine' : 'heldout'}`;
  badge.title = entry.source === 'mine' ? 'Outside the dataset the model was evaluated on.'
    : 'Never used to train or tune the model.';
}

function renderTry() {
  const examples = state.current?.examples || [];
  $('try').hidden = examples.length === 0;
  $('try-chips').replaceChildren(...examples.map(example => {
    const chip = button('chip', example.query);
    chip.addEventListener('click', () => {
      $('query').value = example.query;
      $('search-form').requestSubmit();
    });
    return chip;
  }));
}

// ---- Playback ------------------------------------------------------------------------

function playRange(a, b, {loop = false, label, key}) {
  playback = {from: a, to: b, loop, label, key};
  showError('');
  video.currentTime = a;
  video.play().catch(() => showError('Playback could not start. Use the video’s play button to try again.'));
  renderPlaying();
  renderLoopButtons();
}

function stopPlayback() {
  playback = null;
  video.pause();
  renderPlaying();
  renderLoopButtons();
}

function renderPlaying() {
  let text = 'Ready to play';
  if (!state.current) text = 'Select a video to begin';
  else if (playback) text = `${playback.loop ? 'Looping' : video.paused ? 'Paused on' : 'Playing'} ${playback.label} · ${span(playback.from, playback.to)}`;
  else if (!video.paused) text = 'Playing';
  $('playing').textContent = text;
}

function syncTime(t) {
  timeline.setTime(t);
  for (const strip of strips) strip.setTime(t);
}

// While playing, a requestAnimationFrame loop moves the playhead and ends (or loops)
// a match on time; timeupdate fires only about 4 times a second.
function tick() {
  frame = 0;
  if (playback && video.currentTime >= playback.to) {
    if (playback.loop) {
      video.currentTime = playback.from;
    } else {
      video.pause();
      playback = null;
      renderPlaying();
      renderLoopButtons();
    }
  }
  syncTime(video.currentTime);
  if (!video.paused) frame = requestAnimationFrame(tick);
}

function initVideo() {
  video.addEventListener('play', () => {
    if (!frame) frame = requestAnimationFrame(tick);
    renderPlaying();
  });
  video.addEventListener('pause', () => { syncTime(video.currentTime); renderPlaying(); });
  video.addEventListener('timeupdate', () => { if (video.paused) syncTime(video.currentTime); });
  video.addEventListener('seeking', () => {
    // Seeking away from the match being played cancels its stop or loop.
    if (playback && (video.currentTime < playback.from - 0.25 || video.currentTime > playback.to + 0.25)) {
      playback = null;
      renderPlaying();
      renderLoopButtons();
    }
    syncTime(video.currentTime);
  });
  video.addEventListener('ended', () => {
    if (playback?.loop) {
      video.currentTime = playback.from;
      video.play().catch(() => {});
    } else {
      playback = null;
      renderPlaying();
      renderLoopButtons();
    }
  });
  video.addEventListener('loadedmetadata', () => {
    if (state.current && !state.current.duration && Number.isFinite(video.duration)) {
      state.current.duration = video.duration;
      if (!state.result) timeline.setDuration(video.duration);
      renderCurrentVideo();
    }
  });
  video.addEventListener('error', () => showError('This video could not load. Check that setup completed, then reload the page.'));
}

// ---- Search --------------------------------------------------------------------------

async function runSearch() {
  if (state.busy || !state.current) return;
  const query = $('query').value.trim();
  if (!query) {
    showError('Enter a description between 1 and 500 characters.');
    $('query').focus();
    return;
  }
  showError('');
  setBusy(true);
  setStatus('Searching…', true);
  const slow = setTimeout(() => setStatus('Indexing this video for the first time (a few seconds)…', true), 800);
  let data;
  try {
    data = await search({vid: state.current.vid, query, decoder: $('decoder').value});
  } catch (err) {
    clearTimeout(slow);
    setBusy(false);
    setStatus('');
    showError(err.message || 'Prediction failed. Please try again.');
    return;
  }
  clearTimeout(slow);
  if (data === STALE) return;
  setBusy(false);
  state.result = data;
  state.active = null;
  renderResult();
  const n = Math.min(shownMethod()?.predictions.length || 0, 3);
  setStatus(`${n} ${n === 1 ? 'match' : 'matches'} · ${data.elapsed_seconds.toFixed(2)} s`);
}

function clearResults(message = READY_TEXT) {
  state.result = null;
  state.active = null;
  timeline.clearData('Find moments to see where the description matches.');
  renderCompare();
  $('matches').replaceChildren();
  $('empty').textContent = message;
  $('empty').hidden = false;
  $('method-note').hidden = true;
  $('matches-method').textContent = '';
  $('timeline-method').textContent = '';
}

function renderResult() {
  const data = state.result;
  const shown = shownMethod();
  if (!shown) {
    clearResults((data.notes && data.notes[0]) || 'No method is available on this machine.');
    return;
  }
  const name = methodName(shown.id, shown.label);
  const fellBack = shown.id !== 'final';
  $('method-note').hidden = !fellBack;
  $('method-note').textContent = fellBack
    ? ((data.notes || []).join(' ') || `${methodName('final')} is not available, so ${name} is shown.`) : '';
  $('matches-method').textContent = name;
  $('timeline-method').textContent = name;
  timeline.setColor(methodColor(shown.id));
  timeline.setData({scores: shown.scores, edges: resultEdges(), duration: data.duration, predictions: shown.predictions.slice(0, 3)});
  renderCompare();
  renderMatches();
  syncTime(video.currentTime);
}

// ---- Compare methods (Step 2e) -------------------------------------------------------

function renderCompare() {
  for (const strip of strips) strip.destroy();
  strips = [];
  const data = state.result;
  const on = Boolean(state.compare && data);
  $('compare').hidden = !on;
  $('compare-rows').replaceChildren();
  if (!on) return;
  const edges = resultEdges();
  const shown = shownMethod();
  for (const r of data.results) {
    const name = methodName(r.id, r.label);
    const row = el('li', 'compare-row');
    row.style.setProperty('--method', methodColor(r.id));
    const head = el('div', 'compare-name');
    const title = el('strong');
    title.append(el('span', 'swatch'), document.createTextNode(name));
    head.append(title, el('span', 'compare-desc', r.label));
    const caveat = methodCaveat(r.id);
    if (caveat) head.append(el('span', 'compare-caveat', caveat));
    if (!r.predictions.length) head.append(el('span', 'compare-desc', 'No intervals with this interval method.'));
    const stripRoot = el('div', 'compare-strip');
    row.append(head, stripRoot);
    $('compare-rows').append(row);
    const predictions = r.predictions.slice(0, 3);
    const strip = createTimeline(stripRoot, {
      compact: true,
      label: name,
      onPick: i => {
        const [a, b] = predictions[i];
        if (r.id === shown.id) setActive(i);
        playRange(a, b, {label: `${name} match ${i + 1}`, key: `${r.id}:${i}`});
      },
    });
    strip.setColor(methodColor(r.id));
    strip.setVideo(state.current.vid, state.current.thumb, data.duration);
    strip.setData({scores: r.scores, edges, duration: data.duration, predictions});
    strip.setTime(video.currentTime);
    strips.push(strip);
  }
}

// ---- Match cards (Step 2f) -----------------------------------------------------------

function setActive(index) {
  state.active = index;
  timeline.setActive(index);
  for (const card of $('matches').children) card.classList.toggle('active', Number(card.dataset.index) === index);
}

function isWeak(method, edges, a, b) {
  const threshold = state.settings.final?.threshold;
  return WEAK_FLAG && method.id === 'final' && typeof threshold === 'number' && peakScore(method.scores, edges, a, b) < threshold;
}

function renderMatches() {
  const shown = shownMethod();
  const edges = resultEdges();
  const relative = normalize(shown.scores);
  const predictions = shown.predictions.slice(0, 3);
  $('matches').replaceChildren(...predictions.map(([a, b], i) => matchCard(shown, edges, relative, a, b, i)));
  $('empty').textContent = EMPTY_TEXT;
  $('empty').hidden = predictions.length > 0;
  renderLoopButtons();
}

function matchCard(method, edges, relative, a, b, i) {
  const card = el('li', 'match');
  card.dataset.index = String(i);
  const label = `match ${i + 1}`;
  const key = `${method.id}:${i}`;

  const pick = button('match-pick');
  pick.setAttribute('aria-label', `Select match ${i + 1}, ${span(a, b)}, ${seconds(a, b)}`);
  pick.append(el('span', 'match-rank', String(i + 1)));
  const thumb = el('img', 'match-thumb');
  thumb.src = `${state.current.thumb}?t=${Math.round((a + b) / 2)}`;
  thumb.alt = '';
  pick.append(thumb);
  const info = el('span', 'match-info');
  const when = el('span', 'match-time');
  when.append(el('strong', '', span(a, b)), el('span', 'match-length', ` · ${seconds(a, b)}`));
  const meta = el('span', 'match-meta');
  const strength = meanScore(relative, edges, a, b);
  const filled = Math.round(strength * 5);
  const meter = el('span', 'meter');
  meter.setAttribute('role', 'img');
  meter.setAttribute('aria-label', `Match strength ${filled} of 5`);
  meter.title = `Match strength ${Math.round(strength * 100)}%: the mean relevance inside this match, relative to the rest of this video.`;
  for (let k = 0; k < 5; k++) meter.append(el('i', k < filled ? 'on' : ''));
  meta.append(el('span', 'meter-label', 'Match strength'), meter);
  if (isWeak(method, edges, a, b)) {
    const weak = el('span', 'weak', 'Weak match');
    weak.title = WEAK_TIP;
    meta.append(weak);
  }
  info.append(when, meta);
  pick.append(info);
  pick.addEventListener('click', () => {
    setActive(i);
    playback = null;
    video.pause();
    video.currentTime = a;
    renderPlaying();
    renderLoopButtons();
  });

  const actions = el('div', 'match-actions');
  const play = button('button small', 'Play', `Play match ${i + 1}`);
  play.addEventListener('click', () => {
    setActive(i);
    playRange(a, b, {label, key});
  });
  const loop = button('button small loop', 'Loop', `Loop match ${i + 1}`);
  loop.dataset.key = key;
  loop.setAttribute('aria-pressed', 'false');
  loop.addEventListener('click', () => {
    if (playback?.loop && playback.key === key) {
      stopPlayback();
      return;
    }
    setActive(i);
    playRange(a, b, {loop: true, label, key});
  });
  const add = button('button small accent add', '', `Add match ${i + 1} to the reel`);
  add.dataset.start = String(a);
  add.dataset.end = String(b);
  add.addEventListener('click', () => {
    setActive(i);
    addToReel({
      vid: state.current.vid, start: a, end: b, model_start: a, model_end: b,
      query: state.result.query, method: method.id, rank: i + 1,
      strength: Number(meanScore(method.scores, edges, a, b).toFixed(4)),
      peak: Number(peakScore(method.scores, edges, a, b).toFixed(4)),
      weak: isWeak(method, edges, a, b), origin: 'manual', alternates: [],
    });
  });
  actions.append(play, loop, add);
  card.append(pick, actions);
  card.addEventListener('click', event => {
    if (!event.target.closest('button')) pick.click();
  });
  renderAddButton(add);
  return card;
}

function renderAddButton(add) {
  const inReel = Boolean(state.current) && reel.has(state.current.vid, Number(add.dataset.start), Number(add.dataset.end));
  add.disabled = inReel;
  add.classList.toggle('in-reel', inReel);
  add.textContent = inReel ? '✓ In reel' : '+ Add to reel';
}

function renderLoopButtons() {
  for (const loop of $('matches').querySelectorAll('.loop')) {
    loop.setAttribute('aria-pressed', String(Boolean(playback?.loop && playback.key === loop.dataset.key)));
  }
}

// ---- Wiring --------------------------------------------------------------------------

export function initSearch() {
  timeline = createTimeline($('timeline'), {
    label: 'Video position',
    onSeek: t => { video.currentTime = t; },
    onPick: i => {
      const [a, b] = shownMethod().predictions[i];
      setActive(i);
      playRange(a, b, {label: `match ${i + 1}`, key: `${shownMethod().id}:${i}`});
    },
  });
  timeline.clearData('Find moments to see where the description matches.');
  initVideo();
  $('change-video').addEventListener('click', openPicker);
  $('search-form').addEventListener('submit', event => {
    event.preventDefault();
    runSearch();
  });
  $('query').addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $('search-form').requestSubmit();
    }
  });
  $('reset').addEventListener('click', () => {
    $('query').value = '';
    clearResults();
    showError('');
    setStatus('');
    $('query').focus();
  });
  $('decoder').addEventListener('change', () => {
    if (state.result && $('query').value.trim()) runSearch();
  });
  $('compare-toggle').addEventListener('change', event => {
    state.compare = event.target.checked;
    renderCompare();
  });
  reel.subscribe(() => {
    for (const add of $('matches').querySelectorAll('.add')) renderAddButton(add);
  });
}
