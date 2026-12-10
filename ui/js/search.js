// Search view (Steps 2 and 3): the current video, the query panel, the relevance
// timeline, the Compare rows and the match cards. The active match can be trimmed with
// handles on the timeline or with number fields, and a reel shot opened from the Reel
// view (Step 4) is edited here the same way. Match cards can be downloaded (Step 6).
import {latestOnly, predict, STALE} from './api.js';
import {downloadClip} from './exporter.js';
import {edgesFor, editNote, sameQuery, seconds, span, time} from './format.js';
import {meanScore, normalize, peakScore} from './lib/intervals.js';
import {methodCaveat, methodColor, methodName} from './methods.js';
import {openPicker} from './picker.js';
import {addToReel, focusShot, iconButton, toast} from './reel.js';
import {reel, state, WEAK_FLAG} from './state.js';
import {createTimeline} from './timeline.js';
import {createTrimControls} from './trim.js';

const $ = id => document.getElementById(id);
const video = $('video');
const search = latestOnly(predict);
const READY_TEXT = 'Run a description to see predicted moments here.';
const EMPTY_TEXT = 'No moment stood out. Try rewording, or change the interval method under Advanced.';
const WEAK_TIP = 'No part of this match reached the relevance level tuned for this model. The moment may not be in this video.';
const THUMB_DELAY = 400;  // ms after the last trim before a card's thumbnail is refreshed
let timeline = null;
let strips = [];        // compact timelines of the Compare rows
let playback = null;    // {from, to, loop, label, key} while a match plays
let frame = 0;          // requestAnimationFrame id while the video plays
let refocus = null;     // element to refocus after a search re-enables the form

// Trim targets. Each item is {key, kind: 'match' | 'shot', name, model: {start, end},
// start, end}: matches also have `index`, the reel shot being edited has `shotId`.
let matches = [];       // the shown method's top 3 matches
let editing = null;     // the reel shot opened with "Open in Search", or null
let activeKey = null;   // key of the active item: its range gets the trim handles
let view = null;        // {method, edges, relative} for the current result
const cards = new Map();  // item key -> card parts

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

// Change the view, then run `then` once the new view is showing.
function goTo(hash, then) {
  if (location.hash === hash) { then(); return; }
  window.addEventListener('hashchange', () => then(), {once: true});
  location.hash = hash;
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

const items = () => (editing ? [editing, ...matches] : matches);
const itemByKey = key => items().find(item => item.key === key) || null;
const activeItem = () => (activeKey ? itemByKey(activeKey) : null);
const duration = () => state.result?.duration || state.current?.duration || 0;

// ---- Current video -------------------------------------------------------------------

export function selectVideo(vid, {at = 0.1} = {}) {
  const entry = state.byVid.get(vid);
  if (!entry) return;
  search.cancel();
  setBusy(false);
  setStatus('');
  showError('');
  playback = null;
  video.pause();
  editing = null;
  activeKey = null;
  state.current = entry;
  video.src = `${entry.video}#t=${at}`;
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

function playItem(item, loop = false) {
  setActive(item.key);
  playRange(item.start, item.end, {loop, label: item.name, key: item.key});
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
      renderSelection();
      for (const item of items()) updateCard(item);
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
  renderResult();
  const n = matches.length;
  setStatus(`${n} ${n === 1 ? 'match' : 'matches'} · ${data.elapsed_seconds.toFixed(2)} s`);
}

function clearResults(message = READY_TEXT) {
  state.result = null;
  view = null;
  matches = [];
  if (activeKey !== 'shot') activeKey = null;
  timeline.clearData('Find moments to see where the description matches.');
  $('truth-legend').hidden = true;
  renderSelection();
  renderCompare();
  renderCards();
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
  view = {method: shown, edges: resultEdges(), relative: normalize(shown.scores)};
  matches = shown.predictions.slice(0, 3).map(([a, b], i) => ({
    key: `${shown.id}:${i}`, kind: 'match', index: i, name: `match ${i + 1}`,
    model: {start: a, end: b}, start: a, end: b,
  }));
  if (activeKey !== 'shot') activeKey = null;
  timeline.setColor(methodColor(shown.id));
  timeline.setData({scores: shown.scores, edges: view.edges, duration: data.duration, predictions: ranges()});
  renderTruth();
  renderSelection();
  renderCompare();
  renderCards();
  $('empty').textContent = EMPTY_TEXT;
  $('empty').hidden = matches.length > 0;
  syncTime(video.currentTime);
}

const ranges = () => matches.map(m => [m.start, m.end]);

// The annotated true moment (Step 3): held-out clips only, and only when the query is
// the clip's annotated query.
function renderTruth() {
  const entry = state.current;
  const example = entry?.heldout && state.result
    ? (entry.examples || []).find(e => sameQuery(e.query, state.result.query)) : null;
  timeline.setTruth(example ? example.truth : null);
  $('truth-legend').hidden = !example;
  $('truth-range').textContent = example ? `: ${example.truth.map(([a, b]) => span(a, b)).join(', ')}` : '';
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
        // The shown method's bands are its matches, so they play the trimmed range.
        if (r.id === shown.id && matches[i]) { playItem(matches[i]); return; }
        const [a, b] = predictions[i];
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

// ---- Active item and trimming (Step 3) -----------------------------------------------

function setActive(key) {
  activeKey = key;
  const item = activeItem();
  timeline.setActive(item?.kind === 'match' ? item.index : null);
  renderSelection();
  for (const [k, parts] of cards) parts.li.classList.toggle('active', k === key);
}

function renderSelection() {
  const item = activeItem();
  timeline.setSelection(item ? {start: item.start, end: item.end, name: item.name} : null);
}

// One path for every trim control: timeline handles, number fields, ±0.5 s and Reset.
function applyTrim(item, range) {
  item.start = range.start;
  item.end = range.end;
  if (item.kind === 'match') timeline.setPredictions(ranges());
  if (item.key === activeKey) renderSelection();
  if (playback?.key === item.key) {
    // Loop (and Play) follow the edited range.
    playback.from = item.start;
    playback.to = item.end;
    if (video.currentTime < item.start || video.currentTime > item.end) video.currentTime = item.start;
    renderPlaying();
  }
  updateCard(item);
}

// ---- Cards: the shot being edited, and the matches (Steps 2f, 3 and 4) --------------

function isWeak(a, b) {
  const threshold = state.settings.final?.threshold;
  return WEAK_FLAG && view?.method.id === 'final' && typeof threshold === 'number'
    && peakScore(view.method.scores, view.edges, a, b) < threshold;
}

// Rebuild the match cards. The shot card is only refreshed, so a search that finishes
// while it has focus doesn't take the focus away.
function renderCards() {
  for (const [key, parts] of cards) {
    if (key === 'shot') continue;
    clearTimeout(parts.thumbTimer);
    cards.delete(key);
  }
  $('matches').replaceChildren(...matches.map(buildCard));
  if (editing && cards.has('shot')) updateCard(editing);
  else renderEditing();
  renderLoopButtons();
}

function renderEditing() {
  const section = $('edit-shot');
  clearTimeout(cards.get('shot')?.thumbTimer);
  cards.delete('shot');
  section.hidden = !editing;
  if (!editing) {
    $('edit-card').replaceChildren();
    return;
  }
  $('edit-title').textContent = `Shot ${editing.number} from your reel`;
  $('edit-card').replaceChildren(buildCard(editing));
}

function buildCard(item) {
  const card = el('li', `match${item.kind === 'shot' ? ' shot' : ''}`);
  card.classList.toggle('active', item.key === activeKey);
  const parts = {item, li: card, thumbTimer: 0};

  const pick = button('match-pick');
  pick.append(el('span', 'match-rank', item.kind === 'match' ? String(item.index + 1) : ''));
  const thumb = el('img', 'match-thumb');
  thumb.alt = '';
  pick.append(thumb);
  const info = el('span', 'match-info');
  const when = el('span', 'match-time');
  const range = el('strong');
  const length = el('span', 'match-length');
  when.append(range, length);
  const meta = el('span', 'match-meta');
  const meterLabel = el('span', 'meter-label', 'Match strength');
  const meter = el('span', 'meter');
  meter.setAttribute('role', 'img');
  for (let k = 0; k < 5; k++) meter.append(el('i'));
  const weak = el('span', 'weak', 'Weak match');
  weak.title = WEAK_TIP;
  const note = el('span', 'edited');
  meta.append(meterLabel, meter, weak, note);
  info.append(when, meta);
  pick.append(info);
  pick.addEventListener('click', () => {
    setActive(item.key);
    playback = null;
    video.pause();
    video.currentTime = item.start;
    renderPlaying();
    renderLoopButtons();
  });

  const actions = el('div', 'match-actions');
  const play = button('button small', 'Play');
  play.addEventListener('click', () => playItem(item));
  const loop = button('button small loop', 'Loop');
  loop.dataset.key = item.key;
  loop.setAttribute('aria-pressed', 'false');
  loop.addEventListener('click', () => {
    if (playback?.loop && playback.key === item.key) {
      stopPlayback();
      return;
    }
    playItem(item, true);
  });
  actions.append(play, loop);
  if (item.kind === 'match') {
    const add = button('button small accent add', '');
    add.addEventListener('click', () => {
      setActive(item.key);
      addMatch(item);
    });
    // Download clip (Step 6) uses the trimmed range, like Add to reel.
    const download = iconButton('download', 'Download clip');
    download.addEventListener('click', () => downloadClip({vid: state.current.vid, start: item.start, end: item.end}, download));
    actions.append(add, download);
    parts.add = add;
    parts.download = download;
  } else {
    const update = button('button small accent', 'Update shot');
    update.addEventListener('click', updateShot);
    const cancel = button('button small', 'Cancel', 'Cancel editing and return to the reel');
    cancel.addEventListener('click', cancelEdit);
    actions.append(update, cancel);
  }

  const trimRow = el('div', 'match-trim');
  const trim = createTrimControls({
    onChange: next => applyTrim(item, next),
    onReset: () => applyTrim(item, item.model),
  });
  trimRow.append(trim.root);

  card.append(pick, actions, trimRow);
  card.addEventListener('click', event => {
    if (!event.target.closest('button, input, label, .match-trim')) pick.click();
  });
  Object.assign(parts, {pick, thumb, range, length, meter, meterLabel, weak, note, play, loop, trim});
  cards.set(item.key, parts);
  updateCard(item, {thumbNow: true});
  return card;
}

// Refresh everything on a card that depends on its (possibly trimmed) range.
function updateCard(item, {thumbNow = false} = {}) {
  const parts = cards.get(item.key);
  if (!parts) return;
  const {start: a, end: b} = item;
  parts.range.textContent = span(a, b);
  parts.length.textContent = ` · ${seconds(a, b)}`;
  parts.pick.setAttribute('aria-label', `Select ${item.name}, ${span(a, b)}, ${seconds(a, b)}`);
  parts.play.setAttribute('aria-label', `Play ${item.name}`);
  parts.loop.setAttribute('aria-label', `Loop ${item.name}`);
  parts.download?.setAttribute('aria-label', `Download ${item.name}, ${span(a, b)}, as an MP4`);

  const strength = view ? meanScore(view.relative, view.edges, a, b) : null;
  parts.meter.hidden = parts.meterLabel.hidden = strength == null;
  if (strength != null) {
    const filled = Math.round(strength * 5);
    [...parts.meter.children].forEach((pip, k) => pip.classList.toggle('on', k < filled));
    parts.meter.setAttribute('aria-label', `Match strength ${filled} of 5`);
    parts.meter.title = `Match strength ${Math.round(strength * 100)}%: the mean relevance inside this range, relative to the rest of this video.`;
  }
  parts.weak.hidden = !(item.kind === 'match' && isWeak(a, b));
  const edited = editNote(item, item.model);
  parts.note.textContent = edited;
  parts.note.hidden = !edited;

  parts.trim.update(item, {model: item.model, duration: duration(), name: item.name});
  if (parts.add) renderAddButton(item, parts.add);

  // A trim changes the midpoint; wait until the trimming pauses before asking for a frame.
  const src = `${state.current.thumb}?t=${Math.round((a + b) / 2)}`;
  clearTimeout(parts.thumbTimer);
  if (thumbNow) parts.thumb.src = src;
  else if (!parts.thumb.src.endsWith(src)) parts.thumbTimer = setTimeout(() => { parts.thumb.src = src; }, THUMB_DELAY);
}

function renderAddButton(item, add) {
  const inReel = Boolean(state.current) && reel.has(state.current.vid, item.start, item.end);
  add.disabled = inReel;
  add.classList.toggle('in-reel', inReel);
  add.textContent = inReel ? '✓ In reel' : '+ Add to reel';
  add.setAttribute('aria-label', inReel ? `${item.name} is in the reel` : `Add ${item.name} to the reel`);
}

function renderLoopButtons() {
  for (const loop of $('results').querySelectorAll('.loop')) {
    loop.setAttribute('aria-pressed', String(Boolean(playback?.loop && playback.key === loop.dataset.key)));
  }
}

// Strength, peak and weak for a range, from the shown method's scores.
function scoresFor(a, b) {
  return {
    strength: Number(meanScore(view.method.scores, view.edges, a, b).toFixed(4)),
    peak: Number(peakScore(view.method.scores, view.edges, a, b).toFixed(4)),
    weak: isWeak(a, b),
  };
}

function addMatch(item) {
  addToReel({
    vid: state.current.vid, start: item.start, end: item.end,
    model_start: item.model.start, model_end: item.model.end,
    query: state.result.query, method: view.method.id, rank: item.index + 1,
    ...scoresFor(item.start, item.end),
    origin: 'manual', alternates: [],
  });
}

// ---- Editing a reel shot ("Open in Search", Step 4) ----------------------------------

export function editShot(id) {
  const shot = reel.get(id);
  if (!shot || !state.byVid.has(shot.vid)) return;
  const number = reel.indexOf(id) + 1;
  selectVideo(shot.vid, {at: shot.start});
  editing = {
    key: 'shot', kind: 'shot', shotId: id, number, name: `reel shot ${number}`,
    model: {start: shot.model_start, end: shot.model_end}, start: shot.start, end: shot.end,
  };
  activeKey = 'shot';
  $('query').value = shot.query;
  renderEditing();
  renderSelection();
  syncTime(shot.start);
  goTo('#search', () => cards.get('shot')?.pick.focus());
  // Run the shot's description again, so the relevance curve is there to trim against.
  if (shot.query.trim()) runSearch();
}

function endEdit() {
  editing = null;
  if (activeKey === 'shot') activeKey = null;
  renderEditing();
  renderSelection();
}

function updateShot() {
  const item = editing;
  if (!item) return;
  const shot = reel.get(item.shotId);
  if (!shot) {
    endEdit();
    toast('This shot is no longer in the reel, so it could not be updated.');
    return;
  }
  const before = {start: shot.start, end: shot.end, strength: shot.strength, peak: shot.peak, weak: shot.weak};
  const changes = {start: item.start, end: item.end};
  // Rescore only against the same description and method the shot came from.
  if (view && view.method.id === shot.method && sameQuery(state.result.query, shot.query)) {
    Object.assign(changes, scoresFor(item.start, item.end));
  }
  reel.update(item.shotId, changes);
  const number = reel.indexOf(item.shotId) + 1;
  endEdit();
  goTo('#reel', () => focusShot(item.shotId));
  toast(`Updated shot ${number}`, {action: 'Undo', onAction: () => reel.update(item.shotId, before)});
}

function cancelEdit() {
  const id = editing?.shotId;
  endEdit();
  goTo('#reel', () => focusShot(id));
}

// ---- Wiring --------------------------------------------------------------------------

export function initSearch() {
  timeline = createTimeline($('timeline'), {
    label: 'Video position',
    onSeek: t => { video.currentTime = t; },
    onPick: i => { if (matches[i]) playItem(matches[i]); },
    onTrim: range => {
      const item = activeItem();
      if (item) applyTrim(item, range);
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
    // A shot being edited that has left the reel can't be updated any more.
    if (editing && !reel.get(editing.shotId)) endEdit();
    for (const item of matches) {
      const parts = cards.get(item.key);
      if (parts?.add) renderAddButton(item, parts.add);
    }
  });
}
