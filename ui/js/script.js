// Script mode (Step 7): write several descriptions, one per line, and get one shot per
// line, in that order, chosen across one or more videos. Script-built shots keep their
// runners-up as `alternates`, and Swap replaces a shot with one of them.
// The choosing itself is in pure helpers (lib/intervals.js); pseudocode in
// FRONTEND_TRAILER_PLAN.md Appendix B.
import {OFFLINE, predict} from './api.js';
import {edgesFor, seconds, span, time} from './format.js';
import {bestSubwindow, iou, meanScore, peakScore, pickWithoutRepeats, TRIM_MIN} from './lib/intervals.js';
import {openPicker} from './picker.js';
import {toast} from './reel.js';
import {reel, state, WEAK_FLAG} from './state.js';

const $ = id => document.getElementById(id);
const MAX_LINES = 12;
const MAX_SEARCHES = 60;     // lines × sources
const MAX_QUERY = 500;       // the server's limit per description
const ALTERNATES = 4;        // runners-up kept per line for Swap
const REPEAT_IOU = 0.3;      // "Avoid repeats": max overlap with a chosen shot from the same video
const SAME_IOU = 0.8;        // alternates this close to the shot or to each other are the same moment
const MIN_BUDGET = 2;        // seconds; target length never cuts a shot shorter than this
const TARGET_MIN = 15, TARGET_MAX = 120;

// Step 7a (scripts/cross_video_v2.py -> results/v2/cross_video.json). On the 49 held-out
// clips our model's own confidence put the right video first for 42.9% of descriptions
// and CLIP's for 55.1%, more than 5 points better, so the rule fixed before running
// applies: rank by CLIP's mean cosine inside our model's interval (that ranking: 61.2%,
// 30 of 49; chance 2.0%). Our model still sets each shot's start and end.
const RANK_BY = 'clip';
const CHOICE_TIP = 'Measured on the 49 held-out clips: ranking by CLIP’s similarity put the right video first for '
  + '61% of descriptions (30 of 49; chance is 2%), against 43% for our model’s own confidence. Some descriptions '
  + 'also fit other clips, so this is a lower bound, and a larger library would be harder.';

let job = null;          // the build in progress: {cancelled}
let openedPicker = false; // the picker was opened from this panel
let swapping = null;     // {id, opener} while the Swap dialog is open
let swapEnd = 0;         // where the Swap preview stops
let swapFrame = 0;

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

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const round = (x, digits = 3) => Number(x.toFixed(digits));
const nameOf = vid => state.byVid.get(vid)?.name || vid;
const shotText = c => `${nameOf(c.vid)} · ${span(c.start, c.end)} · ${seconds(c.start, c.end)}`;

// ---- Form ----------------------------------------------------------------------------

const lines = () => $('script-lines').value.split('\n').map(s => s.trim()).filter(Boolean);
const sourceMode = () => document.querySelector('input[name=script-source]:checked').value;
const writeMode = () => document.querySelector('input[name=script-mode]:checked').value;
const selectedSources = () => [...state.sources].filter(vid => state.byVid.has(vid));

function sources() {
  if (sourceMode() === 'selected') return selectedSources();
  return state.current ? [state.current.vid] : [];
}

function targetSeconds() {
  if (!$('script-target-on').checked) return null;
  const t = Number($('script-target').value);
  return Number.isFinite(t) ? t : NaN;
}

// The first thing stopping a build, or ''.
function problem(list, vids) {
  if (list.length > MAX_LINES) return `Use at most ${MAX_LINES} lines; this script has ${list.length}.`;
  const long = list.findIndex(line => line.length > MAX_QUERY);
  if (long >= 0) return `Line ${long + 1} is longer than ${MAX_QUERY} characters. Shorten it.`;
  if (sourceMode() === 'current' && !state.current) return 'Pick a video in Search first, or use selected videos.';
  const searches = list.length * vids.length;
  if (searches > MAX_SEARCHES) {
    return `That is ${searches} searches (${plural(list.length, 'line', 'lines')} × ${plural(vids.length, 'video', 'videos')}); `
      + `the limit is ${MAX_SEARCHES}. Use fewer lines or videos.`;
  }
  const target = targetSeconds();
  if (target !== null && !(target >= TARGET_MIN && target <= TARGET_MAX)) {
    return `Set a target length between ${TARGET_MIN} and ${TARGET_MAX} seconds, or turn it off.`;
  }
  return '';
}

function renderForm() {
  const list = lines();
  const selected = selectedSources();
  const radio = $('script-source-selected');
  radio.disabled = selected.length === 0;
  if (radio.checked && radio.disabled) document.querySelector('input[name=script-source][value=current]').checked = true;
  $('script-current').textContent = state.current ? `(${state.current.name})` : '(none chosen)';
  $('script-selected-label').textContent = `Selected videos (${selected.length})`;
  $('script-target').disabled = !$('script-target-on').checked || Boolean(job);
  $('script-lines-help').textContent = `${list.length} of ${MAX_LINES} lines. Blank lines are skipped.`;

  const vids = sources();
  const issue = problem(list, vids);
  $('script-problem').textContent = issue;
  $('script-problem').hidden = !issue;
  const searches = list.length * vids.length;
  $('script-estimate').textContent = searches && !issue
    ? `${plural(searches, 'search', 'searches')} (${plural(list.length, 'line', 'lines')} × ${plural(vids.length, 'video', 'videos')}). `
      + 'A video searched for the first time takes a few seconds to index.'
    : '';
  $('script-run').disabled = Boolean(job) || Boolean(issue) || searches === 0;
}

function setRunning(running) {
  for (const node of $('script-form').querySelectorAll('textarea, input, #script-choose')) node.disabled = running;
  $('script-run-label').textContent = running ? 'Building…' : 'Build reel';
  $('script-cancel').hidden = !running;
  $('script-cancel').disabled = false;
  $('script-cancel').textContent = 'Cancel';
  $('script-status').classList.toggle('busy', running);
  if (!running) renderForm();
  else $('script-run').disabled = true;
}

// ---- Progress list -------------------------------------------------------------------

function renderRows(list) {
  $('script-progress').replaceChildren(...list.map((line, i) => {
    const li = el('li', 'script-row');
    const text = el('span', 'script-line', line);
    text.title = line;
    const result = el('span', 'script-result', 'Waiting');
    li.append(el('span', 'script-n', String(i + 1)), text, result);
    return li;
  }));
}

function setRow(i, text, kind = '') {
  const li = $('script-progress').children[i];
  if (!li) return;
  li.className = `script-row ${kind}`.trim();
  const result = li.querySelector('.script-result');
  result.replaceChildren(el('span', '', text));
  return result;
}

function showChosen(i, entry) {
  const result = setRow(i, shotText(entry.pick), 'done');
  if (entry.repeat) result.append(el('span', 'repeat', 'repeats an earlier shot'));
  if (entry.pick.weak) {
    const weak = el('span', 'weak', 'Weak match');
    weak.title = 'No part of this shot reached the relevance level tuned for the model. The moment may not be in this video.';
    result.append(weak);
  }
}

// ---- Choosing shots ------------------------------------------------------------------

// Up to 3 candidates from one /api/predict answer: our model's intervals (CLIP's if our
// model is unavailable), scored for ranking across videos.
function candidates(answer, vid) {
  const results = answer.results || [];
  const ours = results.find(r => r.id === 'final');
  const clip = results.find(r => r.id === 'clip');
  const method = ours || clip;
  if (!method) return [];
  const edges = edgesFor(method.scores.length, answer.duration);
  const threshold = state.settings.final?.threshold;
  return method.predictions.slice(0, 3).flatMap(([a, b], i) => {
    if (b - a < TRIM_MIN) return [];
    const strength = meanScore(method.scores, edges, a, b);
    const peak = peakScore(method.scores, edges, a, b);
    return [{
      vid, start: a, end: b, model_start: a, model_end: b, method: method.id, rank: i + 1,
      strength: round(strength, 4), peak: round(peak, 4),
      weak: WEAK_FLAG && method === ours && typeof threshold === 'number' && peak < threshold,
      score: RANK_BY === 'clip' && clip ? meanScore(clip.scores, edges, a, b) : strength,
      curve: {scores: method.scores, edges},
    }];
  });
}

// Target length: if the shots add up to more than `target` seconds, give each a share
// in proportion to its length (at least MIN_BUDGET, on the 0.5 s grid) and keep its
// highest-scoring stretch. The other candidates get the same budget, so a swap keeps
// the length.
function fitTarget(entries, target) {
  const total = entries.reduce((sum, e) => sum + (e.pick.end - e.pick.start), 0);
  if (total <= target) return false;
  for (const entry of entries) {
    const share = target * (entry.pick.end - entry.pick.start) / total;
    const budget = Math.max(MIN_BUDGET, Math.floor(share * 2) / 2);
    for (const c of [entry.pick, ...entry.others]) {
      [c.start, c.end] = bestSubwindow(c.curve.scores, c.curve.edges, c.model_start, c.model_end, budget);
    }
  }
  return true;
}

// The next ALTERNATES candidates in ranking order, skipping any that are nearly the same
// moment as the shot or an alternate already kept (overlapping intervals can shrink to
// the same stretch under a target length).
function alternatesFor(entry) {
  const kept = [];
  const same = (a, b) => a.vid === b.vid && iou([a.start, a.end], [b.start, b.end]) >= SAME_IOU;
  for (const c of entry.others) {
    if (kept.length === ALTERNATES) break;
    if (!same(c, entry.pick) && !kept.some(k => same(c, k))) kept.push(c);
  }
  return kept;
}

const SHOT_FIELDS = ['vid', 'start', 'end', 'model_start', 'model_end', 'method', 'rank', 'strength', 'peak', 'weak'];
const fieldsOf = c => Object.fromEntries(SHOT_FIELDS.map(k => [k, typeof c[k] === 'number' ? round(c[k], 4) : c[k]]));

async function build() {
  const list = lines();
  const vids = sources();
  if (problem(list, vids) || !list.length || !vids.length || job) return;
  const avoid = $('script-avoid').checked;
  const target = targetSeconds();
  const mode = writeMode();
  const mine = {cancelled: false};
  job = mine;
  setRunning(true);
  renderRows(list);
  $('script-status').textContent = 'Building…';

  // "Avoid repeats" also avoids the shots already in the reel when appending.
  const chosen = mode === 'append' ? reel.shots.map(({vid, start, end}) => ({vid, start, end})) : [];
  const entries = [];
  const failed = [];
  let stopped = '';
  outer:
  for (let i = 0; i < list.length; i++) {
    const query = list[i];
    const found = [];
    for (let j = 0; j < vids.length; j++) {
      setRow(i, `Searching ${j + 1} of ${plural(vids.length, 'video', 'videos')}…`, 'busy');
      try {
        found.push(...candidates(await predict({vid: vids[j], query, decoder: 'excess'}), vids[j]));
      } catch (err) {
        if (err.message === OFFLINE) { stopped = err.message; break outer; }
        failed.push(`${nameOf(vids[j])}: ${err.message}`);
      }
      if (mine.cancelled) { stopped = 'cancelled'; break outer; }
    }
    found.sort((x, y) => y.score - x.score);
    const {pick, repeat} = avoid ? pickWithoutRepeats(found, chosen, REPEAT_IOU) : {pick: found[0] ?? null, repeat: false};
    if (!pick) {
      setRow(i, 'No match', 'none');
      continue;
    }
    const entry = {line: i, query, pick, repeat, others: found.filter(c => c !== pick)};
    chosen.push(pick);
    entries.push(entry);
    showChosen(i, entry);
  }

  job = null;
  if (stopped) {
    [...$('script-progress').children].forEach((li, i) => {
      if (!li.classList.contains('done') && !li.classList.contains('none')) setRow(i, 'Stopped', 'none');
    });
    $('script-status').textContent = stopped === 'cancelled' ? 'Cancelled. The reel was not changed.' : `${stopped} The reel was not changed.`;
    setRunning(false);
    return;
  }

  const messages = [];
  if (target !== null && entries.length) {
    const before = entries.reduce((sum, e) => sum + (e.pick.end - e.pick.start), 0);
    if (fitTarget(entries, target)) {
      entries.forEach(e => showChosen(e.line, e));
      const after = entries.reduce((sum, e) => sum + (e.pick.end - e.pick.start), 0);
      messages.push(after > target
        ? `Each shot is at least ${MIN_BUDGET} s, so these shots add up to ${time(after)}, over the ${target} s target.`
        : `Shortened from ${time(before)} to ${time(after)} to fit the ${target} s target.`);
    } else {
      messages.push(`The shots add up to ${time(before)}, already within the ${target} s target, so nothing was shortened.`);
    }
  }
  const misses = list.length - entries.length;
  if (misses) messages.push(`${plural(misses, 'line has', 'lines have')} no match.`);
  if (failed.length) messages.push(`${plural(failed.length, 'search', 'searches')} failed and ${failed.length === 1 ? 'was' : 'were'} skipped (${failed[0]}).`);

  if (entries.length) {
    const shots = entries.map(e => ({
      ...fieldsOf(e.pick), query: e.query, origin: 'script', alternates: alternatesFor(e).map(fieldsOf),
    }));
    const previous = reel.shots.map(s => ({...s}));
    reel.replace(mode === 'replace' ? shots : [...reel.shots, ...shots]);
    const videos = new Set(shots.map(s => s.vid)).size;
    const length = shots.reduce((sum, s) => sum + s.end - s.start, 0);
    messages.unshift(`${mode === 'replace' ? 'Built' : 'Added'} ${plural(shots.length, 'shot', 'shots')} from ${plural(videos, 'video', 'videos')} · ${time(length)}.`);
    toast(mode === 'replace' ? 'Reel replaced from script' : `Added ${plural(shots.length, 'shot', 'shots')} from script`,
      {action: 'Undo', onAction: () => reel.replace(previous)});
  } else {
    messages.unshift('No shots were found, so the reel was not changed.');
  }
  $('script-status').textContent = messages.join(' ');
  setRunning(false);
}

// ---- Swap ----------------------------------------------------------------------------

const finite = x => typeof x === 'number' && Number.isFinite(x);
const usable = c => c && state.byVid.has(c.vid) && finite(c.start) && finite(c.end) && c.end > c.start;

function swapRow(candidate, {current = false, index = -1, number}) {
  const li = el('li', `swap-row${current ? ' current' : ''}`);
  const img = el('img', 'swap-thumb');
  img.alt = '';
  img.src = `${state.byVid.get(candidate.vid).thumb}?t=${Math.round((candidate.start + candidate.end) / 2)}`;
  const info = el('div', 'swap-info');
  const title = el('p', 'swap-title');
  title.append(el('strong', '', nameOf(candidate.vid)), el('span', 'time', ` · ${span(candidate.start, candidate.end)} · ${seconds(candidate.start, candidate.end)}`));
  if (current) title.append(el('span', 'badge', 'In reel'));
  const meta = el('p', 'hint swap-meta');
  meta.textContent = finite(candidate.strength) ? `Strength ${Math.round(candidate.strength * 100)}%` : '';
  meta.title = 'Our model’s mean relevance inside this range.';
  if (candidate.weak) meta.append(' ', el('span', 'weak', 'Weak match'));
  info.append(title, meta);
  const actions = el('div', 'swap-actions');
  const label = current ? 'the current shot' : `alternative ${number}`;
  const play = button('button small', 'Play', `Play ${label}, ${nameOf(candidate.vid)} ${span(candidate.start, candidate.end)}`);
  play.addEventListener('click', () => playSwap(candidate));
  actions.append(play);
  if (!current) {
    const use = button('button small accent', 'Use this clip', `Use alternative ${number} for this shot`);
    use.addEventListener('click', () => useAlternate(index));
    actions.append(use);
  }
  li.append(img, info, actions);
  return li;
}

export function openSwap(id, opener) {
  const shot = reel.get(id);
  if (!shot) return;
  const n = reel.indexOf(id) + 1;
  swapping = {id, opener};
  $('swap-title').textContent = `Swap shot ${n}`;
  $('swap-query').textContent = shot.query ? `“${shot.query}”` : '';
  const rows = [swapRow(shot, {current: true})];
  let number = 0;
  shot.alternates.forEach((alt, index) => {
    if (usable(alt)) rows.push(swapRow(alt, {index, number: ++number}));
  });
  $('swap-list').replaceChildren(...rows);
  $('swap-none').hidden = number > 0;
  $('swap-playing').textContent = 'Choose Play to watch a clip here.';
  const player = $('swap-video');
  delete player.dataset.vid;
  player.removeAttribute('src');
  player.load();
  $('swap').showModal();
  ($('swap-list').querySelector('.swap-row:not(.current) button') || $('swap-list').querySelector('button'))?.focus();
}

function playSwap(c) {
  const player = $('swap-video');
  const entry = state.byVid.get(c.vid);
  swapEnd = c.end;
  $('swap-playing').textContent = `Playing ${shotText(c)}`;
  const start = () => {
    player.currentTime = c.start;
    player.play().catch(() => {});
    watchSwap();
  };
  if (player.dataset.vid !== c.vid) {
    player.dataset.vid = c.vid;
    player.src = entry.video;
    player.addEventListener('loadedmetadata', start, {once: true});
  } else {
    start();
  }
}

// Stop the Swap preview at the end of the clip being shown.
function watchSwap() {
  cancelAnimationFrame(swapFrame);
  const player = $('swap-video');
  const tick = () => {
    if (player.paused) return;
    if (player.currentTime >= swapEnd - 0.03) {
      player.pause();
      return;
    }
    swapFrame = requestAnimationFrame(tick);
  };
  swapFrame = requestAnimationFrame(tick);
}

function useAlternate(index) {
  const shot = swapping && reel.get(swapping.id);
  const alt = shot?.alternates[index];
  if (!usable(alt)) return;
  const before = {...shot, alternates: shot.alternates.map(a => ({...a}))};
  // The replaced clip becomes an alternate, so it can be swapped back.
  const alternates = [fieldsOf(shot), ...shot.alternates.filter((_, j) => j !== index)].slice(0, ALTERNATES);
  const duration = state.byVid.get(alt.vid)?.duration;
  const next = fieldsOf(alt);
  if (duration > 0) next.end = Math.min(next.end, duration);
  reel.update(shot.id, {...next, alternates});
  const n = reel.indexOf(shot.id) + 1;
  const opener = swapping.opener;
  $('swap').close();
  if (opener?.isConnected) opener.focus();
  toast(`Swapped shot ${n}`, {action: 'Undo', onAction: () => reel.update(shot.id, before)});
}

// ---- Wiring --------------------------------------------------------------------------

export function initScript() {
  const form = $('script-form');
  form.addEventListener('submit', event => {
    event.preventDefault();
    build();
  });
  form.addEventListener('input', renderForm);
  form.addEventListener('change', renderForm);
  $('script').addEventListener('toggle', renderForm);
  window.addEventListener('hashchange', renderForm);
  $('script-cancel').addEventListener('click', () => {
    if (!job) return;
    job.cancelled = true;
    $('script-cancel').disabled = true;
    $('script-cancel').textContent = 'Cancelling…';
    $('script-status').textContent = 'Cancelling after the current search…';
  });
  $('script-choose').addEventListener('click', () => {
    openedPicker = true;
    openPicker();
  });
  $('picker').addEventListener('close', () => {
    if (openedPicker && selectedSources().length) {
      $('script-source-selected').disabled = false;
      $('script-source-selected').checked = true;
    }
    if (openedPicker && $('script').open) $('script-choose').focus();
    openedPicker = false;
    renderForm();
  });
  $('script-note-text').title = CHOICE_TIP;
  $('swap').addEventListener('close', () => {
    cancelAnimationFrame(swapFrame);
    $('swap-video').pause();
    const opener = swapping?.opener;
    swapping = null;
    if (opener?.isConnected && !$('swap').contains(document.activeElement)) opener.focus();
  });
  $('swap').addEventListener('click', event => { if (event.target === $('swap')) $('swap').close(); });
  // Playing with the player's own controls also stops at the clip's end, unless the
  // user has moved past it.
  $('swap-video').addEventListener('play', () => {
    if ($('swap-video').currentTime < swapEnd - 0.03) watchSwap();
  });
  renderForm();
}

// The current video changed (Search) or the catalog loaded.
export const refreshScript = renderForm;
