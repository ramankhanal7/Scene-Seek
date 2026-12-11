// Reel summary in the header, the bottom tray of the Search view, and the Reel view's
// storyboard (Step 4): reorder by dragging or with Move buttons, trim with number
// fields, remove, clear, and open a shot in Search to trim it on the timeline.
import {downloadClip} from './exporter.js';
import {seconds, span, time} from './format.js';
import {reel, state} from './state.js';
import {createTrimControls} from './trim.js';

const $ = id => document.getElementById(id);
const SVG_NS = 'http://www.w3.org/2000/svg';
const TRAY_THUMBS = 8;
const EXPORT_LIMIT = 300;  // seconds; the longest reel Step 6's export accepts
const DRAG_TYPE = 'application/x-scene-seek-shot';
export const ICONS = {
  up: 'M8 13V3m-4 4 4-4 4 4',
  down: 'M8 3v10m-4-4 4 4 4-4',
  remove: 'm4 4 8 8m0-8-8 8',
  download: 'M8 2.5v8m-3.5-3.5L8 10.5l3.5-3.5M3 13.5h10',
};
let toastTimer = 0;
let toastTimeout = 0;
let openInSearch = () => {};
let openSwap = () => {};
let dragId = null;          // id of the shot being dragged
const cards = new Map();    // shot id -> storyboard card parts

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function button(className, text) {
  const node = el('button', className, text);
  node.type = 'button';
  return node;
}

export function iconButton(name, title) {
  const node = button('icon-button small');
  node.title = title;
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('d', ICONS[name]);
  svg.append(path);
  node.append(svg);
  return node;
}

const plural = (n, one, many) => (n === 1 ? one : many);

// ---- Toast ---------------------------------------------------------------------------

// A short message at the bottom of the page, optionally with one action (e.g. Undo).
// It stays while hovered or focused.
export function toast(message, {action, onAction, timeout = 8000} = {}) {
  const box = $('toast');
  $('toast-text').textContent = message;
  const actionButton = $('toast-action');
  actionButton.hidden = !action;
  actionButton.textContent = action || '';
  actionButton.onclick = () => { hideToast(); onAction?.(); };
  $('toast-separator').hidden = !action;
  announce(action ? `${message}. ${action} is available.` : message);
  box.hidden = false;
  toastTimeout = timeout;
  armToast();
}

function armToast() {
  clearTimeout(toastTimer);
  toastTimer = setTimeout(hideToast, toastTimeout);
}

function hideToast() {
  clearTimeout(toastTimer);
  $('toast').hidden = true;
}

function announce(message) {
  $('announce').textContent = message;
}

// ---- Reel operations used by other views ---------------------------------------------

export function addToReel(shot) {
  const added = reel.add(shot);
  toast('Added to reel', {action: 'Undo', onAction: () => reel.remove(added.id)});
  return added;
}

// Restore the saved reel once the catalog is loaded, and say what couldn't be restored.
export function restoreReel(byVid) {
  const {missing, damaged, incompatible} = reel.load(byVid);
  const messages = [];
  if (incompatible) messages.push('Your saved reel couldn’t be read, so the reel starts empty.');
  if (missing) {
    messages.push(`${missing} saved ${plural(missing, 'shot was', 'shots were')} removed because ${plural(missing, 'its video is', 'their videos are')} no longer available.`);
  }
  if (damaged) messages.push(`${damaged} saved ${plural(damaged, 'shot was', 'shots were')} damaged and removed.`);
  if (messages.length) toast(messages.join(' '), {timeout: 12000});
}

// Focus a shot's card (after returning from Search).
export function focusShot(id) {
  const parts = cards.get(id);
  if (parts) parts.open.focus();
  else $('reel-title').focus();
}

// Mark the shot the preview is showing (Step 5); null clears the mark.
export function highlightShot(id) {
  for (const [shotId, parts] of cards) parts.li.classList.toggle('playing', shotId === id);
}

// ---- Header, tray and Reel view ------------------------------------------------------

const thumbAt = (shot, t) => `${state.byVid.get(shot.vid)?.thumb || `/thumb/${shot.vid}.jpg`}?t=${Math.round(t)}`;

function summary() {
  const n = reel.shots.length;
  return n ? `${n} ${plural(n, 'shot', 'shots')} · ${time(reel.duration())}` : 'empty';
}

function render() {
  const n = reel.shots.length;
  const total = reel.duration();
  $('nav-reel-meta').textContent = ` · ${summary()}`;

  // Tray: hidden until the first shot is added.
  $('tray').hidden = n === 0;
  $('tray-summary').textContent = summary();
  const thumbs = reel.shots.slice(0, TRAY_THUMBS).map(shot => {
    const li = el('li');
    const img = el('img');
    img.src = thumbAt(shot, shot.start);
    img.alt = '';
    li.append(img);
    return li;
  });
  if (n > TRAY_THUMBS) thumbs.push(el('li', 'tray-more', `+${n - TRAY_THUMBS}`));
  $('tray-thumbs').replaceChildren(...thumbs);

  // Reel view.
  $('reel-summary').textContent = n ? summary() : '';
  $('reel-empty').hidden = n > 0;
  $('reel-help').hidden = n === 0;
  $('clear-reel').disabled = n === 0;
  $('reel-warning').hidden = total <= EXPORT_LIMIT;
  $('reel-warning').textContent = `This reel is ${time(total)} long. Export is limited to ${time(EXPORT_LIMIT)}, so trim or remove shots before exporting.`;
  $('reel-save-error').hidden = reel.saved;
  renderStoryboard();
}

// ---- Storyboard ----------------------------------------------------------------------

// Cards are kept per shot and moved, not rebuilt, so focus and half-typed values survive.
function renderStoryboard() {
  const list = $('storyboard');
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const ids = new Set(reel.shots.map(s => s.id));
  for (const [id, parts] of cards) {
    if (!ids.has(id)) {
      parts.li.remove();
      cards.delete(id);
    }
  }
  reel.shots.forEach((shot, i) => {
    let parts = cards.get(shot.id);
    if (!parts) {
      parts = buildCard(shot.id);
      cards.set(shot.id, parts);
    }
    updateCard(parts, shot, i);
    if (list.children[i] !== parts.li) list.insertBefore(parts.li, list.children[i] || null);
  });
  // Moving a card in the page drops its focus; put it back (on the other Move button if
  // this one is now disabled).
  if (focused?.isConnected && document.activeElement !== focused) {
    const parts = [...cards.values()].find(p => p.li.contains(focused));
    const target = focused.disabled && parts ? (focused === parts.up ? parts.down : parts.up) : focused;
    if (!target.disabled) target.focus();
  }
}

function buildCard(id) {
  const li = el('li', 'story-card');
  li.dataset.id = id;
  const grip = el('span', 'grip');
  grip.draggable = true;
  grip.title = 'Drag to reorder';
  grip.setAttribute('aria-hidden', 'true');
  const index = el('span', 'story-index');
  const thumb = el('img', 'story-thumb');
  thumb.alt = '';
  const body = el('div', 'story-body');
  const title = el('p', 'story-title');
  const name = el('strong');
  const when = el('span', 'time');
  const weak = el('span', 'weak', 'Weak match');
  weak.title = 'No part of this shot reached the relevance level tuned for the model. The moment may not be in this video.';
  title.append(name, when, weak);
  const query = el('p', 'story-query');
  const trim = createTrimControls({onChange: next => reel.update(id, next)});
  body.append(title, query, trim.root);

  const actions = el('div', 'story-actions');
  // Swap (Step 7): script-built shots can be replaced with one of their alternates.
  const swap = button('button small accent', 'Swap');
  swap.addEventListener('click', () => openSwap(id, swap));
  const open = button('button small', 'Open in Search');
  open.addEventListener('click', () => openInSearch(id));
  const download = iconButton('download', 'Download clip');
  download.addEventListener('click', () => {
    const shot = reel.get(id);
    if (shot) downloadClip(shot, download);
  });
  const up = iconButton('up', 'Move up');
  up.addEventListener('click', () => moveBy(id, -1));
  const down = iconButton('down', 'Move down');
  down.addEventListener('click', () => moveBy(id, 1));
  const remove = iconButton('remove', 'Remove');
  remove.addEventListener('click', () => removeShot(id));
  actions.append(swap, open, download, up, down, remove);
  li.append(grip, index, thumb, body, actions);

  grip.addEventListener('dragstart', event => {
    dragId = id;
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData(DRAG_TYPE, id);
    const r = li.getBoundingClientRect();
    event.dataTransfer.setDragImage(li, event.clientX - r.left, event.clientY - r.top);
    // Fade the card after the browser has taken the drag image (unless the drag already ended).
    requestAnimationFrame(() => { if (dragId === id) li.classList.add('dragging'); });
  });
  grip.addEventListener('dragend', () => {
    dragId = null;
    li.classList.remove('dragging');
    clearDropLine();
  });
  return {li, index, thumb, name, when, weak, query, trim, swap, open, download, up, down, remove};
}

function updateCard(parts, shot, i) {
  const n = i + 1;
  const entry = state.byVid.get(shot.vid);
  parts.index.textContent = String(n);
  const src = thumbAt(shot, shot.start);
  if (!parts.thumb.src.endsWith(src)) parts.thumb.src = src;
  parts.name.textContent = entry?.name || shot.vid;
  parts.name.title = shot.vid;
  parts.when.textContent = ` · ${span(shot.start, shot.end)} · ${seconds(shot.start, shot.end)}`;
  parts.weak.hidden = !shot.weak;
  parts.query.hidden = !shot.query;
  parts.query.textContent = `“${shot.query}”`;
  parts.query.title = shot.query;
  parts.trim.update(shot, {duration: entry?.duration || 0, name: `shot ${n}`});
  parts.swap.hidden = !(shot.origin === 'script' && shot.alternates.length > 0);
  parts.swap.setAttribute('aria-label', `Swap shot ${n} for another clip`);
  parts.open.setAttribute('aria-label', `Open shot ${n} in Search to trim it on the timeline`);
  parts.download.setAttribute('aria-label', `Download shot ${n} as an MP4`);
  parts.up.setAttribute('aria-label', `Move shot ${n} up`);
  parts.down.setAttribute('aria-label', `Move shot ${n} down`);
  parts.remove.setAttribute('aria-label', `Remove shot ${n}`);
  parts.up.disabled = i === 0;
  parts.down.disabled = i === reel.shots.length - 1;
}

function moveBy(id, delta) {
  const to = reel.indexOf(id) + delta;
  if (reel.move(id, to)) announce(`Shot moved to position ${reel.indexOf(id) + 1} of ${reel.shots.length}.`);
}

function removeShot(id) {
  const removed = reel.remove(id);
  if (!removed) return;
  // Keep focus nearby: the next card's Remove button, else the previous one's.
  const neighbour = reel.shots[removed.index] || reel.shots[removed.index - 1];
  if (neighbour) cards.get(neighbour.id).remove.focus();
  else $('reel-title').focus();
  toast(`Removed shot ${removed.index + 1}`, {action: 'Undo', onAction: () => reel.add(removed.shot, removed.index)});
}

function clearReel() {
  const before = reel.shots.map(s => ({...s}));
  if (!before.length) return;
  reel.replace([]);
  $('reel-title').focus();
  toast('Reel cleared', {action: 'Undo', onAction: () => reel.replace(before)});
}

// Drag and drop: the drop line sits before the card the pointer is above the middle of.
function dropIndex(y) {
  const items = [...$('storyboard').children];
  const i = items.findIndex(li => {
    const r = li.getBoundingClientRect();
    return y < r.top + r.height / 2;
  });
  return i < 0 ? items.length : i;
}

function clearDropLine() {
  for (const li of $('storyboard').children) li.classList.remove('drop-before', 'drop-after');
}

function showDropLine(to) {
  clearDropLine();
  const from = reel.indexOf(dragId);
  if (to === from || to === from + 1) return;  // dropping here changes nothing
  const items = $('storyboard').children;
  if (to < items.length) items[to].classList.add('drop-before');
  else items[items.length - 1]?.classList.add('drop-after');
}

function initDragAndDrop() {
  const list = $('storyboard');
  list.addEventListener('dragover', event => {
    if (!dragId) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'move';
    showDropLine(dropIndex(event.clientY));
  });
  list.addEventListener('dragleave', event => {
    if (!list.contains(event.relatedTarget)) clearDropLine();
  });
  list.addEventListener('drop', event => {
    if (!dragId) return;
    event.preventDefault();
    const id = dragId;
    const from = reel.indexOf(id);
    const to = dropIndex(event.clientY);
    clearDropLine();
    if (reel.move(id, to > from ? to - 1 : to)) {
      announce(`Shot moved to position ${reel.indexOf(id) + 1} of ${reel.shots.length}.`);
    }
  });
}

// ---- Wiring --------------------------------------------------------------------------

export function initReel({onOpenInSearch, onSwap} = {}) {
  if (onOpenInSearch) openInSearch = onOpenInSearch;
  if (onSwap) openSwap = onSwap;
  const box = $('toast');
  box.addEventListener('pointerenter', () => clearTimeout(toastTimer));
  box.addEventListener('pointerleave', () => { if (!box.contains(document.activeElement)) armToast(); });
  box.addEventListener('focusin', () => clearTimeout(toastTimer));
  box.addEventListener('focusout', () => { if (!box.hidden) armToast(); });
  $('clear-reel').addEventListener('click', clearReel);
  initDragAndDrop();
  reel.subscribe(render);
  render();
}
