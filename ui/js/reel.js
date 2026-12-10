// Reel summary in the header, the bottom tray of the Search view and the Reel view.
// In Step 2 the tray and the Reel view are stubs over the in-memory reel store; Step 4
// replaces them with the storyboard.
import {seconds, span, time} from './format.js';
import {reel, state} from './state.js';

const $ = id => document.getElementById(id);
const TRAY_THUMBS = 8;
let toastTimer = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

let toastTimeout = 0;

// A short message at the bottom of the page, optionally with one action (e.g. Undo).
// It stays while hovered or focused.
export function toast(message, {action, onAction, timeout = 8000} = {}) {
  const box = $('toast');
  $('toast-text').textContent = message;
  const button = $('toast-action');
  button.hidden = !action;
  button.textContent = action || '';
  button.onclick = () => { hideToast(); onAction?.(); };
  $('toast-separator').hidden = !action;
  $('announce').textContent = action ? `${message}. ${action} is available.` : message;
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

export function addToReel(shot) {
  const added = reel.add(shot);
  toast('Added to reel', {action: 'Undo', onAction: () => reel.remove(added.id)});
  return added;
}

const thumbAt = (shot, t) => `${state.byVid.get(shot.vid)?.thumb || `/thumb/${shot.vid}.jpg`}?t=${Math.round(t)}`;

function summary() {
  const n = reel.shots.length;
  return n ? `${n} ${n === 1 ? 'shot' : 'shots'} · ${time(reel.duration())}` : 'empty';
}

function render() {
  const n = reel.shots.length;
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

  // Reel view (stub): the shots in order.
  $('reel-summary').textContent = n ? summary() : '';
  $('reel-empty').hidden = n > 0;
  $('reel-list').replaceChildren(...reel.shots.map((shot, i) => {
    const li = el('li', 'reel-item');
    li.append(el('span', 'reel-index', String(i + 1)));
    const img = el('img', 'reel-thumb');
    img.src = thumbAt(shot, shot.start);
    img.alt = '';
    li.append(img);
    const text = el('div', 'reel-text');
    const title = el('p', 'reel-title');
    title.append(el('strong', '', state.byVid.get(shot.vid)?.name || shot.vid),
                 el('span', 'time', ` · ${span(shot.start, shot.end)} · ${seconds(shot.start, shot.end)}`));
    const query = el('p', 'reel-query', `“${shot.query}”`);
    query.title = shot.query;
    text.append(title, query);
    li.append(text);
    return li;
  }));
}

export function initReel() {
  const box = $('toast');
  box.addEventListener('pointerenter', () => clearTimeout(toastTimer));
  box.addEventListener('pointerleave', () => { if (!box.contains(document.activeElement)) armToast(); });
  box.addEventListener('focusin', () => clearTimeout(toastTimer));
  box.addEventListener('focusout', () => { if (!box.hidden) armToast(); });
  reel.subscribe(render);
  render();
}
