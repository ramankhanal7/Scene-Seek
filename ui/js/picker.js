// Video picker (Step 2b): a <dialog> grid of every video with thumbnails, a filter,
// a "Held-out only" switch and "Use as source" checkboxes for script mode (Step 7).
import {time} from './format.js';
import {MAX_SOURCES, state} from './state.js';

const $ = id => document.getElementById(id);
const dialog = $('picker');
const grid = $('picker-grid');
const filter = $('picker-filter');
const heldoutOnly = $('heldout-only');
let tiles = [];
let roving = null;
let choose = () => {};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

const badgeFor = entry => (entry.source === 'mine' ? ['Your video', 'mine'] : entry.heldout ? ['Held-out', 'heldout'] : null);
const descriptionOf = entry => entry.examples.map(e => e.query).join(' · ');

function buildTile(entry) {
  const li = el('li', 'tile');
  const main = el('button', 'tile-main');
  main.type = 'button';
  main.tabIndex = -1;
  main.title = entry.vid;
  const frame = el('span', 'tile-thumb');
  const img = el('img');
  img.src = entry.thumb;
  img.alt = '';
  img.loading = 'lazy';
  img.decoding = 'async';
  img.width = 320;
  img.height = 180;
  frame.append(img);
  const name = el('span', 'tile-name');
  name.append(el('strong', '', entry.name));
  if (entry.duration) name.append(el('span', 'time', ` · ${time(entry.duration)}`));
  const badge = badgeFor(entry);
  if (badge) name.append(el('span', `badge ${badge[1]}`, badge[0]));
  main.append(frame, name);
  const description = descriptionOf(entry);
  if (description) main.append(el('span', 'tile-desc', description));
  main.addEventListener('click', () => select(entry.vid));

  const source = el('label', 'tile-source');
  const box = el('input');
  box.type = 'checkbox';
  box.tabIndex = -1;
  box.addEventListener('change', () => toggleSource(entry.vid, box));
  source.append(box, document.createTextNode('Use as source'));
  li.append(main, source);
  return {entry, li, main, box, text: `${entry.name} ${description} ${entry.vid}`.toLowerCase()};
}

function select(vid) {
  dialog.close();
  if (vid !== state.current?.vid) choose(vid);
}

function toggleSource(vid, box) {
  if (box.checked && state.sources.size >= MAX_SOURCES) {
    box.checked = false;
    renderCount(`You can use up to ${MAX_SOURCES} sources.`);
    return;
  }
  if (box.checked) state.sources.add(vid);
  else state.sources.delete(vid);
  renderCount();
}

function renderCount(message) {
  const n = state.sources.size;
  $('source-count').textContent = message || `${n} ${n === 1 ? 'source' : 'sources'} selected for script mode (up to ${MAX_SOURCES})`;
}

function visibleTiles() {
  return tiles.filter(t => !t.li.hidden);
}

function applyFilter() {
  const words = filter.value.toLowerCase().split(/\s+/).filter(Boolean);
  for (const t of tiles) {
    t.li.hidden = (heldoutOnly.checked && !t.entry.heldout) || !words.every(w => t.text.includes(w));
  }
  const visible = visibleTiles();
  $('picker-none').hidden = visible.length > 0;
  if (!visible.includes(roving)) setRoving(visible[0] || null);
}

// One tab stop for the grid: the "roving" tile's button and checkbox are tabbable,
// every other tile is reached with the arrow keys.
function setRoving(tile) {
  if (roving) { roving.main.tabIndex = -1; roving.box.tabIndex = -1; }
  roving = tile;
  if (roving) { roving.main.tabIndex = 0; roving.box.tabIndex = 0; }
}

// Scroll only the grid (scrollIntoView and focus() would also scroll the page behind
// the dialog).
function reveal(tile, center = false) {
  const top = tile.li.offsetTop, bottom = top + tile.li.offsetHeight;
  if (center) grid.scrollTop = top - (grid.clientHeight - tile.li.offsetHeight) / 2;
  else if (top < grid.scrollTop) grid.scrollTop = top - 14;
  else if (bottom > grid.scrollTop + grid.clientHeight) grid.scrollTop = bottom - grid.clientHeight + 14;
}

function columns(visible) {
  const top = visible[0]?.li.offsetTop;
  let n = 0;
  while (n < visible.length && visible[n].li.offsetTop === top) n++;
  return Math.max(n, 1);
}

function onKeydown(event) {
  const li = event.target.closest('.tile');
  if (!li) return;
  const visible = visibleTiles();
  const i = visible.findIndex(t => t.li === li);
  const cols = columns(visible);
  const moves = {ArrowRight: i + 1, ArrowLeft: i - 1, ArrowDown: i + cols, ArrowUp: i - cols, Home: 0, End: visible.length - 1};
  if (i < 0 || !Object.hasOwn(moves, event.key)) return;
  event.preventDefault();
  const next = visible[Math.min(Math.max(moves[event.key], 0), visible.length - 1)];
  setRoving(next);
  (event.target === tiles.find(t => t.li === li)?.box ? next.box : next.main).focus({preventScroll: true});
  reveal(next);
}

export function initPicker(onChoose) {
  choose = onChoose;
  tiles = state.videos.map(buildTile);
  grid.replaceChildren(...tiles.map(t => t.li));
  grid.addEventListener('keydown', onKeydown);
  grid.addEventListener('focusin', event => {
    const tile = tiles.find(t => t.li.contains(event.target));
    if (tile && tile !== roving) setRoving(tile);
  });
  filter.addEventListener('input', applyFilter);
  heldoutOnly.addEventListener('change', applyFilter);
  // A click on the backdrop (the dialog element itself, outside its content) closes it.
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  renderCount();
}

export function openPicker() {
  filter.value = '';
  for (const t of tiles) {
    const current = t.entry.vid === state.current?.vid;
    t.li.classList.toggle('current', current);
    if (current) t.main.setAttribute('aria-current', 'true');
    else t.main.removeAttribute('aria-current');
    t.box.checked = state.sources.has(t.entry.vid);
  }
  applyFilter();
  renderCount();
  dialog.showModal();
  const start = visibleTiles().find(t => t.entry.vid === state.current?.vid) || visibleTiles()[0];
  if (start) {
    setRoving(start);
    start.main.focus({preventScroll: true});
    reveal(start, true);
  } else {
    filter.focus();
  }
}
