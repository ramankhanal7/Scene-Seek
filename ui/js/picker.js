// Video picker (Step 2b): a <dialog> grid of every video with thumbnails, a filter,
// a "Held-out only" switch and "Use as source" checkboxes for script mode (Step 7).
// The first tile adds your own video by upload (Step 8b); it is also a drop zone.
import {UPLOAD_LIMIT, UPLOAD_TYPES, uploadVideo} from './api.js';
import {time} from './format.js';
import {toast} from './reel.js';
import {MAX_SOURCES, state} from './state.js';

const $ = id => document.getElementById(id);
const dialog = $('picker');
const grid = $('picker-grid');
const filter = $('picker-filter');
const heldoutOnly = $('heldout-only');
let tiles = [];
let roving = null;
let choose = () => {};
let add = null;          // parts of the "Add your video" tile
let uploading = false;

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

// ---- Your own videos (Step 8b) ------------------------------------------------------

const SVG_NS = 'http://www.w3.org/2000/svg';
const megabytes = bytes => `${Math.round(bytes / (1024 * 1024))} MB`;

function buildAddTile() {
  const li = el('li', 'tile add-tile');
  const main = el('button', 'add-main');
  main.type = 'button';
  main.setAttribute('aria-describedby', 'add-hint add-status');
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('d', 'M12 5v14M5 12h14');
  svg.append(path);
  const hint = el('span', 'add-hint', 'Choose a file or drop it here. MP4, MOV, M4V, MKV or WebM, up to 300 MB and 10 minutes.');
  hint.id = 'add-hint';
  const status = el('span', 'add-status');
  status.id = 'add-status';
  status.setAttribute('aria-live', 'polite');
  const progress = el('span', 'add-progress');
  progress.hidden = true;
  const bar = el('i');
  progress.append(bar);
  main.append(svg, el('span', 'add-title', 'Add your video'), hint, status, progress);
  main.addEventListener('click', () => $('upload-input').click());
  li.append(main);
  return {li, main, status, progress, bar};
}

function setUploadStatus(text, {error = false, fraction = null} = {}) {
  add.status.textContent = text;
  add.status.classList.toggle('error', error);
  add.progress.hidden = fraction === null;
  if (fraction !== null) add.bar.style.width = `${Math.round(fraction * 100)}%`;
}

// The Content-Type to send, or an error message. Checked here so an unusable file is
// rejected before any bytes are sent.
function checkFile(file) {
  const ext = (file.name.match(/\.[^.]+$/)?.[0] || '').toLowerCase();
  const type = UPLOAD_TYPES[ext] || (Object.values(UPLOAD_TYPES).includes(file.type) ? file.type : null);
  if (!type) return {error: `“${file.name}” isn’t a video this demo can use. Choose an MP4, MOV, M4V, MKV or WebM file.`};
  if (file.size === 0) return {error: `“${file.name}” is empty.`};
  if (file.size > UPLOAD_LIMIT) return {error: `“${file.name}” is ${megabytes(file.size)}. Videos can be at most 300 MB.`};
  return {type};
}

async function startUpload(file) {
  if (uploading || !file) return;
  const {type, error} = checkFile(file);
  if (error) {
    setUploadStatus(error, {error: true});
    return;
  }
  uploading = true;
  add.main.disabled = true;
  setUploadStatus('Uploading 0%', {fraction: 0});
  try {
    const entry = await uploadVideo(file, type, {
      onProgress: f => setUploadStatus(`Uploading ${Math.floor(f * 100)}%`, {fraction: f}),
      onSent: () => setUploadStatus('Converting…'),
    });
    addVideo(entry);
    setUploadStatus('');
    if (dialog.open) {
      select(entry.vid);
      toast(`“${entry.name}” is ready. It is indexed the first time you search it.`);
    } else {
      toast(`“${entry.name}” is ready. Find it under Change video.`);
    }
  } catch (err) {
    setUploadStatus(err.message, {error: true});
  } finally {
    uploading = false;
    add.main.disabled = false;
  }
}

// Add a new video to the catalog and the grid (after your other videos). A video that
// is already there (the same file uploaded again) is left as it is.
function addVideo(entry) {
  if (state.byVid.has(entry.vid)) return;
  const at = state.videos.filter(v => v.source === 'mine').length;
  state.videos.splice(at, 0, entry);
  state.byVid.set(entry.vid, entry);
  const tile = buildTile(entry);
  tiles.splice(at, 0, tile);
  grid.insertBefore(tile.li, tiles[at + 1]?.li || null);
  applyFilter();
}

function initUpload() {
  add = buildAddTile();
  const input = $('upload-input');
  input.addEventListener('change', () => {
    const file = input.files[0];
    input.value = '';
    startUpload(file);
  });
  const hasFiles = event => [...(event.dataTransfer?.types || [])].includes('Files');
  dialog.addEventListener('dragover', event => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = uploading ? 'none' : 'copy';
    dialog.classList.add('dropping');
  });
  dialog.addEventListener('dragleave', event => {
    if (!dialog.contains(event.relatedTarget)) dialog.classList.remove('dropping');
  });
  dialog.addEventListener('drop', event => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dialog.classList.remove('dropping');
    startUpload(event.dataTransfer.files[0]);
  });
}

// ---- Choosing ------------------------------------------------------------------------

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
  $('picker-none').hidden = visible.length > 0 || !tiles.length;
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

// Grid columns, from the layout itself (the Add tile takes the first cell, so counting
// the tiles in the first row would be one short).
function columns() {
  return Math.max(getComputedStyle(grid).gridTemplateColumns.split(' ').filter(Boolean).length, 1);
}

function onKeydown(event) {
  const li = event.target.closest('.tile');
  if (!li) return;
  const visible = visibleTiles();
  const i = visible.findIndex(t => t.li === li);
  const cols = columns();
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
  initUpload();
  grid.replaceChildren(add.li, ...tiles.map(t => t.li));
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
