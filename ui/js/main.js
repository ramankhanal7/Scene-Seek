// Bootstrap: load the catalog, restore the saved reel, wire the views and route between
// #search and #reel.
import {getVideos} from './api.js';
import {initExporter} from './exporter.js';
import {initPicker} from './picker.js';
import {hidePreview, initPreview, pausePreview, showPreview} from './preview.js';
import {focusShot, highlightShot, initReel, restoreReel, toast} from './reel.js';
import {initScript, openSwap, refreshScript} from './script.js';
import {editShot, initSearch, selectVideo, showError} from './search.js';
import {state} from './state.js';

const $ = id => document.getElementById(id);
const VIEWS = {search: 'view-search', reel: 'view-reel'};
let previewOnOpen = false;  // the tray's Preview button: start playback once the Reel view shows

// Picker order: your own videos, then held-out clips, then the rest in catalog order.
function pickerOrder(videos) {
  const group = v => (v.source === 'mine' ? 0 : v.heldout ? 1 : 2);
  return videos.map((v, i) => [v, i]).sort((x, y) => group(x[0]) - group(y[0]) || x[1] - y[1]).map(([v]) => v);
}

function route() {
  const view = location.hash === '#reel' ? 'reel' : 'search';
  for (const [name, id] of Object.entries(VIEWS)) $(id).hidden = name !== view;
  for (const name of Object.keys(VIEWS)) {
    const link = $(`nav-${name}`);
    if (name === view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (view === 'reel') {
    showPreview({play: previewOnOpen});
  } else {
    hidePreview();
    $('export-video').pause();
  }
  previewOnOpen = false;
  if (view !== 'search') $('video').pause();
  document.title = view === 'reel' ? 'Reel · Scene Seek' : 'Scene Seek';
  return view;
}

window.addEventListener('hashchange', () => {
  const view = route();
  // If focus was inside the view that just closed, move it to the new view's heading.
  const focused = document.activeElement;
  if (!focused || focused === document.body || focused.closest('[hidden]')) $(`${view}-title`).focus();
});

async function init() {
  initSearch();
  initReel({onOpenInSearch: editShot, onSwap: openSwap});
  initScript();
  initPreview({onShotChange: highlightShot});
  initExporter({onNotify: message => toast(message), onShowShot: focusShot, onResultPlay: pausePreview});
  $('tray-preview').addEventListener('click', () => { previewOnOpen = true; });
  route();
  try {
    const {settings, videos} = await getVideos();
    state.settings = settings || {};
    state.videos = pickerOrder(videos);
    state.byVid = new Map(state.videos.map(v => [v.vid, v]));
    // Only now can saved shots be checked against the catalog.
    restoreReel(state.byVid);
    initPicker(selectVideo);
    // Start on the first sample clip (held-out first), not on one of your own videos.
    if (state.videos.length) {
      selectVideo((state.videos.find(v => v.source !== 'mine') || state.videos[0]).vid);
    } else {
      // Empty library: the picker's "Add your video" tile is the way in.
      $('cv-name').textContent = 'No videos yet';
      $('playing').textContent = 'Add a video to begin';
      $('change-video').disabled = false;
    }
    refreshScript();
  } catch (err) {
    showError(err.message);
  }
}

init();
