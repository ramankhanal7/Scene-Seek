// Bootstrap: load the catalog, restore the saved reel, wire the views and route between
// #search and #reel.
import {getVideos} from './api.js';
import {initPicker} from './picker.js';
import {initReel, restoreReel} from './reel.js';
import {editShot, initSearch, selectVideo, showError} from './search.js';
import {state} from './state.js';

const $ = id => document.getElementById(id);
const VIEWS = {search: 'view-search', reel: 'view-reel'};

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
  initReel({onOpenInSearch: editShot});
  route();
  try {
    const {settings, videos} = await getVideos();
    if (!videos.length) throw new Error('No sample videos are available. Run setup first.');
    state.settings = settings || {};
    state.videos = pickerOrder(videos);
    state.byVid = new Map(state.videos.map(v => [v.vid, v]));
    // Only now can saved shots be checked against the catalog.
    restoreReel(state.byVid);
    initPicker(selectVideo);
    selectVideo(state.videos[0].vid);
  } catch (err) {
    showError(err.message);
  }
}

init();
