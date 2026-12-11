// Page state shared by the views, and the reel store.

export const state = {
  videos: [],          // catalog entries in picker order
  byVid: new Map(),
  settings: {},        // tuned thresholds per method, from /api/videos
  current: null,       // catalog entry of the video on screen
  result: null,        // latest /api/predict answer for the current video
  compare: false,      // Compare methods toggle
  busy: false,
  sources: new Set(),  // vids ticked "Use as source" in the picker (script mode, Step 7)
};

export const MAX_SOURCES = 12;

// The "Weak match" label (Step 2f) is shown only if Step 7a keeps the flag. It didn't:
// on the 49 held-out clips, correct-video shots passed the threshold 87.8% of the time
// and the best wrong video's 98.0% (results/v2/cross_video.json), so the flag stays off
// and Swap covers wrong picks.
export const WEAK_FLAG = false;

// Reel store (Step 4). Shots follow the reel shape in FRONTEND_TRAILER_PLAN.md
// section 4.4. Every change is saved to localStorage, so a reload keeps the reel.
const STORAGE_KEY = 'sceneSeek.reel.v1';
const VERSION = 1;
const listeners = new Set();
const newId = () => `s_${Math.random().toString(16).slice(2, 8)}`;
const finite = x => typeof x === 'number' && Number.isFinite(x);

function save() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      version: VERSION, transition: reel.transition, fade_seconds: reel.fade_seconds, shots: reel.shots,
    }));
    reel.saved = true;
  } catch (err) {
    console.warn('Scene Seek: could not save the reel.', err);
    reel.saved = false;
  }
}

function changed() {
  save();
  listeners.forEach(fn => fn());
}

// A stored shot with every field of the reel shape, or null if it can't be used.
// End times past the video's end are clamped to it.
function cleanShot(raw, duration) {
  if (!raw || typeof raw !== 'object' || typeof raw.vid !== 'string') return null;
  let {start, end} = raw;
  if (!finite(start) || !finite(end) || start < 0 || end <= start) return null;
  if (duration > 0) {
    if (start >= duration) return null;
    end = Math.min(end, duration);
  }
  return {
    id: typeof raw.id === 'string' && raw.id ? raw.id : newId(),
    vid: raw.vid,
    start, end,
    model_start: finite(raw.model_start) ? raw.model_start : start,
    model_end: finite(raw.model_end) ? raw.model_end : end,
    query: typeof raw.query === 'string' ? raw.query : '',
    method: typeof raw.method === 'string' ? raw.method : 'final',
    rank: finite(raw.rank) ? raw.rank : null,
    strength: finite(raw.strength) ? raw.strength : null,
    peak: finite(raw.peak) ? raw.peak : null,
    weak: raw.weak === true,
    origin: raw.origin === 'script' ? 'script' : 'manual',
    alternates: Array.isArray(raw.alternates) ? raw.alternates : [],
  };
}

export const reel = {
  version: VERSION,
  transition: 'cut',
  fade_seconds: 0.5,
  shots: [],
  saved: true,  // false if the browser refused the last save

  get(id) {
    return this.shots.find(s => s.id === id) || null;
  },
  indexOf(id) {
    return this.shots.findIndex(s => s.id === id);
  },
  // Insert a shot (at the end by default). A shot that comes back through Undo keeps
  // its id.
  add(shot, index = this.shots.length) {
    let id = shot.id;
    while (!id || this.get(id)) id = newId();
    const added = {...shot, id};
    this.shots.splice(Math.min(Math.max(index, 0), this.shots.length), 0, added);
    changed();
    return added;
  },
  // Returns {shot, index} for Undo, or null.
  remove(id) {
    const index = this.indexOf(id);
    if (index < 0) return null;
    const [shot] = this.shots.splice(index, 1);
    changed();
    return {shot, index};
  },
  // Move a shot so it ends up at position `to` (0-based).
  move(id, to) {
    const from = this.indexOf(id);
    const target = Math.min(Math.max(to, 0), this.shots.length - 1);
    if (from < 0 || from === target) return false;
    const [shot] = this.shots.splice(from, 1);
    this.shots.splice(target, 0, shot);
    changed();
    return true;
  },
  update(id, changes) {
    const shot = this.get(id);
    if (!shot) return null;
    Object.assign(shot, changes);
    changed();
    return shot;
  },
  // Replace every shot at once (Clear, Undo, script mode). Shots without an id, or with
  // a repeated one, get a new id.
  replace(shots) {
    const ids = new Set();
    this.shots = shots.map(s => {
      let id = s.id;
      while (!id || ids.has(id)) id = newId();
      ids.add(id);
      return {...s, id};
    });
    changed();
  },
  // Export transition (Step 6): 'cut' or 'fade', and the fade length in seconds.
  setTransition(transition, fadeSeconds = this.fade_seconds) {
    this.transition = transition === 'fade' ? 'fade' : 'cut';
    this.fade_seconds = fadeSeconds;
    changed();
  },
  has(vid, start, end) {
    return this.shots.some(s => s.vid === vid && s.start === start && s.end === end);
  },
  duration() {
    return this.shots.reduce((total, s) => total + (s.end - s.start), 0);
  },
  subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },

  // Restore the saved reel once the catalog is known. Returns what happened, so the UI
  // can say so: {missing, damaged} counts dropped shots; {incompatible} means the saved
  // reel has another version and was left untouched.
  load(byVid) {
    let data = null;
    try {
      data = JSON.parse(localStorage.getItem(STORAGE_KEY));
    } catch (err) {
      console.warn('Scene Seek: the saved reel could not be read.', err);
      return {missing: 0, damaged: 0, incompatible: true};
    }
    if (data == null) return {missing: 0, damaged: 0, incompatible: false};
    if (data.version !== VERSION || !Array.isArray(data.shots)) return {missing: 0, damaged: 0, incompatible: true};
    let missing = 0, damaged = 0;
    const ids = new Set();
    const shots = [];
    for (const raw of data.shots) {
      if (raw && typeof raw.vid === 'string' && !byVid.has(raw.vid)) { missing++; continue; }
      const shot = cleanShot(raw, byVid.get(raw?.vid)?.duration);
      if (!shot) { damaged++; continue; }
      if (ids.has(shot.id)) shot.id = newId();
      ids.add(shot.id);
      shots.push(shot);
    }
    this.transition = data.transition === 'fade' ? 'fade' : 'cut';
    this.fade_seconds = finite(data.fade_seconds) && data.fade_seconds >= 0.1 && data.fade_seconds <= 1 ? data.fade_seconds : 0.5;
    this.shots = shots;
    // Save right away if shots were dropped, so the message isn't repeated on every load.
    if (missing || damaged) save();
    listeners.forEach(fn => fn());
    return {missing, damaged, incompatible: false};
  },
};
