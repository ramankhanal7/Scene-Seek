// Page state shared by the views, and the reel store.

export const state = {
  videos: [],          // catalog entries in picker order
  byVid: new Map(),
  settings: {},        // tuned thresholds per method, from /api/videos
  current: null,       // catalog entry of the video on screen
  result: null,        // latest /api/predict answer for the current video
  active: null,        // index of the active match in the method being displayed
  compare: false,      // Compare methods toggle
  busy: false,
  sources: new Set(),  // vids ticked "Use as source" in the picker (script mode, Step 7)
};

export const MAX_SOURCES = 12;

// The "Weak match" label (Step 2f) is shown only if Step 7a keeps the flag. Step 7a
// has not run yet, so it stays off; set this to true if Step 7a keeps it.
export const WEAK_FLAG = false;

// Reel store. Shots follow the reel shape in FRONTEND_TRAILER_PLAN.md section 4.4.
// Step 2 needs add, remove and subscribe; Step 4 adds move, update, replace and
// saving to localStorage.
const listeners = new Set();
const emit = () => listeners.forEach(fn => fn());
const newId = () => `s_${Math.random().toString(16).slice(2, 8)}`;

export const reel = {
  version: 1,
  transition: 'cut',
  fade_seconds: 0.5,
  shots: [],
  add(shot) {
    const added = {...shot, id: newId()};
    this.shots.push(added);
    emit();
    return added;
  },
  remove(id) {
    const i = this.shots.findIndex(s => s.id === id);
    if (i >= 0) { this.shots.splice(i, 1); emit(); }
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
};
