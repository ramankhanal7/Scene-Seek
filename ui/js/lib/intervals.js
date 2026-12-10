// Pure interval helpers shared by the views. No DOM code here, so this file can be
// tested on its own. Intervals are [start, end] in seconds; `edges` has one more entry
// than `scores` (see edgesFor in format.js).

export function iou(a, b) {
  const overlap = Math.max(0, Math.min(a[1], b[1]) - Math.max(a[0], b[0]));
  const union = (a[1] - a[0]) + (b[1] - b[0]) - overlap;
  return union > 0 ? overlap / union : 0;
}

// Min–max scaling within one video, so curves read as "relative to this video".
export function normalize(scores) {
  let lo = Infinity, hi = -Infinity;
  for (const s of scores) { lo = Math.min(lo, s); hi = Math.max(hi, s); }
  const range = hi - lo;
  return scores.map(s => (range > 0 ? (s - lo) / range : 0));
}

// Length-weighted mean of the segments overlapping [a, b].
export function meanScore(scores, edges, a, b) {
  let total = 0, weight = 0;
  for (let i = 0; i < scores.length; i++) {
    const w = Math.min(b, edges[i + 1]) - Math.max(a, edges[i]);
    if (w > 0) { total += scores[i] * w; weight += w; }
  }
  return weight > 0 ? total / weight : 0;
}

// Highest segment overlapping [a, b].
export function peakScore(scores, edges, a, b) {
  let peak = -Infinity;
  for (let i = 0; i < scores.length; i++) {
    if (Math.min(b, edges[i + 1]) - Math.max(a, edges[i]) > 0) peak = Math.max(peak, scores[i]);
  }
  return peak === -Infinity ? 0 : peak;
}

// Trimming (Steps 3 and 4). Every trim control snaps to TRIM_STEP and keeps a shot at
// least TRIM_MIN long, inside [0, duration].
export const TRIM_STEP = 0.5;
export const TRIM_MIN = 1;

export const snap = (t, step = TRIM_STEP) => Math.round(t / step) * step;

// Move one edge of {start, end} to time t. The other edge never moves. An unknown
// duration (null or 0) only drops the upper clamp.
export function moveEdge(range, edge, t, duration) {
  const limit = duration > 0 ? duration : Infinity;
  if (edge === 'start') {
    return {start: Math.max(0, Math.min(snap(t), range.end - TRIM_MIN)), end: range.end};
  }
  return {start: range.start, end: Math.min(limit, Math.max(snap(t), range.start + TRIM_MIN))};
}
