// Time formatting and the 2 s segment grid shared by every view.

export function time(seconds) {
  const whole = Math.max(0, Math.floor(seconds + 1e-6));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

// True for 0.5, 1.5, 2.5, ... (the trim grid's half seconds).
const isHalf = t => Math.abs(t * 2 - Math.round(t * 2)) < 1e-6 && Math.round(t * 2) % 2 !== 0;

// Interval bounds: m:ss, plus ".5" for a bound trimmed onto a half second.
export const stamp = t => (isHalf(t) ? `${time(t)}.5` : time(t));

export const span = (a, b) => `${stamp(a)} – ${stamp(b)}`;

export function seconds(a, b) {
  const length = b - a;
  return `${isHalf(length) ? length.toFixed(1) : Math.round(length)} s`;
}

// Value shown in a trim number field (seconds).
export const fieldValue = t => t.toFixed(1);

// "Edited · start +1.5 s, end −2.0 s", or '' while the range is the model's.
export function editNote(range, model) {
  const parts = [];
  for (const edge of ['start', 'end']) {
    const delta = range[edge] - model[edge];
    if (Math.abs(delta) >= 0.05) parts.push(`${edge} ${delta > 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} s`);
  }
  return parts.length ? `Edited · ${parts.join(', ')}` : '';
}

// Queries count as the same if they differ only in case, extra whitespace or a
// trailing period (used for the true-moment band, Step 3).
export const sameQuery = (a, b) => {
  const norm = s => s.toLowerCase().replace(/\s+/g, ' ').trim().replace(/\.$/, '').trim();
  return norm(a) === norm(b);
};

// Segment edges exactly as aggregate_segments(..., 2) in encoding.py builds them:
// 0, 2, 4, ... (every multiple of 2 below the duration), then the duration itself.
// The server does not send edges, so the client rebuilds them and checks the count.
export function edgesFor(n, duration, step = 2) {
  const edges = [];
  for (let i = 0; i * step < duration; i++) edges.push(i * step);
  edges.push(duration);
  if (edges.length === n + 1) return edges;
  console.warn(`Scene Seek: ${n} scores do not fit the ${step} s grid of a ${duration} s video; using a uniform grid.`);
  return Array.from({length: n + 1}, (_, i) => duration * i / n);
}
