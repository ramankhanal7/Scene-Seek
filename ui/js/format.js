// Time formatting and the 2 s segment grid shared by every view.

export function time(seconds) {
  const whole = Math.max(0, Math.floor(seconds + 1e-6));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

export const span = (a, b) => `${time(a)} – ${time(b)}`;

export const seconds = (a, b) => `${Math.round(b - a)} s`;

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
