// Fetch wrappers for the local server, a stale-response guard and a predict cache.

const OFFLINE = 'Could not reach the local server. Restart it and try again.';

async function request(url, options) {
  try {
    return await fetch(url, options);
  } catch (_) {
    throw new Error(OFFLINE);
  }
}

// {settings, videos} from /api/videos.
export async function getVideos() {
  let response;
  try {
    response = await request('/api/videos');
  } catch (_) {
    response = null;
  }
  if (!response || !response.ok) throw new Error('Could not load the videos. Restart the server and reload.');
  return response.json();
}

// Answers are cached for the session by (vid, query, decoder); the model is deterministic.
const predictions = new Map();

export async function predict({vid, query, decoder}) {
  const key = JSON.stringify([vid, query.trim(), decoder]);
  if (predictions.has(key)) return predictions.get(key);
  const response = await request('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({vid, query, decoder}),
  });
  let data = null;
  try { data = await response.json(); } catch (_) { /* reported below */ }
  if (!response.ok || !data) throw new Error(data?.error || 'Prediction failed. Please try again.');
  predictions.set(key, data);
  return data;
}

// POST /api/export: {shots: [{vid, start, end}], transition, fade_seconds} -> {id, url,
// duration, width, height, bytes, elapsed_seconds}. Errors carry the server's message.
export async function exportReel(body) {
  const response = await request('/api/export', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  let data = null;
  try { data = await response.json(); } catch (_) { /* reported below */ }
  if (!response.ok || !data) throw new Error(data?.error || 'The export failed. Please try again.');
  return data;
}

// Stale-response guard: every call numbers itself, and only the latest call's answer
// (or error) gets through. Earlier calls resolve to STALE. cancel() makes the call in
// flight stale too, e.g. when the user switches video.
export const STALE = Symbol('stale');

export function latestOnly(fn) {
  let latest = 0;
  const run = async (...args) => {
    const mine = ++latest;
    try {
      const value = await fn(...args);
      return mine === latest ? value : STALE;
    } catch (err) {
      if (mine !== latest) return STALE;
      throw err;
    }
  };
  run.cancel = () => { latest++; };
  return run;
}
