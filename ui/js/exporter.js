// Export panel (Step 6): choose Cut or Fade through black, export the reel as one MP4,
// watch it inline and download it. Also the single-clip download used by match cards
// and storyboard cards.
import {exportReel} from './api.js';
import {time} from './format.js';
import {reel, state} from './state.js';

const $ = id => document.getElementById(id);
const LIMIT = 300;  // seconds; the server refuses longer reels
let busy = false;
let ticker = 0;
let exported = null;  // signature of the reel when the shown export was made
let notify = () => {};
let showShot = () => {};

// What an export depends on: the shots' sources and times, and the transition.
const signature = () => JSON.stringify([
  reel.transition, reel.transition === 'fade' ? reel.fade_seconds : null,
  reel.shots.map(s => [s.vid, s.start, s.end]),
]);

// Same rule as the server: 16:9, height = tallest source clamped to [360, 720], even.
function outputSize() {
  const heights = reel.shots.map(s => state.byVid.get(s.vid)?.height).filter(h => h > 0);
  if (!heights.length) return null;
  let height = Math.min(Math.max(Math.max(...heights), 360), 720);
  height -= height % 2;
  return `${2 * Math.round(height * 8 / 9)}×${height}`;
}

function megabytes(bytes) {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function render() {
  const n = reel.shots.length;
  const total = reel.duration();
  for (const radio of document.querySelectorAll('input[name="transition"]')) radio.checked = radio.value === reel.transition;
  $('fade-length').hidden = reel.transition !== 'fade';
  $('fade-seconds').value = String(reel.fade_seconds);
  const size = outputSize();
  let summary = 'Add shots to the reel to export it.';
  if (n) summary = `${n} ${n === 1 ? 'shot' : 'shots'} · ${time(total)}${size ? ` · ${size}` : ''}`;
  $('export-summary').textContent = summary;
  $('export-limit').hidden = total <= LIMIT;
  const weak = reel.shots.filter(s => s.weak);
  $('export-weak').hidden = weak.length === 0;
  $('export-weak-text').textContent = `${weak.length} ${weak.length === 1 ? 'shot is a weak match' : 'shots are weak matches'}.`;
  $('export-run').disabled = busy || n === 0 || total > LIMIT;
  $('export-stale').hidden = exported == null || exported === signature();
}

function setStatus(message, working = false) {
  $('export-status').textContent = message;
  $('export-status').classList.toggle('busy', working);
}

async function runExport() {
  if (busy || !reel.shots.length) return;
  busy = true;
  const made = signature();
  const started = performance.now();
  $('export-error').hidden = true;
  $('export-run-label').textContent = 'Exporting…';
  setStatus('Exporting… 0 s', true);
  ticker = setInterval(() => setStatus(`Exporting… ${Math.floor((performance.now() - started) / 1000)} s`, true), 1000);
  render();
  try {
    const data = await exportReel({
      shots: reel.shots.map(({vid, start, end}) => ({vid, start, end})),
      transition: reel.transition, fade_seconds: reel.fade_seconds,
    });
    exported = made;
    $('export-video').src = data.url;
    $('export-download').href = `${data.url}?download=1`;
    // Rounded, not truncated: the file is a frame or so shorter or longer than the reel.
    // Round to 0.1 s before formatting like the summary line, so a 138.5 s reel reads 2:18
    // in both places even though the file measures 138.53 s (or 30.97 s for a 31 s reel).
    $('export-size').textContent = `${megabytes(data.bytes)} · ${time(Math.round(data.duration * 10) / 10)} · ${data.width}×${data.height}`;
    $('export-result').hidden = false;
    setStatus(`Exported in ${data.elapsed_seconds.toFixed(1)} s.`);
    busy = false;
    render();
    $('export-download').focus();
  } catch (err) {
    setStatus('');
    $('export-error').textContent = err.message || 'The export failed. Please try again.';
    $('export-error').hidden = false;
    busy = false;
    render();
    $('export-run').focus();
  } finally {
    clearInterval(ticker);
    $('export-run-label').textContent = 'Export MP4';
  }
}

// Download one range as its own MP4 (cuts only): the same export endpoint with one shot,
// then the download starts by itself. The button shows a spinner meanwhile.
export async function downloadClip({vid, start, end}, button) {
  if (button.getAttribute('aria-busy') === 'true') return;
  button.setAttribute('aria-busy', 'true');
  button.classList.add('busy');
  try {
    const data = await exportReel({shots: [{vid, start, end}], transition: 'cut', fade_seconds: 0.5});
    const link = document.createElement('a');
    link.href = `${data.url}?download=1`;
    link.download = '';
    document.body.append(link);
    link.click();
    link.remove();
  } catch (err) {
    notify(err.message || 'The clip could not be downloaded. Please try again.');
  } finally {
    button.removeAttribute('aria-busy');
    button.classList.remove('busy');
  }
}

export function initExporter({onNotify, onShowShot, onResultPlay} = {}) {
  if (onNotify) notify = onNotify;
  if (onShowShot) showShot = onShowShot;
  for (const radio of document.querySelectorAll('input[name="transition"]')) {
    radio.addEventListener('change', () => { if (radio.checked) reel.setTransition(radio.value, reel.fade_seconds); });
  }
  $('fade-seconds').addEventListener('change', event => reel.setTransition('fade', Number(event.target.value)));
  $('export-run').addEventListener('click', runExport);
  $('export-weak-show').addEventListener('click', () => {
    const first = reel.shots.find(s => s.weak);
    if (first) showShot(first.id);
  });
  $('export-video').addEventListener('play', () => onResultPlay?.());
  reel.subscribe(render);
  render();
}
