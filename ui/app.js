'use strict';
const $ = id => document.getElementById(id);
const video = $('video');
const tabs = [...document.querySelectorAll('[role=tab]')];
let examples = [], current, result = null, method = 'final', stopAt = null, busy = false;
const time = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const span = (a, b) => `${time(a)} – ${time(b)}`;
const playIcon = '<svg viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="11"/><path d="m11 9 8 5-8 5Z"/></svg>';
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
function clearResults() { result = null; $('output').hidden = true; $('empty').hidden = false; $('empty').textContent = 'Run a description to see predicted moments here.'; $('timing').textContent = ''; }
function choose() {
  current = examples.find(e => e.vid === $('example').value);
  video.pause(); stopAt = null;
  video.src = `${current.video}#t=0.1`;
  $('example-note').textContent = `${examples.length} sample videos · choose any clip`;
  $('duration').textContent = '';
  $('playing').textContent = 'Ready to play';
  clearResults(); error('');
}
function setBusy(value) {
  busy = value;
  ['run', 'example', 'query', 'decoder', 'reset'].forEach(id => $(id).disabled = value);
  $('run').querySelector('span').textContent = value ? 'Finding moments…' : 'Find moments';
  $('result-panel').setAttribute('aria-busy', String(value));
}
async function play(a, b, label) {
  try {
    video.currentTime = a; stopAt = b;
    $('playing').textContent = `${label} · ${span(a, b)}`;
    await video.play();
  } catch (_) { error('Playback could not start. Use the video’s play button to try again.'); }
}
video.addEventListener('timeupdate', () => { if (stopAt !== null && video.currentTime >= stopAt) { video.pause(); stopAt = null; } });
video.addEventListener('seeking', () => { if (stopAt !== null && video.currentTime > stopAt) stopAt = null; });
video.addEventListener('loadedmetadata', () => { current.duration = video.duration; $('duration').textContent = `${time(video.duration)} video`; });
video.addEventListener('error', () => error('This video could not load. Check that setup completed, then reload the page.'));
function track(id, windows, label) {
  $(id).replaceChildren();
  windows.forEach(([a, b], i) => {
    const button = document.createElement('button'); button.className = 'interval';
    button.style.left = `${100 * a / current.duration}%`; button.style.width = `${100 * (b - a) / current.duration}%`;
    button.title = `${label} ${i + 1}: ${span(a, b)}`; button.setAttribute('aria-label', `Play ${button.title}`);
    button.addEventListener('click', () => play(a, b, label)); $(id).append(button);
  });
}
function render() {
  tabs.forEach(t => { const active = t.dataset.method === method; t.setAttribute('aria-selected', String(active)); t.tabIndex = active ? 0 : -1; });
  $('result-panel').setAttribute('aria-labelledby', `tab-${method}`);
  if (!result) return;
  const r = result.results.find(r => r.id === method);
  if (!r) { $('empty').hidden = false; $('output').hidden = true; $('empty').textContent = (result.notes && result.notes[0]) || 'This method is not available on this machine.'; return; }
  $('empty').hidden = true; $('output').hidden = false;
  $('method-name').textContent = r.label;
  $('axis-end').textContent = time(current.duration);
  track('pred-track', r.predictions, 'Predicted interval');
  $('result-note').textContent = !r.predictions.length ? 'No segments passed the threshold. Try excess-mass intervals or compare with CLIP.' : `${r.predictions.length} ranked ${r.predictions.length === 1 ? 'match' : 'matches'} · ${r.decoder_label}${r.decoder === 'fixed' ? ` (${r.window.toFixed(0)} s)` : ''}. Select a match to play just that interval.${r.id === 'old_tcn' ? ' Decoder settings for the old model are borrowed, not tuned for it.' : ''}`;
  $('candidates').replaceChildren();
  r.predictions.forEach(([a, b], i) => {
    const button = document.createElement('button'); button.className = 'candidate';
    button.innerHTML = `<span class="rank">${i + 1}</span>${playIcon}<strong class="time">${span(a, b)}</strong><span>${(b - a).toFixed(0)} sec · Play</span>`;
    button.setAttribute('aria-label', `Play match ${i + 1}, ${span(a, b)}`);
    button.addEventListener('click', () => play(a, b, `Match ${i + 1}`)); $('candidates').append(button);
  });
}
tabs.forEach((tab, i) => {
  tab.onclick = () => { method = tab.dataset.method; render(); };
  tab.onkeydown = event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault(); const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (i + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
    tabs[next].focus(); tabs[next].click();
  };
});
$('example').addEventListener('change', choose);
$('query').addEventListener('input', () => { clearResults(); });
$('reset').onclick = () => { $('query').value = ''; clearResults(); error(''); $('query').focus(); };
$('decoder').onchange = () => { clearResults(); };
$('search-form').onsubmit = async event => {
  event.preventDefault(); if (busy) return;
  error(''); clearResults(); setBusy(true);
  try {
    const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({vid: current.vid, query: $('query').value, decoder: $('decoder').value})});
    const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Prediction failed. Please try again.');
    result = data; current.duration = data.duration; render(); $('timing').textContent = `${data.elapsed_seconds.toFixed(2)}s`;
  } catch (err) { error(err.message || 'Could not reach the local server. Restart it and try again.'); }
  finally { setBusy(false); }
};
async function init() {
  try {
    const response = await fetch('/api/videos'); if (!response.ok) throw new Error('Could not load the videos. Restart the server and reload.');
    examples = (await response.json()).videos; if (!examples.length) throw new Error('No sample videos are available. Run setup first.');
    $('example').replaceChildren(...examples.map((e, i) => { const option = document.createElement('option'); option.value = e.vid; option.textContent = `${String(i + 1).padStart(3, '0')} · ${e.name}`; return option; }));
    setBusy(false); choose();
  } catch (err) { error(err.message); }
}
init();
