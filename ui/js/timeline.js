// Relevance timeline (Steps 2d and 3). The full version draws one method's scores as an
// area chart with the predicted intervals as bands, a playhead, click/drag seeking,
// keyboard seeking and a hover frame. It also draws the selected range with two trim
// handles, and the annotated true moment above the curve. The compact version is one
// Compare row: a small curve and bands that play when clicked.
import {span, stamp, time} from './format.js';
import {moveEdge, normalize, TRIM_STEP} from './lib/intervals.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const HOVER_DELAY = 120;  // ms the pointer must rest before a hover frame is requested
const TICK = 30;          // seconds between axis labels
const BIG_STEP = 2;       // seconds a handle moves with Shift+arrow
const TRUTH_LABEL = 'Annotated moment (QVHighlights)';

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

export function createTimeline(root, {compact = false, label = '', onSeek = () => {}, onPick = () => {}, onTrim = () => {}} = {}) {
  const plot = el('div', 'tl-plot');
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'tl-svg');
  svg.setAttribute('aria-hidden', 'true');
  const area = document.createElementNS(SVG_NS, 'path');
  area.setAttribute('class', 'tl-area');
  const line = document.createElementNS(SVG_NS, 'path');
  line.setAttribute('class', 'tl-line');
  svg.append(area, line);
  const bands = el('div', 'tl-bands');
  const playhead = el('div', 'tl-playhead');
  const empty = el('p', 'tl-empty');
  plot.append(svg, bands, playhead, empty);
  root.classList.add('tl', compact ? 'tl-compact' : 'tl-full');
  root.replaceChildren(plot);

  const model = {vid: null, thumb: null, duration: 0, scores: null, edges: null, predictions: [],
                 active: null, time: 0, emptyText: '', selection: null, truth: []};
  let axis = null, hover = null, hoverImg = null, hoverText = null, truth = null, selection = null;
  const handles = {};
  if (!compact) {
    truth = el('div', 'tl-truth');
    truth.hidden = true;
    root.prepend(truth);
    axis = el('div', 'tl-axis');
    axis.setAttribute('aria-hidden', 'true');
    root.append(axis);
    selection = el('div', 'tl-selection');
    selection.hidden = true;
    for (const edge of ['start', 'end']) {
      const handle = el('div', `tl-handle ${edge}`);
      handle.hidden = true;
      handle.tabIndex = 0;
      handle.setAttribute('role', 'slider');
      handle.setAttribute('aria-orientation', 'horizontal');
      handles[edge] = handle;
    }
    hover = el('div', 'tl-hover');
    hover.hidden = true;
    hoverImg = el('img');
    hoverImg.alt = '';
    hoverImg.hidden = true;
    hoverText = el('span');
    hover.append(hoverImg, hoverText);
    plot.append(selection, handles.start, handles.end, hover);
    plot.tabIndex = 0;
    plot.setAttribute('role', 'slider');
    plot.setAttribute('aria-label', label || 'Video position');
    plot.setAttribute('aria-valuemin', '0');
  }

  function draw() {
    const w = plot.clientWidth, h = plot.clientHeight, d = model.duration;
    if (!w || !h) return;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    const has = Boolean(model.scores && model.scores.length && d > 0);
    empty.hidden = has || !model.emptyText || Boolean(model.selection);
    empty.textContent = model.emptyText;
    if (has) {
      const v = normalize(model.scores), e = model.edges;
      const top = compact ? 3 : 26, bottom = 2;  // the full view keeps room for rank chips
      const y = s => (h - bottom) - s * (h - bottom - top);
      const points = v.map((s, i) => [((e[i] + e[i + 1]) / 2) / d * w, y(s)]);
      points.unshift([0, points[0][1]]);
      points.push([w, points[points.length - 1][1]]);
      const path = points.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)} ${py.toFixed(1)}`).join('');
      line.setAttribute('d', path);
      area.setAttribute('d', `${path}L${w} ${h}L0 ${h}Z`);
    } else {
      line.removeAttribute('d');
      area.removeAttribute('d');
    }
    drawBands(w);
    if (!compact) {
      drawSelection();
      drawTruth();
      drawAxis();
    }
    lastAria = -1;
    setTime(model.time);
  }

  function drawBands(w) {
    const d = model.duration;
    const nodes = [];
    const placed = [];
    // Redrawing replaces the chips; keep keyboard focus on the same one.
    const focused = bands.contains(document.activeElement) ? document.activeElement.dataset.index : null;
    // Narrower bands stack on top, so a band inside a wider one can still be clicked.
    const widthOrder = model.predictions.map(([a, b], i) => [b - a, i]).sort((x, y) => y[0] - x[0]).map(([, i]) => i);
    model.predictions.forEach(([a, b], i) => {
      if (!d) return;
      const left = `${100 * a / d}%`, width = `${100 * (b - a) / d}%`;
      const active = i === model.active;
      if (compact) {
        const band = el('button', `tl-band tl-band-button${active ? ' active' : ''}`, String(i + 1));
        band.type = 'button';
        band.dataset.index = String(i);
        band.style.left = left;
        band.style.width = width;
        band.style.zIndex = String(1 + widthOrder.indexOf(i));
        band.setAttribute('aria-label', `Play ${label} match ${i + 1}, ${span(a, b)}`);
        band.title = `${label} · match ${i + 1} · ${span(a, b)}`;
        band.addEventListener('click', () => onPick(i));
        nodes.push(band);
        return;
      }
      // The active match's band is drawn by the selection (with its trim handles).
      if (!(active && model.selection)) {
        const band = el('div', `tl-band${active ? ' active' : ''}`);
        band.style.left = left;
        band.style.width = width;
        nodes.push(band);
      }
      // Rank chips sit at the band's start; a chip that would collide moves down a row.
      const x = Math.min(a / d * w, w - 24);
      let row = 0;
      while (placed.some(p => p.row === row && Math.abs(p.x - x) < 26)) row++;
      placed.push({x, row});
      const chip = el('button', `tl-chip${active ? ' active' : ''}`, String(i + 1));
      chip.type = 'button';
      chip.dataset.index = String(i);
      chip.style.left = `${x}px`;
      chip.style.top = `${3 + row * 21}px`;
      chip.setAttribute('aria-label', `Play match ${i + 1}, ${span(a, b)}`);
      chip.title = `Match ${i + 1} · ${span(a, b)}`;
      chip.addEventListener('pointerdown', event => event.stopPropagation());  // no seek
      chip.addEventListener('click', () => onPick(i));
      nodes.push(chip);
    });
    bands.replaceChildren(...nodes);
    if (focused != null) bands.querySelector(`[data-index="${focused}"]`)?.focus({preventScroll: true});
  }

  // The selected range (the active match, or a reel shot being edited) with its handles.
  function drawSelection() {
    const sel = model.selection, d = model.duration;
    const show = Boolean(sel && d);
    selection.hidden = !show;
    handles.start.hidden = !show;
    handles.end.hidden = !show;
    if (!show) return;
    selection.style.left = `${100 * sel.start / d}%`;
    selection.style.width = `${100 * (sel.end - sel.start) / d}%`;
    for (const edge of ['start', 'end']) {
      const handle = handles[edge];
      const value = sel[edge];
      handle.style.left = `${100 * value / d}%`;
      handle.setAttribute('aria-label', `${edge === 'start' ? 'Start' : 'End'} of ${sel.name}`);
      handle.setAttribute('aria-valuemin', String(edge === 'start' ? 0 : Math.min(sel.start + 1, d)));
      handle.setAttribute('aria-valuemax', String(edge === 'start' ? Math.max(sel.end - 1, 0) : d));
      handle.setAttribute('aria-valuenow', String(value));
      handle.setAttribute('aria-valuetext', stamp(value));
      handle.title = `Drag to trim · ${stamp(value)}`;
    }
  }

  function drawTruth() {
    const d = model.duration;
    truth.hidden = !(model.truth.length && d);
    if (truth.hidden) return;
    truth.replaceChildren(...model.truth.map(([a, b]) => {
      const band = el('span', 'tl-truth-band');
      band.style.left = `${100 * Math.max(a, 0) / d}%`;
      band.style.width = `${100 * (Math.min(b, d) - Math.max(a, 0)) / d}%`;
      band.title = `${TRUTH_LABEL} · ${span(a, b)}`;
      return band;
    }));
  }

  function drawAxis() {
    const d = model.duration;
    const ticks = [];
    for (let t = 0; d && t <= d + 1e-6; t += TICK) {
      const tick = el('span', '', time(t));
      const pct = 100 * t / d;
      tick.style.left = `${pct}%`;
      if (t === 0) tick.className = 'start';
      else if (pct > 96) tick.className = 'end';
      ticks.push(tick);
    }
    axis.replaceChildren(...ticks);
  }

  let lastAria = -1;
  let resetHover = () => {};
  function setTime(t) {
    model.time = t;
    const d = model.duration;
    playhead.hidden = !d;
    if (!d) return;
    playhead.style.left = `${100 * Math.min(Math.max(t / d, 0), 1)}%`;
    if (!compact && Math.floor(t) !== lastAria) {
      lastAria = Math.floor(t);
      plot.setAttribute('aria-valuenow', String(lastAria));
      plot.setAttribute('aria-valuetext', `${time(t)} of ${time(d)}`);
    }
  }

  if (!compact) {
    const timeAt = clientX => {
      const r = plot.getBoundingClientRect();
      return Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * model.duration;
    };
    let dragging = false, pending = null, frame = 0;
    const seek = t => {
      setTime(t);
      pending = t;
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; onSeek(pending); });
    };
    plot.addEventListener('pointerdown', event => {
      if (!model.duration || event.button !== 0) return;
      dragging = true;
      plot.setPointerCapture(event.pointerId);
      seek(timeAt(event.clientX));
      showHover(timeAt(event.clientX));
    });
    plot.addEventListener('pointermove', event => {
      if (!model.duration) return;
      if (dragging) seek(timeAt(event.clientX));
      showHover(timeAt(event.clientX));
    });
    const stop = event => {
      dragging = false;
      if (plot.hasPointerCapture(event.pointerId)) plot.releasePointerCapture(event.pointerId);
      if (event.pointerType !== 'mouse') hideHover();
    };
    plot.addEventListener('pointerup', stop);
    plot.addEventListener('pointercancel', stop);
    plot.addEventListener('pointerleave', () => { if (!dragging) hideHover(); });
    plot.addEventListener('keydown', event => {
      if (!model.duration || event.target !== plot) return;
      const step = event.shiftKey ? 1 : 5;
      const moves = {ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step, PageDown: -30, PageUp: 30};
      let t;
      if (Object.hasOwn(moves, event.key)) t = model.time + moves[event.key];
      else if (event.key === 'Home') t = 0;
      else if (event.key === 'End') t = model.duration;
      else return;
      event.preventDefault();
      seek(Math.min(Math.max(t, 0), model.duration));
    });

    // Trim handles: drag (snapping to 0.5 s), or arrow keys (0.5 s; 2 s with Shift).
    const trimTo = (edge, t) => {
      const sel = model.selection;
      if (!sel) return;
      const next = moveEdge(sel, edge, t, model.duration);
      if (next.start !== sel.start || next.end !== sel.end) onTrim(next, edge);
    };
    let grab = null;  // {edge, offset} while a handle is dragged
    for (const edge of ['start', 'end']) {
      const handle = handles[edge];
      handle.addEventListener('pointerdown', event => {
        if (event.button !== 0 || !model.selection) return;
        event.stopPropagation();  // no seek
        handle.focus({preventScroll: true});
        handle.setPointerCapture(event.pointerId);
        // Keep the grab point under the pointer, so the handle doesn't jump on the first move.
        grab = {edge, offset: timeAt(event.clientX) - model.selection[edge]};
        handle.classList.add('dragging');
        showHover(model.selection[edge], true);
      });
      handle.addEventListener('pointermove', event => {
        if (grab?.edge !== edge) return;
        event.stopPropagation();
        trimTo(edge, timeAt(event.clientX) - grab.offset);
        if (model.selection) showHover(model.selection[edge], true);
      });
      const release = event => {
        if (grab?.edge !== edge) return;
        grab = null;
        handle.classList.remove('dragging');
        if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
        if (event.pointerType !== 'mouse') hideHover();
      };
      handle.addEventListener('pointerup', release);
      handle.addEventListener('pointercancel', release);
      handle.addEventListener('keydown', event => {
        if (!model.selection) return;
        const step = event.shiftKey ? BIG_STEP : TRIM_STEP;
        const moves = {ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step};
        if (!Object.hasOwn(moves, event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        trimTo(edge, model.selection[edge] + moves[event.key]);
      });
    }

    let hoverTimer = 0, hoverKey = null;
    // Hover label and frame at time t. Trim handles show the exact (snapped) time.
    function showHover(t, exact = false) {
      const r = plot.getBoundingClientRect();
      hover.hidden = false;
      hover.style.left = `${Math.min(Math.max(t / model.duration * r.width, 86), r.width - 86)}px`;
      hoverText.textContent = exact ? stamp(t) : time(t);
      const key = Math.round(t / 2) * 2;  // frames every 2 s keep the thumbnail cache small
      clearTimeout(hoverTimer);
      if (key === hoverKey || !model.thumb) return;
      hoverTimer = setTimeout(() => {
        hoverKey = key;
        hoverImg.src = `${model.thumb}?t=${key}`;
      }, HOVER_DELAY);
    }
    function hideHover() {
      clearTimeout(hoverTimer);
      hover.hidden = true;
    }
    hoverImg.addEventListener('load', () => { hoverImg.hidden = false; });
    hoverImg.addEventListener('error', () => { hoverImg.hidden = true; });
    resetHover = () => { hideHover(); hoverKey = null; hoverImg.hidden = true; hoverImg.removeAttribute('src'); };
  }

  const observer = new ResizeObserver(() => draw());
  observer.observe(plot);

  return {
    setVideo(vid, thumb, duration) {
      Object.assign(model, {vid, thumb, duration: duration || 0, scores: null, edges: null, predictions: [],
                            active: null, time: 0, selection: null, truth: []});
      if (!compact) {
        resetHover();
        plot.setAttribute('aria-valuemax', String(Math.floor(model.duration)));
      }
      draw();
    },
    setDuration(duration) {
      model.duration = duration || 0;
      if (!compact) plot.setAttribute('aria-valuemax', String(Math.floor(model.duration)));
      draw();
    },
    setData({scores, edges, duration, predictions}) {
      Object.assign(model, {scores, edges, duration, predictions, active: null});
      if (!compact) plot.setAttribute('aria-valuemax', String(Math.floor(duration)));
      draw();
    },
    clearData(emptyText = '') {
      Object.assign(model, {scores: null, edges: null, predictions: [], active: null, emptyText, truth: []});
      draw();
    },
    setEmptyText(text) {
      model.emptyText = text;
      draw();
    },
    // Current (possibly trimmed) ranges of the matches, as [start, end] pairs.
    setPredictions(predictions) {
      model.predictions = predictions;
      drawBands(plot.clientWidth);
    },
    setActive(index) {
      model.active = index;
      drawBands(plot.clientWidth);
    },
    // {start, end, name} gets trim handles; null removes them. Full timeline only.
    setSelection(range) {
      if (compact) return;
      model.selection = range ? {...range} : null;
      empty.hidden = Boolean(model.scores && model.scores.length) || !model.emptyText || Boolean(model.selection);
      drawSelection();
      drawBands(plot.clientWidth);
    },
    // Annotated windows ([[start, end], ...]) drawn above the curve. Full timeline only.
    setTruth(windows) {
      if (compact) return;
      model.truth = windows || [];
      drawTruth();
    },
    setColor(color) {
      root.style.setProperty('--method', color);
    },
    setTime,
    destroy() {
      observer.disconnect();
    },
  };
}
