// Start and end number fields with ±0.5 s buttons, shared by the active match card
// (Step 3) and the storyboard cards (Step 4). Values snap to 0.5 s, stay at least 1 s
// apart and stay inside the video (moveEdge in lib/intervals.js).
import {editNote, fieldValue} from './format.js';
import {moveEdge, TRIM_STEP} from './lib/intervals.js';

const BIG_STEP = 2;  // seconds per Shift+arrow, as on the timeline handles
let uid = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

// onChange({start, end}) runs for every committed change. With onReset, the controls
// also have a Reset button, shown while the range differs from the model's.
export function createTrimControls({onChange, onReset = null}) {
  const root = el('div', 'trim');
  let range = {start: 0, end: 0}, model = null, duration = 0, name = '';
  const parts = {};

  const commit = (edge, t) => {
    const next = moveEdge(range, edge, t, duration);
    parts[edge].input.value = fieldValue(next[edge]);
    if (next.start !== range.start || next.end !== range.end) onChange(next);
  };

  for (const edge of ['start', 'end']) {
    const id = `trim-${++uid}`;
    const group = el('div', 'trim-field');
    const label = el('label', 'trim-label', edge === 'start' ? 'Start' : 'End');
    label.htmlFor = id;
    const stepper = el('span', 'stepper');
    const minus = el('button', 'step', '−');
    minus.type = 'button';
    const input = el('input');
    input.type = 'number';
    input.id = id;
    input.step = String(TRIM_STEP);
    input.min = '0';
    input.inputMode = 'decimal';
    const plus = el('button', 'step', '+');
    plus.type = 'button';
    stepper.append(minus, input, el('span', 'unit', 's'), plus);
    group.append(label, stepper);
    root.append(group);
    parts[edge] = {input, minus, plus};

    minus.addEventListener('click', () => commit(edge, range[edge] - TRIM_STEP));
    plus.addEventListener('click', () => commit(edge, range[edge] + TRIM_STEP));
    input.addEventListener('change', () => {
      const value = Number.parseFloat(input.value);
      if (Number.isFinite(value)) commit(edge, value);
      else input.value = fieldValue(range[edge]);
    });
    // Arrow keys step like the timeline handles (the native spinner is hidden).
    input.addEventListener('keydown', event => {
      const sign = {ArrowUp: 1, ArrowDown: -1}[event.key];
      if (!sign) return;
      event.preventDefault();
      commit(edge, range[edge] + sign * (event.shiftKey ? BIG_STEP : TRIM_STEP));
    });
  }

  let reset = null;
  if (onReset) {
    reset = el('button', 'text-button trim-reset', 'Reset');
    reset.type = 'button';
    reset.addEventListener('click', () => {
      // Reset hides itself, so keep focus in the controls.
      parts.start.input.focus();
      onReset();
    });
    root.append(reset);
  }

  function labels() {
    for (const edge of ['start', 'end']) {
      const word = edge === 'start' ? 'Start' : 'End';
      parts[edge].input.setAttribute('aria-label', `${word} of ${name}, in seconds`);
      parts[edge].minus.setAttribute('aria-label', `${word} of ${name} 0.5 s earlier`);
      parts[edge].plus.setAttribute('aria-label', `${word} of ${name} 0.5 s later`);
    }
    if (reset) reset.setAttribute('aria-label', `Reset ${name} to the model’s interval`);
  }

  return {
    root,
    // range {start, end}; model {start, end} (for the note and Reset); duration of the
    // video (0 if unknown); name such as "match 1" for the accessible labels.
    update(next, options = {}) {
      range = {start: next.start, end: next.end};
      if (options.model) model = options.model;
      if (options.duration !== undefined) duration = options.duration || 0;
      if (options.name !== undefined && options.name !== name) {
        name = options.name;
        labels();
      }
      for (const edge of ['start', 'end']) parts[edge].input.value = fieldValue(range[edge]);
      parts.start.input.max = String(Math.max(range.end - 1, 0));
      parts.end.input.min = String(range.start + 1);
      if (duration) parts.end.input.max = String(duration);
      if (reset && model) reset.hidden = !editNote(range, model);
    },
  };
}
