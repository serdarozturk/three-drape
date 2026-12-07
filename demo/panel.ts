/*
 * The widget's controls: a few choices anyone can read, built as plain DOM. Each maker returns the
 * element and a `set` that shows a value without reporting it back, so the demo can keep the
 * controls in step with what it does itself (cut mode switches the animation to idle).
 */
export interface Control<T> {
  element: HTMLElement;
  set(value: T): void;
}

function group(label: string, body: HTMLElement): HTMLElement {
  const element = document.createElement('div');
  element.className = 'control';
  const name = document.createElement('span');
  name.className = 'control-name';
  name.textContent = label;
  element.append(name, body);
  return element;
}

/** One of a few options, as a row of buttons. */
export function choice<T extends string>(label: string, options: T[], value: T, picked: (value: T) => void): Control<T> {
  const row = document.createElement('div');
  row.className = 'segments';
  row.setAttribute('role', 'group');
  row.setAttribute('aria-label', label);
  const buttons = options.map((option) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = option[0].toUpperCase() + option.slice(1);
    button.addEventListener('click', () => {
      set(option);
      picked(option);
    });
    row.appendChild(button);
    return button;
  });
  const set = (now: T) => buttons.forEach((button, index) => button.setAttribute('aria-pressed', String(options[index] === now)));
  set(value);
  return { element: group(label, row), set };
}

/** On or off. */
export function toggle(label: string, value: boolean, changed: (value: boolean) => void): Control<boolean> {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'switch';
  button.setAttribute('role', 'switch');
  button.setAttribute('aria-label', label);
  const set = (now: boolean) => button.setAttribute('aria-checked', String(now));
  button.addEventListener('click', () => {
    const now = button.getAttribute('aria-checked') !== 'true';
    set(now);
    changed(now);
  });
  set(value);
  return { element: group(label, button), set };
}

/** A number on a slider. */
export function slider(label: string, min: number, max: number, value: number, changed: (value: number) => void, onRelease = false): Control<number> {
  const input = document.createElement('input');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = String((max - min) / 20);
  input.value = String(value);
  input.setAttribute('aria-label', label);
  // `onRelease`: report when the handle is let go, for a setting that is costly to apply.
  input.addEventListener(onRelease ? 'change' : 'input', () => changed(Number(input.value)));
  return { element: group(label, input), set: (now) => (input.value = String(now)) };
}

/** One of a few colours, or any other from the system's colour picker (the last, rainbow swatch). */
export function swatches(label: string, colors: string[], value: string, picked: (color: string) => void): Control<string> {
  const row = document.createElement('div');
  row.className = 'swatches';
  const buttons = colors.map((color) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.style.background = color;
    button.setAttribute('aria-label', `${label} ${color}`);
    button.addEventListener('click', () => {
      set(color);
      picked(color);
    });
    row.appendChild(button);
    return button;
  });
  // A label around the colour input: pressing the swatch opens the picker, on a phone as well.
  const custom = document.createElement('label');
  custom.className = 'custom';
  custom.title = 'Pick any colour';
  const input = document.createElement('input');
  input.type = 'color';
  input.setAttribute('aria-label', `${label}: pick any colour`);
  input.addEventListener('input', () => {
    set(input.value);
    picked(input.value);
  });
  custom.appendChild(input);
  row.appendChild(custom);
  const set = (now: string) => {
    buttons.forEach((button, index) => button.setAttribute('aria-pressed', String(colors[index] === now)));
    const own = !colors.includes(now);
    custom.classList.toggle('on', own);
    custom.style.background = own ? now : '';
    input.value = now;
  };
  set(value);
  return { element: group(label, row), set };
}

/** A button that does something; `set` changes its label, `active` marks it as on. */
export function action(label: string, pressed: () => void): Control<string> & { active(on: boolean): void } {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'action';
  button.textContent = label;
  button.addEventListener('click', pressed);
  return {
    element: button,
    set: (now) => (button.textContent = now),
    active: (on) => button.classList.toggle('on', on),
  };
}
