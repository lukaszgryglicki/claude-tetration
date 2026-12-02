'use strict';

// The page is a form that works without this script: sending it asks the
// server for the page again, which then has the result in it. With the
// script the page stays where it is: the fields follow the choices at once,
// the result is taken out of the page that the server answers with, and a
// calculation that takes longer is asked for again until it has ended.

// The numbers of each function, in the order of the command line: two, or
// the three of a logarithmic zeration.
const numbers = {
  tet: ['base', 'height'],
  ate: ['base', 'value'],
  ssrt: ['value', 'height'],
  pen: ['base', 'height'],
  plog: ['base', 'value'],
  proot: ['value', 'height'],
  lzer: ['x', 'y', 'base'],
  lzinv: ['x', 'y', 'base'],
};
const labels = {
  base: 'base b',
  height: 'height h',
  value: 'value z',
  x: 'first operand x',
  y: 'second operand y',
};
const examples = {
  tet: { base: '2', height: '0.5' },
  ate: { base: '2', value: '65536' },
  ssrt: { value: '16', height: '3' },
  pen: { base: '2', height: '0.5' },
  plog: { base: '2', value: '65536' },
  proot: { value: '4', height: '2' },
  lzer: { x: '2', y: '3', base: 'e' },
  lzinv: { x: '3', y: '2', base: 'e' },
};

// What was typed, for each function and each kind of arguments, so that
// switching keeps it.
const typed = {};

// The two parts of the page, tet and symbolic-math: where the result of
// each stands, its button and its status, and the number of the calculation
// that it shows. One that takes longer is asked for again until its result
// is there, or until another is started.
const tet = { result: 'result', button: 'calculate', status: 'status', title: 'result-title', error: 'error', latest: 0 };
const sm = { result: 'sm-result', button: 'sm-calculate', status: 'sm-status', title: 'sm-title', error: 'sm-error', latest: 0 };

const byId = (id) => document.getElementById(id);
const checked = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const fields = () => Array.from(byId('arguments').querySelectorAll('input'));

function names(func, count) {
  const whole = numbers[func];
  return count === '2' ? whole : whole.flatMap((number) => [`${number}_re`, `${number}_im`]);
}

function initial(func, name) {
  if (name.endsWith('_im')) return '0';
  return examples[func][name.replace('_re', '')];
}

function remember() {
  for (const input of fields()) typed[input.dataset.key] = input.value;
}

// The fields of the chosen function and kind of arguments, as the server
// writes them into the page.
function showArguments() {
  const func = checked('func');
  const box = byId('arguments');
  box.replaceChildren();
  for (const name of names(func, checked('numbers'))) {
    const key = `${func}.${name}`;
    const row = document.createElement('div');
    row.className = 'row';
    const label = document.createElement('label');
    label.htmlFor = name;
    const number = name.replace(/_(re|im)$/, '');
    const part = name.endsWith('_re') ? ', real part' : name.endsWith('_im') ? ', imaginary part' : '';
    label.textContent = `${labels[number]}${part}`;
    const input = document.createElement('input');
    input.type = 'text';
    input.id = name;
    input.name = name;
    input.dataset.key = key;
    input.value = key in typed ? typed[key] : initial(func, name);
    input.spellcheck = false;
    input.autocomplete = 'off';
    input.autocapitalize = 'off';
    row.append(label, input);
    box.append(row);
    // Below the field of a number, or below the second of its two parts:
    // what the number may be, from the list of the page.
    const source = name.endsWith('_re')
      ? null
      : document.querySelector(`#domains [data-for="${func}.${number}"] span`);
    if (source) {
      const hint = document.createElement('p');
      hint.className = 'hint domain';
      hint.textContent = source.textContent;
      box.append(hint);
    }
  }
}

// The address of the page for what the form says: what the browser asks
// for when it sends the form, with every value escaped in full.
function address() {
  const parts = [
    'format=html',
    `prec=${encodeURIComponent(byId('prec').value.trim())}`,
    `func=${checked('func')}`,
    `numbers=${checked('numbers')}`,
  ];
  for (const input of fields()) parts.push(`${input.name}=${encodeURIComponent(input.value)}`);
  return `/?${parts.join('&')}`;
}

// The address of the page for what the form of symbolic-math says.
function smAddress() {
  const parts = [
    'format=html',
    `expr=${encodeURIComponent(byId('expr').value)}`,
    `digits=${encodeURIComponent(byId('digits').value.trim())}`,
    `mode=${checked('mode')}`,
    `domain=${checked('domain')}`,
  ];
  return `/sm?${parts.join('&')}`;
}

// Says why there is no page to take a result from.
function fail(part, message) {
  const title = document.createElement('h2');
  title.id = part.title;
  title.textContent = 'No result';
  const error = document.createElement('p');
  error.id = part.error;
  error.className = 'error';
  error.textContent = message;
  const result = byId(part.result);
  delete result.dataset.running;
  result.replaceChildren(title, error);
}

// Asks for the page at `target` and shows its result in the part. With
// `stop` the page is asked to stop the calculation of the form: the address
// that is shown stays the one of the form, without the request to stop.
async function calculate(part, target, stop) {
  const button = byId(part.button);
  const status = byId(part.status);
  part.latest += 1;
  const mine = part.latest;
  // The address says what the page shows, as it does without the script.
  window.history.replaceState(null, '', target);
  if (stop) target += '&stop=1';
  const started = Date.now();
  const tick = () => {
    const doing = stop ? 'stopping' : 'calculating';
    status.textContent = `${doing}… ${((Date.now() - started) / 1000).toFixed(1)} s`;
  };
  button.disabled = true;
  tick();
  const timer = setInterval(tick, 100);
  const free = () => {
    clearInterval(timer);
    status.textContent = '';
    button.disabled = false;
  };
  try {
    for (;;) {
      const response = await fetch(target, { headers: { Accept: 'text/html' } });
      const page = new DOMParser().parseFromString(await response.text(), 'text/html');
      if (mine !== part.latest) return;
      const result = page.getElementById(part.result);
      if (!result) {
        fail(part, `the server answered with status ${response.status} and no result`);
        break;
      }
      byId(part.result).replaceWith(document.adoptNode(result));
      const again = Number(result.dataset.running);
      if (!again) break;
      // The calculation continues on the server. The page is free for
      // another one, and asks for this one again until that is started.
      free();
      await new Promise((resolve) => { setTimeout(resolve, again * 1000); });
      if (mine !== part.latest) return;
    }
  } catch (error) {
    if (mine === part.latest) fail(part, `the server could not be reached: ${error.message}`);
  } finally {
    clearInterval(timer);
    if (mine === part.latest) free();
  }
}

function calculateTet(stop) {
  remember();
  calculate(tet, address(), stop);
}

// Whether the button `Stop` sent the form. The button says so itself when
// it is clicked: an older browser does not name it in the event of the form.
let stopPressed = false;
for (const id of ['stop', 'sm-stop']) {
  byId(id).addEventListener('click', () => { stopPressed = true; });
}
const stops = (event) => {
  const stop = stopPressed || Boolean(event.submitter && event.submitter.name === 'stop');
  stopPressed = false;
  return stop;
};

for (const radio of document.querySelectorAll('input[name="func"], input[name="numbers"]')) {
  radio.addEventListener('change', () => {
    remember();
    showArguments();
  });
}
byId('form').addEventListener('submit', (event) => {
  event.preventDefault();
  calculateTet(stops(event));
});
byId('sm-form').addEventListener('submit', (event) => {
  event.preventDefault();
  calculate(sm, smAddress(), stops(event));
});
// Ctrl+Enter (Cmd+Enter) in the field of the inputs sends them.
byId('expr').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    calculate(sm, smAddress());
  }
});
// An example is a link to the page with its result: here its inputs go
// into the form, and the page stays.
for (const example of document.querySelectorAll('a.example')) {
  example.addEventListener('click', (event) => {
    const inputs = new URL(example.href).searchParams.get('expr');
    if (inputs === null) return;
    event.preventDefault();
    byId('expr').value = inputs;
    calculate(sm, smAddress());
  });
}
// All the examples of the help are a page of their own in a frame. A click
// on a line there fills the form too, with the options of the line, and
// the page stays.
const frame = byId('sm-all-frame');
if (frame) {
  const choices = { mode: ['both', 'numeric', 'exact'], domain: ['complex', 'real', 'quaternion'] };
  const listen = () => {
    const list = frame.contentDocument;
    if (!list || list.listened) return;
    list.listened = true;
    list.addEventListener('click', (event) => {
      const example = event.target.closest('a.example');
      if (!example) return;
      const asked = new URL(example.href).searchParams;
      if (asked.get('expr') === null) return;
      event.preventDefault();
      byId('expr').value = asked.get('expr');
      byId('digits').value = asked.get('digits') || '';
      for (const [name, known] of Object.entries(choices)) {
        const value = known.includes(asked.get(name)) ? asked.get(name) : known[0];
        document.querySelector(`input[name="${name}"][value="${value}"]`).checked = true;
      }
      calculate(sm, smAddress());
      byId('sm-result').scrollIntoView({ block: 'nearest' });
    });
  };
  frame.addEventListener('load', listen);
  listen();
}
// A browser may keep the choices of a page that it loads again, and not
// the fields that the server wrote for them.
if (fields().map((input) => input.name).join() !== names(checked('func'), checked('numbers')).join()) {
  showArguments();
}
remember();
// The server made this page for a calculation that still runs: from here
// on the script asks for it.
if (byId('result').dataset.running) calculateTet();
if (byId('sm-result').dataset.running) calculate(sm, smAddress());
