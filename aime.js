'use strict';
/* aime/index.json lists the tests: [{ "id": "1", "title": "..." }, ...]
   aime/<id>.json holds one: { "questions": [{ "q": html, "a": 0-999, "s": html }, ...x15] }
   Question and solution HTML may contain LaTeX in $...$ or \[...\]. */

const PART_MS = 90 * 60000, BREAK_MS = 10 * 60000;
const PARTS = { part1: [1, 3, 5, 7, 9, 11, 13, 15], part2: [2, 4, 6, 8, 10, 12, 14] };
const $ = id => document.getElementById(id);
const main = $('main');

let tests = [], test = null, state = null;

// ---------- Saved progress ----------
// Deadlines are absolute times, so a reload neither pauses nor resets the clock.
const keyOf = id => 'aime.' + id;
const memory = {};
function load(id) {
  try { return JSON.parse(localStorage.getItem(keyOf(id))); } catch { return memory[id] || null; }
}
function save() {
  memory[test.id] = state;
  try { localStorage.setItem(keyOf(test.id), JSON.stringify(state)); } catch { /* storage unavailable */ }
}

// ---------- Phases: part1 -> break -> part2 -> done ----------
function start() {
  state = { phase: 'part1', deadline: Date.now() + PART_MS, index: 0, answers: {} };
  save();
  render();
}
function nextPhase(from) {
  if (state.phase === 'part1') Object.assign(state, { phase: 'break', deadline: from + BREAK_MS });
  else if (state.phase === 'break') Object.assign(state, { phase: 'part2', deadline: from + PART_MS, index: 0 });
  else Object.assign(state, { phase: 'done', deadline: null });
  save();
}
function advance() {
  $('confirm').close();
  nextPhase(Date.now());
  render();
}
function tick() {
  if (!state || state.phase === 'done') return;
  // Several phases can have run out while the page was closed.
  let changed = false;
  while (state.deadline && Date.now() >= state.deadline) { nextPhase(state.deadline); changed = true; }
  if (changed) { $('confirm').close(); return render(); }
  const s = Math.ceil((state.deadline - Date.now()) / 1000), h = Math.floor(s / 3600);
  const mmss = [Math.floor(s / 60) % 60, s % 60].map(n => String(n).padStart(2, '0')).join(':');
  $('timer').textContent = h ? `${h}:${mmss}` : mmss;
  $('timer').classList.toggle('low', state.phase !== 'break' && s <= 300);
}
setInterval(tick, 200);

// ---------- Rendering ----------
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
function content(html) {
  const node = el('div', { className: 'content', innerHTML: html });
  renderMathInElement(node, {
    delimiters: [
      { left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true },
      { left: '$', right: '$', display: false }, { left: '\\(', right: '\\)', display: false },
    ],
    throwOnError: false,
  });
  return node;
}
const isRight = n => /^\d{1,3}$/.test(state.answers[n] || '') && Number(state.answers[n]) === test.questions[n - 1].a;
const scoreOf = () => test.questions.filter((_, i) => isRight(i + 1)).length;

// motion: 'forward' or 'back' slides a question in; anything else fades.
function render(motion) {
  $('where').replaceChildren();
  $('side').replaceChildren();
  $('timer').textContent = '';
  $('timer').classList.remove('low');
  $('arrows').hidden = true;
  main.replaceChildren();
  document.title = test ? `${test.title} - AIME Mock` : 'AIME Mock';
  if (!test) renderList();
  else if (!state) renderIntro();
  else if (state.phase === 'break') renderBreak();
  else if (state.phase === 'done') renderResults();
  else renderQuestion();
  tick();
  main.className = '';
  void main.offsetWidth; // restarts the animation
  main.className = 'enter ' + (motion || '');
  scrollTo(0, 0);
}
const backLink = () => el('a', { href: '#', textContent: 'All tests' });

function renderList() {
  $('where').append(el('a', { href: 'index.html', textContent: 'Home' }));
  main.append(el('h1', { textContent: 'AIME Mock' }), el('div', { id: 'tests' }, ...tests.map(t => {
    const s = load(t.id);
    const note = !s ? 'Not started' : s.phase !== 'done' ? 'In progress' : `Score ${s.score}/15`;
    return el('a', { className: 'bar', href: '#' + t.id }, el('strong', { textContent: t.title }), el('span', { textContent: note }));
  })));
}
function renderIntro() {
  $('where').append(backLink());
  main.append(
    el('h1', { textContent: test.title }),
    el('p', { textContent: 'Part 1 is the 8 odd-numbered questions and part 2 is the 7 even-numbered ones. You have 90 minutes for each part, with a 10-minute break between them that you can skip.' }),
    el('p', { textContent: 'Once part 1 ends you cannot go back to it. Every answer is an integer from 000 to 999, and leading zeros are optional. The timer keeps running if you close the page.' }),
    el('div', { className: 'actions' }, el('button', { className: 'primary', textContent: 'Start part 1', onclick: start })),
  );
}
function renderQuestion() {
  const numbers = PARTS[state.phase], n = numbers[state.index], first = state.phase === 'part1';
  $('where').textContent = first ? 'Part 1: odd questions' : 'Part 2: even questions';
  $('side').append(el('button', { textContent: first ? 'End part 1' : 'Finish test', onclick: confirmEnd }));
  const input = el('input', { id: 'answer', inputMode: 'numeric', maxLength: 3, autocomplete: 'off', value: state.answers[n] || '' });
  input.oninput = () => {
    input.value = input.value.replace(/\D/g, '');
    state.answers[n] = input.value;
    save();
  };
  input.onkeydown = e => { if (e.key === 'Enter') move(1); };
  main.append(
    el('h1', { textContent: `Question ${n}` }),
    content(test.questions[n - 1].q),
    el('div', { className: 'answer' }, el('label', { htmlFor: 'answer', textContent: 'Answer' }), input),
  );
  $('arrows').hidden = false;
  $('prev').disabled = state.index === 0;
  $('next').disabled = state.index === numbers.length - 1;
}
function move(by) {
  const to = state.index + by;
  if (to < 0 || to >= PARTS[state.phase].length) return;
  state.index = to;
  save();
  render(by > 0 ? 'forward' : 'back');
}
$('prev').onclick = () => move(-1);
$('next').onclick = () => move(1);

function confirmEnd() {
  const first = state.phase === 'part1';
  const blank = PARTS[state.phase].filter(n => !state.answers[n]).length;
  $('confirmTitle').textContent = first ? 'End part 1?' : 'Finish the test?';
  $('confirmText').textContent = (blank ? `${blank} ${blank === 1 ? 'question has' : 'questions have'} no answer. ` : '')
    + (first ? 'You cannot return to these questions.' : 'Your answers will be graded.');
  $('confirmYes').textContent = first ? 'End part 1' : 'Finish test';
  $('confirm').showModal();
}
$('confirmYes').onclick = advance;
$('confirmNo').onclick = () => $('confirm').close();

function renderBreak() {
  $('where').textContent = 'Break';
  main.append(
    el('h1', { textContent: 'Break' }),
    el('p', { textContent: 'Part 2 starts by itself when the timer reaches zero.' }),
    el('div', { className: 'actions' }, el('button', { className: 'primary', textContent: 'Skip break and start part 2', onclick: advance })),
  );
}
function renderResults() {
  const score = scoreOf();
  if (state.score !== score) { state.score = score; save(); }
  $('where').append(backLink());
  main.append(el('h1', { textContent: test.title }), el('p', { id: 'score', textContent: `${score}/15` }));
  test.questions.forEach((question, i) => {
    const n = i + 1, ok = isRight(n), id = 'solution' + n;
    const body = el('div'), solution = el('div', { id, className: 'solution' }, body);
    const toggle = el('button', { textContent: 'View Solution' });
    toggle.setAttribute('aria-expanded', 'false');
    toggle.setAttribute('aria-controls', id);
    toggle.onclick = () => {
      if (!body.firstChild) {
        body.append(content(question.s));
        void solution.offsetHeight; // lay out closed first, so opening animates
      }
      const open = solution.classList.toggle('open');
      toggle.textContent = open ? 'Hide Solution' : 'View Solution';
      toggle.setAttribute('aria-expanded', String(open));
    };
    main.append(el('section', { className: 'result' + (ok ? ' right' : '') },
      el('div', { className: 'head' }, el('h2', { textContent: `Question ${n}` }), el('span', { className: 'mark', textContent: ok ? '✓ 1/1' : '✗ 0/1' })),
      content(question.q),
      el('p', { className: 'yours', textContent: `Your answer: ${state.answers[n] || 'blank'}. Correct answer: ${String(question.a).padStart(3, '0')}.` }),
      toggle, solution));
  });
  main.append(el('div', { className: 'actions' }, el('button', {
    textContent: 'Retake test',
    onclick: () => {
      if (!confirm('Retake this test? Your current score and answers will be erased.')) return;
      state = null;
      delete memory[test.id];
      try { localStorage.removeItem(keyOf(test.id)); } catch { /* storage unavailable */ }
      render();
    },
  })));
}

// ---------- Dark mode: follows the device until the button is used ----------
const root = document.documentElement;
function setTheme(theme) {
  root.dataset.theme = theme;
  $('theme').setAttribute('aria-pressed', String(theme === 'dark'));
}
setTheme(root.dataset.theme);
$('theme').onclick = () => {
  setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark');
  try { localStorage.setItem('aime.theme', root.dataset.theme); } catch { /* storage unavailable */ }
};

// ---------- Routing: aime.html#<test id> ----------
async function getJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}
async function route() {
  const id = location.hash.slice(1);
  try {
    if (!tests.length) tests = await getJSON('aime/index.json');
    const entry = tests.find(t => t.id === id);
    const loaded = entry ? { ...entry, ...await getJSON(`aime/${entry.id}.json`) } : null;
    if (id !== location.hash.slice(1)) return; // navigated away while loading
    test = loaded;
    state = test && load(test.id);
    render();
  } catch (error) {
    console.error(error);
    main.replaceChildren(el('p', { textContent: 'The test could not be loaded. Check your connection and reload the page.' }));
  }
}
addEventListener('hashchange', route);
route();
