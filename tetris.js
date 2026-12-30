'use strict';
/* Coordinates: y points up, row 0 is the floor. A piece's (x, y) is the
   top-left corner of its rotation box; cells are [column, rowFromTop]. */

// ---------- Pieces ----------
const COLS = 10, ROWS = 40, VISIBLE = 20;
const COLORS = {
  I: '#1fd9f2', O: '#f7d51d', T: '#a63df0', S: '#3fd13f',
  Z: '#ee3030', J: '#2f55f0', L: '#f58a1c', used: '#6b7080',
};
const BASE = {
  I: [4, [[0, 1], [1, 1], [2, 1], [3, 1]]],
  O: [2, [[0, 0], [1, 0], [0, 1], [1, 1]]],
  T: [3, [[1, 0], [0, 1], [1, 1], [2, 1]]],
  S: [3, [[1, 0], [2, 0], [0, 1], [1, 1]]],
  Z: [3, [[0, 0], [1, 0], [1, 1], [2, 1]]],
  J: [3, [[0, 0], [0, 1], [1, 1], [2, 1]]],
  L: [3, [[2, 0], [0, 1], [1, 1], [2, 1]]],
};
const SHAPES = {};
for (const [type, [n, cells]] of Object.entries(BASE)) {
  SHAPES[type] = [cells];
  for (let r = 1; r < 4; r++) SHAPES[type].push(SHAPES[type][r - 1].map(([c, w]) => [n - 1 - w, c]));
}

// SRS wall kicks, keyed by "from,to".
const right = [[0, 0], [-1, 0], [-1, 1], [0, -2], [-1, -2]];
const fromR = [[0, 0], [1, 0], [1, -1], [0, 2], [1, 2]];
const left = [[0, 0], [1, 0], [1, 1], [0, -2], [1, -2]];
const fromL = [[0, 0], [-1, 0], [-1, -1], [0, 2], [-1, 2]];
const KICKS = { '01': right, '21': right, '10': fromR, '12': fromR, '23': left, '03': left, '32': fromL, '30': fromL };
const iA = [[0, 0], [-2, 0], [1, 0], [-2, -1], [1, 2]];
const iB = [[0, 0], [2, 0], [-1, 0], [2, 1], [-1, -2]];
const iC = [[0, 0], [-1, 0], [2, 0], [-1, 2], [2, -1]];
const iD = [[0, 0], [1, 0], [-2, 0], [1, -2], [-2, 1]];
const KICKS_I = { '01': iA, '32': iA, '10': iB, '23': iB, '12': iC, '03': iC, '21': iD, '30': iD };
const KICKS_180 = {
  '02': [[0, 0], [0, 1], [1, 1], [-1, 1], [1, 0], [-1, 0]],
  '20': [[0, 0], [0, -1], [-1, -1], [1, -1], [-1, 0], [1, 0]],
  '13': [[0, 0], [1, 0], [1, 2], [1, 1], [0, 2], [0, 1]],
  '31': [[0, 0], [-1, 0], [-1, 2], [-1, 1], [0, 2], [0, 1]],
};

// ---------- Settings ----------
const SDF_INF = 41;
const DEFAULTS = {
  das: 133, arr: 10, sdf: 20, dcd: 0,
  spins: 'all', lockDelay: 500, startLevel: 1, next: 5, ghost: 35, volume: 30, mode: 'marathon',
  keys: {
    left: ['ArrowLeft', ''], right: ['ArrowRight', ''], soft: ['ArrowDown', ''], hard: ['Space', ''],
    cw: ['ArrowUp', 'KeyX'], ccw: ['KeyZ', ''], r180: ['KeyA', ''], hold: ['KeyC', 'ShiftLeft'],
    restart: ['KeyR', ''], pause: ['Escape', 'KeyP'],
  },
};
const ACTION_NAMES = {
  left: 'Move left', right: 'Move right', soft: 'Soft drop', hard: 'Hard drop', cw: 'Rotate right',
  ccw: 'Rotate left', r180: 'Rotate 180°', hold: 'Hold', restart: 'Restart', pause: 'Pause',
};
const ms = v => v + ' ms';
const SLIDERS = {
  handling: [
    ['das', 'DAS', 'Hold time before auto-repeat starts', 0, 300, 1, ms],
    ['arr', 'ARR', 'Time between repeats; 0 jumps to the wall', 0, 100, 1, v => v ? ms(v) : 'Instant'],
    ['sdf', 'SDF', 'Soft drop speed compared with gravity', 5, SDF_INF, 1, v => v === SDF_INF ? '∞' : v + '×'],
    ['dcd', 'DCD', 'Auto-repeat pause after a rotate or new piece', 0, 100, 1, ms],
  ],
  gameplay: [
    ['lockDelay', 'Lock delay', 'Time on the ground before a piece locks', 100, 2000, 50, ms],
    ['startLevel', 'Starting level', 'Marathon only, from the next game', 1, 20, 1, String],
    ['next', 'Next pieces', '', 1, 6, 1, String],
    ['ghost', 'Ghost piece', '', 0, 100, 5, v => v ? v + '%' : 'Off'],
    ['volume', 'Volume', '', 0, 100, 5, v => v ? v + '%' : 'Off'],
  ],
};
const SPIN_OPTIONS = { all: 'All-spin', mini: 'All-mini (non-T spins are minis)', t: 'T-spins only' };

function readStore(key) {
  try { return JSON.parse(localStorage.getItem(key)) || {}; } catch { return {}; }
}
function writeStore(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ }
}
let cfg = structuredClone(DEFAULTS);
{
  const saved = readStore('tetris.settings');
  cfg = { ...cfg, ...saved, keys: { ...cfg.keys, ...saved.keys } };
}
const saveCfg = () => writeStore('tetris.settings', cfg);
const bests = readStore('tetris.bests');

// ---------- Game state ----------
let phase = 'menu'; // menu | ready | playing | paused | over
let g = null;
let readyLeft = 0;
const input = { left: false, right: false, soft: false, dir: null, charge: { left: 0, right: 0 }, arrAcc: 0, dcd: 0 };

const emptyRow = () => Array(COLS).fill(null);

function newGame() {
  g = {
    mode: cfg.mode, board: Array.from({ length: ROWS }, emptyRow), queue: [], hold: null, holdUsed: false,
    piece: null, time: 0, score: 0, lines: 0, pieces: 0, combo: -1, b2b: -1,
    startLevel: cfg.mode === 'marathon' ? cfg.startLevel : 1, action: null,
  };
  refill();
  begin(g.mode === 'zen' ? 0 : 900);
}
function begin(delay) {
  readyLeft = delay;
  phase = 'ready';
  hideMenu();
  if (!delay) go();
}
function go() {
  phase = 'playing';
  if (!g.piece) spawn(nextType());
}
const level = () => Math.min(20, g.startLevel + Math.floor(g.lines / 10));

function refill() {
  while (g.queue.length < 7) {
    const bag = [...'IOTSZJL'];
    for (let i = 6; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [bag[i], bag[j]] = [bag[j], bag[i]];
    }
    g.queue.push(...bag);
  }
}
function nextType() {
  const type = g.queue.shift();
  refill();
  return type;
}
function spawn(type) {
  const y = VISIBLE + 1;
  g.piece = {
    type, x: type === 'O' ? 4 : 3, y, r: 0,
    rotated: false, kick: 0, fall: 0, lock: 0, resets: 0, lowest: y, landed: false,
  };
  input.dcd = cfg.dcd;
  if (!fits(g.piece)) {
    if (g.mode !== 'zen') return endGame(false);
    g.board = Array.from({ length: ROWS }, emptyRow);
    g.combo = g.b2b = -1;
  }
  instantMoves();
}

const filled = (x, y) => x < 0 || x >= COLS || y < 0 || y >= ROWS || g.board[y][x] !== null;
function fits(p, dx = 0, dy = 0, r = p.r) {
  return SHAPES[p.type][r].every(([c, w]) => !filled(p.x + dx + c, p.y + dy - w));
}
const grounded = p => !fits(p, 0, -1);

// ---------- Movement ----------
function resetLock(p) {
  if (p.landed && p.resets < 15) { p.resets++; p.lock = 0; }
}
function shift(dir) {
  const p = g.piece, dx = dir === 'left' ? -1 : 1;
  if (!fits(p, dx)) return false;
  p.x += dx;
  p.rotated = false;
  resetLock(p);
  return true;
}
function fallOne() {
  const p = g.piece;
  if (grounded(p)) return false;
  p.y--;
  p.rotated = false;
  if (p.y < p.lowest) { p.lowest = p.y; p.resets = 0; p.lock = 0; p.landed = false; }
  return true;
}
function rotate(turn) {
  const p = g.piece;
  if (p.type === 'O') return;
  const to = (p.r + turn) % 4, key = `${p.r}${to}`;
  const table = turn === 2 ? KICKS_180 : p.type === 'I' ? KICKS_I : KICKS;
  const i = table[key].findIndex(([x, y]) => fits(p, x, y, to));
  if (i < 0) return;
  p.x += table[key][i][0];
  p.y += table[key][i][1];
  p.r = to;
  p.rotated = true;
  p.kick = turn === 2 ? 0 : i;
  resetLock(p);
  input.dcd = cfg.dcd;
  if (detectSpin(p)) beep(620, .05);
}
function softDropInstant() {
  while (fallOne()) g.score++;
}
// Zero-ARR shifts and infinite soft drop happen at once, not on the next frame.
function instantMoves() {
  if (phase !== 'playing' || !g.piece) return;
  if (input.dir && cfg.arr === 0 && input.dcd <= 0 && input.charge[input.dir] >= cfg.das) while (shift(input.dir));
  if (input.soft && cfg.sdf === SDF_INF) softDropInstant();
}
function hardDrop() {
  let n = 0;
  while (fallOne()) n++;
  g.score += n * 2;
  lockPiece();
}
function hold() {
  if (g.holdUsed) return;
  const next = g.hold || nextType();
  g.hold = g.piece.type;
  g.holdUsed = true;
  spawn(next);
}

// ---------- Spins, locking, scoring ----------
// Returns null, 'mini' or 'full'. T uses the 3-corner rule; every other piece
// counts when its last move was a rotation and it cannot move in any direction.
function detectSpin(p) {
  if (!p.rotated) return null;
  const stuck = !fits(p, 1) && !fits(p, -1) && !fits(p, 0, 1) && !fits(p, 0, -1);
  if (p.type !== 'T') return stuck && cfg.spins !== 't' ? (cfg.spins === 'all' ? 'full' : 'mini') : null;
  // Corners clockwise from top-left; the two the T points at are r and r+1.
  const corners = [[0, 0], [2, 0], [2, 2], [0, 2]].map(([c, w]) => filled(p.x + c, p.y - w));
  if (corners.filter(Boolean).length < 3) return stuck && cfg.spins !== 't' ? 'mini' : null;
  return (corners[p.r] && corners[(p.r + 1) % 4]) || p.kick === 4 ? 'full' : 'mini';
}

const CLEAR_NAMES = ['', 'Single', 'Double', 'Triple', 'Quad'];
function lockPiece() {
  const p = g.piece, spin = detectSpin(p), lvl = level();
  let above = true;
  for (const [c, w] of SHAPES[p.type][p.r]) {
    g.board[p.y - w][p.x + c] = p.type;
    if (p.y - w < VISIBLE) above = false;
  }
  g.pieces++;

  // Rows vanish and the next piece spawns in this same call: no clear delay.
  g.board = g.board.filter(row => row.includes(null));
  const n = ROWS - g.board.length;
  while (g.board.length < ROWS) g.board.push(emptyRow());

  let points = (spin === 'full' ? [400, 800, 1200, 1600, 2000] : spin === 'mini' ? [100, 200, 400, 800, 1200] : [0, 100, 300, 500, 800])[n];
  const text = [];
  if (spin) text.push(`${p.type}-spin${spin === 'mini' ? ' mini' : ''}`);
  if (n) {
    text.push(CLEAR_NAMES[n]);
    g.lines += n;
    g.combo++;
    if (spin || n === 4) {
      if (++g.b2b > 0) { points *= 1.5; text.push(`B2B ×${g.b2b}`); }
    } else g.b2b = -1;
    if (g.combo > 0) { points += 50 * g.combo; text.push(`Combo ${g.combo}`); }
    if (g.board[0].every(c => c === null)) { points += [0, 800, 1200, 1800, 2000][n]; text.push('All clear'); }
    beep(spin || n === 4 ? 880 : 440 + 60 * Math.min(g.combo, 10), .12);
  } else {
    g.combo = -1;
    beep(170, .04);
  }
  g.score += points * lvl;
  if (text.length) g.action = { text, color: spin ? p.type : n === 4 ? 'I' : null, at: g.time };

  g.piece = null;
  g.holdUsed = false;
  if (g.mode === 'sprint' && g.lines >= 40) return endGame(true);
  if (above && !n && g.mode !== 'zen') return endGame(false);
  spawn(nextType());
}

// ---------- Clock ----------
let last = performance.now();
// Brings the simulation up to now in 1 ms steps, so handling settings
// are accurate regardless of the display's refresh rate.
function advance() {
  const now = performance.now();
  let dt = Math.min(now - last, 250);
  last = now;
  for (; dt > 0 && (phase === 'playing' || phase === 'ready'); dt--) step(Math.min(dt, 1));
}
function step(dt) {
  const dir = input.dir;
  for (const d of ['left', 'right']) if (input[d]) input.charge[d] += dt;
  if (phase === 'ready') {
    if ((readyLeft -= dt) <= 0) go();
    return;
  }
  g.time += dt;
  if (g.mode === 'blitz' && g.time >= 120000) { g.time = 120000; return endGame(true); }

  if (input.dcd > 0) input.dcd -= dt;
  else if (dir && input.charge[dir] >= cfg.das) {
    if (cfg.arr === 0) while (shift(dir));
    else for (input.arrAcc += dt; input.arrAcc >= cfg.arr; input.arrAcc -= cfg.arr) shift(dir);
  }

  const p = g.piece, l = level();
  if (input.soft && cfg.sdf === SDF_INF) softDropInstant();
  let speed = g.mode === 'zen' ? 0 : 1 / (1000 * (0.8 - (l - 1) * 0.007) ** (l - 1));
  if (input.soft) speed = Math.max(speed, .001) * cfg.sdf;
  for (p.fall += speed * dt; p.fall >= 1; p.fall--) if (fallOne() && input.soft) g.score++;

  if (grounded(p)) {
    p.landed = true;
    p.fall = 0;
    if (g.mode !== 'zen' && (p.lock += dt) >= cfg.lockDelay) lockPiece();
  }
}

// ---------- Input ----------
function press(act) {
  if (act === 'pause') return phase === 'paused' ? begin(900) : pause();
  if (act === 'restart') { if (phase !== 'menu') newGame(); return; }
  if (phase !== 'playing' && phase !== 'ready') return;
  advance();
  if (act === 'left' || act === 'right') {
    input[act] = true;
    input.dir = act;
    input.charge[act] = 0;
    input.arrAcc = cfg.arr;
  }
  if (act === 'soft') input.soft = true;
  if (phase !== 'playing') return;
  if (act === 'left' || act === 'right') shift(act);
  else if (act === 'cw') rotate(1);
  else if (act === 'ccw') rotate(3);
  else if (act === 'r180') rotate(2);
  else if (act === 'hard') hardDrop();
  else if (act === 'hold') hold();
  instantMoves();
}
function release(act) {
  if (!(act in input) || !input[act]) return;
  advance();
  input[act] = false;
  if (act === input.dir) {
    const other = act === 'left' ? 'right' : 'left';
    input.dir = input[other] ? other : null;
    input.arrAcc = cfg.arr;
  }
}
function releaseAll() {
  input.left = input.right = input.soft = false;
  input.dir = null;
}
const actionFor = code => Object.keys(cfg.keys).find(a => cfg.keys[a].includes(code));

addEventListener('keydown', e => {
  if (dialog.open) return;
  const inMenu = !overlay.hidden, act = actionFor(e.code);
  if (inMenu && phase === 'over' && e.code === 'Space') e.preventDefault(); // stray hard drops
  if (inMenu && act !== 'pause' && act !== 'restart') {
    if (e.code === 'Enter' && document.activeElement === document.body) playBtn.click();
    return;
  }
  if (!act || (e.metaKey || e.ctrlKey) && !/^(Control|Meta)/.test(e.code)) return;
  e.preventDefault();
  if (!e.repeat) press(act);
});
addEventListener('keyup', e => {
  const act = actionFor(e.code);
  if (act && !cfg.keys[act].some(c => c !== e.code && downKeys.has(c))) release(act);
});
// Tracks physical keys so releasing one of two bindings does not drop the action.
const downKeys = new Set();
addEventListener('keydown', e => downKeys.add(e.code), true);
addEventListener('keyup', e => downKeys.delete(e.code), true);
addEventListener('blur', () => { downKeys.clear(); releaseAll(); pause(); });
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

for (const b of document.querySelectorAll('#touch button')) {
  b.addEventListener('pointerdown', e => { e.preventDefault(); press(b.dataset.act); });
  for (const ev of ['pointerup', 'pointercancel']) b.addEventListener(ev, () => release(b.dataset.act));
  b.addEventListener('contextmenu', e => e.preventDefault());
}

// ---------- Menus ----------
const $ = id => document.getElementById(id);
const overlay = $('overlay'), dialog = $('settings'), playBtn = $('play');

function showMenu(title, text, playLabel) {
  $('menuTitle').textContent = title;
  $('menuText').textContent = text;
  $('menuText').hidden = !text;
  playBtn.textContent = playLabel;
  $('restart').hidden = $('quit').hidden = phase !== 'paused';
  $('modes').hidden = $('home').hidden = phase === 'paused';
  overlay.hidden = false;
}
function hideMenu() {
  overlay.hidden = true;
  document.activeElement.blur();
}
function pause() {
  if (phase !== 'playing' && phase !== 'ready') return;
  phase = 'paused';
  releaseAll();
  showMenu('Paused', '', 'Resume');
}
function endGame(finished) {
  phase = 'over';
  releaseAll();
  const { mode, score, time, lines } = g;
  let text, isBest = false;
  if (mode === 'sprint') {
    if (finished && !(bests.sprint <= time)) { bests.sprint = time; isBest = true; }
    text = finished ? `Time ${clock(time)}` : `${lines} of 40 lines`;
    if (bests.sprint) text += `\nBest ${clock(bests.sprint)}`;
  } else {
    if (score > (bests[mode] || 0)) { bests[mode] = score; isBest = true; }
    text = `Score ${score.toLocaleString()}\nBest ${(bests[mode] || 0).toLocaleString()}`;
  }
  writeStore('tetris.bests', bests);
  showMenu(isBest ? 'New best' : finished ? 'Finished' : 'Game over', text, 'Play again');
}
playBtn.onclick = () => phase === 'paused' ? begin(900) : newGame();
$('restart').onclick = newGame;
$('quit').onclick = () => { phase = 'menu'; g = null; showMenu('Tetris', '', 'Play'); };
for (const radio of document.querySelectorAll('[name=mode]')) {
  radio.onchange = () => { cfg.mode = radio.value; saveCfg(); };
}

// ---------- Settings dialog ----------
const KEY_NAMES = { ArrowLeft: '←', ArrowRight: '→', ArrowUp: '↑', ArrowDown: '↓', ShiftLeft: 'L Shift', ShiftRight: 'R Shift', ControlLeft: 'L Ctrl', ControlRight: 'R Ctrl', Escape: 'Esc' };
const keyName = c => KEY_NAMES[c] || c.replace(/^(Key|Digit)/, '').replace(/^Numpad/, 'Num ') || '—';
let listening = null;

function buildSettings() {
  for (const [box, sliders] of Object.entries(SLIDERS)) {
    $(box).replaceChildren(...sliders.map(([key, name, hint, min, max, stepBy, format]) => {
      const row = document.createElement('label');
      row.className = 'row';
      row.innerHTML = `<span>${name}<small>${hint}</small></span><input type="range" min="${min}" max="${max}" step="${stepBy}"><output></output>`;
      const range = row.querySelector('input'), out = row.querySelector('output');
      range.value = cfg[key];
      out.textContent = format(cfg[key]);
      range.oninput = () => { cfg[key] = +range.value; out.textContent = format(cfg[key]); saveCfg(); };
      return row;
    }));
  }
  const row = document.createElement('label');
  row.className = 'row';
  row.innerHTML = '<span>Spin detection</span><select></select>';
  const select = row.querySelector('select');
  for (const [value, name] of Object.entries(SPIN_OPTIONS)) select.add(new Option(name, value));
  select.value = cfg.spins;
  select.onchange = () => { cfg.spins = select.value; saveCfg(); };
  $('gameplay').prepend(row);
  buildBinds();
  document.querySelector(`[name=mode][value=${cfg.mode}]`).checked = true;
}
function buildBinds() {
  $('binds').replaceChildren(...Object.entries(ACTION_NAMES).map(([act, name]) => {
    const row = document.createElement('div');
    row.className = 'bind';
    row.innerHTML = `<span>${name}</span>`;
    for (const slot of [0, 1]) {
      const b = document.createElement('button');
      const active = listening && listening.act === act && listening.slot === slot;
      b.textContent = active ? 'Press a key' : keyName(cfg.keys[act][slot]);
      b.classList.toggle('listening', !!active);
      b.setAttribute('aria-label', `${name}, key ${slot + 1}: ${b.textContent}`);
      b.onclick = () => { listening = { act, slot }; buildBinds(); focusBind(act, slot); };
      row.append(b);
    }
    return row;
  }));
}
// Rebuilding the list drops focus, and the dialog only hears keys while focused.
function focusBind(act, slot) {
  $('binds').children[Object.keys(ACTION_NAMES).indexOf(act)].querySelectorAll('button')[slot].focus();
}
// Backspace clears a binding; a key already used elsewhere moves to the new action.
dialog.addEventListener('keydown', e => {
  if (!listening) return;
  e.preventDefault();
  e.stopPropagation();
  const { act, slot } = listening;
  listening = null;
  for (const slots of Object.values(cfg.keys)) slots.forEach((c, i) => { if (c === e.code) slots[i] = ''; });
  cfg.keys[act][slot] = e.code === 'Backspace' ? '' : e.code;
  saveCfg();
  buildBinds();
  focusBind(act, slot);
});
dialog.addEventListener('close', () => { listening = null; });
$('openSettings').onclick = () => { buildSettings(); dialog.showModal(); };
$('closeSettings').onclick = () => dialog.close();
$('resetSettings').onclick = () => {
  cfg = { ...structuredClone(DEFAULTS), mode: cfg.mode };
  listening = null;
  saveCfg();
  buildSettings();
};

// ---------- Sound ----------
let audio = null;
function beep(freq, length) {
  if (!cfg.volume) return;
  try {
    audio ||= new AudioContext();
    if (audio.state === 'suspended') audio.resume();
    const osc = audio.createOscillator(), gain = audio.createGain(), t = audio.currentTime;
    osc.type = 'triangle';
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(cfg.volume / 100 * .4, t);
    gain.gain.exponentialRampToValueAtTime(.0001, t + length);
    osc.connect(gain).connect(audio.destination);
    osc.start(t);
    osc.stop(t + length);
  } catch { /* audio unavailable */ }
}

// ---------- Drawing ----------
const canvas = $('game'), ctx = canvas.getContext('2d');
const W = 21, H = 23, BX = 5.5, TOP = 2.7; // layout, in cells
let C = 30;
function resize() {
  const touch = matchMedia('(pointer: coarse)').matches ? 180 : 0;
  C = Math.max(8, Math.floor(Math.min((innerWidth - 8) / W, (innerHeight - 16 - touch) / H)));
  const dpr = devicePixelRatio || 1;
  canvas.width = W * C * dpr;
  canvas.height = H * C * dpr;
  canvas.style.width = W * C + 'px';
  canvas.style.height = H * C + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
addEventListener('resize', resize);

function clock(t) {
  const s = t / 1000;
  return `${Math.floor(s / 60)}:${(Math.floor(s * 100) / 100 % 60).toFixed(2).padStart(5, '0')}`;
}
function block(px, py, size, type) {
  ctx.fillStyle = COLORS[type];
  ctx.fillRect(px, py, size, size);
  const e = Math.max(1, Math.round(size * .12));
  ctx.fillStyle = 'rgb(255 255 255 / .32)';
  ctx.fillRect(px, py, size, e);
  ctx.fillStyle = 'rgb(0 0 0 / .28)';
  ctx.fillRect(px, py + size - e, size, e);
  ctx.strokeStyle = 'rgb(0 0 0 / .45)';
  ctx.lineWidth = 1;
  ctx.strokeRect(px + .5, py + .5, size - 1, size - 1);
}
const cellX = x => (BX + x) * C;
const cellY = y => (TOP + VISIBLE - 1 - y) * C;

function preview(type, cx, cy, color = type) {
  const s = Math.floor(C * .85), cells = SHAPES[type][0];
  const w = type === 'I' ? 4 : type === 'O' ? 2 : 3, top = type === 'I' ? 1 : 0, h = type === 'I' ? 1 : 2;
  const x0 = Math.round(cx * C - w * s / 2), y0 = Math.round(cy * C - h * s / 2);
  for (const [c, r] of cells) block(x0 + c * s, y0 + (r - top) * s, s, color);
}
function text(str, x, y, size, color, bold = false) {
  ctx.font = `${bold ? 600 : 400} ${size * C}px Rubik, system-ui, sans-serif`;
  ctx.fillStyle = color;
  ctx.fillText(str, x * C, y * C);
}
// Gives every digit the same width so running numbers do not jitter.
function numberText(str, x, y, size, color) {
  text('', x, y, size, color, true);
  const digit = ctx.measureText('0').width;
  let px = x * C;
  for (const ch of str) {
    const w = ctx.measureText(ch).width, slot = /\d/.test(ch) ? digit : w;
    ctx.fillText(ch, px + (slot - w) / 2, y * C);
    px += slot;
  }
}
function draw() {
  ctx.clearRect(0, 0, W * C, H * C);
  ctx.textAlign = 'left';

  // Well
  ctx.fillStyle = '#0c0d11';
  ctx.fillRect(BX * C, TOP * C, COLS * C, VISIBLE * C);
  ctx.fillStyle = '#1b1e26';
  for (let x = 1; x < COLS; x++) ctx.fillRect(cellX(x), TOP * C, 1, VISIBLE * C);
  for (let y = 1; y < VISIBLE; y++) ctx.fillRect(BX * C, (TOP + y) * C, COLS * C, 1);
  ctx.strokeStyle = '#6b7080';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(BX * C - 1, TOP * C);
  ctx.lineTo(BX * C - 1, (TOP + VISIBLE) * C + 1);
  ctx.lineTo((BX + COLS) * C + 1, (TOP + VISIBLE) * C + 1);
  ctx.lineTo((BX + COLS) * C + 1, TOP * C);
  ctx.stroke();

  text('Hold', .3, TOP + .6, .65, '#a0a6b4');
  text('Next', BX + COLS + .6, TOP + .6, .65, '#a0a6b4');
  if (!g) return;

  // Stack, ghost and active piece
  for (let y = 0; y < VISIBLE + 3; y++) {
    for (let x = 0; x < COLS; x++) if (g.board[y][x]) block(cellX(x), cellY(y), C, g.board[y][x]);
  }
  const p = g.piece;
  if (p) {
    const cells = SHAPES[p.type][p.r];
    if (cfg.ghost && phase !== 'over') {
      let drop = 0;
      while (fits(p, 0, drop - 1)) drop--;
      ctx.globalAlpha = cfg.ghost / 100;
      ctx.fillStyle = COLORS[p.type];
      if (drop) for (const [c, w] of cells) ctx.fillRect(cellX(p.x + c) + 1, cellY(p.y - w + drop) + 1, C - 1, C - 1);
      ctx.globalAlpha = 1;
    }
    for (const [c, w] of cells) block(cellX(p.x + c), cellY(p.y - w), C, p.type);
  }

  if (g.hold) preview(g.hold, 2.4, TOP + 2.2, g.holdUsed ? 'used' : g.hold);
  g.queue.slice(0, cfg.next).forEach((type, i) => preview(type, BX + COLS + 2.8, TOP + 2.2 + i * 2.9));

  // What the last clear was; fades without holding up play
  if (g.action) {
    const age = g.time - g.action.at;
    ctx.globalAlpha = Math.max(0, Math.min(1, (2200 - age) / 400));
    g.action.text.forEach((t, i) => text(t, .3, TOP + 5.2 + i * .95, .74, g.action.color && !i ? tint(COLORS[g.action.color]) : '#eceef2', true));
    ctx.globalAlpha = 1;
  }

  const stats = [
    [g.mode === 'blitz' ? 'Time left' : 'Time', clock(g.mode === 'blitz' ? 120000 - g.time : g.time)],
    ['Score', g.score.toLocaleString()],
    ['Lines', g.mode === 'sprint' ? `${g.lines}/40` : g.lines],
    ['Level', level()],
    ['Pieces/s', (g.time ? g.pieces / g.time * 1000 : 0).toFixed(2)],
  ];
  stats.forEach(([name, value], i) => {
    const y = TOP + 11.2 + i * 1.95;
    text(name, .3, y, .6, '#a0a6b4');
    numberText(String(value), .3, y + .85, String(value).length > 8 ? .75 : .9, '#eceef2');
  });
  if (phase === 'ready') {
    ctx.textAlign = 'center';
    text('Ready', BX + COLS / 2, TOP + 9, 1.6, '#eceef2', true);
  }
}
// Lightens a piece color enough to read as text on the dark page.
const tint = hex => `color-mix(in srgb, ${hex} 65%, white)`;

function frame() {
  advance();
  draw();
  requestAnimationFrame(frame);
}
document.fonts.load('600 16px Rubik');
buildSettings();
resize();
requestAnimationFrame(frame);
