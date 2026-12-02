// Reco game log: tap along during a game (pauses, scores, sync tone) and
// share the log to the desktop app, which turns pauses into cuts and
// scores into the on-video scoreboard. The log format is described in
// README.md; it is saved on the phone after every tap.

import { playTone } from './tone.js';

const APP = 'reco-companion 0.1';
const KEY_GAME = 'reco-game';
const KEY_HISTORY = 'reco-history';
const KEY_TEAMS = 'reco-teams';
/** Stoppages shorter than this are not cut (the desktop app decides; shown as a hint). */
const MIN_CUT_SECS = 5;
/** A pause this long may be a camera restart (half-time): remind about the tone. */
const REMIND_AFTER_PAUSE_SECS = 5 * 60;
/** Keep reminding this long after such a pause ends. */
const REMIND_AFTER_RESUME_SECS = 3 * 60;
const HISTORY_MAX = 20;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

let game = load(KEY_GAME);

// ---------------------------------------------------------------- storage

function load(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

function save() {
  if (game) localStorage.setItem(KEY_GAME, JSON.stringify(game));
  else localStorage.removeItem(KEY_GAME);
}

function history() {
  return load(KEY_HISTORY) || [];
}

// ------------------------------------------------------------------ state

/** The game's state from its events: 'ready' | 'playing' | 'paused' | 'ended'. */
function phase(g) {
  let p = 'ready';
  for (const e of g.events) {
    if (e.kind === 'start' || e.kind === 'resume') p = 'playing';
    else if (e.kind === 'pause') p = 'paused';
    else if (e.kind === 'end') p = 'ended';
  }
  return p;
}

function scores(g) {
  const s = { home: 0, away: 0 };
  for (const e of g.events) if (e.kind === 'score') s[e.team] += e.points;
  return s;
}

/** The game's last event of `kind`. */
function eventAt(kind) {
  return game.events.findLast((e) => e.kind === kind);
}

function add(event) {
  game.events.push({ ms: Date.now(), ...event });
  save();
  render();
}

// ---------------------------------------------------------------- helpers

function fmtClock(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`;
}

function fmtTime(ms) {
  return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function shortOf(name) {
  const words = name.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return '';
  if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
  return words.map((w) => w[0]).join('').slice(0, 4).toUpperCase();
}

function teamName(t) {
  return t.short || t.name || '?';
}

function buzz(pattern = 25) {
  navigator.vibrate?.(pattern);
}

let toastTimer;
function toast(text) {
  const el = $('#toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2200);
}

function ask(text, yes = 'OK') {
  return new Promise((resolve) => {
    $('#dialog-text').textContent = text;
    $('#dialog-yes').textContent = yes;
    $('#dialog').hidden = false;
    const done = (v) => {
      $('#dialog').hidden = true;
      $('#dialog-yes').onclick = $('#dialog-no').onclick = null;
      resolve(v);
    };
    $('#dialog-yes').onclick = () => done(true);
    $('#dialog-no').onclick = () => done(false);
  });
}

function describe(e, g) {
  switch (e.kind) {
    case 'start': return 'Start';
    case 'pause': return 'Pause';
    case 'resume': return 'Resume';
    case 'end': return 'End';
    case 'tone': return 'Sync tone';
    case 'whistle': return 'Whistle';
    case 'score': return `${teamName(g[e.team])} +${e.points}`;
    default: return e.kind;
  }
}

// -------------------------------------------------------------- wake lock

let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on && !wakeLock && navigator.wakeLock && document.visibilityState === 'visible') {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    } else if (!on && wakeLock) {
      await wakeLock.release();
      wakeLock = null;
    }
  } catch {
    // Not allowed now (e.g. battery saver); the screen may sleep.
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') render();
});

// ----------------------------------------------------------------- setup

function showSetup() {
  const teams = load(KEY_TEAMS);
  if (teams) {
    $(`input[name=sport][value=${teams.sport}]`).checked = true;
    for (const side of ['home', 'away']) {
      const form = $(`.team-form[data-team=${side}]`);
      $('.t-name', form).value = teams[side].name;
      $('.t-short', form).value = teams[side].short;
      $('.t-color', form).value = teams[side].color;
    }
  }
  renderHistory();
}

for (const form of $$('.team-form')) {
  const name = $('.t-name', form);
  const short = $('.t-short', form);
  name.addEventListener('input', () => {
    if (!short.dataset.edited) short.value = shortOf(name.value);
  });
  short.addEventListener('input', () => {
    short.dataset.edited = short.value ? '1' : '';
    short.value = short.value.toUpperCase();
  });
}

$('#new-game').onclick = () => {
  const team = (side, fallback) => {
    const form = $(`.team-form[data-team=${side}]`);
    const name = $('.t-name', form).value.trim() || fallback;
    return {
      name,
      short: $('.t-short', form).value.trim().toUpperCase() || shortOf(name),
      color: $('.t-color', form).value,
    };
  };
  const sport = $('input[name=sport]:checked').value;
  const home = team('home', 'Home');
  const away = team('away', 'Away');
  localStorage.setItem(KEY_TEAMS, JSON.stringify({ sport, home, away }));
  game = {
    format: 'reco-game-log',
    version: 1,
    app: APP,
    sport,
    home,
    away,
    created_ms: Date.now(),
    tz_offset_min: -new Date().getTimezoneOffset(),
    events: [],
  };
  save();
  // Ask the browser not to clear the saved games when space runs low.
  navigator.storage?.persist?.().catch(() => {});
  render();
};

function renderHistory() {
  const past = history();
  const box = $('#history');
  box.replaceChildren();
  if (!past.length) return;
  const h = document.createElement('h2');
  h.textContent = 'Earlier games';
  box.append(h);
  past.forEach((p, i) => {
    const row = document.createElement('div');
    row.className = 'past';
    const s = scores(p);
    const label = document.createElement('span');
    label.textContent = `${new Date(p.created_ms).toLocaleDateString()} - ${teamName(p.home)} ${s.home}-${s.away} ${teamName(p.away)}`;
    const share = document.createElement('button');
    share.textContent = 'Share';
    share.onclick = () => shareLog(p);
    const del = document.createElement('button');
    del.textContent = 'Delete';
    del.className = 'ghost';
    del.onclick = async () => {
      if (!(await ask(`Delete the log of ${label.textContent}? It can't be shared again.`, 'Delete'))) return;
      const list = history();
      list.splice(i, 1);
      localStorage.setItem(KEY_HISTORY, JSON.stringify(list));
      renderHistory();
    };
    row.append(label, share, del);
    box.append(row);
  });
}

// ------------------------------------------------------------------ game

function buildScoreButtons() {
  const points = game.sport === 'basketball' ? [2, 1, 3] : [1];
  for (const side of ['home', 'away']) {
    const box = $(`.team[data-team=${side}] .score-buttons`);
    box.replaceChildren();
    box.classList.toggle('three', points.length > 1);
    for (const p of points) {
      const b = document.createElement('button');
      b.className = 'plus';
      b.textContent = `+${p}`;
      b.onclick = () => {
        buzz();
        add({ kind: 'score', team: side, points: p });
        toast(`${teamName(game[side])} +${p}`);
      };
      box.append(b);
    }
    const minus = document.createElement('button');
    minus.className = 'minus minus-row';
    minus.textContent = '−1';
    minus.onclick = () => minusOne(side);
    box.append(minus);
  }
}

/** -1 takes a point off the team's last score, so the video never shows the score go down. */
function minusOne(side) {
  const i = game.events.findLastIndex((e) => e.kind === 'score' && e.team === side);
  if (i < 0) {
    buzz([20, 60, 20]);
    toast(`${teamName(game[side])} has no score to fix`);
    return;
  }
  buzz();
  const e = game.events[i];
  e.points -= 1;
  if (e.points <= 0) {
    game.events.splice(i, 1);
    toast(`Removed ${teamName(game[side])}'s last score`);
  } else {
    toast(`${teamName(game[side])}'s last score is now +${e.points}`);
  }
  save();
  render();
}

$('#big').onclick = () => {
  const p = phase(game);
  buzz(40);
  if (p === 'ready') add({ kind: 'start' });
  else if (p === 'playing') add({ kind: 'pause' });
  else if (p === 'paused') add({ kind: 'resume' });
};

$('#tone').onclick = async () => {
  const btn = $('#tone');
  btn.disabled = true;
  btn.textContent = 'Playing...';
  try {
    const ms = await playTone();
    // Taps made while it played are already logged: keep time order.
    const at = game.events.findLastIndex((e) => e.ms <= ms) + 1;
    game.events.splice(at, 0, { ms, kind: 'tone' });
    save();
    toast('Sync tone played');
  } catch (err) {
    toast(`Could not play the tone: ${err.message || err}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Sync tone';
    render();
  }
};

$('#whistle').onclick = () => {
  buzz();
  add({ kind: 'whistle' });
  toast('Whistle marked');
};

$('#undo').onclick = async () => {
  const e = game.events.at(-1);
  if (!e) return;
  if (!(await ask(`Undo "${describe(e, game)}" at ${fmtTime(e.ms)}?`, 'Undo'))) return;
  game.events.pop();
  save();
  render();
};

$('#end-game').onclick = async () => {
  const p = phase(game);
  const text = p === 'ready'
    ? 'Leave this game? Nothing was recorded yet.'
    : 'End the game? You can come back to it if you tapped this by mistake.';
  if (!(await ask(text, p === 'ready' ? 'Leave' : 'End game'))) return;
  if (p === 'ready' && !game.events.length) {
    game = null;
    save();
  } else {
    add({ kind: 'end' });
    return;
  }
  render();
};

// ----------------------------------------------------------------- ended

$('#resume-game').onclick = () => {
  const i = game.events.findLastIndex((e) => e.kind === 'end');
  if (i >= 0) game.events.splice(i, 1);
  save();
  render();
};

$('#done').onclick = async () => {
  if (!(await ask('Start a new game? This log stays under "Earlier games" on this phone.', 'New game'))) return;
  const list = history();
  list.unshift(game);
  localStorage.setItem(KEY_HISTORY, JSON.stringify(list.slice(0, HISTORY_MAX)));
  game = null;
  save();
  render();
};

function fileOf(g) {
  const day = new Date(g.created_ms);
  const date = `${day.getFullYear()}-${String(day.getMonth() + 1).padStart(2, '0')}-${String(day.getDate()).padStart(2, '0')}`;
  const slug = (t) => (t.short || t.name).replace(/[^\w-]+/g, '').toLowerCase() || 'team';
  const name = `${date}_${slug(g.home)}-vs-${slug(g.away)}.recolog.json`;
  return new File([JSON.stringify(g, null, 1)], name, { type: 'application/json' });
}

async function shareLog(g) {
  const file = fileOf(g);
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: file.name });
      return;
    } catch (err) {
      if (err.name === 'AbortError') return;
    }
  }
  download(file);
}

function download(file) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  toast(`Saved ${file.name}`);
}

$('#share').onclick = () => shareLog(game);
$('#download').onclick = () => download(fileOf(game));

// ---------------------------------------------------------------- render

function show(id) {
  for (const s of $$('.screen')) s.hidden = s.id !== id;
}

let builtFor = null;

function render() {
  if (!game) {
    keepAwake(false);
    show('setup');
    showSetup();
    return;
  }
  const p = phase(game);
  if (p === 'ended') {
    keepAwake(false);
    renderEnded();
    show('ended');
    return;
  }
  keepAwake(true);
  show('game');
  if (builtFor !== game) {
    buildScoreButtons();
    builtFor = game;
  }
  const s = scores(game);
  for (const side of ['home', 'away']) {
    const el = $(`.team[data-team=${side}]`);
    el.style.setProperty('--c', game[side].color);
    $('.t-label', el).textContent = game[side].name;
    $('.score', el).textContent = s[side];
  }
  // What is happening now, and (smaller) what a tap does.
  const big = $('#big');
  big.className = `big ${p}`;
  big.innerHTML = p === 'ready' ? 'NOT STARTED<small>tap at kick-off to start</small>'
    : p === 'playing' ? 'PLAYING<small>tap to pause</small>'
      : 'PAUSED<small>tap to resume</small>';
  const last = game.events.at(-1);
  $('#undo').disabled = !last;
  $('#undo').textContent = last ? `Undo ${describe(last, game).toLowerCase()}` : 'Undo';
  $('#end-game').textContent = p === 'ready' && !game.events.length ? 'Back' : 'End game';
  tick();
}

function tick() {
  if (!game || phase(game) === 'ended' || $('#game').hidden) return;
  const p = phase(game);
  const start = eventAt('start');
  $('#clock').textContent = start ? fmtClock(Date.now() - start.ms) : '--:--';
  const status = $('#status');
  status.classList.toggle('paused', p === 'paused');
  $('#reminder').hidden = !needsReminder();
  if (p === 'ready') {
    const tones = game.events.filter((e) => e.kind === 'tone').length;
    status.textContent = tones ? `Synced (${tones} tone${tones > 1 ? 's' : ''})`
      : 'Start the cameras, then play the sync tone within a minute';
  } else if (p === 'playing') {
    status.textContent = 'Playing';
  } else {
    const secs = (Date.now() - eventAt('pause').ms) / 1000;
    status.textContent = secs < MIN_CUT_SECS ? `Paused ${fmtClock(secs * 1000)}` : `Paused ${fmtClock(secs * 1000)} - cut`;
  }
}
setInterval(tick, 500);

/** After a long pause (maybe half-time), until a tone is played. */
function needsReminder() {
  const now = Date.now();
  const long = REMIND_AFTER_PAUSE_SECS * 1000;
  let from = null; // start of the current pause
  let until = 0; // keep reminding until then after a long pause
  for (const e of game.events) {
    if (e.kind === 'pause') {
      from = e.ms;
    } else if (e.kind === 'resume') {
      if (from !== null && e.ms - from >= long) until = e.ms + REMIND_AFTER_RESUME_SECS * 1000;
      from = null;
    } else if (e.kind === 'tone') {
      from = null;
      until = 0;
    }
  }
  if (phase(game) === 'paused' && from !== null) return now - from >= long;
  return now < until;
}

function renderEnded() {
  const s = scores(game);
  $('#final').textContent = `${teamName(game.home)} ${s.home} - ${s.away} ${teamName(game.away)}`;
  const start = eventAt('start');
  const end = eventAt('end');
  let pausedMs = 0;
  let pauses = 0;
  let from = null;
  for (const e of game.events) {
    if (e.kind === 'pause') from = e.ms;
    else if ((e.kind === 'resume' || e.kind === 'end') && from !== null) {
      if (e.ms - from >= MIN_CUT_SECS * 1000) {
        pausedMs += e.ms - from;
        pauses += 1;
      }
      from = null;
    }
  }
  const tones = game.events.filter((e) => e.kind === 'tone').length;
  const total = start && end ? end.ms - start.ms : 0;
  $('#summary').textContent = `${fmtClock(total)} from start to end; ${pauses} stoppage${pauses === 1 ? '' : 's'} `
    + `(${fmtClock(pausedMs)}) to cut. ${tones ? `${tones} sync tone${tones > 1 ? 's' : ''}.` : 'No sync tone: line the log up by hand in Reco.'}`;
  const list = $('#events');
  list.replaceChildren(...game.events.map((e) => {
    const li = document.createElement('li');
    li.textContent = `${fmtTime(e.ms)}  ${describe(e, game)}`;
    return li;
  }));
}

if ('serviceWorker' in navigator && location.protocol !== 'file:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

render();
