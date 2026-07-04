/* Connect Four — frontend. All rules live server-side in the Python engine. */
"use strict";

const ROWS = 6, COLS = 7;
const COLOR = { 1: "red", "-1": "gold" };

const $ = (id) => document.getElementById(id);
const boardInner = $("boardInner");
const discsEl = $("discs");
const hitCols = $("hitCols");
const colGlow = $("colGlow");
const ghost = $("ghost");
const statusEl = $("status");
const banner = $("banner");
const bannerText = $("bannerText");
const bannerDisc = $("bannerDisc");

let game = null;       // last server state
let busy = false;      // block input during requests/animations
let muted = localStorage.getItem("c4mute") === "1";
let aiMode = localStorage.getItem("c4mode") === "ai";
let scores = JSON.parse(localStorage.getItem("c4scores") || '{"1":0,"-1":0}');
const AI_SIMS = 400;
const BOT_NAME = "MCTS Bot";

/* ---------------- names & scores (persisted) ---------------- */
for (const [id, key, fallback] of [["name1", "c4name1", "Player 1"], ["name2", "c4name2", "Player 2"]]) {
  const el = $(id);
  el.textContent = localStorage.getItem(key) || fallback;
  el.addEventListener("blur", () => {
    el.textContent = el.textContent.trim().slice(0, 14) || fallback;
    localStorage.setItem(key, el.textContent);
    updateStatus();
  });
  el.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); el.blur(); } });
}
const playerName = (p) => (p === 1 ? $("name1") : $("name2")).textContent;

function renderScores() {
  $("score1").textContent = scores["1"];
  $("score2").textContent = scores["-1"];
  localStorage.setItem("c4scores", JSON.stringify(scores));
}

/* ---------------- sound (synthesized, no assets) ---------------- */
let actx = null;
function audio() {
  if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
  if (actx.state === "suspended") actx.resume();
  return actx;
}
function tone(freq, t0, dur, type = "sine", gain = 0.18) {
  const ctx = audio();
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = type;
  o.frequency.setValueAtTime(freq, ctx.currentTime + t0);
  g.gain.setValueAtTime(0, ctx.currentTime + t0);
  g.gain.linearRampToValueAtTime(gain, ctx.currentTime + t0 + 0.012);
  g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + t0 + dur);
  o.connect(g).connect(ctx.destination);
  o.start(ctx.currentTime + t0);
  o.stop(ctx.currentTime + t0 + dur + 0.05);
}
function sndDrop() {
  if (muted) return;
  tone(170, 0, 0.12, "sine", 0.25);
  tone(90, 0.015, 0.16, "triangle", 0.2);
}
function sndWin() {
  if (muted) return;
  [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => tone(f, i * 0.11, 0.3, "triangle", 0.16));
}
$("muteBtn").textContent = muted ? "🔇" : "🔊";
$("muteBtn").addEventListener("click", () => {
  muted = !muted;
  localStorage.setItem("c4mute", muted ? "1" : "0");
  $("muteBtn").textContent = muted ? "🔇" : "🔊";
});

/* ---------------- board interaction ---------------- */
for (let c = 0; c < COLS; c++) {
  const strip = document.createElement("div");
  strip.className = "hit-col";
  strip.dataset.col = c;
  strip.addEventListener("pointerenter", () => showPreview(c));
  strip.addEventListener("pointerleave", hidePreview);
  strip.addEventListener("click", () => dropIn(c));
  hitCols.appendChild(strip);
}
document.addEventListener("keydown", (e) => {
  if (document.activeElement?.isContentEditable) return;
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= 7) dropIn(n - 1);
});

const humanTurn = () => game && !(aiMode && game.current_player === -1);

function showPreview(c) {
  if (!game || game.done || busy || !humanTurn()) return;
  ghost.className = `ghost-disc show ${COLOR[game.current_player]}`;
  ghost.style.left = `calc(var(--pad) + (100% - 2 * var(--pad)) / 7 * ${c + 0.1})`;
  colGlow.style.opacity = "1";
  colGlow.style.transform = `translateX(${c * 100}%)`;
}
function hidePreview() {
  ghost.classList.remove("show");
  colGlow.style.opacity = "0";
}

/* ---------------- game flow ---------------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) throw Object.assign(new Error("api"), { status: res.status });
  return res.json();
}

async function newGame(clearAnim) {
  busy = true;
  hidePreview();
  hideThinking();
  banner.classList.remove("show");
  if (clearAnim && discsEl.children.length) await sweepBoard();
  discsEl.innerHTML = "";
  game = await api("/api/games", { method: "POST" });
  busy = false;
  updateStatus();
}

function sweepBoard() {
  const h = boardInner.clientHeight;
  const discs = [...discsEl.children];
  discs.forEach((d, i) => {
    d.animate(
      [{ transform: "translateY(0)", opacity: 1 }, { transform: `translateY(${h}px)`, opacity: 0.4 }],
      { duration: 420, delay: i * 14, easing: "cubic-bezier(0.5, 0, 1, 0.6)", fill: "forwards" }
    );
  });
  return new Promise((r) => setTimeout(r, 420 + discs.length * 14));
}

async function dropIn(col) {
  if (!game || game.done || busy || !humanTurn()) return;
  busy = true;
  hideThinking();
  let st;
  try {
    st = await api(`/api/games/${game.id}/move`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ col }),
    });
  } catch (e) {
    busy = false;
    if (e.status === 400) {
      statusEl.classList.add("shake");
      setTimeout(() => statusEl.classList.remove("shake"), 400);
    } else if (e.status === 404) {
      newGame(false); // server restarted — start fresh
    }
    return;
  }
  game = st;
  busy = false;
  updateStatus();
  const settled = animateDrop(st.last_move);
  if (st.done) {
    busy = true; // block input until the winning disc lands
    hidePreview();
    await settled;
    endRound(st);
    return;
  }
  if (aiMode && game.current_player === -1) {
    hidePreview();
    aiTurn();
    return;
  }
  // refresh preview color for the next player if pointer is still on a column
  const hovered = document.querySelector(".hit-col:hover");
  if (hovered) showPreview(+hovered.dataset.col);
  else hidePreview();
}

/* ---------------- AI opponent (MCTS) ---------------- */
async function aiTurn() {
  busy = true;
  statusEl.textContent = `${BOT_NAME} is thinking…`;
  $("card2").classList.add("thinking");
  let st;
  try {
    st = await api(`/api/games/${game.id}/ai-move`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sims: AI_SIMS }),
    });
  } catch {
    $("card2").classList.remove("thinking");
    busy = false;
    statusEl.textContent = "AI failed to move — try again";
    return;
  }
  $("card2").classList.remove("thinking");
  game = st;
  showThinking(st.ai);
  const settled = animateDrop(st.last_move);
  if (st.done) {
    await settled;
    endRound(st);
    return;
  }
  busy = false;
  updateStatus();
  const hovered = document.querySelector(".hit-col:hover");
  if (hovered) showPreview(+hovered.dataset.col);
}

/* visit-share bars over the columns + confidence meter */
function showThinking(ai) {
  const bars = $("aiBars");
  bars.innerHTML = "";
  const maxP = Math.max(...ai.policy, 1e-9);
  const best = ai.policy.indexOf(maxP);
  const top3 = [...ai.policy.keys()].sort((a, b) => ai.policy[b] - ai.policy[a]).slice(0, 3);
  const labeled = new Set(top3.filter((c) => ai.policy[c] >= 0.05));
  for (let c = 0; c < COLS; c++) {
    const cell = document.createElement("div");
    cell.className = "ai-cell";
    if (labeled.has(c)) {
      const pct = document.createElement("span");
      pct.className = "ai-pct";
      pct.textContent = `${Math.round(ai.policy[c] * 100)}%`;
      cell.appendChild(pct);
    }
    const bar = document.createElement("div");
    bar.className = "ai-bar" + (c === best ? " best" : "");
    bar.style.height = "0%";
    cell.appendChild(bar);
    bars.appendChild(cell);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => { bar.style.height = `${(ai.policy[c] / maxP) * 72}%`; })
    );
  }
  bars.classList.add("show");
  const p = Math.round(((ai.value + 1) / 2) * 100);
  $("confFill").style.width = `${p}%`;
  $("confLabel").textContent = `confidence ${p}%`;
}
function hideThinking() {
  $("aiBars").classList.remove("show");
}

/* mode toggle */
function applyMode() {
  document.body.classList.toggle("ai-mode", aiMode);
  $("modeBtn").textContent = aiMode ? "👥 2 Players" : "🤖 vs AI";
  const n2 = $("name2");
  if (aiMode) {
    n2.dataset.saved = n2.textContent;
    n2.textContent = BOT_NAME;
  } else {
    n2.textContent = localStorage.getItem("c4name2") || n2.dataset.saved || "Player 2";
    $("confLabel").textContent = "confidence —";
  }
}
$("modeBtn").addEventListener("click", () => {
  if (busy) return;
  aiMode = !aiMode;
  localStorage.setItem("c4mode", aiMode ? "ai" : "2p");
  applyMode();
  newGame(true);
});

function animateDrop({ row, col, player }) {
  const d = document.createElement("div");
  d.className = `disc ${COLOR[player]}`;
  d.dataset.cell = `${row},${col}`;
  const cellH = boardInner.clientHeight / ROWS;
  d.style.left = `${(col / COLS) * 100}%`;
  d.style.top = `${((ROWS - 1 - row) / ROWS) * 100}%`;
  discsEl.appendChild(d);

  const fall = (ROWS - row) * cellH + cellH * 0.6; // from above the frame
  const dur = 130 + Math.sqrt(fall) * 26;
  const bounce = Math.min(cellH * 0.22, 14);
  const anim = d.animate(
    [
      { transform: `translateY(${-fall}px)`, easing: "cubic-bezier(0.4, 0, 1, 0.6)" },
      { transform: "translateY(0)", offset: 0.62, easing: "cubic-bezier(0, 0.4, 0.4, 1)" },
      { transform: `translateY(${-bounce}px)`, offset: 0.8, easing: "cubic-bezier(0.5, 0, 1, 0.6)" },
      { transform: "translateY(0)" },
    ],
    { duration: dur, easing: "linear" }
  );
  setTimeout(sndDrop, dur * 0.6);
  return anim.finished.catch(() => {});
}

function updateStatus() {
  if (!game) return;
  $("card1").classList.toggle("active", !game.done && game.current_player === 1);
  $("card2").classList.toggle("active", !game.done && game.current_player === -1);
  if (!game.done) statusEl.textContent = `${playerName(game.current_player)}'s turn`;
}

function endRound(st) {
  $("card1").classList.remove("active");
  $("card2").classList.remove("active");
  const winSet = new Set(st.win_line.map(([r, c]) => `${r},${c}`));
  for (const d of discsEl.children) {
    d.classList.add(winSet.has(d.dataset.cell) ? "win" : "dim");
    if (winSet.size === 0) d.classList.remove("dim"); // draw: leave board lit
  }
  if (st.winner !== 0) {
    scores[String(st.winner)] += 1;
    renderScores();
    statusEl.textContent = `${playerName(st.winner)} wins the round!`;
    bannerText.textContent = `${playerName(st.winner)} wins! 🎉`;
    bannerDisc.className = `banner-disc ${COLOR[st.winner]} ${COLOR[st.winner] === "red" ? "red" : "gold"}`;
    bannerDisc.classList.add("chip"); // reuse chip gradient classes
    sndWin();
    confetti(st.winner);
  } else {
    statusEl.textContent = "It's a draw!";
    bannerText.textContent = "It's a draw 🤝";
    bannerDisc.className = "banner-disc draw";
  }
  setTimeout(() => banner.classList.add("show"), 900);
  busy = false;
}

$("newRound").addEventListener("click", () => { if (!busy) newGame(true); });
$("playAgain").addEventListener("click", () => { if (!busy) newGame(true); });

/* ---------------- confetti ---------------- */
const cv = $("confetti"), cx = cv.getContext("2d");
function confetti(winner) {
  cv.width = innerWidth * devicePixelRatio;
  cv.height = innerHeight * devicePixelRatio;
  cx.scale(devicePixelRatio, devicePixelRatio);
  const base = winner === 1
    ? ["#f43f5e", "#ff9d9d", "#ffffff", "#fda4af"]
    : ["#fbbf24", "#ffe9a3", "#ffffff", "#fcd34d"];
  const parts = Array.from({ length: 160 }, () => ({
    x: innerWidth / 2 + (Math.random() - 0.5) * innerWidth * 0.4,
    y: innerHeight * 0.35,
    vx: (Math.random() - 0.5) * 14,
    vy: -6 - Math.random() * 10,
    w: 5 + Math.random() * 7,
    h: 8 + Math.random() * 8,
    rot: Math.random() * Math.PI,
    vr: (Math.random() - 0.5) * 0.3,
    color: base[(Math.random() * base.length) | 0],
    life: 1,
  }));
  const t0 = performance.now();
  (function tick(t) {
    const dt = Math.min((t - (tick.last || t0)) / 16.7, 3);
    tick.last = t;
    cx.clearRect(0, 0, innerWidth, innerHeight);
    let alive = false;
    for (const p of parts) {
      p.vy += 0.35 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.rot += p.vr * dt;
      p.life -= 0.004 * dt;
      if (p.life <= 0 || p.y > innerHeight + 30) continue;
      alive = true;
      cx.save();
      cx.translate(p.x, p.y);
      cx.rotate(p.rot);
      cx.globalAlpha = Math.max(p.life, 0);
      cx.fillStyle = p.color;
      cx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      cx.restore();
    }
    if (alive) requestAnimationFrame(tick);
    else cx.clearRect(0, 0, innerWidth, innerHeight);
  })(t0);
}

/* ---------------- boot ---------------- */
renderScores();
applyMode();
newGame(false);
