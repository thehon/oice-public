// oice training-process explainer: renders every frame deterministically, then dumps PNG data URLs into #out.
const W = 800, H = 450, FPS = 20;
const C = {
  bg: "#0d1117", panel: "#161b22", line: "#30363d", fg: "#e6edf3", muted: "#9198a1",
  us: "#4cc483", them: "#f09a45", exp: "#e5534b", champ: "#e3b341", scripted: "#8b949e", blue: "#6cb6ff",
};
const SANS = '"DejaVu Sans", Arial, sans-serif', MONO = '"DejaVu Sans Mono", monospace';
const SCENES = [
  { t0: 0.0, t1: 3.0, key: "Java", step: "1", title: "The real game", cap: "FightingICE 7.1 in Java. Every agent sees the fight 14 frames late." },
  { t0: 3.0, t1: 5.8, key: "C engine", step: "2", title: "Rewritten in C", cap: "Same combat rules, millions of frames a second, checked against recorded Java games." },
  { t0: 5.8, t1: 8.6, key: "PufferLib", step: "3", title: "3,840 games at once", cap: "PufferLib's GPU PPO trainer plays thousands of simulated games in parallel." },
  { t0: 8.6, t1: 12.8, key: "League", step: "4", title: "Who it fights", cap: "Every training game draws an opponent: itself, its past, or a league built to attack it." },
  { t0: 12.8, t1: 15.6, key: "Generations", step: "5", title: "League generations", cap: "Exploiters attack each champion; new champions train against everything so far." },
  { t0: 15.6, t1: 19.0, key: "BlackMamba", step: "6", title: "Back in the real game", cap: "One plain network, never trained against BlackMamba, in real time." },
];
const SLOW = 1.5; SCENES.forEach(s => { s.t0 *= SLOW; s.t1 *= SLOW; });
const T = SCENES[SCENES.length - 1].t1;
const cv = document.getElementById("c"), g = cv.getContext("2d");
const IMG = {};

function hash(a, b = 0) { let h = (a * 374761393 + b * 668265263) | 0; h = (h ^ (h >>> 13)) * 1274126177 | 0; return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = x => { x = clamp(x); return x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2; };
function rr(x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
function text(s, x, y, { size = 14, font = SANS, weight = "400", color = C.fg, align = "left", base = "alphabetic" } = {}) {
  g.font = `${weight} ${size}px ${font}`; g.fillStyle = color; g.textAlign = align; g.textBaseline = base; g.fillText(s, x, y);
}
function panel(x, y, w, h, stroke, fill = C.panel) { rr(x, y, w, h, 10); g.fillStyle = fill; g.fill(); g.lineWidth = 2; g.strokeStyle = stroke; g.stroke(); }
function arrow(x1, y1, x2, y2, color, p = 1, width = 3) {
  const x = x1 + (x2 - x1) * p, y = y1 + (y2 - y1) * p;
  g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x, y); g.stroke();
  if (p > 0.05) { const a = Math.atan2(y2 - y1, x2 - x1); g.fillStyle = color; g.beginPath(); g.moveTo(x, y); g.lineTo(x - 12 * Math.cos(a - .45), y - 12 * Math.sin(a - .45)); g.lineTo(x - 12 * Math.cos(a + .45), y - 12 * Math.sin(a + .45)); g.closePath(); g.fill(); }
}
function sprite(anim, frame, cx, ground, { flip = false, alpha = 1, scale = 1 } = {}) {
  const list = IMG[anim]; const im = list[((frame % list.length) + list.length) % list.length];
  const w = im.width * scale, h = im.height * scale;
  g.save(); g.globalAlpha *= alpha; g.translate(cx, ground);
  if (flip) g.scale(-1, 1);
  g.drawImage(im, -w / 2, -h, w, h); g.restore();
}
function arena(x, y, w, h, label, scale) {
  panel(x, y, w, h, C.them, "#1a1510");
  g.strokeStyle = "#3a2d1c"; g.lineWidth = 2; g.beginPath(); g.moveTo(x + 14, y + h - 28); g.lineTo(x + w - 14, y + h - 28); g.stroke();
  text(label, x + 14, y + 22, { size: 12 * Math.max(scale, .85), font: MONO, color: C.them });
  return y + h - 28;
}
function fmt(n) { return Math.floor(n).toLocaleString("en-US"); }

function header(sc, a) {
  g.globalAlpha = a;
  text(`STEP ${sc.step} / 6`, 32, 40, { size: 12, font: MONO, color: C.muted, weight: "700" });
  text(sc.title, 32, 72, { size: 28, weight: "700" });
  text(sc.cap, 32, 98, { size: 14, color: C.muted });
  g.globalAlpha = 1;
}
function progress(t) {
  const x0 = 32, y = 428, w = (W - 64 - 5 * 6) / 6;
  SCENES.forEach((s, i) => {
    const x = x0 + i * (w + 6), p = clamp((t - s.t0) / (s.t1 - s.t0));
    rr(x, y, w, 4, 2); g.fillStyle = C.line; g.fill();
    if (p > 0) { rr(x, y, Math.max(4, w * p), 4, 2); g.fillStyle = t >= s.t0 && t < s.t1 ? C.us : "#2f6f4c"; g.fill(); }
    text(s.key, x, y - 7, { size: 10.5, font: MONO, color: t >= s.t0 && t < s.t1 ? C.fg : C.muted });
  });
}

// ---- scenes ----
function s1(t, u) {
  const gy = arena(60, 118, 680, 272, "FIGHTINGICE 7.1 · JAVA · 60 FRAMES A SECOND", 1);
  const f = Math.floor(t * 60);
  sprite("STAND", f, 300, gy, { scale: 1.25 });
  sprite("STAND_FB", f - 14, 500, gy, { flip: true, alpha: .42, scale: 1.25 });
  sprite("STAND_FB", f, 500, gy, { flip: true, scale: 1.25 });
  text("our agent", 300, gy + 20, { size: 12, font: MONO, color: C.us, align: "center" });
  text("opponent", 500, gy + 20, { size: 12, font: MONO, color: C.them, align: "center" });
  const a = clamp((u - .25) * 3);
  g.globalAlpha = a;
  rr(560, 150, 160, 52, 8); g.fillStyle = "#0d1117cc"; g.fill();
  text("faded figure = what", 572, 172, { size: 12, color: C.fg });
  text("our agent sees: 14", 572, 188, { size: 12, color: C.fg });
  text("frames ago", 572, 200 + 4, { size: 12, color: C.fg });
  g.globalAlpha = 1;
}
function s2(t, u) {
  const gy = arena(32, 128, 290, 190, "JAVA GAME", .9);
  const f = Math.floor(t * 60);
  sprite("STAND", f, 130, gy, { scale: .8 }); sprite("STAND_FB", f, 230, gy, { flip: true, scale: .8 });
  text("60 frames / s", 177, 342, { size: 15, font: MONO, color: C.them, align: "center", weight: "700" });
  arrow(336, 222, 456, 222, C.fg, ease(u * 2.5));
  g.globalAlpha = clamp(u * 3 - .2); text("rewritten in C", 396, 210, { size: 12, font: MONO, color: C.muted, align: "center" }); g.globalAlpha = 1;
  const b = clamp(u * 2.2 - .35);
  g.globalAlpha = b;
  panel(470, 128, 298, 190, C.us, "#101a14");
  text("C ENGINE", 484, 150, { size: 12, font: MONO, color: C.us });
  text("hit boxes · motion tables · energy", 484, 178, { size: 12.5, color: C.muted });
  text("projectiles · guarding · combos", 484, 196, { size: 12.5, color: C.muted });
  const k = clamp((u - .35) / .5);
  const v = 60 * Math.pow(1e6 / 60, ease(k));
  text(fmt(v) + (k >= 1 ? "+" : ""), 619, 262, { size: 34, font: MONO, weight: "700", color: C.us, align: "center" });
  text("frames / s, one GPU", 619, 290, { size: 12, font: MONO, color: C.muted, align: "center" });
  g.globalAlpha = 1;
  const chips = ["hit boxes", "combos", "projectiles", "energy", "guarding"];
  text("checked frame by frame against recorded Java games:", 32, 360, { size: 12.5, color: C.muted });
  chips.forEach((c, i) => {
    const a = clamp((u - .45 - i * .08) * 6); if (a <= 0) return;
    g.globalAlpha = a; const x = 32 + i * 148;
    rr(x, 370, 138, 26, 13); g.fillStyle = "#13261b"; g.fill();
    text("✓ " + c, x + 12, 388, { size: 12.5, color: C.us, weight: "700" }); g.globalAlpha = 1;
  });
}
function s3(t, u) {
  const cols = 64, rows = 60, x0 = 80, y0 = 116, cw = 10, ch = 3.95;
  const tick = Math.floor(t * 12);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const i = r * cols + c, on = (c + r * .9) < u * 2.4 * (cols + rows * .9);
    let col = "#1b222b";
    if (on) { const h = hash(i, tick); col = h < .45 ? "#2f8f5e" : h < .7 ? "#b86f2a" : h < .93 ? "#24453a" : C.fg; }
    g.fillStyle = col; g.fillRect(x0 + c * cw, y0 + r * ch, cw - 2, ch - 1.2);
  }
  const n = Math.min(3840, Math.floor(3840 * clamp(u * 2.4)));
  g.drawImage(IMG.PUFFER[0], 650, 22, 44, 44);
  text("PufferLib", 700, 50, { size: 15, weight: "700", color: C.fg });
  text(fmt(n), 80, 408, { size: 22, font: MONO, weight: "700", color: C.us });
  text("games in parallel", 80, 384, { size: 12, font: MONO, color: C.muted });
  const steps = 1.5e9 * Math.pow(clamp((u - .1) / .85), 1.6);
  text(fmt(steps), 720, 408, { size: 22, font: MONO, weight: "700", color: C.us, align: "right" });
  text("training steps (of 1.5 billion)", 720, 384, { size: 12, font: MONO, color: C.muted, align: "right" });
}
const LEAGUE = [["champ", C.champ]].concat(Array(4).fill(["exp", C.exp]), Array(6).fill(["clone", C.them]), Array(4).fill(["bot", C.scripted]));
function s4(t, u, st) {
  const L = { x: 170, y: 262 };
  const groups = [
    { name: "itself", share: "25%", y: 150, nodes: [{ x: 430, y: 166, c: C.us, ring: true }] },
    { name: "past selves, sampled toward those it loses to", share: "37.5%", y: 214, nodes: [] },
    { name: "league of 15", share: "37.5%", y: 300, nodes: [] },
  ];
  const pool = Math.min(26, 3 + Math.floor(st * 6.5));
  for (let i = 0; i < pool; i++) groups[1].nodes.push({ x: 430 + (i % 13) * 24, y: 232 + Math.floor(i / 13) * 22, c: "#2f8f5e" });
  LEAGUE.forEach(([k, c], i) => groups[2].nodes.push({ x: 430 + i * 22, y: 318, c }));
  // beams
  const period = .22, k0 = Math.floor(st / period);
  for (let k = Math.max(0, k0 - 3); k <= k0; k++) {
    const age = st - k * period; if (age < 0) continue;
    const r = hash(k, 7), gi = r < .25 ? 0 : r < .625 ? 1 : 2;
    const nodes = groups[gi].nodes; const nd = nodes[Math.floor(hash(k, 11) * nodes.length)];
    const p = clamp(age / .14), fade = clamp(1 - (age - .14) / .55);
    g.globalAlpha = fade; g.strokeStyle = gi === 2 ? nd.c : C.us; g.lineWidth = 2.5;
    g.beginPath(); g.moveTo(L.x + 46, L.y); g.lineTo(L.x + 46 + (nd.x - L.x - 46) * p, L.y + (nd.y - L.y) * p); g.stroke();
    if (p >= 1) { g.beginPath(); g.arc(nd.x, nd.y, 13, 0, 7); g.lineWidth = 2; g.stroke(); }
    g.globalAlpha = 1;
  }
  g.beginPath(); g.arc(L.x, L.y, 46, 0, 7); g.fillStyle = "#13261b"; g.fill(); g.lineWidth = 3; g.strokeStyle = C.us; g.stroke();
  text("learner", L.x, L.y + 5, { size: 15, weight: "700", color: C.us, align: "center" });
  groups.forEach(gr => {
    text(gr.share, 380, gr.y + 2, { size: 15, font: MONO, weight: "700", color: C.fg });
    text(gr.name, 430, gr.y, { size: 12.5, color: C.muted });
    gr.nodes.forEach(n => { g.beginPath(); g.arc(n.x, n.y, 7.5, 0, 7); if (n.ring) { g.lineWidth = 3; g.strokeStyle = n.c; g.stroke(); } else { g.fillStyle = n.c; g.fill(); } });
  });
  const leg = [["last champion", C.champ], ["exploiters", C.exp], ["bot clones", C.them], ["scripted", C.scripted]];
  let x = 430;
  leg.forEach(([s, c]) => { g.beginPath(); g.arc(x, 352, 5.5, 0, 7); g.fillStyle = c; g.fill(); text(s, x + 10, 356, { size: 12, color: C.muted }); x += 26 + g.measureText(s).width; });
  text("exploiters: trained only to beat the champion", 430, 380, { size: 11.5, color: C.muted });
  text("bot clones: learned from 3,500 recorded Java games", 430, 396, { size: 11.5, color: C.muted });
}
function s5(t, u) {
  const bx = i => 48 + i * 182, by = 178, bw = 158, bh = 84;
  for (let i = 0; i < 4; i++) {
    const a = clamp((u - i * .15) * 6); if (a <= 0) continue;
    const lost = u > .72 && i > 0, ship = u > .72 && i === 0;
    g.globalAlpha = a * (lost ? .45 : 1);
    panel(bx(i), by, bw, bh, ship ? C.champ : lost ? C.line : C.us, ship ? "#231d0e" : C.panel);
    text(`Generation ${i + 1}`, bx(i) + 14, by + 30, { size: 16, weight: "700", color: ship ? C.champ : C.fg });
    text("champion", bx(i) + 14, by + 52, { size: 12.5, color: C.muted });
    // exploiters
    const ea = clamp((u - i * .15 - .07) * 6);
    for (let e = 0; e < 4; e++) {
      g.globalAlpha = a * ea * (lost ? .45 : 1);
      const ex = bx(i) + 22 + e * 38, ey = by + bh + 46;
      g.strokeStyle = C.exp; g.lineWidth = 1.5; g.beginPath(); g.moveTo(ex, ey - 8); g.lineTo(ex, by + bh + 4); g.stroke();
      g.beginPath(); g.arc(ex, ey, 7, 0, 7); g.fillStyle = C.exp; g.fill();
    }
    if (i < 3 && u > (i + 1) * .15) { g.globalAlpha = lost ? .45 : 1; arrow(bx(i) + bw + 2, by + bh / 2, bx(i + 1) - 4, by + bh / 2, C.muted, 1, 2); }
    g.globalAlpha = 1;
    if (lost) text("lost to Gen 1", bx(i) + 14, by + 72, { size: 12, font: MONO, color: C.exp });
    if (ship) { rr(bx(i) + 14, by + 60, 74, 18, 9); g.fillStyle = C.champ; g.fill(); text("SHIPPED", bx(i) + 51, by + 73, { size: 11, font: MONO, weight: "700", color: "#231d0e", align: "center" }); }
  }
  g.globalAlpha = clamp((u - .07) * 6);
  text("4 exploiters per champion: standard, defensive, aggressive, zoning", 48, 328 + 22, { size: 12.5, color: C.exp });
  g.globalAlpha = clamp((u - .74) * 5);
  text("Every later champion lost to the first one head to head, by 160–283 HP a game.", 48, 388, { size: 14, color: C.fg });
  g.globalAlpha = 1;
}
function s6(t, u) {
  const gy = arena(32, 118, 430, 290, "FIGHTINGICE 7.1 · JAVA · REAL TIME", 1);
  const f = Math.floor(t * 60);
  sprite("STAND_FB", f, 190, gy, { scale: 1.15 });
  sprite("STAND_RECOV", f, 330, gy, { flip: true, scale: 1.15 });
  text("our agent", 190, gy + 20, { size: 12, font: MONO, color: C.us, align: "center" });
  text("BlackMamba", 330, gy + 20, { size: 12, font: MONO, color: C.them, align: "center" });
  const rows = [["+387", "HP a game, real time"], ["352 / 400", "matches won"], ["800 / 800", "vs eight other competition bots"]];
  rows.forEach(([big, small], i) => {
    const a = clamp((u - .12 - i * .14) * 5); if (a <= 0) return;
    g.globalAlpha = a; const y = 176 + i * 80;
    text(big, 488, y, { size: 34, font: MONO, weight: "700", color: i === 0 ? C.us : C.fg });
    text(small, 488, y + 22, { size: 13, color: C.muted }); g.globalAlpha = 1;
  });
}

function draw(t) {
  g.fillStyle = C.bg; g.fillRect(0, 0, W, H);
  const i = SCENES.findIndex(s => t < s.t1), sc = SCENES[i < 0 ? SCENES.length - 1 : i];
  const st = t - sc.t0, u = st / (sc.t1 - sc.t0), a = .15 + .85 * clamp(st / .3);
  header(sc, a);
  g.globalAlpha = a;
  [s1, s2, s3, s4, s5, s6][SCENES.indexOf(sc)](t, u, st);
  g.globalAlpha = 1;
  progress(t);
}

window.addEventListener("load", () => {
  for (const k of Object.keys(SPR)) IMG[k] = [...document.querySelectorAll(`img[data-a="${k}"]`)];
  const k = +(location.hash.slice(1) || 0);
  draw(k / FPS);
});
