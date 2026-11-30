"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const SPOKEN = new Set(["plan_started", "step_started", "check_passed", "check_failed", "step_failed", "plan_done", "plan_stopped", "paused", "resumed", "step_replaced", "step_skipped"]);
const LOG_CAP = 200, REPLAY_FALLBACK = 60, STICK_PX = 60;

const targetName = id => String(id || "").split("_").pop();
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const skillName = id => /^pick_place_/.test(id || "") ? cap(targetName(id)) + " to the box" : cap(String(id || "").replace(/_/g, " "));
const frameUrl = p => "/frame?path=" + encodeURIComponent(p);
const fmt1 = v => (typeof v === "number" ? v.toFixed(1) : v);
// ElevenLabs expressive tags such as "[happy]" are for the voice, not for reading.
const cleanSpeech = t => String(t || "").replace(/\[[^\]]{1,40}\]/g, "").replace(/\s{2,}/g, " ").trim();

let steps = [];                    // {id, status, attempt}
let plan = {phase: "idle"};        // idle | running | paused | stopped | done | failed
let status = null, ar = 4 / 3;
let lastStarted = null;            // {skill, attempt} from the latest step_started
// The overlay shows one skill at a time: its demo start positions and, from its own feasibility
// result, where its target is now. Results are kept per skill because the agent checks several
// skills in one turn and they arrive in any order.
let focusSkill = null, coverage = null, feas = null;
const covBySkill = {}, feasBySkill = {};
const mq = {};
let mqFocus = null, lastQuestion = "";
let micOn = false, voiceConnected = null;
const lastParams = {};

/* ---------- theme ---------- */
const ICON = {
  sun: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4 6 18M18 6l1.4-1.4"/></svg>',
  moon: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z"/></svg>',
  mic: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>',
  micOff: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M3 3l18 18"/></svg>',
  sound: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4"/></svg>',
  spinner: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 1 0 9 9"/></svg>',
};
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  const label = t === "dark" ? "Switch to light theme" : "Switch to dark theme";
  const btn = $("themeBtn");
  // Show the theme the button switches to.
  btn.innerHTML = t === "dark" ? ICON.sun : ICON.moon;
  btn.setAttribute("aria-label", label);
  btn.title = label;
  try { localStorage.setItem("theme", t); } catch (_) {}
}
let startTheme = "light";
try { startTheme = new URLSearchParams(location.search).get("theme") || localStorage.getItem("theme") || "light"; } catch (_) {}
setTheme(startTheme === "dark" ? "dark" : "light");
$("themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

/* ---------- controls ---------- */
async function post(path, body) {
  try {
    const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
    return await r.json();
  } catch (_) { return {ok: false, error: "no connection"}; }
}
let stopTimer = null;
function fireStop() {
  post("/control/stop");
  const b = $("stopBtn");
  b.classList.add("sent");
  $("stopLabel").textContent = "Sent";
  clearTimeout(stopTimer);
  stopTimer = setTimeout(() => { b.classList.remove("sent"); $("stopLabel").textContent = "Stop"; }, 2000);
}
// Pointer-down, not click: the stop must not wait for the finger to lift. A click with
// detail 0 is a keyboard activation.
$("stopBtn").addEventListener("pointerdown", fireStop);
$("stopBtn").addEventListener("click", e => { if (e.detail === 0) fireStop(); });

async function setMicRemote(on) {
  const r = await post("/control/ptt", typeof on === "boolean" ? {on} : {});
  if (r.ok === false) flashMeta("Voice session not running");
  return r;
}
$("talkBtn").onclick = () => setMicRemote(!micOn);
function setMic(on) {
  micOn = !!on;
  $("talkBtn").setAttribute("aria-pressed", micOn);
  $("talkLabel").textContent = micOn ? "Listening" : "Talk";
  if (!micOn) setLevel(0);
}

const isTextField = el => !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
let spaceHeld = false;
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { fireStop(); return; }
  if (e.code === "Space" && !isTextField(e.target)) {
    e.preventDefault();
    if (!e.repeat && !spaceHeld && !micOn) { spaceHeld = true; setMicRemote(true); }
  }
});
document.addEventListener("keyup", e => {
  if (e.code === "Space" && !isTextField(e.target)) {
    e.preventDefault();
    if (spaceHeld) { spaceHeld = false; setMicRemote(false); }
  }
});
window.addEventListener("blur", () => { if (spaceHeld) { spaceHeld = false; setMicRemote(false); } });

/* ---------- voice pill ---------- */
let voice = {state: "idle", line: "", latency: null};
let metaFlash = null;
function flashMeta(text) {
  $("pillMeta").textContent = text;
  clearTimeout(metaFlash);
  metaFlash = setTimeout(renderPill, 3000);
}
function setLevel(rms) {
  const lvl = Math.min(1, Math.sqrt(Math.max(0, rms) * 6));
  $("pillDisc").style.setProperty("--lvl", lvl.toFixed(2));
}
function renderPill() {
  const pill = $("pill");
  let state = voice.state;
  if (state === "idle" && voiceConnected === false) state = "offline";
  pill.dataset.state = state;
  const icon = {idle: ICON.mic, offline: ICON.micOff, listening: ICON.mic, thinking: ICON.spinner, speaking: ICON.sound}[state];
  $("pillDisc").innerHTML = icon;
  const text = {
    idle: "Press Talk or hold Space", offline: "Voice session not running", listening: "Listening", thinking: "Thinking",
    speaking: voice.line || "Speaking",
  }[state];
  const t = $("pillText");
  t.textContent = text;
  t.title = state === "speaking" ? text : "";
  $("pillMeta").textContent = state !== "listening" && voice.latency != null ? `${(voice.latency / 1000).toFixed(1)} s to reply` : "";
}

/* ---------- conversation ---------- */
const feed = $("feed");
let feedEmpty = true, curTurn = null, feedOn = true;
function feedAdd(node) {
  if (feedEmpty) { feed.innerHTML = ""; feedEmpty = false; }
  const stick = feed.scrollTop + feed.clientHeight >= feed.scrollHeight - STICK_PX;
  feed.appendChild(node);
  while (feed.children.length > LOG_CAP) feed.removeChild(feed.firstChild);
  if (stick) feed.scrollTop = feed.scrollHeight;
}
function toolPhrase(tool, p) {
  switch (tool) {
    case "look": return "looked at the table";
    case "run_plan": return "started: " + (p.steps || []).map(targetName).join(", ");
    case "replace_next": return "swapped the next step to " + targetName(p.step);
    case "pause": return "asked it to hold after this step";
    case "resume": return "asked it to carry on";
    case "stop": return "stopped it";
    case "status": return "checked progress";
    case "list_skills": return "checked what it can do";
    case "query_mosaico":
      return p.query === "feasibility" ? `checked the ${targetName(p.skill)}'s spot`
        : "asked Mosaico about " + (p.skill ? targetName(p.skill) : "its data");
  }
  return tool;
}
function newTurn(userText, typed) {
  const node = document.createElement("div");
  node.className = "turn row";
  node.innerHTML = (userText != null ? `<div><small>You${typed ? "<em>typed</em>" : ""}</small>${esc(userText)}</div>` : "") +
    '<div class="act" hidden></div>';
  curTurn = {node, act: node.querySelector(".act"), phrases: []};
  feedAdd(node);
}
function addAction(tool, params) {
  if (!curTurn) newTurn(null);
  const text = toolPhrase(tool, params);
  if (curTurn.phrases.includes(text)) return;
  curTurn.phrases.push(text);
  curTurn.act.hidden = false;
  curTurn.act.textContent = cap(curTurn.phrases.join(", "));
}
function addAgent(text) {
  const t = cleanSpeech(text);
  if (!t) return;
  const m = document.createElement("div");
  m.className = "row";
  m.innerHTML = `<small>Robot</small>${esc(t)}`;
  feedAdd(m);
}
function robotLine(e) {
  const d = e.data, s = skillName(d.skill);
  switch (e.kind) {
    case "plan_started": return "Plan started: " + (d.steps || []).map(skillName).join(", then ");
    case "step_started": return d.attempt > 1 ? `Second try: ${s}` : `Started ${s}`;
    case "check_passed": return `${s} passed. ${d.reason || ""}`;
    case "check_failed": return `${s} did not pass. ${d.reason || ""}`;
    case "step_failed": return `Gave up on ${s} after ${d.attempts} tries`;
    case "step_skipped": return `Skipped ${s}: ${d.reason || ""}`;
    case "plan_done": return (d.failed || []).length ? "Plan finished with a failed step" : "Plan finished";
    case "plan_stopped": return "Stopped";
    case "paused": return "Holding after this step";
    case "resumed": return "Carrying on";
    case "step_replaced": return `Swapped ${skillName(d.old)} for ${skillName(d.new)}`;
  }
  return e.kind;
}
function addRobot(e) {
  const m = document.createElement("div");
  m.className = "row robot";
  m.textContent = robotLine(e);
  feedAdd(m);
}

/* ---------- composer ---------- */
$("composer").addEventListener("submit", async ev => {
  ev.preventDefault();
  const input = $("sayInput"), note = $("sayNote"), text = input.value.trim();
  if (!text) return;
  const r = await post("/control/say", {text});
  if (r.ok) { input.value = ""; note.textContent = ""; note.className = "composer-note"; }
  else {
    note.className = "composer-note err";
    note.textContent = /no voice session|not connected/i.test(r.error || "") || r.error == null ? "Voice session not running" : r.error;
  }
});

/* ---------- tabs ---------- */
let currentTab = "conv";
function selectTab(name) {
  for (const [t, tab, pan] of [["conv", "tabConv", "panConv"], ["data", "tabData", "panData"], ["log", "tabLog", "panLog"]]) {
    $(tab).setAttribute("aria-selected", t === name);
    $(pan).hidden = t !== name;
  }
  currentTab = name;
  if (name === "data") $("dataDot").hidden = true;
  if (name === "conv") feed.scrollTop = feed.scrollHeight;
  if (name === "log") $("log").scrollTop = $("log").scrollHeight;
}
$("tabConv").onclick = () => selectTab("conv");
$("tabData").onclick = () => selectTab("data");
$("tabLog").onclick = () => selectTab("log");
document.querySelector(".tabs").addEventListener("keydown", e => {
  const names = ["conv", "data", "log"], ids = ["tabConv", "tabData", "tabLog"];
  const i = names.indexOf(currentTab);
  const next = e.key === "ArrowRight" ? (i + 1) % 3 : e.key === "ArrowLeft" ? (i + 2) % 3 : -1;
  if (next < 0) return;
  selectTab(names[next]);
  $(ids[next]).focus();
});
const logLines = [];
function logAdd(e) {
  logLines.push(new Date(e.ts * 1000).toLocaleTimeString() + "  " + e.kind + "  " + JSON.stringify(e.data || {}));
  if (logLines.length > LOG_CAP) logLines.shift();
}
function renderLog() {
  const log = $("log");
  log.textContent = logLines.join("\n");
  $("count").textContent = `${logLines.length} / ${LOG_CAP}`;
  if (currentTab === "log") log.scrollTop = log.scrollHeight;
}

/* ---------- camera and health ---------- */
const stream = $("stream");
stream.onload = () => {
  if (stream.naturalWidth) { ar = stream.naturalWidth / stream.naturalHeight; $("frame").style.setProperty("--ar", ar); drawOverlay(); }
};
function startStream() { stream.hidden = false; stream.src = "/stream?t=" + Date.now(); }
stream.onerror = () => { stream.hidden = true; setTimeout(startStream, 3000); };
startStream();

function chain(id, tone, label, detail) {
  const li = $(id);
  li.querySelector(".dot").className = "dot " + tone;
  li.querySelector("span").innerHTML = `<b>${esc(label)}</b> ${esc(detail)}`;
  li.title = label + " " + detail;
}
const SRC = {camera: "Live camera", rollout: "Skill view", none: "No camera"};
async function pollHealth() {
  let h = null;
  try { h = await (await fetch("/health", {cache: "no-store"})).json(); } catch (_) {}
  if (!h) {
    chain("chCamera", "warn", "Camera", "unknown"); chain("chVoice", "warn", "Voice", "unknown"); chain("chMosaico", "warn", "Mosaico", "unknown");
    return;
  }
  const c = h.camera, src = $("srcChip"), age = $("ageText");
  src.textContent = SRC[c.source] || "No camera";
  if (!c.has_frame) {
    age.textContent = "no picture"; age.className = "age stale";
    chain("chCamera", "stop", "Camera", "no picture");
  } else {
    const stale = c.age_s >= 2;
    age.textContent = c.age_s < 1.5 ? "" : `${c.age_s.toFixed(0)} s old`;
    age.className = "age" + (stale ? " stale" : "");
    chain("chCamera", stale ? "warn" : "ok", "Camera", stale ? `${c.age_s.toFixed(0)} s old` : (c.source === "rollout" ? "skill view" : "live"));
  }
  voiceConnected = !!h.voice.connected;
  chain("chVoice", voiceConnected ? "ok" : "stop", "Voice", voiceConnected ? "connected" : "not running");
  const m = h.mosaico.ok;
  chain("chMosaico", m === true ? "ok" : m === false ? "stop" : "warn", "Mosaico", m === true ? "ok" : m === false ? "unreachable" : "not asked yet");
  renderPill();
}
setInterval(pollHealth, 1000); pollHealth();

/* ---------- overlay ---------- */
async function loadCoverage(skill) {
  if (!skill) return;
  focusSkill = skill;
  feas = feasBySkill[skill] || null;
  coverage = covBySkill[skill] || null;
  drawOverlay(); renderFeas();
  if (covBySkill[skill]) return;
  let c = null;
  try { c = await (await fetch("/coverage?skill=" + encodeURIComponent(skill), {cache: "no-store"})).json(); }
  catch (_) { c = null; }
  if (c) covBySkill[skill] = c;
  if (focusSkill !== skill) return;  // another skill took the overlay while this one loaded
  coverage = c;
  drawOverlay(); renderFeas();
}
function drawOverlay() {
  const W = 1000 * ar, H = 1000, svg = $("overlay");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  let out = "";
  if (coverage && coverage.ok) {
    for (const p of coverage.demo_positions || [])
      out += `<circle class="demo-dot" cx="${p.x * W}" cy="${p.y * H}" r="9"><title>${esc(p.sequence)}</title></circle>`;
  }
  if (feas && feas.position) {
    const x = feas.position.x * W, y = feas.position.y * H;
    out += `<circle class="target-ring" cx="${x}" cy="${y}" r="30"/><circle class="target-dot" cx="${x}" cy="${y}" r="14"/>`;
  }
  svg.innerHTML = out;
}
function syncContext() { $("context").hidden = $("answer").hidden && $("feasNote").hidden; }
const VERDICT = {familiar: "Familiar spot", edge: "Edge of its range", unfamiliar: "Unfamiliar spot", unknown: "Not sure"};
function renderFeas() {
  const chip = $("feasChip"), note = $("feasNote");
  if (!feas || !feas.ok || !feas.position) { chip.hidden = true; note.hidden = true; $("camCap").classList.remove("top"); syncContext(); return; }
  const word = VERDICT[feas.verdict] || VERDICT.unknown;
  const warn = feas.verdict === "edge" || feas.verdict === "unfamiliar";
  chip.hidden = false;
  const fx = feas.position.x, fy = feas.position.y;
  chip.className = "feas-chip" + (warn ? " warn" : "") + (fx > 0.6 ? " left" : "") + (fy < 0.12 ? " below" : fy > 0.9 ? " above" : "");
  chip.style.left = (feas.position.x * 100) + "%";
  chip.style.top = (feas.position.y * 100) + "%";
  chip.innerHTML = `<i></i>${esc(word)}`;
  chip.title = feas.summary || word;
  $("camCap").classList.toggle("top", fx > 0.6 && fy > 0.7);
  const dots = coverage && coverage.ok && (coverage.demo_positions || []).length;
  note.hidden = !feas.summary && !dots;
  syncContext();
  note.innerHTML = (feas.summary ? `<p title="${esc(feas.summary)}">${esc(feas.summary)}</p>` : "") +
    (dots ? `<div class="legend"><span class="d"><i></i>Demo start</span><span class="t"><i></i>Target: ${esc(feas.target || "")}</span></div>` : "");
}

/* ---------- perception ---------- */
function renderAnswer(o) {
  const box = $("answer");
  box.hidden = false; syncContext();
  box.innerHTML =
    (o.frame_path ? `<img class="thumb" src="${frameUrl(o.frame_path)}" alt="Picture it looked at">` : '<div class="thumb"></div>') +
    `<div><div class="q">${esc(o.title)}</div><div class="a" title="${esc(o.text)}">${esc(o.text)}</div>` +
    (o.why ? `<div class="why" title="${esc(o.why)}">${esc(o.why)}</div>` : "") +
    (o.latency_s != null ? `<div class="lat">${esc(fmt1(o.latency_s))} s to answer</div>` : "") + `</div>`;
}

/* ---------- Mosaico ---------- */
function mqAdd(res, params) {
  if (!res || res.ok === false) return;
  const skill = res.skill || params.skill || "_all";
  const m = mq[skill] = mq[skill] || {};
  if (res.demo_count != null) m.demos = res.demo_count;
  if (res.total_demos != null && m.demos == null) m.demos = res.total_demos;
  if (res.median_s != null) m.typical = res.median_s;
  const dur = res.durations_s || res.durations;
  if (Array.isArray(dur) && dur.length) m.durations = dur;
  if (res.eval_runs != null) m.runs = res.eval_runs;
  if (res.successes != null) m.succ = res.successes;
  if ("label" in res && res.evidence) m.difficulty = res;
  mqFocus = skill;
  renderMq();
  if (currentTab !== "data" && !replaying) $("dataDot").hidden = false;
}
function evidenceLine(e) {
  const parts = [];
  if (e.demo_count != null) parts.push(`${e.demo_count} demos`);
  if (e.eval_runs != null) parts.push(`${e.eval_runs} runs`);
  if (e.success_rate != null) parts.push(`${Math.round(e.success_rate * 100)}% succeeded`);
  if (e.mean_attempts != null) parts.push(`${e.mean_attempts} tries on average`);
  return parts.join(", ");
}
function barsSvg(vals) {
  const mx = Math.max(...vals), mn = Math.min(...vals), w = 100 / vals.length;
  return `<svg viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="Demo lengths, from zero">` +
    vals.map((v, i) => { const h = Math.max(1, 40 * v / (mx || 1)); return `<rect x="${i * w + w * 0.12}" y="${40 - h}" width="${w * 0.76}" height="${h}"/>`; }).join("") +
    `</svg><div class="cap"><span>Demo lengths</span><span>${fmt1(mn)} to ${fmt1(mx)} s</span></div>`;
}
function renderMq() {
  const m = mq[mqFocus];
  if (!m) return;
  $("mqSkill").textContent = mqFocus === "_all" ? "All skills" : skillName(mqFocus);
  const runs = m.runs != null ? (m.succ != null ? `${m.succ}/${m.runs}` : String(m.runs)) : "none";
  let h = `<div class="nums">
    <div class="num"><b>${m.demos ?? "-"}</b><span>demos</span></div>
    <div class="num"><b>${esc(runs)}</b><span>${m.succ != null ? "runs passed" : "runs so far"}</span></div>
    <div class="num"><b>${m.typical != null ? esc(fmt1(m.typical)) + "<small> s</small>" : "-"}</b><span>typical time</span></div></div>`;
  if (m.durations) h += `<div class="bars">${barsSvg(m.durations)}</div>`;
  if (m.difficulty) {
    const d = m.difficulty;
    h += d.label
      ? `<div class="diff"><b>Difficulty: ${esc(d.label)}</b><span>${esc(evidenceLine(d.evidence || {}))}</span></div>`
      : `<div class="diff"><b>Difficulty: not rated yet</b><span>${esc((d.notes || []).join(", "))}</span></div>`;
  }
  const seqs = (m.demos || 0) + (m.runs || 0);
  h += `<div class="src">From Mosaico, ${seqs} sequences</div>`;
  $("mqBody").innerHTML = h;
}

/* ---------- plan and activity ---------- */
const find = id => steps.find(s => s.id === id && s.status !== "passed" && s.status !== "failed") || steps.find(s => s.id === id);
function currentPhase() {
  const st = status ? status.state : "idle";
  let phase = plan.phase;
  if (st === "running" && phase !== "paused") phase = "running";
  if (st === "paused") phase = "paused";
  return phase;
}
function renderPlan() {
  const box = $("plan");
  box.innerHTML = steps.map(s => {
    const tail = s.status === "failed" ? "failed" : s.attempt > 1 ? `try ${s.attempt}` : "";
    return `<li class="${s.status}"><i class="sd"></i><span>${esc(skillName(s.id))}</span>` +
      (tail ? `<span class="tail">${tail}</span>` : "") + `</li>`;
  }).join("");
}
function renderActivity() {
  const phase = currentPhase();
  const cur = status && status.current;
  let label = "Idle", sub = "Press Talk and say what to move", left = "";
  const skill = (cur && cur.skill) || (lastStarted && lastStarted.skill);
  const attempt = (cur && cur.attempt) || (lastStarted && lastStarted.attempt) || 1;
  const idx = steps.findIndex(s => s.id === skill);
  const where = idx >= 0 ? ` \u00b7 step\u00a0${idx + 1}\u00a0of\u00a0${steps.length}` : "";
  if (phase === "running") {
    label = "Running";
    if (skill) sub = `Moving the ${targetName(skill)}${where}${attempt > 1 ? " \u00b7 try\u00a0" + attempt : ""}`;
    else sub = status && status.queue.length ? "Next: " + skillName(status.queue[0]) : "Starting";
    if (cur && cur.planned_s != null) {
      const rest = Math.round(cur.planned_s - cur.elapsed_s);
      left = rest > 0 ? `about ${rest} s left` : "a little longer than planned";
    }
  } else if (phase === "paused") {
    label = "Paused"; sub = status && status.queue.length ? "Holding before " + skillName(status.queue[0]) : "Holding";
  } else if (phase === "stopped") { label = "Stopped"; sub = "The arm is back at its start pose"; }
  else if (phase === "failed") { label = "Failed"; sub = (status ? status.failed : []).map(skillName).join(", ") || "A step did not work"; }
  else if (phase === "done") { label = "Done"; sub = steps.length ? `All ${steps.length} steps passed` : "Every step passed"; }
  $("state").dataset.phase = phase;
  $("stateLabel").textContent = label;
  $("stateSub").textContent = sub;
  $("leftText").textContent = left;
}
async function poll() {
  try { status = await (await fetch("/status", {cache: "no-store"})).json(); } catch (_) { status = null; }
  renderActivity();
}
setInterval(poll, 500); poll();

/* ---------- events ---------- */
function handle(e, show) {
  const d = e.data || {};
  if (e.kind !== "mic_level") logAdd(e);
  if (show) {
    if (e.kind === "user_said") newTurn(d.text, !!d.typed);
    else if (e.kind === "agent_said") addAgent(d.text);
    else if (SPOKEN.has(e.kind)) addRobot(e);
    else if (e.kind === "tool_call") addAction(d.tool, d.params || {});
  }

  switch (e.kind) {
    case "mic_state": setMic(d.on); break;
    case "mic_level": setLevel(d.rms || 0); break;
    case "voice_state":
      voice.state = d.state;
      if (d.latency_ms != null) voice.latency = d.latency_ms;
      renderPill(); break;
    case "agent_said": voice.line = cleanSpeech(d.text); if (voice.state === "speaking") renderPill(); break;
    case "plan_started":
      steps = (d.steps || []).map(id => ({id, status: "queued", attempt: 0}));
      plan.phase = "running"; lastStarted = null; loadCoverage(steps[0] && steps[0].id); break;
    case "step_started": {
      const s = steps.find(x => x.id === d.skill && x.status === "queued") || find(d.skill);
      if (s) { s.status = "running"; s.attempt = d.attempt; }
      lastStarted = {skill: d.skill, attempt: d.attempt};
      loadCoverage(d.skill); break; }
    case "check_passed": {
      const s = find(d.skill); if (s) s.status = "passed";
      // The target has moved, so its feasibility spot is stale.
      delete feasBySkill[d.skill];
      if (focusSkill === d.skill) { feas = null; drawOverlay(); renderFeas(); }
      renderAnswer({title: `Checked ${skillName(d.skill)}`, text: "It worked. " + (d.reason || ""), frame_path: d.frame_path});
      break; }
    case "check_failed": {
      const s = find(d.skill); if (s) s.status = "retried";
      renderAnswer({title: `Checked ${skillName(d.skill)}`, text: "It did not work. " + (d.reason || ""), frame_path: d.frame_path});
      break; }
    case "step_failed": { const s = find(d.skill); if (s) s.status = "failed"; plan.phase = "failed"; break; }
    case "step_replaced": {
      const s = steps.find(x => x.id === d.old && x.status === "queued");
      if (s) s.id = d.new; else steps.push({id: d.new, status: "queued", attempt: 0});
      break; }
    case "plan_done": plan.phase = (d.failed || []).length ? "failed" : "done"; lastStarted = null; break;
    case "plan_stopped": plan.phase = "stopped"; lastStarted = null; break;
    case "paused": plan.phase = "paused"; break;
    case "resumed": plan.phase = "running"; break;
    case "tool_call":
      lastParams[d.tool] = d.params || {};
      if (d.tool === "look") lastQuestion = (d.params || {}).question || "";
      break;
    case "tool_result": {
      const r = d.result || {}, p = lastParams[d.tool] || {};
      if (d.tool === "look") {
        if (r.ok === false) renderAnswer({title: "Could not look", text: r.error || "No picture available"});
        else renderAnswer({title: lastQuestion || "What it sees", text: r.answer || "", why: r.reasoning, latency_s: r.latency_s, frame_path: r.frame_path});
      } else if (d.tool === "query_mosaico") {
        if (p.query === "feasibility" || r.verdict) {
          if (r.ok && r.skill) {
            feasBySkill[r.skill] = r;
            // While a plan runs the overlay stays on the running step.
            const busy = plan.phase === "running" || plan.phase === "paused";
            if (!busy || r.skill === focusSkill) loadCoverage(r.skill);
          }
        } else mqAdd(r, p);
      }
      break; }
  }
  if (e.kind !== "mic_level") { renderPlan(); renderActivity(); }
}

// History replay arrives as one burst before "replay_end". Every event updates state, but
// the conversation shows only the current voice session, or the last events when there is none.
let replaying = true, replayBuf = [];
function finishReplay() {
  let from = replayBuf.length - REPLAY_FALLBACK;
  for (let i = replayBuf.length - 1; i >= 0; i--)
    if (replayBuf[i].kind === "voice_session" && (replayBuf[i].data || {}).on) { from = i; break; }
  from = Math.max(0, from);
  replayBuf.forEach((e, i) => { try { handle(e, i >= from); } catch (err) { console.error(err); } });
  replayBuf = [];
  replaying = false;
  renderLog();
  feed.scrollTop = feed.scrollHeight;
}
const es = new EventSource("/events");
es.onopen = () => {
  // A reconnect replays the history again, so start the views from scratch.
  replaying = true; replayBuf = [];
  feed.innerHTML = ""; feedEmpty = true; curTurn = null; logLines.length = 0;
};
es.addEventListener("replay_end", finishReplay);
es.onmessage = m => {
  let e;
  try { e = JSON.parse(m.data); } catch (err) { console.error(err); return; }
  if (replaying) { replayBuf.push(e); return; }
  try { handle(e, true); if (e.kind !== "mic_level") renderLog(); } catch (err) { console.error(err); }
};
