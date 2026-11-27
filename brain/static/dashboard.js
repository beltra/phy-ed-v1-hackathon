"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const SPOKEN = new Set(["plan_started", "step_started", "check_passed", "check_failed", "retrying", "step_failed", "plan_done", "plan_stopped", "paused", "resumed", "step_replaced"]);

const skillName = id => String(id || "").replace(/^pick_place_/, "pick and place ").replace(/_/g, " ");
const targetName = id => String(id || "").split("_").pop();
const frameUrl = p => "/frame?path=" + encodeURIComponent(p);
const fmt1 = v => (typeof v === "number" ? v.toFixed(1) : v);

let steps = [];                    // {id, status, attempt, note}
let plan = {phase: "idle"};        // idle | running | paused | stopped | done | failed
let status = null, n = 0, feedEmpty = true;
let ar = 4 / 3;
let focusSkill = null, coverage = null, feas = null;
const mq = {};                     // per skill: accumulated Mosaico answers
let mqFocus = null, lastQuestion = "";

/* ---------- theme and details ---------- */
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  $("themeBtn").textContent = t === "dark" ? "Light" : "Dark";
  try { localStorage.setItem("theme", t); } catch (_) {}
}
let saved = new URLSearchParams(location.search).get("theme") || "light";
try { saved = new URLSearchParams(location.search).get("theme") || localStorage.getItem("theme") || "light"; } catch (_) {}
setTheme(saved === "dark" ? "dark" : "light");
$("themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("detailsBtn").onclick = () => setDetails($("detailsBtn").getAttribute("aria-pressed") !== "true");
function setDetails(on) {
  $("detailsBtn").setAttribute("aria-pressed", on);
  $("detailsBtn").textContent = on ? "Hide details" : "Show details";
  $("details").hidden = !on;
  document.body.classList.toggle("show-details", on);
}
if (new URLSearchParams(location.search).get("details") === "1") setDetails(true);

/* ---------- controls ---------- */
async function post(path) {
  try { return await (await fetch(path, {method: "POST"})).json(); } catch (_) { return {ok: false}; }
}
$("stopBtn").onclick = () => post("/control/stop");
$("talkBtn").onclick = async () => {
  const r = await post("/control/ptt");
  if (r.ok === false) $("talkLabel").textContent = "Mic not connected";
};
function setMic(on) {
  $("talkBtn").setAttribute("aria-pressed", !!on);
  $("talkLabel").textContent = on ? "Listening" : "Talk";
}

/* ---------- conversation ---------- */
function robotLine(e) {
  const d = e.data, s = skillName(d.skill);
  switch (e.kind) {
    case "plan_started": return "Starting a plan: " + (d.steps || []).map(skillName).join(", then ") + ".";
    case "step_started": return d.attempt > 1 ? `Second try at ${s}.` : `Working on ${s}.`;
    case "check_passed": return `${cap(s)} worked. ${d.reason || ""}`;
    case "check_failed": return `${cap(s)} did not work. ${d.reason || ""}`;
    case "retrying": return `Trying ${s} again.`;
    case "step_failed": return `Gave up on ${s} after ${d.attempts} tries.`;
    case "plan_done": return "Plan finished.";
    case "plan_stopped": return "Stopped.";
    case "paused": return "Holding after this step.";
    case "resumed": return "Carrying on.";
    case "step_replaced": return `Swapped ${skillName(d.old)} for ${skillName(d.new)}.`;
  }
  return e.kind;
}
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

function chipText(tool, p) {
  switch (tool) {
    case "look": return "looked at the table";
    case "run_plan": return "started a plan: " + (p.steps || []).map(targetName).join(", ");
    case "replace_next": return "swapped the next step to " + targetName(p.step);
    case "pause": return "asked to hold";
    case "resume": return "asked to carry on";
    case "stop": return "stopped";
    case "status": return "checked progress";
    case "list_skills": return "checked what it can do";
    case "query_mosaico":
      return p.query === "feasibility" ? "checked whether it can reach the " + targetName(p.skill)
        : "asked Mosaico about " + (p.skill ? targetName(p.skill) : "its data");
  }
  return tool;
}

function feedAdd(node) {
  const box = $("feed");
  if (feedEmpty) { box.innerHTML = ""; feedEmpty = false; }
  const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 60;
  box.appendChild(node);
  while (box.children.length > 200) box.removeChild(box.firstChild);
  if (stick) box.scrollTop = box.scrollHeight;
}
function addMsg(cls, who, text) {
  const m = document.createElement("div");
  m.className = "msg " + cls;
  m.innerHTML = (who ? `<small>${who}</small>` : "") + esc(text);
  feedAdd(m);
}
let lastChip = null;
function addChip(tool, params) {
  const text = chipText(tool, params);
  if (lastChip && lastChip.text === text && lastChip.node === $("feed").lastElementChild) {
    lastChip.count += 1;
    lastChip.node.querySelector(".chip").textContent = `${text} (${lastChip.count})`;
    return;
  }
  const w = document.createElement("div");
  w.innerHTML = `<div class="chips"><span class="chip">${esc(chipText(tool, params))}</span></div>` +
    `<pre class="chip-json">${esc(tool + " " + JSON.stringify(params))}</pre>`;
  feedAdd(w);
  lastChip = {text, node: w, count: 1};
}

/* ---------- camera ---------- */
const stream = $("stream");
stream.onload = () => {
  if (stream.naturalWidth) { ar = stream.naturalWidth / stream.naturalHeight; $("frame").style.setProperty("--ar", ar); drawOverlay(); }
};
function startStream() {
  stream.hidden = false;
  stream.src = "/stream?t=" + Date.now();
}
stream.onerror = () => { stream.hidden = true; setTimeout(startStream, 3000); };
startStream();

const SRC = {camera: "Live camera", rollout: "Skill view", none: "No camera"};
async function pollCamera() {
  try {
    const c = await (await fetch("/camera", {cache: "no-store"})).json();
    $("srcChip").textContent = SRC[c.source] || "No camera";
    const age = $("ageText");
    if (!c.has_frame) { age.textContent = "no picture"; age.className = "age stale"; }
    else {
      age.textContent = c.age_s < 1.5 ? "live" : `${c.age_s.toFixed(0)} s old`;
      age.className = "age" + (c.age_s >= 2 ? " stale" : "");
    }
  } catch (_) { $("srcChip").textContent = "No camera"; $("ageText").textContent = ""; }
}
setInterval(pollCamera, 1000); pollCamera();

/* ---------- overlay ---------- */
async function loadCoverage(skill) {
  if (!skill || skill === focusSkill) return;
  focusSkill = skill;
  try { coverage = await (await fetch("/coverage?skill=" + encodeURIComponent(skill), {cache: "no-store"})).json(); }
  catch (_) { coverage = null; }
  drawOverlay();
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
const VERDICT = {
  familiar: "A spot it knows", edge: "Near the edge of what it practised",
  unfamiliar: "Further than any demo", unknown: "Not sure about this spot",
};
function renderFeas() {
  const box = $("feas");
  if (!feas || !feas.ok) { box.hidden = true; return; }
  box.hidden = false;
  box.innerHTML = `<b>${esc(VERDICT[feas.verdict] || VERDICT.unknown)}</b>` +
    `<span class="muted">${esc(feas.summary || "")}</span>` +
    `<span class="legend"><span class="d"><i></i>Demo start</span><span class="t"><i></i>Now: ${esc(feas.target || "target")}</span></span>`;
}

/* ---------- perception ---------- */
function renderAnswer(o) {
  const lat = o.latency_s != null ? `<div class="lat"><b>${esc(fmt1(o.latency_s))}</b><span>seconds to answer</span></div>` : "<div></div>";
  $("answer").innerHTML =
    (o.frame_path ? `<img class="thumb" src="${frameUrl(o.frame_path)}" alt="Picture it looked at">` : "<div></div>") +
    `<div><div class="q">${esc(o.title)}</div><div class="a">${esc(o.text)}</div>` +
    (o.why ? `<div class="why">${esc(o.why)}</div>` : "") + `</div>` + lat;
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
}
function evidenceLine(e) {
  const parts = [];
  if (e.demo_count != null) parts.push(`${e.demo_count} demos`);
  if (e.eval_runs != null) parts.push(`${e.eval_runs} runs`);
  if (e.success_rate != null) parts.push(`${Math.round(e.success_rate * 100)}% succeeded`);
  if (e.mean_attempts != null) parts.push(`${e.mean_attempts} tries on average`);
  return parts.join(" · ");
}
function barsSvg(vals) {
  const mx = Math.max(...vals), mn = Math.min(...vals), w = 100 / vals.length;
  return `<svg viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="Demo lengths">` +
    vals.map((v, i) => { const h = 6 + 34 * (v - mn * 0.6) / (mx - mn * 0.6 || 1); return `<rect x="${i * w + w * 0.12}" y="${40 - h}" width="${w * 0.76}" height="${h}" rx="0.6"/>`; }).join("") +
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
  h += `<div class="src">from Mosaico, ${seqs} sequences</div>`;
  $("mqBody").innerHTML = h;
}

/* ---------- plan and state ---------- */
const find = id => steps.find(s => s.id === id && s.status !== "passed" && s.status !== "failed") || steps.find(s => s.id === id);
const TAG = {queued: "Queued", running: "Running", passed: "Passed", retried: "Retrying", failed: "Failed"};
function renderPlan() {
  const box = $("plan");
  if (!steps.length) { box.innerHTML = '<li class="plan-empty">No plan yet. Ask the robot to move something.</li>'; return; }
  const cur = status && status.current;
  box.innerHTML = steps.map((s, i) => {
    const w = s.status === "running" && cur && cur.skill === s.id ? Math.round(cur.progress * 100) : (s.status === "passed" ? 100 : 0);
    const att = s.attempt > 1 ? ` · try ${s.attempt}` : "";
    return `<li class="step ${s.status}"><div class="name">${i + 1}. ${esc(cap(skillName(s.id)))}</div>` +
      `<div class="tag"><i></i>${TAG[s.status]}${att}</div><div class="bar" style="width:${w}%"></div></li>`;
  }).join("");
}
function renderBanner() {
  const st = status ? status.state : "idle";
  const cur = status && status.current;
  let phase = plan.phase;
  if (st === "running" && phase !== "paused") phase = "running";
  if (st === "paused") phase = "paused";
  let label = "Idle", sub = "Waiting for a plan", pct = null;
  if (phase === "running") {
    label = "Running";
    if (cur) { pct = Math.round(cur.progress * 100); sub = cap(skillName(cur.skill)) + (cur.attempt > 1 ? `, try ${cur.attempt}` : ""); }
    else sub = status && status.queue.length ? "Next: " + skillName(status.queue[0]) : "Starting";
  } else if (phase === "paused") {
    label = "Paused"; sub = status && status.queue.length ? "Holding before " + skillName(status.queue[0]) : "Holding";
  } else if (phase === "stopped") { label = "Stopped"; sub = "The arm is back at its start pose"; }
  else if (phase === "failed") { label = "Failed"; sub = (status ? status.failed : []).map(skillName).join(", ") || "A step did not work"; }
  else if (phase === "done") { label = "Done"; sub = "Every step passed"; }
  $("state").dataset.phase = phase;
  $("stateLabel").textContent = label;
  $("stateSub").textContent = sub;
  $("statePct").hidden = pct == null;
  if (pct != null) $("pctNum").textContent = pct;
}
async function poll() {
  try { status = await (await fetch("/status", {cache: "no-store"})).json(); } catch (_) { status = null; }
  renderBanner(); renderPlan();
}
setInterval(poll, 500); poll();

/* ---------- events ---------- */
function handle(e) {
  const d = e.data || {};
  $("count").textContent = ++n;
  const log = $("log");
  log.textContent += new Date(e.ts * 1000).toLocaleTimeString() + "  " + e.kind + "  " + JSON.stringify(d) + "\n";
  if (log.textContent.length > 200000) log.textContent = log.textContent.slice(-100000);
  if (!$("details").hidden) log.scrollTop = log.scrollHeight;

  if (e.kind === "user_said") addMsg("user", "You", d.text);
  else if (e.kind === "agent_said") addMsg("agent", "Robot", d.text);
  else if (SPOKEN.has(e.kind)) addMsg("robot", "", robotLine(e));
  else if (e.kind === "tool_call") addChip(d.tool, d.params || {});

  switch (e.kind) {
    case "mic_state": setMic(d.on); break;
    case "plan_started":
      steps = (d.steps || []).map(id => ({id, status: "queued", attempt: 0}));
      plan.phase = "running"; loadCoverage(steps[0] && steps[0].id); break;
    case "step_started": {
      const s = steps.find(x => x.id === d.skill && x.status === "queued") || find(d.skill);
      if (s) { s.status = "running"; s.attempt = d.attempt; }
      loadCoverage(d.skill); break; }
    case "check_passed": {
      const s = find(d.skill); if (s) s.status = "passed";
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
    case "plan_done": plan.phase = (d.failed || []).length ? "failed" : "done"; break;
    case "plan_stopped": plan.phase = "stopped"; break;
    case "paused": plan.phase = "paused"; break;
    case "resumed": plan.phase = "running"; break;
    case "tool_call":
      if (d.tool === "look") lastQuestion = (d.params || {}).question || "";
      break;
    case "tool_result": {
      const r = d.result || {}, p = lastParams[d.tool] || {};
      if (d.tool === "look") {
        if (r.ok === false) renderAnswer({title: "Could not look", text: r.error || "No picture available"});
        else renderAnswer({title: lastQuestion || "What it sees", text: r.answer || "", why: r.reasoning, latency_s: r.latency_s, frame_path: r.frame_path});
      } else if (d.tool === "query_mosaico") {
        if (p.query === "feasibility" || r.verdict) {
          if (r.ok) { feas = r; loadCoverage(r.skill); drawOverlay(); renderFeas(); }
        } else mqAdd(r, p);
      }
      break; }
  }
  if (e.kind === "tool_call") lastParams[d.tool] = d.params || {};
  renderPlan(); renderBanner();
}
const lastParams = {};

const es = new EventSource("/events");
es.onopen = () => { $("conn").textContent = "Connected"; };
es.onerror = () => { $("conn").textContent = "Reconnecting"; };
es.onmessage = m => { try { handle(JSON.parse(m.data)); } catch (err) { console.error(err); } };
