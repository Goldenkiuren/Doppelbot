// The training screen: a form to start a run, then its progress (stages, steps, time left,
// loss curve, last log lines). The run itself lives on the server (doppelbot.jobs), so this
// screen only reads /api/info's "training" block and sends start / stop requests.
import { locale, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
let ctx = null;          // { post, onStatus, useModel }
let options = null;      // /api/train/options, fetched when the screen first opens
const form = { mode: "reply", author: null, chat: null, speakers: [null, null], labels: ["A", "B"] };
const view = { error: "", showForm: false, hover: null, samples: [], jobName: null, last: null };

export function initTraining(context) {
  ctx = context;
}

const el = (tag, { dataset = {}, ...props } = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  Object.assign(node.dataset, dataset);
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
};
const number = (n) => new Intl.NumberFormat(locale()).format(n);
const running = (job) => job && (job.state === "running" || job.state === "starting");

function errorText(error) {
  const key = `err_${error.code}`;
  return t(key, { detail: error.detail }) !== key ? t(key, { detail: error.detail }) : t("other_error", { error: error.message });
}

// --- Time ------------------------------------------------------------------------
function clock(text) {
  if (!text || text.includes("?")) return null;
  return text.split(":").reduce((total, part) => total * 60 + Number(part), 0);
}

function duration(seconds) {
  if (seconds == null || !isFinite(seconds)) return "?";
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "<1 min";
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)}h${String(minutes % 60).padStart(2, "0")}`;
}

// Time left from the recent speed. tqdm's own estimate is far off right after a resume,
// because the skipped steps fly by.
function timeLeft(job) {
  const now = Date.now() / 1000;
  if (job.name !== view.jobName || (view.samples.at(-1)?.step ?? 0) > job.step) view.samples = [];
  view.jobName = job.name;
  if (job.step != null && view.samples.at(-1)?.step !== job.step) view.samples.push({ time: now, step: job.step });
  view.samples = view.samples.filter((s) => now - s.time < 600);
  const first = view.samples[0];
  const last = view.samples.at(-1);
  if (first && last && last.time - first.time > 20 && last.step > first.step) {
    return ((job.total - job.step) * (last.time - first.time)) / (last.step - first.step);
  }
  return clock(job.remaining);
}

// --- Rendering ----------------------------------------------------------------------
export async function openTraining(training) {
  view.error = "";
  if (!options) {
    try {
      const response = await fetch("/api/train/options");
      options = await response.json();
      form.author = options.reply_authors[0] ?? null;
      pickChat(options.chats[0]?.path ?? null);
    } catch (error) {
      options = { persona: false, chats: [], reply_authors: [] };
      view.error = t("other_error", { error: error.message });
    }
  }
  renderTraining(training, { form: true });
}

function pickChat(path) {
  form.chat = path;
  const chat = options?.chats.find((c) => c.path === path);
  form.speakers = [chat?.authors[0] ?? null, chat?.authors[1] ?? null];
}

// Called on every status poll while the screen is open. The form is only rebuilt when asked,
// so polling never wipes what you are typing.
export function renderTraining(training, { form: rebuildForm = false } = {}) {
  view.last = training;
  const job = training?.job;
  const showForm = !running(job) && (!job || view.showForm);
  $("train-progress").replaceChildren(...(job && !(view.showForm && !running(job)) ? progress(job, training) : []));
  const formRoot = $("train-form");
  if (!showForm) formRoot.replaceChildren();
  else if (rebuildForm || !formRoot.childElementCount) formRoot.replaceChildren(...formView(training));
}

function progress(job, training) {
  const stages = el("ol", { className: "stages" }, ...job.stages.map((key, i) => el("li", {
    className: "stage",
    textContent: t(`stage_${key}`),
    dataset: { state: i < job.stage || job.state === "done" ? "done" : i === job.stage ? (running(job) ? "current" : job.state) : "todo" },
  })));

  const training_ = job.stages[job.stage] === "train" && job.step != null && job.total;
  const pct = training_ ? Math.floor((100 * job.step) / job.total) : 0;
  const started = job.started ? (running(job) ? Date.now() / 1000 : job.finished) - job.started : null;
  const bar = el("div", { className: "progress-bar" }, el("span", { style: `width:${job.state === "done" ? 100 : pct}%` }));
  const facts = el("p", { className: "progress-facts" },
    training_ ? t("stepsProgress", { step: number(job.step), total: number(job.total), pct }) : running(job) ? t("preparing") : "",
    started != null ? el("span", { textContent: t("elapsed", { t: duration(started) }) }) : null,
    running(job) && training_ ? el("span", { textContent: t("remaining", { t: duration(timeLeft(job)) }) }) : null,
  );

  const message = { done: "doneMessage", stopped: "stoppedMessage", failed: "failedMessage" }[job.state];
  const canResume = training.resumable.some((run) => run.name === job.name);
  const actions = el("div", { className: "train-actions" },
    running(job) ? button(t("stopTraining"), "danger", stop) : null,
    job.state === "done" ? button(t("useModel"), "primary", () => ctx.useModel(job.mode, job.output)) : null,
    !running(job) && canResume ? button(t("resumeTraining"), "primary", () => start({ resume: job.name })) : null,
    !running(job) ? button(t("newTraining"), "", () => { view.showForm = true; renderTraining(view.last, { form: true }); }) : null,
  );

  return [
    el("div", { className: "train-card" },
      el("div", { className: "train-card-head" },
        el("strong", { textContent: t(job.mode === "reply" ? "modeReply" : "modeConversation") }),
        el("span", { className: "job-name", textContent: job.name }),
        el("span", { className: `state-chip state-${job.state}`, textContent: t(`state_${job.state}`) }),
      ),
      stages, bar, facts,
      message ? el("p", { className: `train-message ${job.state}`, textContent: t(message) }) : null,
      view.error ? el("p", { className: "train-error", textContent: view.error }) : null,
      actions,
    ),
    lossChart(job),
    el("div", { className: "train-card" },
      el("h3", { textContent: t("logTitle") }),
      el("pre", { className: "log-tail", textContent: job.tail.join("\n") || "..." }),
    ),
  ];
}

function button(text, kind, onClick) {
  return el("button", { type: "button", className: `pixel-button ${kind}`, textContent: text, onclick: onClick });
}

function field(label, control, help) {
  return el("label", { className: "field" }, el("span", { className: "field-label", textContent: label }), control,
    help ? el("span", { className: "field-help", textContent: help }) : null);
}

function select(values, value, onChange) {
  const node = el("select", {}, ...values.map((v) => new Option(v, v)));
  node.value = value ?? "";
  node.addEventListener("change", () => onChange(node.value));
  return node;
}

function formView(training) {
  if (!options) return [el("p", { className: "field-help", textContent: "..." })];
  const tabs = el("div", { className: "tabs" }, ...["reply", "conversation"].map((mode) => el("button", {
    type: "button", className: "tab", role: "tab", textContent: t(mode === "reply" ? "modeReply" : "modeConversation"),
    onclick: () => { form.mode = mode; view.error = ""; renderTraining(view.last, { form: true }); },
  })));
  tabs.querySelectorAll(".tab").forEach((tab, i) => tab.setAttribute("aria-selected", String((i === 0) === (form.mode === "reply"))));

  const fields = [];
  let ready = true;
  if (form.mode === "reply") {
    const categories = new Set(options.chats.map((c) => c.path.split("/")[0])).size;
    fields.push(el("p", { className: "field-help", textContent: t("trainReplyHelp", { n: options.chats.length, k: categories }) }));
    if (!options.persona) { fields.push(el("p", { className: "train-error", textContent: t("noPersona") })); ready = false; }
    if (!options.reply_authors.length) { fields.push(el("p", { className: "train-error", textContent: t("noChats") })); ready = false; }
    fields.push(field(t("yourName"), select(options.reply_authors, form.author, (v) => { form.author = v; })));
    fields.push(el("p", { className: "field-help", textContent: t("estimateReply") }));
  } else {
    fields.push(el("p", { className: "field-help", textContent: t("trainConversationHelp") }));
    if (!options.chats.length) { fields.push(el("p", { className: "train-error", textContent: t("noChats") })); ready = false; }
    const chat = options.chats.find((c) => c.path === form.chat);
    fields.push(field(t("chatFile"), select(options.chats.map((c) => c.path), form.chat, (v) => {
      pickChat(v);
      renderTraining(view.last, { form: true });
    })));
    const authors = chat?.authors ?? [];
    const pair = el("div", { className: "field-row" },
      field(t("speakerA"), select(authors, form.speakers[0], (v) => { form.speakers[0] = v; })),
      field(t("speakerB"), select(authors, form.speakers[1], (v) => { form.speakers[1] = v; })),
    );
    const labelInput = (i) => {
      const input = el("input", { type: "text", maxLength: 30, value: form.labels[i] });
      input.addEventListener("input", () => { form.labels[i] = input.value; });
      return input;
    };
    fields.push(pair, field(t("labels"), el("div", { className: "field-row" }, labelInput(0), labelInput(1)), t("labelsHelp")));
    fields.push(el("p", { className: "field-help", textContent: t("estimateConversation") }));
  }

  const startButton = button(t("startTraining"), "primary", () => start(form.mode === "reply"
    ? { mode: "reply", author: form.author }
    : { mode: "conversation", chat: form.chat, speakers: form.speakers, labels: form.labels }));
  startButton.disabled = !ready;

  const resumable = (training?.resumable ?? []).map((run) => el("li", {},
    el("span", { textContent: t("resumableItem", { name: run.name, step: number(run.step ?? 0), total: number(run.total ?? 0) }) }),
    button(t("resumeTraining"), "", () => start({ resume: run.name })),
  ));

  return [
    el("div", { className: "train-card" },
      tabs, ...fields,
      el("p", { className: "train-warning", textContent: t("trainWarning") }),
      view.error ? el("p", { className: "train-error", textContent: view.error }) : null,
      el("div", { className: "train-actions" }, startButton),
    ),
    resumable.length ? el("div", { className: "train-card" },
      el("h3", { textContent: t("resumableTitle") }), el("ul", { className: "resumable" }, ...resumable)) : null,
  ].filter(Boolean);
}

// --- Actions -------------------------------------------------------------------------
async function start(request) {
  view.error = "";
  try {
    const training = await ctx.post("/api/train/start", request);
    view.showForm = false;
    view.samples = [];
    ctx.onStatus(training);
  } catch (error) {
    view.error = errorText(error);
    renderTraining(view.last, { form: true });
  }
}

async function stop() {
  try {
    ctx.onStatus(await ctx.post("/api/train/stop", {}));
  } catch (error) {
    view.error = errorText(error);
    renderTraining(view.last);
  }
}

// --- Loss chart --------------------------------------------------------------------------
// One series, so no legend; thin line, recessive grid, and a hover readout of the nearest point.
function lossChart(job) {
  const canvas = el("canvas", { className: "loss-chart" });
  const tip = el("div", { className: "chart-tip", hidden: true });
  const wrap = el("div", { className: "chart-wrap" }, canvas, tip);
  const card = el("div", { className: "train-card" }, el("h3", { textContent: t("lossTitle") }));
  if (job.losses.length < 2) {
    card.append(el("p", { className: "field-help", textContent: t("lossEmpty") }));
    return card;
  }
  card.append(wrap);
  const draw = () => drawLoss(canvas, tip, job);
  canvas.addEventListener("mousemove", (event) => {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    if (!canvas.geometry) draw(); // rebuilt by a status update and not drawn yet
    const { scaleX } = canvas.geometry;
    let best = 0;
    job.losses.forEach(([step], i) => {
      if (Math.abs(scaleX(step) - x) < Math.abs(scaleX(job.losses[best][0]) - x)) best = i;
    });
    view.hover = best;
    draw();
  });
  canvas.addEventListener("mouseleave", () => { view.hover = null; draw(); });
  requestAnimationFrame(draw);
  return card;
}

function drawLoss(canvas, tip, job) {
  const width = canvas.clientWidth || 600;
  const height = 150;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.height = `${height}px`;
  const g = canvas.getContext("2d");
  g.scale(ratio, ratio);

  const pad = { left: 44, right: 12, top: 10, bottom: 22 };
  const points = job.losses;
  const xMax = job.total || points.at(-1)[0] || 1;
  const values = points.map(([, loss]) => loss);
  let [low, high] = [Math.min(...values), Math.max(...values)];
  const margin = (high - low) * 0.08 || 0.5;
  low -= margin;
  high += margin;
  const scaleX = (step) => pad.left + (step / xMax) * (width - pad.left - pad.right);
  const scaleY = (loss) => pad.top + (1 - (loss - low) / (high - low)) * (height - pad.top - pad.bottom);
  canvas.geometry = { scaleX };

  const font = getComputedStyle(document.body).fontFamily;
  g.font = `12px ${font}`;
  g.fillStyle = "#627069";
  g.strokeStyle = "#e2dac8";
  g.lineWidth = 1;
  const fmt = (v) => v.toLocaleString(locale(), { maximumFractionDigits: 1, minimumFractionDigits: 1 });
  for (const value of [low + margin, (low + high) / 2, high - margin]) {
    const y = Math.round(scaleY(value)) + 0.5;
    g.beginPath(); g.moveTo(pad.left, y); g.lineTo(width - pad.right, y); g.stroke();
    g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText(fmt(value), pad.left - 6, y);
  }
  g.textAlign = "left"; g.textBaseline = "alphabetic";
  g.fillText("0", pad.left, height - 6);
  g.textAlign = "right";
  g.fillText(number(xMax), width - pad.right, height - 6);

  g.strokeStyle = "#12806e";
  g.lineWidth = 2;
  g.lineJoin = "round";
  g.beginPath();
  points.forEach(([step, loss], i) => (i ? g.lineTo : g.moveTo).call(g, scaleX(step), scaleY(loss)));
  g.stroke();

  const hover = view.hover != null && points[view.hover] ? points[view.hover] : null;
  tip.hidden = !hover;
  if (hover) {
    const [x, y] = [scaleX(hover[0]), scaleY(hover[1])];
    g.strokeStyle = "#627069";
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(Math.round(x) + 0.5, pad.top); g.lineTo(Math.round(x) + 0.5, height - pad.bottom); g.stroke();
    g.fillStyle = "#13221f";
    g.fillRect(Math.round(x) - 4, Math.round(y) - 4, 8, 8);
    tip.textContent = t("lossTooltip", { step: number(hover[0]), loss: hover[1].toLocaleString(locale(), { maximumFractionDigits: 3 }) });
    tip.style.left = `${Math.min(Math.max(x, 70), width - 70)}px`;
    tip.style.top = `${Math.max(y - 34, 0)}px`;
  }
}

// Short text for the sidebar while a run is going.
export function stripText(training) {
  const job = training?.job;
  if (!running(job)) return null;
  const pct = job.stages[job.stage] === "train" && job.step != null && job.total ? Math.floor((100 * job.step) / job.total) : null;
  return { text: pct == null ? t("trainingStripPrep") : t("trainingStrip", { pct: `${pct}%` }), pct: pct ?? 0 };
}
