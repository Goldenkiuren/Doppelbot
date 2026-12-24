import { drawIcon, drawPixelText, drawSprite, makeCharacter, makeTail, makeWallpaper } from "./pixels.js";
import { getLang, locale, setLang, t, translatePage } from "./i18n.js";
import { initTraining, openTraining, renderTraining, stripText } from "./train.js";

const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, reducedMotion ? 0 : ms));
const POLL_MS = 2500;

const state = {
  info: null,                                  // from /api/info, refreshed by poll()
  view: "chat",                                // "chat" or "train" (the right-hand pane)
  mode: "reply",                               // "reply" or "conversation"
  modelId: { reply: null, conversation: null },
  chats: new Map(),                            // key -> chat, kept until the page is closed
  activeKey: null,
  lastKey: { reply: null, conversation: null },
  loadingModel: false,                         // a /api/load request is in flight
};

// --- Models and contacts ----------------------------------------------------------
const modelsFor = (mode) => state.info.models.filter((m) => m.mode === mode);
const currentModel = () => state.info.models.find((m) => m.id === state.modelId[state.mode]);
const trainingRuns = () => ["starting", "running"].includes(state.info.training?.job?.state);

function modelName(model) {
  if (!model) return "";
  if (model.kind === "base") return t("baseModel");
  if (model.kind === "demo") return model.label ? `${t("demoModel")} \u00b7 ${model.label}` : t("demoModel");
  const name = model.mode === "reply" ? state.info.bot_name : t("conversationModel");
  return model.label ? `${name} \u00b7 ${model.label}` : name;
}

// The chats on offer: in reply mode one per category, in conversation mode one per side.
function contacts() {
  if (state.mode === "reply") {
    // Only the personas this model was trained on (models from before that was recorded: all).
    const known = currentModel()?.categories;
    const names = known ? state.info.characters.filter((name) => known.includes(name)) : state.info.characters;
    return (names.length ? names : state.info.characters).map((name) => ({
      key: `reply:${name}`, you: name, partner: state.info.bot_name, partnerIsBot: true,
    }));
  }
  const speakers = currentModel()?.speakers || [];
  return speakers.map((name) => ({
    key: `conversation:${speakers.join("|")}:${name}`,
    you: name,
    partner: speakers.find((other) => other !== name) ?? name,
    partnerIsBot: false,
  }));
}

function chatFor(contact) {
  if (!state.chats.has(contact.key)) {
    state.chats.set(contact.key, { ...contact, mode: state.mode, messages: [], unread: 0, busy: false, typing: false, draft: "" });
  }
  return state.chats.get(contact.key);
}

const activeChat = () => (state.view === "chat" && state.activeKey ? state.chats.get(state.activeKey) : null);
const formatTime = (date) => date.toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" });

// --- Pixel art ---------------------------------------------------------------------
const sprites = new Map();
function sprite(name, bot = false) {
  const key = `${bot}:${name}`;
  if (!sprites.has(key)) sprites.set(key, makeCharacter(name, { bot }));
  return sprites.get(key);
}

// The open chat's partner blinks every few seconds, like an idle sprite.
let blinkTimer = null;
function blinkingAvatar(canvas, art, scale) {
  clearTimeout(blinkTimer);
  drawSprite(canvas, art, scale);
  if (reducedMotion) return;
  const blink = () => {
    drawSprite(canvas, art, scale, { blink: true });
    setTimeout(() => drawSprite(canvas, art, scale), 140);
    blinkTimer = setTimeout(blink, 2500 + Math.random() * 3500);
  };
  blinkTimer = setTimeout(blink, 1200 + Math.random() * 2500);
}

function drawTitles() {
  for (const canvas of document.querySelectorAll("canvas.pixel-title")) {
    drawPixelText(canvas, canvas.dataset.text, {
      scale: Number(canvas.dataset.scale || 4),
      color: canvas.dataset.color || undefined,
      shadow: canvas.dataset.shadow || undefined,
    });
  }
}

// --- Sidebar -------------------------------------------------------------------------
function renderSidebar() {
  const { info } = state;
  for (const tab of document.querySelectorAll(".sidebar .tab")) {
    const mode = tab.dataset.mode;
    tab.setAttribute("aria-selected", String(mode === state.mode));
    tab.disabled = modelsFor(mode).length === 0;
  }
  for (const button of document.querySelectorAll(".lang-toggle button")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === getLang()));
  }

  const select = $("model-select");
  select.replaceChildren(...modelsFor(state.mode).map((model) => new Option(modelName(model), model.id)));
  select.value = state.modelId[state.mode] ?? "";
  select.disabled = state.loadingModel || select.options.length < 2;

  $("demo-chip").hidden = !info.demo;
  $("mode-help").textContent = t(state.mode === "reply" ? "modeReplyHelp" : "modeConversationHelp", { bot: info.bot_name });
  renderModelStatus();
  renderTrainButton();

  const list = $("chat-list");
  list.replaceChildren(...contacts().map((contact) => chatItem(chatFor(contact))));
}

// Whether the chosen model is on the GPU, with the button that changes that.
function renderModelStatus() {
  const model = currentModel();
  const box = $("model-status");
  const action = $("model-action");
  box.hidden = !model;
  if (!model) return;
  let status;
  let button = null;
  if (model.kind === "demo") status = "demo";
  else if (trainingRuns()) status = "training";
  else if (state.loadingModel) status = "loading";
  else status = state.info.model_state;
  if (status === "unloaded") button = ["load", () => loadModel(model.id)];
  if (status === "error") button = ["retry", () => loadModel(model.id)];
  if (status === "ready") button = ["unload", unloadModel];
  box.dataset.status = status;
  $("model-status-text").textContent = t({
    demo: "modelDemoState", training: "modelTraining", loading: "modelLoadingState",
    unloaded: "modelUnloaded", ready: "modelReady", error: "modelFailed",
  }[status] ?? "modelUnloaded");
  box.title = status === "error" ? state.info.model_error ?? "" : "";
  action.hidden = !button;
  if (button) {
    action.textContent = t(button[0]);
    action.onclick = button[1];
  }
}

function renderTrainButton() {
  const strip = stripText(state.info.training);
  $("train-button-text").textContent = strip ? strip.text : t("trainButton");
  $("train-strip").hidden = !strip;
  $("train-strip-fill").style.width = `${strip?.pct ?? 0}%`;
  $("train-button").classList.toggle("active", state.view === "train");
  $("train-button").classList.toggle("running", Boolean(strip));
}

function chatItem(chat) {
  const last = [...chat.messages].reverse().find((m) => m.from !== "system");
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "chat-item";
  button.setAttribute("role", "option");
  button.setAttribute("aria-selected", String(state.view === "chat" && chat.key === state.activeKey));
  button.dataset.key = chat.key;
  button.dataset.unread = String(chat.unread);

  const avatar = document.createElement("canvas");
  avatar.className = "avatar";
  drawSprite(avatar, sprite(chat.you), 3);
  const name = Object.assign(document.createElement("span"), { className: "chat-item-name", textContent: chat.you });
  const time = Object.assign(document.createElement("span"), {
    className: "chat-item-time", textContent: last ? formatTime(last.time) : "",
  });
  const preview = document.createElement("span");
  preview.className = "chat-item-preview";
  if (chat.typing) {
    preview.classList.add("typing");
    preview.textContent = `${t("typing")}...`;
  } else if (last) {
    preview.textContent = (last.from === "you" ? "\u2713\u2713 " : "") + last.text;
  } else {
    preview.textContent = chat.mode === "reply"
      ? t("replyPreview", { bot: chat.partner })
      : t("playsOther", { other: chat.partner });
  }
  button.append(avatar, name, time, preview);
  if (chat.unread) button.append(Object.assign(document.createElement("span"), { className: "badge", textContent: chat.unread }));
  button.addEventListener("click", () => openChat(chat.key));
  item.append(button);
  return item;
}

// --- Right-hand pane ------------------------------------------------------------------------
function openChat(key) {
  const chat = state.chats.get(key);
  if (!chat) return;
  saveDraft();
  state.view = "chat";
  state.activeKey = state.lastKey[state.mode] = key;
  chat.unread = 0;
  renderSidebar();
  renderPane();
  $("message-input").focus();
}

function closePane() {
  saveDraft();
  state.view = "chat";
  state.activeKey = null;
  renderSidebar();
  renderPane();
  document.querySelector(".chat-item")?.focus();
}

function openTrainPane() {
  saveDraft();
  state.view = "train";
  renderSidebar();
  renderPane();
  openTraining(state.info.training);
}

function saveDraft() {
  const chat = activeChat();
  if (chat) chat.draft = $("message-input").value;
}

function renderPane() {
  const chat = activeChat();
  const training = state.view === "train";
  $("shell").classList.toggle("chat-open", Boolean(chat) || training);
  $("chat-empty").hidden = Boolean(chat) || training;
  $("chat-pane").hidden = !chat;
  $("train-pane").hidden = !training;
  if (!chat) return clearTimeout(blinkTimer);

  blinkingAvatar($("partner-avatar"), sprite(chat.partner, chat.partnerIsBot), 3);
  drawSprite($("you-avatar"), sprite(chat.you), 2);
  $("partner-name").textContent = chat.partner;
  $("you-name").textContent = chat.you;
  $("memory-text").textContent = chat.mode === "reply"
    ? t("memoryReply")
    : t("memoryConversation", { n: state.info.context });

  const messages = $("messages");
  const chip = Object.assign(document.createElement("div"), { className: "day-chip", textContent: t("today") });
  const showModel = new Set(chat.messages.filter((m) => m.from === "bot").map((m) => m.model)).size > 1;
  messages.replaceChildren(chip, ...chat.messages.map((m, i) => messageElement(m, chat.messages[i - 1], showModel)));
  if (chat.typing) messages.append(typingBubble());
  $("message-input").value = chat.draft;
  updateStatus();
  scrollDown();
}

function updateStatus() {
  const chat = activeChat();
  if (!chat) return;
  const status = $("partner-status");
  const typing = chat.typing && !state.loadingModel;
  status.textContent = state.loadingModel ? t("modelLoading") : typing ? t("typing") : t("online");
  status.classList.toggle("typing", typing);
  $("chat-pane").classList.toggle("busy", chat.busy);
  const disabled = chat.busy || state.loadingModel;
  $("message-input").disabled = disabled;
  $("send-button").disabled = disabled;
}

function messageElement(message, previous, showModel) {
  if (message.from === "divider") return Object.assign(document.createElement("div"), { className: "day-chip", textContent: message.text });
  const bubble = document.createElement("div");
  bubble.className = `msg from-${message.from}`;
  if (message.from !== "system" && previous?.from !== message.from) bubble.classList.add("first");
  bubble.append(Object.assign(document.createElement("span"), { className: "msg-text", textContent: message.text }));
  if (message.from === "system") return bubble;

  const meta = Object.assign(document.createElement("span"), { className: "msg-meta" });
  if (message.from === "bot" && showModel) {
    const model = state.info.models.find((m) => m.id === message.model);
    meta.append(Object.assign(document.createElement("span"), { className: "msg-model", textContent: modelName(model) }));
  }
  meta.append(formatTime(message.time));
  if (message.from === "you") {
    const ticks = Object.assign(document.createElement("span"), {
      className: `ticks${message.read ? " read" : ""}`, textContent: "\u2713\u2713",
    });
    ticks.setAttribute("aria-hidden", "true");
    meta.append(ticks);
  }
  bubble.append(meta);
  return bubble;
}

function typingBubble() {
  const bubble = document.createElement("div");
  bubble.className = "typing-bubble";
  bubble.setAttribute("aria-label", t("typing"));
  bubble.append(...Array.from({ length: 3 }, () => document.createElement("span")));
  return bubble;
}

function scrollDown() {
  const messages = $("messages");
  messages.scrollTop = messages.scrollHeight;
}

// Adds a message to a chat, drawing it right away if that chat is open.
function push(chat, message) {
  const modelsBefore = new Set(chat.messages.filter((m) => m.from === "bot").map((m) => m.model)).size;
  chat.messages.push({ time: new Date(), read: false, ...message });
  if (chat !== activeChat()) {
    if (message.from === "bot") chat.unread += 1;
  } else {
    const modelsAfter = new Set(chat.messages.filter((m) => m.from === "bot").map((m) => m.model)).size;
    if (modelsAfter > 1 && modelsBefore <= 1) {
      renderPane(); // the first reply from a second model: label every reply with its model
    } else {
      document.querySelector(".typing-bubble")?.remove();
      const list = chat.messages;
      $("messages").append(messageElement(list.at(-1), list.at(-2), modelsAfter > 1));
      if (chat.typing) $("messages").append(typingBubble());
      scrollDown();
    }
    updateStatus();
  }
  renderSidebar();
}

function setTyping(chat, typing) {
  chat.typing = typing;
  if (chat === activeChat()) {
    document.querySelector(".typing-bubble")?.remove();
    if (typing) $("messages").append(typingBubble());
    updateStatus();
    scrollDown();
  }
  renderSidebar();
}

function markRead(chat) {
  for (const message of chat.messages) if (message.from === "you") message.read = true;
  if (chat === activeChat()) {
    document.querySelectorAll(".msg.from-you .ticks:not(.read)").forEach((ticks) => ticks.classList.add("read"));
  }
}

// How long "typing..." stays up before each extra line appears.
const typingTime = (line) => Math.min(2200, Math.max(500, 250 + 40 * line.length));

async function post(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Object.assign(new Error(data.error || `HTTP ${response.status}`), { code: data.code, detail: data.detail });
  }
  return data;
}

const failure = (error) => (error.code === "training" ? t("gpuTraining") : t("replyFailed", { error: error.message }));

async function send(chat, text) {
  const model = currentModel();
  if (!text || !model || chat.busy || state.loadingModel) return;
  chat.busy = true;
  updateStatus();
  // Another model answers from here on: say so in the chat, where the switch takes effect.
  if (chat.lastModel && chat.lastModel !== model.id) push(chat, { from: "divider", text: t("nowAnswering", { model: modelName(model) }) });
  chat.lastModel = model.id;
  push(chat, { from: "you", text });
  // A real model that isn't on the GPU yet gets loaded by this first message.
  if (model.kind !== "demo" && state.info.model_state === "unloaded" && !trainingRuns()) {
    state.info.model_state = "loading";
    renderModelStatus();
  }
  await sleep(350);
  markRead(chat);
  setTyping(chat, true);
  const started = performance.now();
  try {
    let lines;
    if (chat.mode === "reply") {
      ({ lines } = await post("/api/reply", { model: model.id, category: chat.you, message: text }));
    } else {
      const history = chat.messages
        .filter((m) => m.from === "you" || m.from === "bot")
        .map((m) => ({ speaker: m.from === "you" ? chat.you : chat.partner, text: m.text }));
      const { text: turn } = await post("/api/next", { model: model.id, history, speaker: chat.partner });
      lines = turn ? [turn] : [];
    }
    if (!lines.length) lines = ["..."];

    // The first line appears after a short beat; the rest arrive one by one with
    // "typing..." in between, like a real burst of messages.
    await sleep(Math.max(0, 600 - (performance.now() - started)));
    for (const [i, line] of lines.entries()) {
      if (i > 0) {
        setTyping(chat, true);
        await sleep(typingTime(line));
      }
      chat.typing = false;
      push(chat, { from: "bot", text: line, model: model.id });
      if (i < lines.length - 1) await sleep(250);
    }
  } catch (error) {
    chat.typing = false;
    push(chat, { from: "system", text: failure(error) });
  } finally {
    chat.busy = false;
    setTyping(chat, false);
    poll();
    if (chat === activeChat()) $("message-input").focus();
  }
}

// --- Modes, models, language ------------------------------------------------------------
async function loadModel(id) {
  state.loadingModel = true;
  renderSidebar();
  updateStatus();
  try {
    await post("/api/load", { model: id });
  } catch (error) {
    const chat = activeChat();
    if (chat) push(chat, { from: "system", text: error.code === "training" ? t("gpuTraining") : t("loadError", { error: error.message }) });
  } finally {
    state.loadingModel = false;
    await poll();
    updateStatus();
  }
}

async function unloadModel() {
  try {
    await post("/api/unload", {});
  } finally {
    await poll();
  }
}

// Once Llama 3 is on the GPU (you asked for it), switching adapters is quick: do it right away.
function warmUp() {
  const model = currentModel();
  if (model && model.kind !== "demo" && state.info.model_state === "ready" && !trainingRuns()) loadModel(model.id);
}

function setMode(mode) {
  if (mode === state.mode || !modelsFor(mode).length) return;
  saveDraft();
  state.mode = mode;
  state.view = "chat";
  state.activeKey = state.chats.has(state.lastKey[mode]) ? state.lastKey[mode] : null;
  renderSidebar();
  renderPane();
  warmUp();
}

function setModel(id) {
  saveDraft();
  state.modelId[state.mode] = id;
  // A conversation model with other speakers has other chats.
  if (state.activeKey && !contacts().some((c) => c.key === state.activeKey)) state.activeKey = null;
  renderSidebar();
  renderPane();
  warmUp();
}

// "Use the new model" on the training screen.
function useModel(mode, folder) {
  const model = state.info.models.find((m) => m.mode === mode && m.folder === folder);
  if (!model) return;
  state.view = "chat";
  if (state.mode !== mode) {
    state.mode = mode;
    state.activeKey = null;
  }
  setModel(model.id);
}

function changeLanguage(lang) {
  saveDraft();
  setLang(lang);
  translatePage();
  renderSidebar();
  renderPane();
  if (state.view === "train") renderTraining(state.info.training, { form: true });
}

// --- Status polling ------------------------------------------------------------------------
// Picks up model loading, training progress and models that a finished run added.
async function poll() {
  let info;
  try {
    const response = await fetch("/api/info");
    if (!response.ok) return;
    info = await response.json();
  } catch {
    return;
  }
  const modelsChanged = JSON.stringify(info.models) !== JSON.stringify(state.info.models);
  state.info = info;
  for (const mode of ["reply", "conversation"]) {
    if (!modelsFor(mode).some((m) => m.id === state.modelId[mode])) state.modelId[mode] = modelsFor(mode)[0]?.id ?? null;
  }
  if (modelsChanged) renderSidebar(); // rebuilding the list would steal keyboard focus, so only when needed
  else {
    renderModelStatus();
    renderTrainButton();
  }
  if (state.view === "train") renderTraining(info.training);
}

function onTrainingStatus(training) {
  state.info.training = training;
  renderTrainButton();
  renderModelStatus();
  renderTraining(training, { form: true });
  poll();
}

// --- Events ------------------------------------------------------------------------------
$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const chat = activeChat();
  const input = $("message-input");
  const text = input.value.trim();
  if (!chat || !text || chat.busy || state.loadingModel) return;
  input.value = "";
  chat.draft = "";
  send(chat, text);
});
$("back-button").addEventListener("click", closePane);
$("train-close").addEventListener("click", closePane);
$("train-button").addEventListener("click", () => (state.view === "train" ? closePane() : openTrainPane()));
$("clear-button").addEventListener("click", () => {
  const chat = activeChat();
  if (!chat || chat.busy) return;
  chat.messages = [];
  renderPane();
  renderSidebar();
});
$("model-select").addEventListener("change", (event) => setModel(event.target.value));
for (const tab of document.querySelectorAll(".sidebar .tab")) tab.addEventListener("click", () => setMode(tab.dataset.mode));
for (const button of document.querySelectorAll(".lang-toggle button")) {
  button.addEventListener("click", () => changeLanguage(button.dataset.lang));
}

document.addEventListener("keydown", (event) => {
  if ($("shell").hidden) return;
  const items = [...document.querySelectorAll(".chat-item")];
  if (event.key === "Escape" && (state.activeKey || state.view === "train")) {
    closePane();
  } else if (event.altKey && (event.key === "ArrowDown" || event.key === "ArrowUp") && items.length) {
    // Alt+Up/Down: previous or next chat, from anywhere.
    event.preventDefault();
    const index = items.findIndex((item) => item.dataset.key === state.activeKey);
    const step = event.key === "ArrowDown" ? 1 : -1;
    openChat(items[(index + step + items.length) % items.length].dataset.key);
  } else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && items.includes(document.activeElement)) {
    event.preventDefault();
    const index = items.indexOf(document.activeElement);
    items[(index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
  }
});

// --- Start ---------------------------------------------------------------------------------
function show(id) {
  for (const el of [$("loading-screen"), $("error-screen"), $("shell")]) el.hidden = el.id !== id;
}

async function init() {
  setLang(getLang());
  translatePage();
  drawTitles();
  drawIcon($("send-icon"), "send", { scale: 2, color: "#fbf7ec" });
  drawIcon($("back-icon"), "back", { scale: 3 });
  drawIcon($("train-back-icon"), "back", { scale: 3 });
  drawIcon($("trash-icon"), "trash", { scale: 3 });
  drawIcon($("lock-icon"), "lock", { scale: 2, color: "#627069" });
  $("messages").style.backgroundImage = `url(${makeWallpaper()})`;
  const root = document.documentElement.style;
  root.setProperty("--tail-bot", `url(${makeTail({ fill: "#ffffff" })})`);
  root.setProperty("--tail-you", `url(${makeTail({ fill: "#d4f5b0", flip: true })})`);

  try {
    const response = await fetch("/api/info");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.info = await response.json();
  } catch (error) {
    $("error-text").textContent = t("offlineText", { error: error.message });
    $("error-note").innerHTML = t("offlineNote");
    return show("error-screen");
  }

  // Nothing is loaded onto the GPU here: that waits until you press "Load" or send a message.
  const { info } = state;
  for (const mode of ["reply", "conversation"]) state.modelId[mode] = modelsFor(mode)[0]?.id ?? null;
  state.mode = modelsFor(info.start_mode).length ? info.start_mode : modelsFor("reply").length ? "reply" : "conversation";
  document.title = info.demo ? "Doppelbot (demo)" : `${info.bot_name} \u00b7 Doppelbot`;
  drawSprite($("bot-avatar-side"), sprite(info.bot_name, true), 3);
  initTraining({ post, onStatus: onTrainingStatus, useModel });
  show("shell");
  renderSidebar();
  renderPane();
  document.querySelector(".chat-item")?.focus();
  setInterval(poll, POLL_MS);
}

init();
