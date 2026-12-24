// The Chats screen: the WhatsApp exports the models train on (data/raw), one folder per
// category. Add an export (upload it and pick a category), move a chat or remove it.
// The server keeps the files; this screen only reads /api/chats and sends changes.
import { locale, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
let ctx = null;        // { post, onChanged, openTraining }
let listing = null;    // /api/chats
const upload = { file: null, data: null, summary: null, category: "", newCategory: "", busy: false, error: "", added: null };
const view = { error: "" };
const NEW = "\u0000new";

export function initChats(context) {
  ctx = context;
}

const el = (tag, { dataset = {}, ...props } = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  Object.assign(node.dataset, dataset);
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
};
const number = (n) => new Intl.NumberFormat(locale()).format(n);
const month = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString(locale(), { month: "short", year: "numeric" }) : "?");
const categories = () => (listing?.categories ?? []).map((c) => c.name);

function errorText(error) {
  const key = `chatsErr_${error.code}`;
  const text = t(key, { detail: error.detail });
  return text !== key ? text : t("other_error", { error: error.message });
}

export async function openChats() {
  view.error = "";
  renderChats();
  try {
    const response = await fetch("/api/chats");
    listing = await response.json();
  } catch (error) {
    view.error = t("other_error", { error: error.message });
  }
  renderChats();
}

export function renderChats() {
  const body = $("chats-body");
  if (!body) return;
  body.replaceChildren(uploadCard(), ...listView(), helpCard());
}

// --- Adding a chat ---------------------------------------------------------------------
function uploadCard() {
  const input = el("input", { type: "file", accept: ".txt,.zip", hidden: true, onchange: () => pick(input.files[0]) });
  const zone = el("label", { className: "drop-zone" }, input,
    el("span", { textContent: upload.file ? upload.file.name : t("chatsDrop") }));
  zone.addEventListener("dragover", (event) => { event.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("over");
    pick(event.dataTransfer.files[0]);
  });

  const card = el("div", { className: "train-card" },
    el("h3", { textContent: t("chatsAddTitle") }),
    el("p", { className: "field-help", textContent: t("chatsAddHelp") }),
    zone);
  if (upload.busy && !upload.summary) card.append(el("p", { className: "field-help", textContent: t("chatsReading") }));
  if (upload.summary) card.append(summaryView(upload.summary), categoryField(), addButton());
  if (upload.error) card.append(el("p", { className: "train-message failed", textContent: upload.error }));
  if (upload.added) {
    card.append(el("p", { className: "train-message", textContent: t("chatsAdded", upload.added) }),
      el("div", { className: "train-actions" },
        el("button", { type: "button", className: "pixel-button", textContent: t("trainButton"), onclick: () => ctx.openTraining() })));
  }
  return card;
}

function summaryView(summary) {
  const language = summary.language === "en" ? t("langEnglish") : t("langPortuguese");
  return el("div", { className: "chat-summary" },
    el("strong", { textContent: summary.name }),
    el("span", { textContent: t("chatsSummary", {
      n: number(summary.messages), from: month(summary.first), to: month(summary.last), language,
    }) }),
    el("span", { className: "field-help", textContent: t("chatsAuthors", { names: summary.authors.join(", ") }) }));
}

function categoryField() {
  const select = el("select", {
    onchange: () => { upload.category = select.value; renderChats(); if (select.value === NEW) $("new-category")?.focus(); },
  }, el("option", { value: "", textContent: t("chatsChoose"), disabled: true, selected: !upload.category }),
  ...categories().map((name) => el("option", { value: name, textContent: name, selected: upload.category === name })),
  el("option", { value: NEW, textContent: t("chatsNewCategory"), selected: upload.category === NEW }));
  const field = el("label", { className: "field" }, el("span", { className: "field-label", textContent: t("chatsCategory") }), select);
  if (upload.category === NEW) {
    const input = el("input", {
      id: "new-category", type: "text", maxLength: 40, placeholder: t("chatsNewPlaceholder"), value: upload.newCategory,
      oninput: () => { upload.newCategory = input.value; $("chats-add").disabled = !target(); },
    });
    field.append(input);
  }
  field.append(el("span", { className: "field-help", textContent: t("chatsCategoryHelp", { category: "{category}" }) }));
  return field;
}

const target = () => (upload.category === NEW ? upload.newCategory.trim() : upload.category);

function addButton() {
  return el("div", { className: "train-actions" },
    el("button", {
      id: "chats-add", type: "button", className: "pixel-button primary", textContent: t("chatsAdd"),
      disabled: upload.busy || !target(), onclick: add,
    }));
}

async function pick(file) {
  if (!file) return;
  Object.assign(upload, { file, data: null, summary: null, error: "", added: null, busy: true });
  renderChats();
  try {
    upload.data = await readBase64(file);
    upload.summary = await ctx.post("/api/chats/check", { file: file.name, data: upload.data });
  } catch (error) {
    upload.error = errorText(error);
  }
  upload.busy = false;
  renderChats();
}

async function add() {
  const category = target();
  upload.busy = true;
  renderChats();
  try {
    listing = await ctx.post("/api/chats/add", { file: upload.file.name, data: upload.data, category });
    const name = upload.summary?.name || listing.added.split("/").pop();
    Object.assign(upload, { file: null, data: null, summary: null, category: "", newCategory: "", error: "",
      added: { name, category } });
    ctx.onChanged();
  } catch (error) {
    upload.error = errorText(error);
  }
  upload.busy = false;
  renderChats();
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] ?? "");
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

// --- The chats, by category -----------------------------------------------------------
function listView() {
  if (view.error) return [el("p", { className: "train-message failed", textContent: view.error })];
  if (!listing) return [el("p", { className: "field-help", textContent: t("chatsLoading") })];
  if (!listing.categories.length) return [el("div", { className: "train-card" }, el("p", { className: "field-help", textContent: t("chatsEmpty") }))];
  return listing.categories.map((category) => el("div", { className: "train-card" },
    el("div", { className: "train-card-head" },
      el("h3", { textContent: category.name }),
      el("span", { className: "field-help", textContent: t(category.chats.length === 1 ? "chatsCountOne" : "chatsCount", {
        n: category.chats.length, messages: number(category.chats.reduce((sum, c) => sum + c.messages, 0)),
      }) })),
    el("ul", { className: "chat-rows" }, ...category.chats.map((chat) => chatRow(chat, category.name)))));
}

function chatRow(chat, current) {
  const move = el("select", {
    className: "small-select", title: t("chatsMove"),
    onchange: () => change("/api/chats/move", { path: chat.path, category: move.value }),
  }, el("option", { value: current, textContent: t("chatsMoveTo"), selected: true, disabled: true }),
  ...categories().filter((name) => name !== current).map((name) => el("option", { value: name, textContent: name })));
  const remove = el("button", {
    type: "button", className: "small-button", textContent: t("chatsRemove"),
    onclick: () => window.confirm(t("chatsRemoveConfirm", { name: chat.name })) && change("/api/chats/remove", { path: chat.path }),
  });
  const details = chat.unreadable ? t("chatsUnreadable")
    : t("chatsRow", { n: number(chat.messages), from: month(chat.first), to: month(chat.last) });
  return el("li", {},
    el("span", { className: "chat-row-name", textContent: chat.name, title: chat.path }),
    el("span", { className: "field-help", textContent: details }),
    el("span", { className: "chat-row-actions" }, categories().length > 1 ? move : null, remove));
}

async function change(path, body) {
  view.error = "";
  try {
    listing = await ctx.post(path, body);
    ctx.onChanged();
  } catch (error) {
    view.error = errorText(error);
  }
  renderChats();
}

function helpCard() {
  return el("div", { className: "train-card" },
    el("h3", { textContent: t("chatsHowTitle") }),
    el("p", { className: "field-help", textContent: listing?.demo ? t("chatsHowDemo") : t("chatsHow") }));
}
