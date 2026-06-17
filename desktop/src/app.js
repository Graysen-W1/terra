"use strict";

/*
 * Terra Desktop — web UI controller.
 *
 * Dependency-free (no bundler, no CDN — see the CSP in tauri.conf.json). Talks
 * to the local Terra engine (FastAPI) over 127.0.0.1. The engine's base URL is
 * provided by the Rust shell via the `engine_url` Tauri command; when running
 * the UI in a plain browser for development we fall back to a default port.
 *
 * The engine is the ONLY writer of the three stores (markdown / relational /
 * vector). This UI never touches files directly — every mutation is an HTTP
 * call, preserving the single-writer + consistency-ledger guarantees from WS1.
 *
 * Engine HTTP contract consumed here (shared with WS6 — see docs/desktop.md):
 *   GET  /health
 *   GET  /cases
 *   POST /cases                                   {name}
 *   GET  /cases/{case}/projects
 *   POST /cases/{case}/projects                   {name}
 *   GET  /cases/{case}/projects/{project}/chats
 *   POST /cases/{case}/projects/{project}/chats   {name}
 *   GET  /cases/{case}/projects/{project}/chats/{chat}/notes
 *   GET  /notes/{id}                              -> {frontmatter, body, provenance}
 *   POST /search                                  {query, filters, k}
 *   POST /ingest  (multipart: file + scope fields) -> {note_id, ...}
 *
 * Provenance JSON mirrors terra.core.interfaces.Provenance:
 *   { note_id, file_path, git_rev, heading_breadcrumb, chunk_id }
 * Search hits mirror SearchResult: { note_id, score, snippet, provenance,
 *   matched_channels[] }. Field reads below fall back gracefully so the UI is
 *   resilient to minor WS6 serialization differences.
 */

const DEFAULT_ENGINE_URL = "http://127.0.0.1:8787";

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------
const state = {
  engineUrl: DEFAULT_ENGINE_URL,
  // Optional per-launch bearer token. WS6's engine accepts --token and then
  // requires `Authorization: Bearer <token>` on every route except /health.
  // The Tauri shell generates one and exposes it via the `engine_token`
  // command; when absent (browser dev, or tokenless v0) we simply omit it.
  engineToken: null,
  cases: [],
  projects: [],
  chats: [],
  notes: [],
  selected: { case: null, project: null, chat: null, note: null },
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Engine URL resolution + HTTP client (no silent failures)
// ---------------------------------------------------------------------------

/** Resolve the engine base URL from the Rust shell, falling back for browser dev. */
async function resolveEngineUrl() {
  try {
    const invoke = window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke;
    if (invoke) {
      const url = await invoke("engine_url");
      if (typeof url === "string" && url) return url;
    }
  } catch (err) {
    console.warn("engine_url invoke failed, using default:", err);
  }
  return DEFAULT_ENGINE_URL;
}

/** Resolve the optional per-launch bearer token from the Rust shell. */
async function resolveEngineToken() {
  try {
    const invoke = window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke;
    if (invoke) {
      const token = await invoke("engine_token");
      if (typeof token === "string" && token) return token;
    }
  } catch (err) {
    // No `engine_token` command (older shell / browser dev) — run tokenless.
    console.warn("engine_token invoke unavailable:", err);
  }
  return null;
}

/**
 * Thin fetch wrapper. Throws on non-2xx with the engine's error message so
 * callers can surface it — errors are never swallowed.
 */
async function api(method, path, { json, form } = {}) {
  const opts = { method, headers: {} };
  // Attach the bearer token when the shell provided one (/health is auth-exempt
  // but sending the header there is harmless).
  if (state.engineToken) {
    opts.headers["Authorization"] = `Bearer ${state.engineToken}`;
  }
  if (json !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(json);
  } else if (form !== undefined) {
    opts.body = form; // FormData — browser sets the multipart boundary.
  }
  let resp;
  try {
    resp = await fetch(state.engineUrl + path, opts);
  } catch (networkErr) {
    throw new Error(`Cannot reach the Terra engine (${networkErr.message}).`);
  }
  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!resp.ok) {
    // WS6 error envelope is {code, message, details}; tolerate FastAPI's
    // default {detail} and bare strings too.
    const detail = (data && (data.message || data.detail))
      ? (data.message || data.detail)
      : (typeof data === "string" && data ? data : resp.statusText);
    if (resp.status === 401) {
      throw new Error("Engine rejected the request (401): missing or invalid auth token.");
    }
    throw new Error(`${method} ${path} failed (${resp.status}): ${detail}`);
  }
  return data;
}

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------

function showError(message) {
  const banner = $("banner");
  banner.textContent = message;
  banner.classList.add("show");
  clearTimeout(showError._t);
  showError._t = setTimeout(() => banner.classList.remove("show"), 6000);
}

/** Escape HTML to prevent XSS — applied before any markdown transformation. */
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setEngineStatus(kind, label) {
  const el = $("engine-status");
  el.className = kind; // "", "ok", "err"
  el.querySelector(".label").textContent = label;
}

// ---------------------------------------------------------------------------
// Minimal, XSS-safe markdown renderer
//
// We deliberately avoid a third-party renderer (CSP forbids CDN scripts and we
// ship no bundler). This handles the subset Terra notes use: headings, bold,
// italic, inline + fenced code, links, [[wiki-links]], blockquotes, lists, hr.
// ALL input is HTML-escaped first, so no markdown construct can inject markup.
// ---------------------------------------------------------------------------
function renderMarkdown(src) {
  const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let inCode = false;
  let listType = null; // "ul" | "ol" | null

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  // Inline-level transforms applied to already-escaped text.
  const inline = (text) => {
    let t = text;
    // Inline code first so its contents are not further transformed.
    t = t.replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`);
    // [[wiki-link]] -> clickable note loader (id is escaped already).
    t = t.replace(/\[\[([^\]]+)\]\]/g, (_, id) => {
      const safe = id.trim();
      return `<a href="#" class="wikilink" data-note="${safe}">${safe}</a>`;
    });
    // [text](url) — only allow http(s) and in-app anchors; drop anything else.
    t = t.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      const ok = /^(https?:\/\/|#|\/)/i.test(url.trim());
      return ok ? `<a href="${url.trim()}" target="_blank" rel="noopener">${label}</a>` : label;
    });
    t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    t = t.replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
    return t;
  };

  for (let raw of lines) {
    const line = escapeHtml(raw);

    // Fenced code blocks.
    if (/^```/.test(raw)) {
      if (inCode) {
        out.push("</code></pre>");
        inCode = false;
      } else {
        closeList();
        out.push("<pre><code>");
        inCode = true;
      }
      continue;
    }
    if (inCode) {
      out.push(line + "\n");
      continue;
    }

    if (/^\s*$/.test(raw)) {
      closeList();
      continue;
    }
    // Headings
    const h = raw.match(/^(#{1,6})\s+(.*)$/);
    if (h) {
      closeList();
      const level = h[1].length;
      out.push(`<h${level}>${inline(escapeHtml(h[2]))}</h${level}>`);
      continue;
    }
    // Horizontal rule
    if (/^\s*---\s*$/.test(raw)) {
      closeList();
      out.push("<hr />");
      continue;
    }
    // Blockquote
    const bq = raw.match(/^>\s?(.*)$/);
    if (bq) {
      closeList();
      out.push(`<blockquote>${inline(escapeHtml(bq[1]))}</blockquote>`);
      continue;
    }
    // Ordered list
    const ol = raw.match(/^\s*\d+\.\s+(.*)$/);
    if (ol) {
      if (listType !== "ol") { closeList(); out.push("<ol>"); listType = "ol"; }
      out.push(`<li>${inline(escapeHtml(ol[1]))}</li>`);
      continue;
    }
    // Unordered list
    const ul = raw.match(/^\s*[-*+]\s+(.*)$/);
    if (ul) {
      if (listType !== "ul") { closeList(); out.push("<ul>"); listType = "ul"; }
      out.push(`<li>${inline(escapeHtml(ul[1]))}</li>`);
      continue;
    }
    // Paragraph
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  if (inCode) out.push("</code></pre>");
  closeList();
  return out.join("\n");
}

// ---------------------------------------------------------------------------
// Navigation: cases -> projects -> chats
// ---------------------------------------------------------------------------

function renderTree(elId, items, activeName, onClick, emptyText) {
  const ul = $(elId);
  ul.innerHTML = "";
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = emptyText;
    ul.appendChild(li);
    return;
  }
  for (const item of items) {
    const name = item.name || item;
    const li = document.createElement("li");
    li.textContent = name;
    if (name === activeName) li.classList.add("active");
    li.addEventListener("click", () => onClick(name));
    ul.appendChild(li);
  }
}

async function loadCases() {
  try {
    state.cases = (await api("GET", "/cases")) || [];
    renderTree("case-list", state.cases, state.selected.case, selectCase, "No cases yet — click +");
  } catch (err) {
    showError(err.message);
  }
}

async function selectCase(name) {
  state.selected = { case: name, project: null, chat: null, note: null };
  renderTree("case-list", state.cases, name, selectCase, "No cases yet — click +");
  state.projects = [];
  state.chats = [];
  state.notes = [];
  renderChats();
  renderNotes();
  updateBreadcrumb();
  try {
    state.projects = (await api("GET", `/cases/${enc(name)}/projects`)) || [];
    renderTree("project-list", state.projects, null, selectProject, "No projects — click +");
  } catch (err) {
    showError(err.message);
  }
}

async function selectProject(name) {
  state.selected.project = name;
  state.selected.chat = null;
  state.selected.note = null;
  renderTree("project-list", state.projects, name, selectProject, "No projects — click +");
  state.chats = [];
  state.notes = [];
  renderNotes();
  updateBreadcrumb();
  try {
    const c = state.selected.case;
    state.chats = (await api("GET", `/cases/${enc(c)}/projects/${enc(name)}/chats`)) || [];
    renderChats();
  } catch (err) {
    showError(err.message);
  }
}

async function selectChat(name) {
  state.selected.chat = name;
  state.selected.note = null;
  renderChats();
  updateBreadcrumb();
  await loadNotes();
}

function renderChats() {
  renderTree("chat-list", state.chats, state.selected.chat, selectChat,
    state.selected.project ? "No chats — click +" : "Select a project");
}

function updateBreadcrumb() {
  const { case: c, project: p, chat: ch } = state.selected;
  const parts = [];
  if (c) parts.push(`<b>${escapeHtml(c)}</b>`);
  if (p) parts.push(`<b>${escapeHtml(p)}</b>`);
  if (ch) parts.push(`<b>${escapeHtml(ch)}</b>`);
  $("breadcrumb").innerHTML = parts.length
    ? parts.join(" &nbsp;›&nbsp; ")
    : "<span class='muted'>No selection</span>";
}

// ---------------------------------------------------------------------------
// Notes: list + viewer
// ---------------------------------------------------------------------------

async function loadNotes() {
  const { case: c, project: p, chat: ch } = state.selected;
  if (!(c && p && ch)) { state.notes = []; renderNotes(); return; }
  try {
    state.notes = (await api("GET",
      `/cases/${enc(c)}/projects/${enc(p)}/chats/${enc(ch)}/notes`)) || [];
    renderNotes();
  } catch (err) {
    showError(err.message);
  }
}

function renderNotes() {
  const ul = $("note-list");
  ul.innerHTML = "";
  if (!state.notes.length) {
    const li = document.createElement("li");
    li.className = "empty muted";
    li.textContent = state.selected.chat ? "No notes in this chat yet." : "Select a chat to view its memory.";
    ul.appendChild(li);
    return;
  }
  for (const note of state.notes) {
    const li = document.createElement("li");
    if (note.id === state.selected.note) li.classList.add("active");
    const title = note.title || note.id;
    li.innerHTML =
      `<div class="row" style="justify-content:space-between">` +
      `<span>${escapeHtml(title)}</span>` +
      `<span class="note-type">${escapeHtml(note.type || "note")}</span></div>` +
      `<div class="note-meta">${escapeHtml(note.updated || "")} · ${escapeHtml(note.id)}</div>`;
    li.addEventListener("click", () => openNote(note.id));
    ul.appendChild(li);
  }
}

async function openNote(id) {
  try {
    const note = await api("GET", `/notes/${enc(id)}`);
    state.selected.note = id;
    renderNotes();
    renderNoteViewer(note);
    showBrowseView();
  } catch (err) {
    showError(err.message);
  }
}

function renderNoteViewer(note) {
  const viewer = $("note-viewer");
  const prov = note.provenance || {};
  const fm = note.frontmatter || {};
  // Provenance line — the auditability moat: file path + git revision + id.
  const provHtml =
    `<div class="provenance">` +
    `📄 ${escapeHtml(prov.file_path || prov.path || "(unknown path)")}` +
    (prov.git_rev ? ` · git <span class="rev">${escapeHtml(String(prov.git_rev).slice(0, 12))}</span>` : "") +
    (prov.note_id || note.id ? ` · id ${escapeHtml(prov.note_id || note.id)}` : "") +
    `</div>`;
  const tags = Array.isArray(fm.tags) && fm.tags.length
    ? `<div class="muted" style="margin-bottom:8px">tags: ${fm.tags.map(escapeHtml).join(", ")}</div>`
    : "";
  viewer.innerHTML = provHtml + tags + `<div class="md">${renderMarkdown(note.body || "")}</div>`;

  // Wire [[wiki-links]] to load the linked note.
  viewer.querySelectorAll("a.wikilink").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      openNote(a.getAttribute("data-note"));
    });
  });
}

// ---------------------------------------------------------------------------
// Hybrid search (dense + keyword + metadata pre-filter, fused server-side)
// ---------------------------------------------------------------------------

async function runSearch() {
  const query = $("search-input").value.trim();
  if (!query) return;
  const { case: c, project: p, chat: ch } = state.selected;
  const filters = {};
  if (c) filters.case = c;
  if (p) filters.project = p;
  if (ch) filters.chat = ch;
  try {
    const res = await api("POST", "/search", { json: { query, filters, k: 20 } });
    renderSearchResults(res, query);
  } catch (err) {
    showError(err.message);
  }
}

function renderSearchResults(res, query) {
  const results = (res && res.results) || res || [];
  const box = $("search-results");
  box.innerHTML = "";
  if (!results.length) {
    box.innerHTML = `<div class="empty-state">No matches for “${escapeHtml(query)}”.</div>`;
  } else {
    for (const r of results) {
      const prov = r.provenance || {};
      const div = document.createElement("div");
      div.className = "search-result";
      const score = (typeof r.score === "number") ? r.score.toFixed(3) : "";
      const crumb = prov.heading_breadcrumb || r.heading_breadcrumb || r.title || "";
      const path = prov.file_path || prov.path || "";
      const channels = Array.isArray(r.matched_channels) && r.matched_channels.length
        ? ` · ${r.matched_channels.map(escapeHtml).join("+")}` : "";
      div.innerHTML =
        (score ? `<span class="score">${score}</span>` : "") +
        `<div class="crumb">${escapeHtml(crumb)}` +
        (path ? ` · ${escapeHtml(path)}` : "") +
        (prov.git_rev ? ` · git ${escapeHtml(String(prov.git_rev).slice(0, 8))}` : "") +
        channels +
        `</div>` +
        `<div class="snippet">${highlight(escapeHtml(r.snippet || ""), query)}</div>`;
      const id = r.note_id || (prov && prov.note_id);
      if (id) div.addEventListener("click", () => openNote(id));
      box.appendChild(div);
    }
  }
  showSearchView();
}

/** Wrap query terms in <mark> within already-escaped text. */
function highlight(escapedText, query) {
  const terms = query.split(/\s+/).filter((t) => t.length > 1).map(escapeHtml);
  let out = escapedText;
  for (const term of terms) {
    const re = new RegExp(`(${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "ig");
    out = out.replace(re, "<mark>$1</mark>");
  }
  return out;
}

function showSearchView() {
  $("search-view").classList.remove("hidden");
  $("browse-view").classList.add("hidden");
}
function showBrowseView() {
  $("search-view").classList.add("hidden");
  $("browse-view").classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Ingestion (documents/images -> parsed/OCR'd markdown note + binary ref)
// ---------------------------------------------------------------------------

async function ingestFile(file) {
  const { case: c, project: p, chat: ch } = state.selected;
  if (!(c && p && ch)) {
    showError("Select a case, project, and chat before ingesting a document.");
    return;
  }
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("case", c);
  form.append("project", p);
  form.append("chat", ch);
  try {
    setEngineStatus("ok", `ingesting ${file.name}…`);
    const res = await api("POST", "/ingest", { form });
    await loadNotes();
    setEngineStatus("ok", "engine connected");
    if (res && res.note_id) openNote(res.note_id);
  } catch (err) {
    setEngineStatus("ok", "engine connected");
    showError(err.message);
  }
}

// ---------------------------------------------------------------------------
// Create case / project / chat
// ---------------------------------------------------------------------------

async function createCase() {
  const name = prompt("New case name:");
  if (!name) return;
  try {
    await api("POST", "/cases", { json: { name: name.trim() } });
    await loadCases();
    selectCase(name.trim());
  } catch (err) { showError(err.message); }
}

async function createProject() {
  const c = state.selected.case;
  if (!c) { showError("Select a case first."); return; }
  const name = prompt("New project name:");
  if (!name) return;
  try {
    await api("POST", `/cases/${enc(c)}/projects`, { json: { name: name.trim() } });
    await selectCase(c);
    selectProject(name.trim());
  } catch (err) { showError(err.message); }
}

async function createChat() {
  const { case: c, project: p } = state.selected;
  if (!(c && p)) { showError("Select a case and project first."); return; }
  const name = prompt("New chat name:");
  if (!name) return;
  try {
    await api("POST", `/cases/${enc(c)}/projects/${enc(p)}/chats`, { json: { name: name.trim() } });
    await selectProject(p);
    selectChat(name.trim());
  } catch (err) { showError(err.message); }
}

/** Encode a single path segment (case/project/chat/id names). */
function enc(s) { return encodeURIComponent(s); }

// ---------------------------------------------------------------------------
// Engine health polling
// ---------------------------------------------------------------------------

async function pollHealth() {
  try {
    const h = await api("GET", "/health");
    const version = h && h.version ? ` v${h.version}` : "";
    setEngineStatus("ok", `engine connected${version}`);
    return true;
  } catch {
    setEngineStatus("err", "engine offline");
    return false;
  }
}

/** Wait for the engine to come up (the sidecar takes a moment to boot). */
async function waitForEngine() {
  for (let attempt = 0; attempt < 60; attempt++) {
    if (await pollHealth()) return true;
    await new Promise((r) => setTimeout(r, 500));
  }
  showError("The Terra engine did not start. Check the application log.");
  return false;
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function wireEvents() {
  $("add-case").addEventListener("click", createCase);
  $("add-project").addEventListener("click", createProject);
  $("add-chat").addEventListener("click", createChat);
  $("search-btn").addEventListener("click", runSearch);
  $("search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
  $("close-search").addEventListener("click", showBrowseView);

  // Ingest via hidden file input.
  $("ingest-btn").addEventListener("click", () => $("ingest-file").click());
  $("ingest-file").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) ingestFile(file);
    e.target.value = ""; // allow re-selecting the same file
  });

  // Drag-and-drop ingest.
  const drop = $("ingest-drop");
  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) ingestFile(file);
  });
}

async function main() {
  wireEvents();
  updateBreadcrumb();
  state.engineUrl = await resolveEngineUrl();
  state.engineToken = await resolveEngineToken();
  const up = await waitForEngine();
  if (up) await loadCases();
  // Keep the status indicator honest.
  setInterval(pollHealth, 10000);
}

window.addEventListener("DOMContentLoaded", main);
