/* Interview Intelligence Engine — frontend */

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const selectedChunks = new Map(); // chunk_id → chunk object

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  loadTranscripts();
  bindEvents();
});

// ---------------------------------------------------------------------------
// Health check
// ---------------------------------------------------------------------------
async function checkHealth() {
  const badge = document.getElementById("health-badge");
  try {
    const data = await api("/health");
    const mode = data.voyage_enabled ? "Voyage AI" : "TF-IDF fallback";
    badge.textContent = `${data.index_size} chunks · ${mode}`;
    badge.className = `badge ${data.voyage_enabled ? "badge-ok" : "badge-tfidf"}`;
  } catch {
    badge.textContent = "offline";
    badge.className = "badge badge-error";
  }
}

// ---------------------------------------------------------------------------
// Transcript sidebar
// ---------------------------------------------------------------------------
async function loadTranscripts() {
  const list = document.getElementById("transcript-list");
  const transcripts = await api("/transcripts");
  list.innerHTML = "";
  transcripts.forEach(t => {
    const card = el("div", "transcript-card");
    card.innerHTML = `
      <div class="tc-title">${esc(t.title)}</div>
      <div class="tc-meta">${esc(t.participant.role)} · ${esc(t.participant.company_size)}</div>
      <div class="tc-tags">${t.tags.map(tag => `<span class="tag">${esc(tag)}</span>`).join("")}</div>`;
    card.addEventListener("click", () => openModal(t.id));
    list.appendChild(card);
  });
}

async function openModal(transcriptId) {
  const t = await api(`/transcripts/${transcriptId}`);
  const overlay = document.getElementById("modal-overlay");
  const content = document.getElementById("modal-content");
  content.innerHTML = `
    <div class="modal-title">${esc(t.title)}</div>
    <div class="modal-meta">${esc(t.participant.role)} · ${esc(t.participant.company_size)} · ${esc(t.participant.industry)} · ${esc(t.date)}</div>
    ${t.turns.map(turn => `
      <div class="turn ${turn.speaker}">
        ${turn.speaker === "participant" ? "" : ""}
        <div class="turn-bubble">${esc(turn.text)}</div>
        <div class="turn-ts">${esc(turn.timestamp)}</div>
      </div>`).join("")}`;
  overlay.classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
function bindEvents() {
  document.getElementById("search-btn").addEventListener("click", runSearch);
  document.getElementById("search-input").addEventListener("keydown", e => {
    if (e.key === "Enter") runSearch();
  });
  document.getElementById("modal-close").addEventListener("click", () => {
    document.getElementById("modal-overlay").classList.add("hidden");
  });
  document.getElementById("modal-overlay").addEventListener("click", e => {
    if (e.target === e.currentTarget) e.currentTarget.classList.add("hidden");
  });
  document.getElementById("generate-btn").addEventListener("click", generateInsights);
  document.getElementById("upload-btn").addEventListener("click", uploadTranscript);
  document.getElementById("insight-query").addEventListener("input", () => {
    document.getElementById("generate-btn").disabled =
      selectedChunks.size === 0 || document.getElementById("insight-query").value.trim() === "";
  });
  document.getElementById("copy-btn").addEventListener("click", () => {
    const raw = document.getElementById("insights-output").dataset.raw || "";
    navigator.clipboard.writeText(raw);
    document.getElementById("copy-btn").textContent = "Copied!";
    setTimeout(() => { document.getElementById("copy-btn").textContent = "Copy"; }, 1500);
  });
}

async function runSearch() {
  const query = document.getElementById("search-input").value.trim();
  if (!query) return;
  const meta = document.getElementById("search-meta");
  const list = document.getElementById("results-list");
  meta.textContent = "Searching...";
  list.innerHTML = "";
  try {
    const data = await api("/search", { method: "POST", json: { query, top_k: 6 } });
    meta.textContent = `${data.results.length} results for "${query}"`;
    data.results.forEach(r => list.appendChild(buildResultCard(r)));
  } catch (err) {
    meta.textContent = "Search failed.";
  }
}

function buildResultCard(r) {
  const card = el("div", "result-card");
  const scorePct = Math.round(Math.max(0, r.score) * 100);
  const isSelected = selectedChunks.has(r.chunk_id);
  card.innerHTML = `
    <div class="rc-header">
      <span class="rc-role">${esc(r.participant_role)}</span>
      <span class="rc-source">${esc(r.company_size)} · ${esc(r.transcript_title)}</span>
    </div>
    <div class="rc-quote">"${esc(r.text)}"</div>
    <div class="rc-footer">
      <div class="score-bar"><div class="score-fill" style="width:${scorePct}%"></div></div>
      <span style="font-size:11px;color:var(--text-muted)">${scorePct}%</span>
      <label class="use-checkbox">
        <input type="checkbox" data-id="${esc(r.chunk_id)}" ${isSelected ? "checked" : ""} />
        Use in insights
      </label>
    </div>`;
  card.querySelector("input[type=checkbox]").addEventListener("change", e => {
    if (e.target.checked) {
      selectedChunks.set(r.chunk_id, r);
    } else {
      selectedChunks.delete(r.chunk_id);
    }
    refreshTray();
    updateGenerateBtn();
  });
  return card;
}

// ---------------------------------------------------------------------------
// Context tray
// ---------------------------------------------------------------------------
function refreshTray() {
  const tray = document.getElementById("context-tray");
  if (selectedChunks.size === 0) {
    tray.innerHTML = `<p class="tray-hint">Check quotes below to add them to your context.</p>`;
    return;
  }
  tray.innerHTML = "";
  selectedChunks.forEach(r => {
    const item = el("div", "tray-item");
    item.innerHTML = `<span class="tray-role">${esc(r.participant_role)}</span>
      <div class="tray-text">${esc(r.text)}</div>`;
    tray.appendChild(item);
  });
}

function updateGenerateBtn() {
  const hasChunks = selectedChunks.size > 0;
  const hasQuery = document.getElementById("insight-query").value.trim() !== "";
  document.getElementById("generate-btn").disabled = !(hasChunks && hasQuery);
}

// ---------------------------------------------------------------------------
// Insights streaming
// ---------------------------------------------------------------------------
async function generateInsights() {
  const query = document.getElementById("insight-query").value.trim();
  if (!query || selectedChunks.size === 0) return;

  const output = document.getElementById("insights-output");
  const btn = document.getElementById("generate-btn");
  const copyBtn = document.getElementById("copy-btn");

  btn.disabled = true;
  btn.textContent = "Generating...";
  copyBtn.style.display = "none";
  output.innerHTML = `<span class="streaming-cursor"></span>`;
  output.dataset.raw = "";

  let raw = "";

  try {
    const response = await fetch("/insights", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, chunk_ids: Array.from(selectedChunks.keys()) }),
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep incomplete last line

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6);
        if (payload === "[DONE]") break;
        raw += payload.replace(/\\n/g, "\n");
        output.dataset.raw = raw;
        output.innerHTML = marked.parse(raw) + `<span class="streaming-cursor"></span>`;
        output.scrollTop = output.scrollHeight;
      }
    }

    // Final render without cursor
    output.innerHTML = marked.parse(raw);
    copyBtn.style.display = "block";
  } catch (err) {
    output.innerHTML = `<p style="color:var(--red)">Error: ${esc(String(err))}</p>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Insights";
  }
}

// ---------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------
async function uploadTranscript() {
  const title = document.getElementById("upload-title").value.trim();
  const role = document.getElementById("upload-role").value.trim() || "Unknown Role";
  const company_size = document.getElementById("upload-size").value.trim() || "Unknown";
  const text = document.getElementById("upload-text").value.trim();
  const status = document.getElementById("upload-status");

  if (!title || !text) { status.textContent = "Title and text are required."; return; }

  const form = new FormData();
  form.append("title", title);
  form.append("role", role);
  form.append("company_size", company_size);
  form.append("text", text);

  status.textContent = "Indexing...";
  document.getElementById("upload-btn").disabled = true;

  try {
    const data = await fetch("/upload", { method: "POST", body: form }).then(r => r.json());
    status.textContent = `Added ${data.chunks_added} chunks (ID: ${data.transcript_id})`;
    document.getElementById("upload-title").value = "";
    document.getElementById("upload-text").value = "";
    checkHealth();
  } catch {
    status.textContent = "Upload failed.";
  } finally {
    document.getElementById("upload-btn").disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
async function api(path, { method = "GET", json } = {}) {
  const opts = { method, headers: {} };
  if (json) {
    opts.body = JSON.stringify(json);
    opts.headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

function el(tag, className) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  return e;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
