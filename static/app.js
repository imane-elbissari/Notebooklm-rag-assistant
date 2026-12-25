const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const sourcesList = document.getElementById("sources-list");
const resetBtn = document.getElementById("reset-btn");

const chatThread = document.getElementById("chat-thread");
const askForm = document.getElementById("ask-form");
const questionInput = document.getElementById("question-input");
const askBtn = document.getElementById("ask-btn");
const askStatus = document.getElementById("ask-status");
const sourceSelect = document.getElementById("source-select");
const summaryBtn = document.getElementById("summary-btn");
const qcmBtn = document.getElementById("qcm-btn");
const newChatBtn = document.getElementById("new-chat-btn");

const MAX_HISTORY = 6; // 3 derniers échanges envoyés au modèle
let history = [];
let busy = false;

// ---------- Utilitaires ----------

function setStatus(el, text, type = "") {
  el.textContent = text;
  el.className = `status ${type}`.trim();
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatAnswer(text) {
  // échappe le HTML puis transforme **gras** en <strong>
  return escapeHtml(text || "").replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

function scrollToBottom() {
  chatThread.scrollTop = chatThread.scrollHeight;
}

function setBusy(value) {
  busy = value;
  askBtn.disabled = value;
  summaryBtn.disabled = value;
  qcmBtn.disabled = value;
}

function pushHistory(userText, assistantText) {
  history.push({ role: "user", content: userText }, { role: "assistant", content: assistantText });
  history = history.slice(-MAX_HISTORY);
}

async function postJson(url, body) {
  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Impossible de joindre le serveur Flask.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Erreur serveur.");
  return data;
}

// ---------- Affichage du chat ----------

function showWelcome() {
  chatThread.innerHTML = `
    <div class="empty-chat">
      Importez un document à gauche, puis posez une question ou utilisez les boutons
      <strong>Résumé</strong> et <strong>QCM</strong>.
    </div>`;
}

function addMessage(role, html) {
  const empty = chatThread.querySelector(".empty-chat");
  if (empty) empty.remove();

  const msg = document.createElement("div");
  msg.className = `message ${role}`;
  msg.innerHTML = `<div class="bubble">${html}</div>`;
  chatThread.appendChild(msg);
  scrollToBottom();
  return msg.querySelector(".bubble");
}

function addLoading() {
  return addMessage("bot", `<span class="typing" aria-label="Réponse en cours"><span></span><span></span><span></span></span>`);
}

function renderCitations(sources) {
  if (!sources || sources.length === 0) return "";
  const seen = new Set();
  const items = [];

  for (const s of sources) {
    const key = `${s.source}::${s.page ?? ""}`;
    if (seen.has(key)) continue;
    seen.add(key);

    const page = s.page !== null && s.page !== undefined ? `, p. ${s.page}` : "";
    const title = `${escapeHtml(s.source)}${page}`;
    if (s.excerpt) {
      const excerpt = s.excerpt.length > 160 ? `${s.excerpt.slice(0, 160)}…` : s.excerpt;
      items.push(`<details class="citation"><summary>${title}</summary><p>${escapeHtml(excerpt)}</p></details>`);
    } else {
      items.push(`<span class="citation">${title}</span>`);
    }
  }
  return `<div class="citations">${items.join("")}</div>`;
}

function renderError(bubble, message) {
  bubble.innerHTML = `<span class="error-text">${escapeHtml(message)}</span>`;
}

function renderQcm(bubble, data) {
  const questions = data.questions || [];
  let answered = 0;
  let score = 0;

  bubble.innerHTML = `<div class="qcm-title">QCM sur ${escapeHtml(data.source)} (${questions.length} questions)</div>`;
  const scoreEl = document.createElement("div");
  scoreEl.className = "qcm-score";

  questions.forEach((q, qi) => {
    const block = document.createElement("div");
    block.className = "qcm-question";
    block.innerHTML = `<p class="qcm-q"><strong>${qi + 1}. ${escapeHtml(q.question)}</strong></p>`;

    const optionsEl = document.createElement("div");
    optionsEl.className = "qcm-options";

    const explanation = document.createElement("p");
    explanation.className = "qcm-explanation";
    explanation.hidden = true;

    q.options.forEach((opt, oi) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "qcm-option";
      btn.textContent = `${String.fromCharCode(65 + oi)}. ${opt}`;

      btn.addEventListener("click", () => {
        optionsEl.querySelectorAll("button").forEach((b) => (b.disabled = true));
        optionsEl.children[q.answer].classList.add("correct");

        const isRight = oi === q.answer;
        if (isRight) score += 1;
        else btn.classList.add("wrong");

        answered += 1;
        explanation.textContent = `${isRight ? "Bonne réponse." : "Mauvaise réponse."} ${q.explanation || ""}`;
        explanation.className = `qcm-explanation ${isRight ? "ok" : "ko"}`;
        explanation.hidden = false;

        if (answered === questions.length) {
          scoreEl.textContent = `Score : ${score} / ${questions.length}`;
          scrollToBottom();
        }
      });
      optionsEl.appendChild(btn);
    });

    block.append(optionsEl, explanation);
    bubble.appendChild(block);
  });

  bubble.appendChild(scoreEl);
}

// ---------- Sources ----------

function renderSources(sources) {
  sourcesList.innerHTML = "";
  const previous = sourceSelect.value;
  sourceSelect.innerHTML = `<option value="">Tous les documents</option>`;

  if (!sources || sources.length === 0) {
    sourcesList.innerHTML = `<li class="source-meta">Aucune source indexée pour le moment.</li>`;
    return;
  }

  for (const item of sources) {
    const li = document.createElement("li");
    li.className = "source-item";
    li.innerHTML = `
      <span>${escapeHtml(item.source)}</span>
      <span class="source-meta">${item.chunks} seg.</span>`;
    sourcesList.appendChild(li);

    const opt = document.createElement("option");
    opt.value = item.source;
    opt.textContent = item.source;
    sourceSelect.appendChild(opt);
  }

  if ([...sourceSelect.options].some((o) => o.value === previous)) {
    sourceSelect.value = previous;
  }
}

async function fetchInitialState() {
  try {
    const res = await fetch("/api/sources");
    const data = await res.json();
    renderSources(data.sources || []);
  } catch {
    setStatus(uploadStatus, "Impossible de charger les sources.", "err");
  }
}

// ---------- Actions ----------

async function askQuestion(question) {
  if (busy) return;
  setBusy(true);
  addMessage("user", escapeHtml(question));
  const bubble = addLoading();
  setStatus(askStatus, "Recherche dans vos documents…");

  try {
    const data = await postJson("/api/ask", { question, history });
    bubble.innerHTML = `<div class="answer">${formatAnswer(data.answer)}</div>${renderCitations(data.sources)}`;
    pushHistory(question, data.answer);
    setStatus(askStatus, "");
  } catch (err) {
    renderError(bubble, err.message);
    setStatus(askStatus, "");
  } finally {
    setBusy(false);
    scrollToBottom();
    questionInput.focus();
  }
}

askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy) return;
  questionInput.value = "";
  askQuestion(question);
});

// Entrée = envoyer, Maj+Entrée = nouvelle ligne
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askForm.requestSubmit();
  }
});

summaryBtn.addEventListener("click", async () => {
  if (busy) return;
  const source = sourceSelect.value || null;
  const label = source || "tous les documents";

  setBusy(true);
  addMessage("user", `📝 Résumé de <em>${escapeHtml(label)}</em>`);
  const bubble = addLoading();
  setStatus(askStatus, "Génération du résumé…");

  try {
    const data = await postJson("/api/summary", { source });
    bubble.innerHTML = `<div class="answer">${formatAnswer(data.answer)}</div>${renderCitations(data.sources)}`;
    // on garde le résumé dans l'historique pour pouvoir demander « explique le point 2 »
    pushHistory(`Résume ${label}`, data.answer);
    setStatus(askStatus, "");
  } catch (err) {
    renderError(bubble, err.message);
    setStatus(askStatus, "");
  } finally {
    setBusy(false);
    scrollToBottom();
  }
});

qcmBtn.addEventListener("click", async () => {
  if (busy) return;
  const source = sourceSelect.value || null;
  const label = source || "tous les documents";

  setBusy(true);
  addMessage("user", `✅ QCM sur <em>${escapeHtml(label)}</em>`);
  const bubble = addLoading();
  setStatus(askStatus, "Génération du QCM… (cela peut prendre un moment)");

  try {
    const data = await postJson("/api/qcm", { source, count: 5 });
    renderQcm(bubble, data);
    setStatus(askStatus, "");
  } catch (err) {
    renderError(bubble, err.message);
    setStatus(askStatus, "");
  } finally {
    setBusy(false);
    scrollToBottom();
  }
});

newChatBtn.addEventListener("click", () => {
  if (busy) return;
  history = [];
  showWelcome();
  setStatus(askStatus, "Nouvelle conversation démarrée.", "ok");
});

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  uploadBtn.disabled = true;
  setStatus(uploadStatus, "Indexation en cours…");

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      setStatus(uploadStatus, data.error || "Erreur d'import.", "err");
    } else {
      setStatus(uploadStatus, data.message, "ok");
      renderSources(data.sources || []);
      fileInput.value = "";
      addMessage("bot", `📄 <strong>${escapeHtml(data.source)}</strong> est prêt. Posez une question ou demandez un résumé ou un QCM.`);
    }
  } catch {
    setStatus(uploadStatus, "Erreur réseau lors de l'import.", "err");
  } finally {
    uploadBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", async () => {
  resetBtn.disabled = true;
  try {
    const data = await postJson("/api/reset", {});
    renderSources(data.sources || []);
    history = [];
    showWelcome();
    setStatus(uploadStatus, data.message || "Réinitialisé.", "ok");
  } catch (err) {
    setStatus(uploadStatus, err.message, "err");
  } finally {
    resetBtn.disabled = false;
  }
});

showWelcome();
fetchInitialState();