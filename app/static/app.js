const $ = (id) => document.getElementById(id);

const screens = {
  login: $("login-screen"),
  password: $("password-screen"),
  setup: $("setup-screen"),
  chat: $("chat-screen"),
  done: $("done-screen"),
  admin: $("admin-screen"),
};
const setupForm = $("setup-form");
const repoUrlInput = $("repo-url");
const setupSubmit = $("setup-submit");
const setupError = $("setup-error");
const busyNotice = $("busy-notice");
const existsNotice = $("exists-notice");
const repoListEl = $("repo-list");
const progressEl = $("progress");
const stepperEl = $("stepper");
const cancelButton = $("cancel-button");
const messagesEl = $("messages");
const emptyState = $("empty-state");
const chatForm = $("chat-form");
const chatInput = $("chat-message");
const sendButton = $("send-button");

const PIPELINE_LABELS = {
  vector: "Vector RAG",
  graph: "GraphRAG",
  sql: "Text-to-SQL",
  hybrid: "Hybrid",
  adaptive: "Adaptive Hybrid",
};

const STAGE_LABELS = {
  extract: "Baixando o repositório e extraindo commits, pull requests e issues",
  vector: "Gerando embeddings para busca semântica",
  graph: "Construindo o grafo de relacionamentos",
  sql: "Montando o banco de dados relacional",
  pipelines: "Preparando os assistentes",
};

const VERDICT_LABELS = {
  a: "Você preferiu a resposta A",
  b: "Você preferiu a resposta B",
  tie: "Empate — as duas foram igualmente boas",
  both_bad: "Nenhuma das respostas foi adequada",
};

let pollTimer = null;
let elapsedTimer = null;
let startedAt = null;
let voteCount = 0;
let currentRepo = null; // repo metadata of the chat in progress
let pendingIngestBody = null; // last ingest request, re-sent with replace=true from the "exists" notice
let currentUser = null; // {username, name, is_admin} once logged in
let testMode = false; // admin-only, non-blind: answer cards show their pipeline
let loginPassword = ""; // kept in memory only between login and the forced password change
let contactEmail = ""; // who participants write to for help (config.CONTACT_EMAIL)

function applyContact(email) {
  contactEmail = email || "";
  $("contact-chip").hidden = !contactEmail;
  $("contact-link").textContent = contactEmail;
  $("contact-link").href = contactEmail ? `mailto:${contactEmail}` : "";
}

// ---------- helpers ----------

async function api(path, options) {
  const res = await fetch(path, {
    method: options?.method || "GET",
    headers: options?.body ? { "Content-Type": "application/json" } : undefined,
    body: options?.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && data.code === "auth") showLogin(data.error);
  if (res.status === 403 && data.code === "must_change_password") showPasswordScreen();
  if (!res.ok) {
    const err = new Error(data.error || `Erro (${res.status})`);
    err.code = data.code;
    err.data = data;
    throw err;
  }
  return data;
}

function toast(message, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 6000);
}

function renderMarkdown(target, text) {
  if (window.marked && window.DOMPurify) {
    target.innerHTML = DOMPurify.sanitize(marked.parse(text || ""));
    target.querySelectorAll("a").forEach((a) => {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    });
  } else {
    target.textContent = text || "";
    target.classList.add("plain");
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showScreen(name) {
  for (const [key, screen] of Object.entries(screens)) screen.hidden = key !== name;
}

function scrollToBottom() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

function normalizeRepo(value) {
  const v = value.trim().replace(/\.git$/, "").replace(/\/+$/, "");
  const m = v.match(/^(?:https?:\/\/)?(?:www\.)?github\.com\/(.+)$/i);
  return m ? m[1] : v;
}

function repoDisplay(url) {
  return (url || "").replace(/^https?:\/\/(www\.)?github\.com\//i, "");
}

function formatDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleDateString("pt-BR", { day: "2-digit", month: "short", year: "numeric" });
}

function commitSummary(repo) {
  const c = repo?.latest_commit;
  if (!c) return null;
  return { short: c.hash.slice(0, 7), message: c.message, date: formatDate(c.date), author: c.author };
}

// ---------- confirmation dialog ----------

function confirmDialog({ title, paragraphs, okLabel, checkLabel, hideCancel = false }) {
  const dialog = $("confirm-dialog");
  $("confirm-title").textContent = title;
  const body = $("confirm-body");
  body.innerHTML = "";
  for (const p of paragraphs) body.appendChild(el("p", "", p));
  $("confirm-ok").textContent = okLabel;
  const check = $("confirm-check");
  const checkInput = $("confirm-check-input");
  check.hidden = !checkLabel;
  checkInput.checked = false;
  $("confirm-check-label").textContent = checkLabel || "";
  $("confirm-cancel").hidden = hideCancel;
  $("confirm-ok").classList.toggle("btn-danger", !hideCancel);
  $("confirm-ok").classList.toggle("btn-primary", hideCancel);
  dialog.hidden = false;
  (hideCancel ? $("confirm-ok") : $("confirm-cancel")).focus();

  return new Promise((resolve) => {
    const close = (ok) => {
      dialog.hidden = true;
      $("confirm-ok").onclick = $("confirm-cancel").onclick = dialog.onclick = document.onkeydown = null;
      resolve({ ok, checked: checkInput.checked });
    };
    $("confirm-ok").onclick = () => close(true);
    $("confirm-cancel").onclick = () => close(false);
    dialog.onclick = (e) => e.target === dialog && close(false);
    document.onkeydown = (e) => e.key === "Escape" && close(false);
  });
}

// ---------- top bar ----------

function updateTopbar(state) {
  const ready = state && state.status === "ready" && state.repo;
  $("repo-chip").hidden = !ready;
  if (ready) {
    const c = commitSummary(state.repo);
    $("repo-chip-text").textContent = c ? `${state.repo.full_name} @ ${c.short}` : state.repo.full_name;
    $("repo-chip").title = c ? `Commit mais recente carregado: ${c.short} — ${c.message} (${c.date})` : "";
  }
  $("user-chip").hidden = $("logout-button").hidden = !currentUser;
  const isAdmin = Boolean(currentUser?.is_admin);
  $("test-toggle").hidden = $("admin-button").hidden = !isAdmin;
  $("test-toggle-input").checked = isAdmin && testMode;
  if (currentUser) $("user-chip").textContent = currentUser.name || currentUser.username;
  $("end-button").hidden = !(state && ["ready", "error"].includes(state.status) && state.repo);
  updateVoteCount();
}

function updateVoteCount() {
  const badge = $("vote-count");
  badge.hidden = screens.chat.hidden || voteCount === 0;
  badge.textContent = `${voteCount} ${voteCount === 1 ? "avaliação" : "avaliações"}`;
}

// ---------- repo library ----------

async function loadRepos() {
  let repos;
  try {
    repos = (await api("/api/repos")).repos;
  } catch (err) {
    repoListEl.innerHTML = "";
    repoListEl.appendChild(el("p", "muted small", `Não foi possível carregar a lista (${err.message}).`));
    return;
  }
  repoListEl.innerHTML = "";
  if (!repos.length) {
    repoListEl.appendChild(
      el(
        "p",
        "muted small",
        currentUser?.is_admin
          ? "Nenhum repositório carregado ainda. Analise um abaixo."
          : "Nenhum repositório disponível para a sua conta. Fale com o responsável pela pesquisa."
      )
    );
    return;
  }
  for (const repo of repos) repoListEl.appendChild(repoItem(repo));
}

function repoItem(repo) {
  const item = el("div", "repo-item");
  const main = el("div", "repo-main");

  const name = el("div", "repo-name");
  const link = el("a", "", repo.full_name);
  link.href = `https://github.com/${repo.full_name}`;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  name.appendChild(link);
  if (repo.updating) name.appendChild(el("span", "tag-inuse", "atualizando"));
  else if (repo.in_use) name.appendChild(el("span", "tag-inuse", "em uso"));

  const commit = el("div", "repo-commit");
  const c = commitSummary(repo);
  if (c) {
    commit.appendChild(el("code", "", c.short));
    commit.appendChild(document.createTextNode(`${c.message} · ${c.date}`));
    commit.title = `Commit mais recente carregado (${c.author}): ${c.message}`;
  } else {
    commit.textContent = "Nenhum commit no período analisado";
  }

  const n = repo.counts || {};
  const meta = el(
    "div",
    "repo-meta",
    `${n.commits ?? 0} commits · ${n.pull_requests ?? 0} PRs · ${n.issues ?? 0} issues · carregado em ${formatDate(repo.loaded_at)}` +
      (repo.updated_at ? ` · atualizado em ${formatDate(repo.updated_at)}` : "")
  );
  main.append(name, commit, meta);

  const actions = el("div", "repo-actions");
  const use = el("button", "btn btn-primary btn-small", "Usar");
  use.type = "button";
  use.addEventListener("click", () => selectRepo(repo.slug, repo.full_name));
  const upd = el("button", "btn btn-small", "Atualizar");
  upd.type = "button";
  upd.title = "Adiciona os commits, pull requests e issues novos desde o último carregamento";
  upd.addEventListener("click", () => updateRepo(repo, upd));
  const del = el("button", "btn btn-small btn-danger-text", "Excluir");
  del.type = "button";
  del.addEventListener("click", () => deleteRepo(repo));
  for (const b of [use, upd, del]) b.disabled = Boolean(repo.updating);
  actions.append(use, upd);
  if (currentUser?.is_admin) actions.append(del);

  item.append(main, actions);
  return item;
}

async function selectRepo(slug, fullName) {
  hideNotices();
  try {
    await api("/api/select", { method: "POST", body: { slug } });
    startedAt = Date.now();
    setProgress("loading", { repo_label: fullName });
  } catch (err) {
    showSetupError(err.message);
    loadRepos();
  }
}

function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many}`;
}

async function updateRepo(repo, button) {
  // First ask GitHub whether there is anything newer than what is loaded.
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Verificando…";
  let check = null;
  let checkError = "";
  try {
    check = await api(`/api/repos/${encodeURIComponent(repo.slug)}/check`);
  } catch (err) {
    if (err.code !== "check_failed") {
      toast(err.message, "error");
      loadRepos();
      return;
    }
    checkError = err.message;
  } finally {
    button.disabled = false;
    button.textContent = label;
  }

  if (check && !check.has_updates) {
    await confirmDialog({
      title: `${repo.full_name} já está atualizado`,
      paragraphs: [
        "Não há commits novos nem pull requests ou issues criados ou alterados no GitHub desde o último carregamento. Não é preciso atualizar.",
      ],
      okLabel: "Ok",
      hideCancel: true,
    });
    return;
  }

  const found = check
    ? "Novidades no GitHub desde o último carregamento: " +
      [
        plural(check.commits, "commit", "commits") + (check.commits_capped ? " ou mais" : ""),
        plural(check.pull_requests, "pull request", "pull requests"),
        plural(check.issues, "issue", "issues"),
      ].join(", ") +
      "." +
      (check.links_outdated
        ? " Esta atualização também aplica a nova forma de ligar commits, pull requests e issues."
        : "")
    : `${checkError} Não foi possível verificar se há novidades; você pode atualizar mesmo assim.`;
  const { ok } = await confirmDialog({
    title: `Atualizar ${repo.full_name}?`,
    paragraphs: [
      found,
      "A atualização adiciona isso ao que já está carregado. Só os trechos novos ou alterados passam pelos embeddings, então costuma ser bem mais rápido que analisar de novo.",
      "Enquanto a atualização roda, ninguém consegue usar este repositório. Se algo falhar, ele continua como estava.",
    ],
    okLabel: "Atualizar repositório",
  });
  if (!ok) return;
  hideNotices();
  try {
    await api(`/api/repos/${encodeURIComponent(repo.slug)}/update`, { method: "POST" });
    startedAt = Date.now();
    lastStatus = "ingesting";
    setProgress("ingesting", { repo_label: repo.full_name, job_kind: "update", stage: "extract" });
  } catch (err) {
    if (err.code === "busy") {
      busyNotice.hidden = false;
      $("busy-text").textContent = " " + err.message;
    } else {
      showSetupError(err.message);
    }
    loadRepos();
  }
}

// ---------- repo library: update all (admin) ----------

const UPDATE_ALL_STATUS = {
  queued: "na fila",
  checking: "verificando novidades",
  waiting: "aguardando outra análise terminar",
  running: "atualizando",
  done: "atualizado",
  up_to_date: "já estava atualizado",
  in_use: "em uso, não foi atualizado",
  failed: "falhou, continua como estava",
};
let updateAllTimer = null;

function renderUpdateAll(state) {
  $("update-all-button").disabled = state.running;
  const box = $("update-all-status");
  box.hidden = !state.items.length;
  box.innerHTML = "";
  if (!state.items.length) return;
  box.appendChild(el("strong", "", state.running ? "Atualizando todos os repositórios" : "Última atualização de todos"));
  const list = el("ul", "update-all-list");
  for (const item of state.items) {
    let text = UPDATE_ALL_STATUS[item.status] || item.status;
    if (item.status === "running" && item.stage) text += ` (${item.stage}${item.progress ? ` ${item.progress}` : ""})`;
    if (item.status === "failed" && item.error) text += `: ${item.error}`;
    list.appendChild(el("li", "", `${item.full_name}: ${text}`));
  }
  box.appendChild(list);
}

function stopUpdateAllPolling() {
  clearInterval(updateAllTimer);
  updateAllTimer = null;
}

async function refreshUpdateAll() {
  if (!currentUser?.is_admin) return stopUpdateAllPolling();
  const state = await api("/api/admin/update-all").catch(() => null);
  if (!state) return;
  renderUpdateAll(state);
  if (state.running && !updateAllTimer) {
    updateAllTimer = setInterval(refreshUpdateAll, 3000);
  } else if (!state.running && updateAllTimer) {
    stopUpdateAllPolling();
    loadRepos();
  }
}

$("update-all-button").addEventListener("click", async () => {
  const { ok } = await confirmDialog({
    title: "Atualizar todos os repositórios?",
    paragraphs: [
      "Cada repositório com novidades no GitHub é atualizado, um de cada vez. Os que não têm novidades ficam como estão.",
      "Repositórios usados por alguém nos últimos minutos são pulados e aparecem na lista como “em uso”.",
      "Enquanto um repositório é atualizado, ninguém consegue usá-lo, e as respostas dos demais ficam mais lentas.",
    ],
    okLabel: "Atualizar todos",
  });
  if (!ok) return;
  try {
    renderUpdateAll(await api("/api/admin/update-all", { method: "POST" }));
    refreshUpdateAll();
  } catch (err) {
    toast(err.message, "error");
  }
});

async function deleteRepo(repo) {
  const { ok } = await confirmDialog({
    title: `Excluir ${repo.full_name}?`,
    paragraphs: [
      "Os dados extraídos, o grafo e os índices deste repositório serão apagados do servidor.",
      "Os votos já registrados não são afetados. Para usá-lo de novo, será preciso analisá-lo outra vez.",
    ],
    okLabel: "Excluir repositório",
  });
  if (!ok) return;
  try {
    await api(`/api/repos/${encodeURIComponent(repo.slug)}`, { method: "DELETE" });
    toast(`${repo.full_name} foi excluído.`);
  } catch (err) {
    toast(err.message, "error");
  }
  loadRepos();
}

// ---------- setup / ingest / loading ----------

function hideNotices() {
  setupError.hidden = true;
  existsNotice.hidden = true;
}

function showSetupError(message) {
  setupError.textContent = message;
  setupError.hidden = false;
}

function renderStepper(stages, current, progress) {
  stepperEl.innerHTML = "";
  const idx = stages.indexOf(current);
  stages.forEach((stage, i) => {
    const li = el("li", "step" + (i < idx ? " done" : i === idx ? " active" : ""));
    const icon = el("span", "step-icon", i < idx ? "✓" : "");
    let label = STAGE_LABELS[stage] || stage;
    if (i === idx && stage === "vector" && progress) label += ` — ${progress} trechos`;
    li.append(icon, el("span", "", label));
    stepperEl.appendChild(li);
  });
}

// mode: "ingesting" | "loading" | null (hide)
function setProgress(mode, state) {
  progressEl.hidden = !mode;
  setupForm.hidden = Boolean(mode);
  $("repo-list").closest(".card-section").hidden = Boolean(mode);
  setupForm.closest(".card-section").hidden = Boolean(mode) || !currentUser?.is_admin;

  if (!mode) {
    clearInterval(elapsedTimer);
    clearInterval(pollTimer);
    elapsedTimer = pollTimer = null;
    startedAt = null;
    return;
  }

  const ingesting = mode === "ingesting";
  const updating = state?.job_kind === "update";
  $("progress-title").firstChild.textContent = !ingesting ? "Abrindo " : updating ? "Atualizando " : "Analisando ";
  $("progress-repo").textContent = state?.repo_label || repoDisplay(state?.ingesting_repo || "");
  stepperEl.hidden = !ingesting;
  cancelButton.hidden = !ingesting;
  if (ingesting) {
    renderStepper(state?.stages || Object.keys(STAGE_LABELS), state?.stage || "extract", state?.progress);
    const cancelling = Boolean(state?.cancelling);
    // An update replaces the graph/tables after the embedding step, so it can't be cancelled from there on.
    const pastPointOfNoReturn = updating && !["extract", "vector"].includes(state?.stage || "extract");
    cancelButton.disabled = cancelling || pastPointOfNoReturn;
    cancelButton.textContent = cancelling ? "Cancelando…" : updating ? "Cancelar atualização" : "Cancelar análise";
    $("progress-sub").textContent = cancelling
      ? "Cancelando — aguardando a etapa atual chegar a um ponto seguro para apagar o que já foi processado."
      : "Isso pode levar alguns minutos. Pode deixar esta aba aberta.";
  } else {
    $("progress-sub").textContent = "Preparando o grafo e os assistentes. Costuma levar de 10 a 30 segundos.";
  }

  if (!elapsedTimer) {
    startedAt = startedAt || Date.now();
    const tick = () => {
      const s = Math.floor((Date.now() - startedAt) / 1000);
      $("progress-elapsed").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    };
    tick();
    elapsedTimer = setInterval(tick, 1000);
  }
  if (!pollTimer) pollTimer = setInterval(pollSession, 2000);
}

function showLogin(message) {
  setProgress(null);
  currentUser = null;
  currentRepo = null;
  showScreen("login");
  updateTopbar(null);
  $("login-error").hidden = !message;
  $("login-error").textContent = message || "";
  $("login-user").focus();
}

$("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("login-submit").disabled = true;
  $("login-error").hidden = true;
  try {
    const password = $("login-password").value;
    const data = await api("/api/login", {
      method: "POST",
      body: { login: $("login-user").value.trim(), password },
    });
    $("login-password").value = "";
    loginPassword = data.user?.must_change_password ? password : "";
    await init();
  } catch (err) {
    $("login-error").textContent = err.message;
    $("login-error").hidden = false;
  } finally {
    $("login-submit").disabled = false;
  }
});

function showPasswordScreen() {
  setProgress(null);
  showScreen("password");
  updateTopbar(null);
  $("test-toggle").hidden = $("admin-button").hidden = true;
  $("pw-current-wrap").hidden = Boolean(loginPassword);
  $("pw-current").required = !loginPassword;
  $("pw-error").hidden = true;
  (loginPassword ? $("pw-new") : $("pw-current")).focus();
}

$("password-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const showError = (message) => {
    $("pw-error").textContent = message;
    $("pw-error").hidden = false;
  };
  $("pw-error").hidden = true;
  if ($("pw-new").value !== $("pw-confirm").value) return showError("As duas senhas novas não são iguais.");
  $("pw-submit").disabled = true;
  try {
    await api("/api/password", {
      method: "POST",
      body: { current: loginPassword || $("pw-current").value, new: $("pw-new").value },
    });
    loginPassword = "";
    for (const id of ["pw-current", "pw-new", "pw-confirm"]) $(id).value = "";
    toast("Senha salva. Use a nova senha nos próximos acessos.");
    await init();
  } catch (err) {
    // A wrong remembered password (shouldn't happen) falls back to asking for it.
    if (loginPassword && err.message.startsWith("A senha atual")) {
      loginPassword = "";
      showPasswordScreen();
    }
    showError(err.message);
  } finally {
    $("pw-submit").disabled = false;
  }
});

$("logout-button").addEventListener("click", async () => {
  await api("/api/logout", { method: "POST" }).catch(() => null);
  voteCount = 0;
  showLogin();
});

function showSetup(state) {
  showScreen("setup");
  $("ingest-section").hidden = !currentUser?.is_admin;
  $("repo-list-title").textContent = currentUser?.is_admin ? "Repositórios carregados" : "Seus repositórios";
  $("update-all-button").hidden = !currentUser?.is_admin;
  if (currentUser?.is_admin) refreshUpdateAll();
  else $("update-all-status").hidden = true;
  updateTopbar(state);
  busyNotice.hidden = !state?.ingest_busy;
  if (state?.ingest_busy) {
    $("busy-text").textContent =
      " Você pode usar agora um repositório já carregado, ou tentar analisar um novo em alguns minutos.";
  }
  loadRepos();
}

let lastStatus = null;
let lastJobKind = "";

async function pollSession() {
  const state = await api("/api/session").catch(() => null);
  if (!state) return;
  if (state.status === "anonymous") return showLogin();
  const previous = lastStatus;
  lastStatus = state.status;
  const previousJobKind = lastJobKind;
  lastJobKind = state.job_kind || "";

  if (state.status === "ingesting") {
    setProgress("ingesting", state);
  } else if (state.status === "loading") {
    setProgress("loading", { repo_label: $("progress-repo").textContent });
  } else if (state.status === "ready") {
    setProgress(null);
    enterChat(state);
  } else {
    setProgress(null);
    showSetup(state);
    if (state.status === "error") {
      showSetupError(state.error_message || "Algo deu errado. Tente novamente.");
    } else if (previous === "ingesting") {
      toast(
        previousJobKind === "update"
          ? "Atualização cancelada. O repositório continua como estava."
          : "Análise cancelada. O que já tinha sido processado foi apagado."
      );
    }
  }
}

async function startIngest(body) {
  hideNotices();
  setupSubmit.disabled = true;
  try {
    await api("/api/ingest", { method: "POST", body });
    startedAt = Date.now();
    lastStatus = "ingesting";
    setProgress("ingesting", { ingesting_repo: body.repo_url, stage: "extract" });
  } catch (err) {
    if (err.code === "exists") {
      const repo = err.data.repo;
      const c = commitSummary(repo);
      $("exists-text").textContent = c
        ? ` Commit mais recente carregado: ${c.short} — “${c.message}” (${c.date}), carregado em ${formatDate(repo.loaded_at)}.`
        : ` Carregado em ${formatDate(repo.loaded_at)}.`;
      existsNotice.hidden = false;
      $("exists-use").onclick = () => selectRepo(repo.slug, repo.full_name);
      $("exists-replace").onclick = () => startIngest({ ...pendingIngestBody, replace: true });
    } else if (err.code === "busy") {
      busyNotice.hidden = false;
      $("busy-text").textContent = " " + err.message;
    } else {
      showSetupError(err.message);
    }
  } finally {
    setupSubmit.disabled = false;
  }
}

setupForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const repo = normalizeRepo(repoUrlInput.value);
  if (!repo) return;
  const num = (id) => Number($(id).value) || undefined;
  pendingIngestBody = {
    repo_url: `https://github.com/${repo}`,
    lookback_days: num("opt-days"),
    max_commits: num("opt-commits"),
    max_prs: num("opt-prs"),
    max_issues: num("opt-issues"),
  };
  startIngest(pendingIngestBody);
});

cancelButton.addEventListener("click", async () => {
  const updating = cancelButton.textContent === "Cancelar atualização";
  const { ok } = await confirmDialog(
    updating
      ? {
          title: "Cancelar a atualização?",
          paragraphs: ["A atualização para assim que a etapa atual chegar a um ponto seguro, e o repositório continua como estava antes."],
          okLabel: "Cancelar atualização",
        }
      : {
          title: "Cancelar a análise?",
          paragraphs: [
            "A análise para assim que a etapa atual chegar a um ponto seguro, e tudo o que já foi processado deste repositório é apagado.",
          ],
          okLabel: "Cancelar análise",
        }
  );
  if (!ok) return;
  try {
    await api("/api/ingest/cancel", { method: "POST" });
    setProgress("ingesting", { ...(await api("/api/session")), repo_label: $("progress-repo").textContent });
  } catch (err) {
    toast(err.message, "error");
  }
});

// ---------- chat ----------

function setComposerEnabled(enabled) {
  chatInput.disabled = !enabled;
  sendButton.disabled = !enabled;
  $("composer-hint").textContent = enabled
    ? "Enter envia · Shift+Enter quebra a linha"
    : "Avalie as respostas acima para continuar a conversa";
}

function addUserMessage(text) {
  emptyState.hidden = true;
  const div = el("div", "msg-user", text);
  messagesEl.appendChild(div);
  return div;
}

function addAssistantMessage(text, verdict, { error = false } = {}) {
  emptyState.hidden = true;
  const wrap = el("div", "msg-assistant");
  if (verdict) {
    const meta = el("div", "msg-meta");
    meta.appendChild(el("span", "tag", VERDICT_LABELS[verdict]));
    wrap.appendChild(meta);
  }
  const body = el("div", "msg-body md" + (error ? " msg-error" : ""));
  if (verdict === "both_bad") {
    body.classList.add("msg-note");
    body.textContent = "Você marcou as duas respostas como inadequadas. Tente reformular a pergunta.";
  } else {
    renderMarkdown(body, text);
  }
  wrap.appendChild(body);
  messagesEl.appendChild(wrap);
  return wrap;
}

function answerCard(answer) {
  const card = el("article", "card answer-card");
  card.dataset.id = answer.id;

  const head = el("header", "answer-card-head");
  const title = el("span");
  title.append(el("span", "answer-letter", answer.id.toUpperCase()), `Resposta ${answer.id.toUpperCase()}`);
  head.appendChild(title);
  if (answer.pipeline) head.appendChild(el("span", "pipeline-tag", PIPELINE_LABELS[answer.pipeline] || answer.pipeline));

  let body;
  if (answer.text === null) {
    body = el("div", "skeleton");
    body.innerHTML = '<div class="skeleton-line"></div>'.repeat(5);
  } else {
    body = el("div", "answer-card-body md");
    renderMarkdown(body, answer.text);
  }

  card.append(head, body);
  return card;
}

function renderArena(turnId, answers) {
  const arena = el("section", "arena");
  const head = el("div", "arena-head");
  const labeled = answers.some((a) => a.pipeline);
  head.innerHTML = turnId
    ? labeled
      ? "<h3>Qual resposta é melhor?</h3><span>Modo de teste: este voto fica marcado como teste e não entra na análise.</span>"
      : "<h3>Qual resposta é melhor?</h3><span>Considere correção, completude e clareza.</span>"
    : "<h3>Gerando duas respostas…</h3><span>Isso costuma levar de 20 a 60 segundos.</span>";

  const grid = el("div", "arena-grid");
  answers.forEach((a) => grid.appendChild(answerCard(a)));
  arena.append(head, grid);

  if (turnId) {
    const reason = el("textarea", "vote-reason");
    reason.rows = 2;
    reason.maxLength = 2000;
    reason.placeholder = "Por que essa resposta é melhor? (opcional)";
    reason.setAttribute("aria-label", "Motivo do voto (opcional)");
    arena.appendChild(reason);

    const bar = el("div", "vote-bar");
    const buttons = [
      ["a", "← A é melhor"],
      ["tie", "Empate"],
      ["both_bad", "Ambas ruins"],
      ["b", "B é melhor →"],
    ];
    for (const [verdict, label] of buttons) {
      const btn = el("button", "vote-btn", label);
      btn.type = "button";
      btn.dataset.verdict = verdict;
      btn.addEventListener("click", () => submitVote(arena, turnId, verdict));
      bar.appendChild(btn);
    }
    arena.appendChild(bar);
  }

  messagesEl.appendChild(arena);
  return arena;
}

async function submitVote(arena, turnId, verdict) {
  const buttons = arena.querySelectorAll(".vote-btn");
  const reasonEl = arena.querySelector(".vote-reason");
  const reason = reasonEl ? reasonEl.value.trim() : "";
  buttons.forEach((b) => (b.disabled = true));
  if (reasonEl) reasonEl.disabled = true;
  try {
    const data = await api("/api/vote", {
      method: "POST",
      body: { turn_id: turnId, verdict, ...(reason ? { reason } : {}) },
    });
    arena.remove();
    addAssistantMessage(data.answer, verdict);
    voteCount += 1;
    updateVoteCount();
    setComposerEnabled(true);
    chatInput.focus();
    scrollToBottom();
  } catch (err) {
    buttons.forEach((b) => (b.disabled = false));
    if (reasonEl) reasonEl.disabled = false;
    toast(err.message, "error");
  }
}

function enterChat(state) {
  showScreen("chat");
  currentRepo = state.repo;
  messagesEl.querySelectorAll(".msg-user, .msg-assistant, .arena").forEach((node) => node.remove());
  emptyState.hidden = state.history.length > 0 || Boolean(state.pending_turn);
  voteCount = state.history.length;
  for (const turn of state.history) {
    addUserMessage(turn.question);
    addAssistantMessage(turn.answer, turn.verdict);
  }
  if (state.pending_turn) {
    addUserMessage(state.pending_turn.question);
    renderArena(state.pending_turn.turn_id, state.pending_turn.answers);
  }
  setComposerEnabled(!state.pending_turn);
  updateTopbar(state);
  scrollToBottom();
}

function autosize() {
  chatInput.style.height = "auto";
  chatInput.style.height = `${Math.min(chatInput.scrollHeight, 180)}px`;
}

async function sendMessage(message) {
  if (!message) return;
  chatInput.value = "";
  autosize();
  addUserMessage(message);
  setComposerEnabled(false);
  const placeholder = renderArena(null, [
    { id: "a", text: null },
    { id: "b", text: null },
  ]);
  scrollToBottom();

  try {
    const data = await api("/api/chat", { method: "POST", body: { message } });
    placeholder.remove();
    renderArena(data.turn_id, data.answers);
  } catch (err) {
    placeholder.remove();
    addAssistantMessage(`**Erro:** ${err.message}`, null, { error: true });
    setComposerEnabled(true);
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value.trim());
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});
chatInput.addEventListener("input", autosize);

document.querySelectorAll(".suggestion").forEach((btn) =>
  btn.addEventListener("click", () => {
    if (!chatInput.disabled) sendMessage(btn.textContent);
  })
);

// ---------- end session ----------

$("end-button").addEventListener("click", async () => {
  const name = currentRepo?.full_name || "este repositório";
  const { ok, checked } = await confirmDialog({
    title: "Encerrar a sessão?",
    paragraphs: [
      "Use quando terminar de participar. Seus votos continuam registrados, de forma anônima, para a pesquisa, e o histórico desta conversa é apagado.",
      `O repositório ${name} continua disponível para você e sua equipe` +
        (currentUser?.is_admin ? ", a menos que você marque a opção abaixo." : "."),
    ],
    okLabel: "Encerrar sessão",
    checkLabel: currentUser?.is_admin ? `Excluir também ${name} do servidor (dados extraídos, grafo e índices)` : "",
  });
  if (!ok) return;
  try {
    const data = await api("/api/end", { method: "POST", body: { delete_repo: checked } });
    voteCount = 0;
    currentRepo = null;
    $("done-extra").textContent = data.warning
      ? `O repositório não foi excluído: ${data.warning}`
      : checked
        ? "O repositório também foi excluído do servidor."
        : "";
    showScreen("done");
    updateTopbar(null);
  } catch (err) {
    toast(err.message, "error");
  }
});

$("restart-button").addEventListener("click", () => window.location.reload());

// ---------- test mode (admin) ----------

$("test-toggle-input").addEventListener("change", async (e) => {
  const enabled = e.target.checked;
  try {
    testMode = (await api("/api/test-mode", { method: "POST", body: { enabled } })).test_mode;
    toast(
      testMode
        ? "Modo de teste ligado: a partir da próxima pergunta, cada resposta mostra o RAG que a gerou."
        : "Modo de teste desligado: as próximas perguntas voltam a ser cegas."
    );
  } catch (err) {
    e.target.checked = !enabled;
    toast(err.message, "error");
  }
});

// ---------- admin: recorded votes ----------

const VERDICT_SHORT = { a: "Preferiu A", b: "Preferiu B", tie: "Empate", both_bad: "Ambas ruins" };
let adminVotes = [];
let screenBeforeAdmin = "setup";

function pipelineName(p) {
  return PIPELINE_LABELS[p] || p;
}

function pct(n, d) {
  return d ? `${Math.round((100 * n) / d)}%` : "—";
}

async function openAdmin() {
  screenBeforeAdmin = Object.keys(screens).find((k) => !screens[k].hidden) || "setup";
  if (screenBeforeAdmin === "admin") screenBeforeAdmin = "setup";
  showScreen("admin");
  updateVoteCount();
  await loadAdminVotes();
}

async function loadAdminVotes() {
  $("admin-list").innerHTML = "";
  $("admin-list").appendChild(el("p", "muted small", "Carregando votos…"));
  try {
    adminVotes = (await api("/api/admin/votes-data")).votes;
  } catch (err) {
    $("admin-list").innerHTML = "";
    $("admin-list").appendChild(el("p", "notice notice-error", err.message));
    return;
  }
  fillAdminFilters();
  renderAdmin();
}

function fillSelect(select, values, allLabel, labelFor) {
  const previous = select.value;
  select.innerHTML = "";
  select.appendChild(new Option(allLabel, ""));
  for (const v of values) select.appendChild(new Option(labelFor(v), v));
  select.value = values.includes(previous) ? previous : "";
}

function fillAdminFilters() {
  const count = (key) => adminVotes.reduce((m, v) => m.set(v[key], (m.get(v[key]) || 0) + 1), new Map());
  const byParticipant = count("participant");
  const byRepo = count("repo");
  fillSelect($("f-participant"), [...byParticipant.keys()].sort(), "Todos", (p) => `${p} (${byParticipant.get(p)})`);
  fillSelect($("f-repo"), [...byRepo.keys()].sort(), "Todos", (r) => `${r || "(sem repo)"} (${byRepo.get(r)})`);
}

function filteredVotes() {
  const participant = $("f-participant").value;
  const repo = $("f-repo").value;
  return adminVotes.filter(
    (v) =>
      (!participant || v.participant === participant) &&
      (!repo || v.repo === repo) &&
      ($("f-admin").checked || !v.from_admin) &&
      ($("f-test").checked || !v.test_mode)
  );
}

function renderAdmin() {
  const votes = filteredVotes();
  renderAdminStats(votes);
  renderPipelineTable(votes);
  renderVoteList(votes);
}

function renderAdminStats(votes) {
  const stats = [
    [votes.length, votes.length === 1 ? "voto" : "votos"],
    [new Set(votes.map((v) => v.participant)).size, "participantes"],
    [new Set(votes.map((v) => v.session_id)).size, "conversas"],
    [votes.filter((v) => v.verdict === "tie").length, "empates"],
    [votes.filter((v) => v.verdict === "both_bad").length, "ambas ruins"],
  ];
  const box = $("admin-stats");
  box.innerHTML = "";
  for (const [value, label] of stats) {
    const card = el("div", "stat");
    card.append(el("div", "stat-value", String(value)), el("div", "stat-label", label));
    box.appendChild(card);
  }
}

function renderPipelineTable(votes) {
  const rows = new Map();
  const row = (p) => {
    if (!rows.has(p)) rows.set(p, { shown: 0, wins: 0, losses: 0, ties: 0, bad: 0 });
    return rows.get(p);
  };
  for (const v of votes) {
    for (const [p, other] of [
      [v.pipeline_a, v.pipeline_b],
      [v.pipeline_b, v.pipeline_a],
    ]) {
      const r = row(p);
      r.shown += 1;
      if (v.verdict === "tie") r.ties += 1;
      else if (v.verdict === "both_bad") r.bad += 1;
      else if (v.chosen_pipeline === p) r.wins += 1;
      else if (v.chosen_pipeline === other) r.losses += 1;
    }
  }
  const box = $("admin-pipelines");
  box.innerHTML = "";
  if (!rows.size) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const table = el("table", "admin-table");
  table.appendChild(el("caption", "", "Desempenho por RAG"));
  const head = table.createTHead().insertRow();
  for (const h of ["RAG", "Apareceu", "Vitórias", "Derrotas", "Empates", "Ambas ruins", "Taxa de vitória"]) {
    head.appendChild(el("th", "", h));
  }
  const body = table.createTBody();
  const sorted = [...rows.entries()].sort(
    ([, x], [, y]) => y.wins / (y.wins + y.losses || 1) - x.wins / (x.wins + x.losses || 1)
  );
  for (const [p, r] of sorted) {
    const tr = body.insertRow();
    tr.appendChild(el("td", "", pipelineName(p)));
    for (const n of [r.shown, r.wins, r.losses, r.ties, r.bad]) tr.appendChild(el("td", "", String(n)));
    const rate = el("td", "", pct(r.wins, r.wins + r.losses));
    rate.title = "Vitórias ÷ (vitórias + derrotas); empates e “ambas ruins” não contam";
    const bar = el("span", "bar");
    const fill = el("span");
    fill.style.width = r.wins + r.losses ? `${(100 * r.wins) / (r.wins + r.losses)}%` : "0";
    bar.appendChild(fill);
    rate.appendChild(bar);
    tr.appendChild(rate);
  }
  box.appendChild(table);
}

function groupBy(items, key) {
  const map = new Map();
  for (const item of items) {
    const k = item[key];
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(item);
  }
  return map;
}

function formatDateTime(iso) {
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleString("pt-BR", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
}

function renderVoteList(votes) {
  const list = $("admin-list");
  list.innerHTML = "";
  if (!votes.length) {
    list.appendChild(el("p", "muted small", "Nenhum voto com esses filtros."));
    return;
  }
  const participants = [...groupBy(votes, "participant").entries()].sort(
    ([, a], [, b]) => b[b.length - 1].created_at.localeCompare(a[a.length - 1].created_at)
  );
  const single = participants.length === 1;
  for (const [code, pVotes] of participants) {
    const block = el("details", "participant");
    block.open = single;
    const summary = el("summary");
    const sessions = groupBy(pVotes, "session_id");
    const flags = [];
    if (pVotes.some((v) => v.from_admin)) flags.push("admin");
    summary.append(
      el("span", "participant-code", code + (flags.length ? ` · ${flags.join(", ")}` : "")),
      el(
        "span",
        "participant-meta",
        `${pVotes.length} ${pVotes.length === 1 ? "voto" : "votos"} · ${sessions.size} ${sessions.size === 1 ? "conversa" : "conversas"} · último em ${formatDateTime(pVotes[pVotes.length - 1].created_at)}`
      )
    );
    block.appendChild(summary);
    // Rendering every answer up front is slow with many votes — fill in on first open.
    const fill = () => {
      if (block.dataset.filled) return;
      block.dataset.filled = "1";
      for (const [sessionId, sVotes] of [...sessions.entries()].reverse()) block.appendChild(sessionBlock(sessionId, sVotes));
    };
    if (single) fill();
    block.addEventListener("toggle", () => block.open && fill());
    list.appendChild(block);
  }
}

function sessionBlock(sessionId, votes) {
  const box = el("div", "session");
  const head = el("div", "session-head");
  const repos = [...new Set(votes.map((v) => v.repo))].join(", ");
  head.append(
    el("span", "", `Conversa de ${formatDateTime(votes[0].created_at)} · ${repos || "(sem repo)"}`),
    el("code", "", sessionId.slice(0, 8))
  );
  box.appendChild(head);
  for (const v of [...votes].sort((a, b) => a.turn - b.turn)) box.appendChild(turnBlock(v));
  return box;
}

function turnBlock(v) {
  const box = el("div", "turn");
  const q = el("div", "turn-q");
  q.append(el("span", "turn-n", `#${v.turn}`), el("span", "turn-question", v.question));
  const flags = el("span", "turn-flags");
  if (v.test_mode) flags.appendChild(el("span", "tag-inuse", "teste"));
  flags.appendChild(el("span", "verdict" + (v.verdict === "both_bad" ? " verdict-bad" : ""), VERDICT_SHORT[v.verdict] || v.verdict));
  q.appendChild(flags);
  const grid = el("div", "turn-grid");
  for (const side of ["a", "b"]) {
    const pipeline = v[`pipeline_${side}`];
    const chosen = v.verdict === side;
    const card = el("div", "turn-answer" + (chosen ? " chosen" : ""));
    const h = el("div", "turn-answer-head");
    const left = el("span");
    left.append(`${side.toUpperCase()} · `, el("strong", "", pipelineName(pipeline)));
    h.appendChild(left);
    if (chosen) h.appendChild(el("span", "chosen-tag", "✓ escolhida"));
    const body = el("div", "turn-answer-body md");
    renderMarkdown(body, v[`answer_${side}`]);
    const more = el("button", "expand-btn", "Ver resposta completa");
    more.type = "button";
    more.addEventListener("click", () => {
      const expanded = body.classList.toggle("expanded");
      more.textContent = expanded ? "Recolher" : "Ver resposta completa";
    });
    card.append(h, body, more);
    grid.appendChild(card);
    // Short answers need no fade or "see more" — measured once the block is in the page.
    requestAnimationFrame(() => {
      if (body.scrollHeight <= body.clientHeight + 4) {
        body.classList.add("expanded");
        more.hidden = true;
      }
    });
  }
  box.append(q, grid);
  if (v.reason) {
    const why = el("div", "turn-reason");
    why.append(el("strong", "", "Motivo: "), v.reason);
    box.appendChild(why);
  }
  return box;
}

$("admin-button").addEventListener("click", openAdmin);
$("admin-refresh").addEventListener("click", loadAdminVotes);
$("admin-back").addEventListener("click", () => {
  showScreen(screenBeforeAdmin);
  updateVoteCount();
});
for (const id of ["f-participant", "f-repo", "f-admin", "f-test"]) $(id).addEventListener("change", renderAdmin);

// ---------- init ----------

async function init() {
  const state = await api("/api/session").catch(() => null);
  lastStatus = state?.status || null;
  currentUser = state?.user || null;
  testMode = Boolean(state?.test_mode);
  applyContact(state?.contact_email);
  if (state?.status === "anonymous") {
    showLogin();
  } else if (state?.user?.must_change_password) {
    showPasswordScreen();
  } else if (!state) {
    showSetup(null);
  } else if (state.status === "ready") {
    enterChat(state);
  } else if (state.status === "ingesting") {
    showSetup(state);
    setProgress("ingesting", state);
  } else if (state.status === "loading") {
    showSetup(state);
    setProgress("loading", { repo_label: "" });
  } else {
    showSetup(state);
    if (state.status === "error" && state.error_message) showSetupError(state.error_message);
  }
}

init();
