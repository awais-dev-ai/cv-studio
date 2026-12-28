/* Same-origin FastAPI bridge, SSE streaming, binary exports, navigation, and shared state. */
window.CVStudio = (function () {
  const { $ } = window.DOM;
  const NOTICE_MS = { info: 3500, error: 6500 };
  const LOADING_TIMEOUT_MS = 20000;
  let lastNoticeId = 0;
  let toastTimer = null;
  let loadingTimer = null;
  let elapsedTimer = null;
  let cancelHandler = null;

  const state = {
    dirty: false,
    hasCv: false,
    busy: false,
    previewStale: false,
    providerStatus: {},
    providerStates: {},
    activeView: "dashboard",
  };

  function applyState(args) {
    if (!args || typeof args !== "object") return;
    state.hasCv = Boolean(args.cv);
    state.providerStatus = args.provider_status || {};
    state.providerStates = args.provider_states || {};
    state.previewStale = args.preview_html === null && Boolean(args.cv);
    const notice = args.notice;
    if (notice && notice.id !== lastNoticeId) {
      lastNoticeId = notice.id;
      showNotice(notice.text, notice.level);
    }
    window.dispatchEvent(new CustomEvent("cv-studio:render", { detail: args }));
  }

  async function loadInitialState() {
    try {
      const response = await fetch("/api/state", { credentials: "same-origin" });
      if (!response.ok) throw new Error("state_failed");
      applyState(await response.json());
    } catch {
      showNotice("Could not connect to the CV Studio server. Please refresh the page.", "error");
    }
  }

  async function emitAction(action, payload = {}, options = {}) {
    const silent = Boolean(options.silent);
    const includePreview = options.includePreview !== false;
    try {
      const response = await fetch("/api/action", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, payload, include_preview: includePreview }),
        signal: options.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        showNotice(data.error || "Something went wrong. Please try again.", "error");
        if (!silent) window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
        return null;
      }
      applyState(data);
      return data;
    } catch (error) {
      if (error && error.name === "AbortError") {
        if (!silent) window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
        return null;
      }
      showNotice("Could not reach the server. Please check that CV Studio is running.", "error");
      if (!silent) window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
      return null;
    } finally {
      if (!silent) hideLoading();
    }
  }

  async function streamBuild(payload, onEvent, signal) {
    const response = await fetch("/api/build/stream", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
      signal,
    });
    if (!response.ok || !response.body) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.error || "Could not start CV generation.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const block of parts) {
        for (const line of block.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const raw = line.slice(5).trim();
          if (!raw) continue;
          let event;
          try {
            event = JSON.parse(raw);
          } catch {
            continue;
          }
          if (event.state) applyState(event.state);
          if (onEvent) onEvent(event);
        }
      }
    }
  }

  function _filenameFromHeader(header, fallback) {
    const match = /filename="?([^";]+)"?/i.exec(header || "");
    return match ? match[1] : fallback;
  }

  function _bytesFromBase64(b64) {
    const binary = window.atob(String(b64 || ""));
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }

  function _isValidExportBytes(bytes, kind) {
    if (!bytes || !bytes.length) return false;
    if (kind === "pdf") {
      return (
        bytes.length >= 4 &&
        bytes[0] === 0x25 && // %
        bytes[1] === 0x50 && // P
        bytes[2] === 0x44 && // D
        bytes[3] === 0x46    // F
      );
    }
    return true;
  }

  async function downloadExport(kind, payload) {
    try {
      // Request JSON-wrapped bytes so PDF download-manager extensions cannot hijack fetch().
      const response = await fetch(`/api/export/${kind}`, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload || {}),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showNotice(err.error || "Could not export your CV. Please try again.", "error");
        return false;
      }
      let filename = `cv.${kind}`;
      let blob;
      const contentType = (response.headers.get("Content-Type") || "").toLowerCase();
      if (contentType.includes("application/json")) {
        const body = await response.json();
        const bytes = _bytesFromBase64(body.data_b64);
        if (!_isValidExportBytes(bytes, kind)) {
          showNotice("Exported file was empty or invalid. Please try again.", "error");
          return false;
        }
        filename = body.filename || filename;
        blob = new Blob([bytes], { type: body.mime_type || "application/octet-stream" });
      } else {
        const raw = new Uint8Array(await response.arrayBuffer());
        if (!_isValidExportBytes(raw, kind)) {
          showNotice("Exported file was empty or invalid. Please try again.", "error");
          return false;
        }
        filename = _filenameFromHeader(response.headers.get("Content-Disposition"), filename);
        blob = new Blob([raw], { type: contentType || "application/octet-stream" });
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.style.display = "none";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      showNotice(`Downloaded ${filename}`);
      return true;
    } catch {
      showNotice("Could not download the exported file. Please try again.", "error");
      return false;
    } finally {
      hideLoading();
      window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
    }
  }

  async function uploadPdf(file) {
    try {
      const response = await fetch("/api/import/pdf", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/pdf" },
        body: file,
      });
      const data = await response.json().catch(() => ({}));
      if (response.status === 401) {
        loadInitialState();
        return { ok: false, error: data.error || "Please sign in to import a PDF CV." };
      }
      if (!response.ok) {
        return { ok: false, error: data.error || "Could not read that PDF. Please try again." };
      }
      applyState(data);
      return { ok: true };
    } catch {
      return { ok: false, error: "Could not reach the server. Please check that CV Studio is running." };
    } finally {
      hideLoading();
    }
  }

  function focusSafe(element) {
    if (!element || typeof element.focus !== "function") return;
    try {
      element.focus({ preventScroll: true });
    } catch {
      // Ignore browser focus errors.
    }
  }

  function setButtonBusy(btn, busy, busyLabel) {
    if (!btn) return;
    if (busy) {
      if (!btn.dataset.idleLabel) btn.dataset.idleLabel = btn.textContent;
      if (busyLabel) btn.textContent = busyLabel;
      btn.dataset.loading = "true";
      btn.disabled = true;
    } else {
      if (btn.dataset.idleLabel) {
        btn.textContent = btn.dataset.idleLabel;
        delete btn.dataset.idleLabel;
      }
      delete btn.dataset.loading;
      btn.disabled = false;
    }
  }

  function clearLoadingTimer() {
    if (loadingTimer) { clearTimeout(loadingTimer); loadingTimer = null; }
    if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
  }

  function armTimeout(ms = LOADING_TIMEOUT_MS) {
    if (loadingTimer) clearTimeout(loadingTimer);
    loadingTimer = setTimeout(() => {
      const onCancel = cancelHandler;
      clearLoadingTimer();
      cancelHandler = null;
      state.busy = false;
      if (onCancel) onCancel(true);
      $("loading-overlay").classList.add("hidden");
      $("loading-overlay").setAttribute("aria-busy", "false");
      $("loading-cancel-btn").classList.add("hidden");
      $("loading-elapsed").textContent = "";
      window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
      showNotice("The request took too long to respond. Please try again.", "error");
    }, ms);
  }

  function showLoading(text, timeoutMs = LOADING_TIMEOUT_MS, onCancel = null) {
    const started = Date.now();
    state.busy = true;
    cancelHandler = typeof onCancel === "function" ? onCancel : null;
    $("loading-text").textContent = text || "Working...";
    $("loading-elapsed").textContent = "0s";
    $("loading-cancel-btn").classList.toggle("hidden", !cancelHandler);
    $("loading-overlay").classList.remove("hidden");
    $("loading-overlay").setAttribute("aria-busy", "true");
    armTimeout(timeoutMs);
    elapsedTimer = setInterval(() => {
      const secs = Math.floor((Date.now() - started) / 1000);
      $("loading-elapsed").textContent = `${secs}s`;
    }, 1000);
  }

  function hideLoading() {
    clearLoadingTimer();
    cancelHandler = null;
    state.busy = false;
    $("loading-overlay").classList.add("hidden");
    $("loading-overlay").setAttribute("aria-busy", "false");
    $("loading-cancel-btn").classList.add("hidden");
    $("loading-elapsed").textContent = "";
  }

  function hideNotice() {
    clearTimeout(toastTimer);
    $("toast").classList.add("hidden");
  }

  function showNotice(message, level = "info") {
    if (!message) return;
    const root = $("toast");
    $("toast-text").textContent = message;
    root.dataset.level = level;
    root.setAttribute("role", level === "error" ? "alert" : "status");
    root.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(hideNotice, NOTICE_MS[level] || NOTICE_MS.info);
  }

  const nav = window.CVNav.createController(state, loadInitialState);
  $("toast-close-btn").addEventListener("click", hideNotice);
  $("loading-cancel-btn").addEventListener("click", () => {
    const fn = cancelHandler;
    hideLoading();
    if (fn) fn(false);
    window.dispatchEvent(new CustomEvent("cv-studio:unlock"));
  });

  return {
    state,
    loadInitialState,
    emitAction,
    streamBuild,
    uploadPdf,
    downloadExport,
    applyState,
    showLoading,
    hideLoading,
    armTimeout,
    setButtonBusy,
    focusSafe,
    showNotice,
    hideNotice,
    ...nav,
  };
})();
