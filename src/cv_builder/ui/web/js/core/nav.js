/* Workspace view routing, active-view persistence, dirty guard, and shortcuts. */
window.CVNav = (function () {
  const { $ } = window.DOM;
  const VIEWS = ["dashboard", "import", "editor", "job-fit", "preview"];
  const VIEW_LABELS = {
    dashboard: "Dashboard",
    import: "Import & AI rewrite",
    editor: "CV Editor",
    "job-fit": "Job fit",
    preview: "Preview & export",
  };
  const VIEW_KEY = "cv_studio_view";

  function getSavedView() {
    const hash = (window.location.hash || "").replace(/^#/, "");
    if (VIEWS.includes(hash)) return hash;
    try {
      const saved = sessionStorage.getItem(VIEW_KEY);
      if (VIEWS.includes(saved)) return saved;
    } catch {
      // Ignore storage errors.
    }
    return "dashboard";
  }

  function clearSavedView() {
    try {
      sessionStorage.removeItem(VIEW_KEY);
    } catch {
      // Ignore storage errors.
    }
    if (window.location.hash) {
      history.replaceState(null, "", window.location.pathname + window.location.search);
    }
  }

  function openSettings() {
    const modal = $("settings-modal");
    if (modal && !modal.open) modal.showModal();
  }

  function createController(state, onPreviewStale) {
    function switchView(viewId, persist = true) {
      if (!VIEWS.includes(viewId)) return;
      if (state.activeView === "editor" && viewId !== "editor" && window.CVEditor) {
        window.CVEditor.flushPending();
      }
      state.activeView = viewId;
      if (persist) {
        try { sessionStorage.setItem(VIEW_KEY, viewId); } catch { /* ignore */ }
        history.replaceState(null, "", `#${viewId}`);
      }
      document.querySelectorAll(".nav-item").forEach((item) => {
        const active = item.dataset.view === viewId;
        item.classList.toggle("active", active);
        if (active) item.setAttribute("aria-current", "page");
        else item.removeAttribute("aria-current");
      });
      document.querySelectorAll(".view").forEach((section) => {
        section.classList.toggle("active", section.id === `view-${viewId}`);
      });
      $("active-view-label").textContent = VIEW_LABELS[viewId] || "Workspace";
      if (viewId === "preview" && state.previewStale && onPreviewStale) onPreviewStale();
    }

    function setDirty(value) {
      const next = Boolean(value);
      if (state.dirty !== next) {
        state.dirty = next;
        window.dispatchEvent(new CustomEvent("cv-studio:dirty", { detail: { dirty: next } }));
      }
    }

    function confirmDiscard() {
      return !state.dirty || window.confirm("You have unsaved edits to the current CV. Discard them?");
    }

    window.addEventListener("beforeunload", (event) => {
      if (state.dirty) {
        event.preventDefault();
        event.returnValue = "";
      }
    });
    document.querySelectorAll(".nav-item").forEach((item) => {
      item.addEventListener("click", () => switchView(item.dataset.view));
    });
    document.addEventListener("keydown", (event) => {
      const tag = (event.target && event.target.tagName) || "";
      const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(tag);
      if ((event.ctrlKey || event.metaKey) && event.key === ",") {
        event.preventDefault();
        openSettings();
      } else if (!inInput && event.altKey && /^[1-5]$/.test(event.key)) {
        event.preventDefault();
        switchView(VIEWS[Number(event.key) - 1]);
      }
    });

    return { switchView, getSavedView, clearSavedView, setDirty, confirmDiscard, openSettings };
  }

  return { createController };
})();
