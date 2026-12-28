/* Preview & export view: template selector, sandboxed iframe, and binary PDF/DOCX downloads. */
(function () {
  const { $, el, setError } = window.DOM;
  const {
    state, emitAction, downloadExport, loadInitialState,
    showLoading, setButtonBusy, showNotice, switchView,
  } = window.CVStudio;
  let themesSignature = "";

  function unlockButtons() {
    ["export-pdf-btn", "export-docx-btn"].forEach((id) => {
      const btn = $(id);
      if (btn.dataset.loading === "true") {
        setButtonBusy(btn, false);
        btn.disabled = !state.hasCv;
      }
    });
  }

  function exportAs(buttonId, kind, loadingText, extra, timeoutMs = 20000) {
    if (state.busy) return;
    if (!state.hasCv) {
      showNotice("Create or load a CV before exporting.", "error");
      return;
    }
    if (window.CVEditor) window.CVEditor.cancelPendingSync();
    setButtonBusy($(buttonId), true, "Preparing...");
    showLoading(loadingText, timeoutMs);
    downloadExport(kind, {
      ...extra,
      version_title: $("cv-version-title").value,
      cv_update: window.CVEditor ? window.CVEditor.collectCvPayload() : null,
    });
  }

  $("back-to-editor-btn").addEventListener("click", () => switchView("editor"));
  $("template-select").addEventListener("change", (event) => {
    emitAction("select_template", { template: event.target.value });
  });
  $("export-pdf-btn").addEventListener("click", () => {
    exportAs("export-pdf-btn", "pdf", "Preparing your PDF...", { template: $("template-select").value }, 45000);
  });
  $("export-docx-btn").addEventListener("click", () => {
    exportAs("export-docx-btn", "docx", "Preparing your DOCX...", {}, 20000);
  });

  window.addEventListener("cv-studio:unlock", unlockButtons);
  window.addEventListener("cv-studio:reset", () => {
    themesSignature = "";
    unlockButtons();
    setError($("preview-error"), "");
    $("preview-frame").srcdoc = "";
    $("preview-frame").classList.add("hidden");
    $("preview-empty").classList.remove("hidden");
  });

  window.addEventListener("cv-studio:render", (event) => {
    unlockButtons();
    const args = event.detail;
    const select = $("template-select");
    const sig = JSON.stringify(args.themes || []);
    if (Array.isArray(args.themes) && sig !== themesSignature) {
      themesSignature = sig;
      select.replaceChildren(
        ...args.themes.map((theme) => {
          const option = el("option", "", theme.label);
          option.value = theme.name;
          return option;
        })
      );
    }
    if (args.template) select.value = args.template;

    const hasCv = Boolean(args.cv);
    ["export-pdf-btn", "export-docx-btn"].forEach((id) => {
      $(id).disabled = !hasCv;
      if (!hasCv) $(id).title = "Create or load a CV before exporting";
      else $(id).removeAttribute("title");
    });

    const frame = $("preview-frame");
    if (!hasCv) {
      setError($("preview-error"), args.preview_error || "");
      $("preview-empty").classList.toggle("hidden", Boolean(args.preview_error));
      frame.classList.add("hidden");
      frame.srcdoc = "";
      return;
    }
    if (typeof args.preview_html !== "string") return;
    const hasPreview = Boolean(args.preview_html);
    setError($("preview-error"), args.preview_error || "");
    $("preview-empty").classList.toggle("hidden", hasPreview || Boolean(args.preview_error));
    frame.classList.toggle("hidden", !hasPreview);
    if (hasPreview && frame.srcdoc !== args.preview_html) frame.srcdoc = args.preview_html;
  });

  loadInitialState();
})();
