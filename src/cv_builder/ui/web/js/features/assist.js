/* Editor alerts, completeness tip bar, and AI wording/skill suggestions panel. */
(function () {
  const { $, el, button, chips, setError, copyText } = window.DOM;
  const { state, emitAction, showLoading, setButtonBusy, focusSafe, showNotice, openSettings } = window.CVStudio;
  const SUGGESTION_SECTIONS = [
    ["bullet_improvements", "Suggested action bullets"],
    ["clarity_notes", "Clarity and grammar notes"],
  ];
  let alertsSignature = "";
  let assistSignature = "";
  let lastAssist = null;

  function ownedSkillsSet() {
    const raw = ($("cv-skills") && $("cv-skills").value) || "";
    return new Set(raw.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean));
  }

  function formatSentence(text) {
    const clean = String(text || "").trim();
    if (!clean) return "";
    const capitalized = clean.charAt(0).toUpperCase() + clean.slice(1);
    return /[.!?]$/.test(capitalized) ? capitalized : `${capitalized}.`;
  }

  function renderAlerts(args) {
    const sig = JSON.stringify([args.warnings, args.fallbacks, args.missing_sections, Boolean(args.cv)]);
    if (sig === alertsSignature) return;
    alertsSignature = sig;

    const seen = new Set();
    const items = [];
    const pushUnique = (label, raw) => {
      const sentence = formatSentence(raw);
      const key = sentence.toLowerCase();
      if (!sentence || seen.has(key)) return;
      seen.add(key);
      items.push([label, sentence]);
    };
    (args.warnings || []).forEach((text) => pushUnique("Warning", text));
    (args.fallbacks || []).forEach((text) => pushUnique("Note", text));

    const alertRoot = $("build-alerts");
    alertRoot.classList.toggle("hidden", !items.length);
    alertRoot.replaceChildren(
      ...items.map(([label, text]) => {
        const line = el("p", "alert-line");
        line.append(el("strong", "", `${label}: `), document.createTextNode(text));
        return line;
      })
    );

    const missing = args.cv ? (args.missing_sections || []) : [];
    const tipRoot = $("cv-completeness");
    tipRoot.classList.toggle("hidden", !missing.length);
    if (!missing.length) {
      tipRoot.replaceChildren();
    } else if (missing.length >= 5) {
      tipRoot.replaceChildren(
        document.createTextNode("Start by filling in your Summary, Education, Skills, Experience, or Projects below.")
      );
    } else {
      tipRoot.replaceChildren(
        el("strong", "", "Recommended sections still empty: "),
        document.createTextNode(missing.join(", "))
      );
    }
  }

  function suggestionRow(key, title, text, index) {
    const row = el("div", "suggestion-row");
    const editor = el("textarea", "text-area-sm");
    editor.setAttribute("aria-label", `${title}, suggestion ${index + 1}`);
    editor.maxLength = 2000;
    editor.value = text;
    editor.addEventListener("change", () => {
      emitAction(
        "update_assist_suggestion",
        { field: key, index, value: editor.value },
        { silent: true, includePreview: false }
      );
    });
    const actions = el("div", "suggestion-row-actions");
    actions.append(
      button("Copy", "ghost-btn btn-sm", async () => {
        const ok = await copyText(editor.value);
        showNotice(
          ok ? "Copied suggestion to clipboard." : "Could not copy automatically — press Ctrl+C.",
          ok ? "info" : "error"
        );
      }, "copy")
    );
    row.append(editor, actions);
    return row;
  }

  function renderSuggestions(assist, force = false) {
    lastAssist = assist || null;
    const owned = ownedSkillsSet();
    const filteredSkills = assist
      ? (assist.recommended_skills || []).filter((skill) => !owned.has(String(skill).trim().toLowerCase()))
      : [];
    const sig = JSON.stringify([assist || null, filteredSkills]);
    if (!force && sig === assistSignature) return;
    assistSignature = sig;
    const root = $("assist-panel");
    root.classList.toggle("hidden", !assist);
    if (!assist) {
      root.replaceChildren();
      return;
    }
    const header = el("div", "pane-header");
    header.append(
      el("h3", "", "Suggestions"),
      button("Dismiss", "ghost-btn btn-sm", () => emitAction("dismiss_assist"))
    );
    const nodes = [
      header,
      el("p", "field-help", "Review each suggestion carefully and verify it matches your real experience."),
      ...(assist.warnings || []).map((text) => el("p", "alert-box", text)),
    ];
    if (filteredSkills.length) {
      const list = el("div", "chip-list");
      chips(list, filteredSkills, "", (skill) => {
        if (window.CVEditor) window.CVEditor.addSkill(skill);
      });
      nodes.push(el("h4", "", "Recommended skills (click to add)"), list);
    }
    SUGGESTION_SECTIONS.forEach(([key, title]) => {
      const items = assist[key] || [];
      if (!items.length) return;
      nodes.push(el("h4", "", title), ...items.map((item, idx) => suggestionRow(key, title, item, idx)));
    });
    root.replaceChildren(...nodes);
  }

  function unlockAssistButtons() {
    ["suggest-skills-btn", "improve-clarity-btn"].forEach((id) => {
      const btn = $(id);
      if (btn.dataset.loading === "true") {
        setButtonBusy(btn, false);
        btn.disabled = !state.hasCv;
      }
    });
  }

  $("suggest-skills-btn").addEventListener("click", () => {
    if (!state.hasCv || $("suggest-skills-btn").dataset.loading === "true") return;
    const role = $("target-role").value.trim();
    if (!role) {
      setError($("editor-error"), "Enter a target role above (e.g. Data Engineer) to get skill suggestions.");
      focusSafe($("target-role"));
      return;
    }
    if (window.CVEditor) window.CVEditor.cancelPendingSync();
    setError($("editor-error"), "");
    setButtonBusy($("suggest-skills-btn"), true, "Finding...");
    emitAction("suggest_role_skills", {
      target_role: role,
      cv_update: window.CVEditor ? window.CVEditor.collectCvPayload() : null,
    });
  });

  $("improve-clarity-btn").addEventListener("click", () => {
    if (!state.hasCv || state.busy) return;
    if (!state.providerStatus.ready) {
      setError(
        $("editor-error"),
        state.providerStatus.message || "Add an API key in Settings to review wording.",
        { label: "Open Settings", onClick: openSettings }
      );
      return;
    }
    if (window.CVEditor) window.CVEditor.cancelPendingSync();
    setError($("editor-error"), "");
    setButtonBusy($("improve-clarity-btn"), true, "Reviewing...");
    const controller = new AbortController();
    showLoading("Reviewing wording and bullet clarity...", 32000, (timedOut) => {
      controller.abort();
      if (!timedOut) showNotice("Wording review cancelled.");
    });
    emitAction(
      "improve_clarity",
      {
        target_role: $("target-role").value,
        cv_update: window.CVEditor ? window.CVEditor.collectCvPayload() : null,
      },
      { signal: controller.signal }
    );
  });

  window.addEventListener("cv-studio:skills-changed", () => {
    if (lastAssist) renderSuggestions(lastAssist, true);
  });
  $("cv-skills").addEventListener("input", () => {
    if (lastAssist) renderSuggestions(lastAssist);
  });
  window.addEventListener("cv-studio:unlock", unlockAssistButtons);
  window.addEventListener("cv-studio:reset", () => {
    alertsSignature = "";
    assistSignature = "";
    lastAssist = null;
    unlockAssistButtons();
    setError($("editor-error"), "");
    $("build-alerts").classList.add("hidden");
    $("build-alerts").replaceChildren();
    $("cv-completeness").classList.add("hidden");
    $("cv-completeness").replaceChildren();
    $("assist-panel").classList.add("hidden");
    $("assist-panel").replaceChildren();
  });

  window.addEventListener("cv-studio:render", (event) => {
    unlockAssistButtons();
    const args = event.detail;
    const editorError = args.editor_error || "";
    const needsSettings = /Settings|API key|model/i.test(editorError);
    setError(
      $("editor-error"),
      editorError,
      needsSettings ? { label: "Open Settings", onClick: openSettings } : null
    );
    renderAlerts(args);
    renderSuggestions(args.assist_suggestions);
  });
})();
