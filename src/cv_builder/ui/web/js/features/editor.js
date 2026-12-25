/* Focused full-width CV editor: sticky toolbar, section jumps, original CV modal, sync. */
window.CVEditor = (function () {
  const { $, setError } = window.DOM;
  const { state, emitAction, setButtonBusy, focusSafe, showNotice, switchView, setDirty, confirmDiscard } = window.CVStudio;
  const BASIC_FIELDS = [
    "cv-name", "cv-label", "cv-email", "cv-phone", "cv-location", "cv-url", "cv-summary", "cv-skills",
  ];
  const LIST_SECTIONS = ["education", "work", "projects", "certifications", "achievements"];
  const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;
  const SYNC_DELAY_MS = 450;

  let currentCv = null;
  let syncTimer = null;
  let lastCvRev = -1;
  let lastSaveRev = -1;
  let lastTitle = null;
  let lastSourceText = "";

  function flattenSkills(skills) {
    const out = [];
    (skills || []).forEach((item) => {
      if (typeof item === "string") {
        if (item.trim() && !out.includes(item.trim())) out.push(item.trim());
        return;
      }
      const keywords = (item.keywords || []).map((k) => String(k).trim()).filter(Boolean);
      const values = keywords.length ? keywords : [String(item.name || "").trim()].filter(Boolean);
      values.forEach((v) => { if (!out.includes(v)) out.push(v); });
    });
    return out;
  }

  function collectCvPayload() {
    if (!currentCv) return null;
    const payload = {
      name: $("cv-name").value,
      label: $("cv-label").value,
      email: $("cv-email").value,
      phone: $("cv-phone").value,
      location: $("cv-location").value,
      url: $("cv-url").value,
      summary: $("cv-summary").value,
      skills: $("cv-skills").value.split(",").map((skill) => skill.trim()).filter(Boolean),
    };
    LIST_SECTIONS.forEach((section) => { payload[section] = currentCv[section] || []; });
    return payload;
  }

  function validateBasics() {
    const name = $("cv-name").value.trim();
    const email = $("cv-email").value.trim();
    const badName = !name;
    const badEmail = Boolean(email) && !EMAIL_RE.test(email);
    $("cv-name").classList.toggle("field-invalid", badName);
    $("cv-email").classList.toggle("field-invalid", badEmail);
    $("cv-name-error").textContent = badName ? "Full name is required before saving or exporting." : "";
    $("cv-email-error").textContent = badEmail ? "Enter a valid email address." : "";
    return { valid: !badName && !badEmail, firstInvalid: badName ? $("cv-name") : (badEmail ? $("cv-email") : null) };
  }

  function cancelPendingSync() {
    if (syncTimer) {
      clearTimeout(syncTimer);
      syncTimer = null;
    }
  }

  function emitFullCvUpdate() {
    cancelPendingSync();
    const payload = collectCvPayload();
    if (payload) emitAction("update_cv", payload, { silent: true, includePreview: false });
  }

  function flushPending() {
    if (syncTimer) emitFullCvUpdate();
  }

  function renderSection(section, focusHint) {
    if (!currentCv) return;
    currentCv[section] = currentCv[section] || [];
    window.CVSections.renderSectionList(
      `${section}-list`,
      section,
      currentCv[section],
      (skipRerender, focusNext) => scheduleCvSync(skipRerender, section, focusNext),
      focusHint
    );
  }

  function renderAllSections(focusSection) {
    if (!currentCv) return;
    LIST_SECTIONS.forEach((section) => {
      renderSection(section, section === focusSection ? { last: true } : null);
    });
  }

  function scheduleCvSync(skipRerender, section, focusHint) {
    if (!skipRerender && currentCv) {
      if (section) renderSection(section, focusHint);
      else renderAllSections();
    }
    validateBasics();
    setDirty(true);
    cancelPendingSync();
    syncTimer = setTimeout(emitFullCvUpdate, SYNC_DELAY_MS);
  }

  function addSkill(skill) {
    const existing = $("cv-skills").value.split(",").map((s) => s.trim()).filter(Boolean);
    if (existing.some((item) => item.toLowerCase() === skill.toLowerCase())) {
      showNotice(`${skill} is already in your skills.`);
      return;
    }
    existing.push(skill);
    $("cv-skills").value = existing.join(", ");
    scheduleCvSync(true);
    window.dispatchEvent(new CustomEvent("cv-studio:skills-changed"));
    showNotice(`Added "${skill}" to your skills.`);
  }

  function updateSaveBadge() {
    const badge = $("save-status-badge");
    badge.classList.toggle("hidden", !currentCv);
    if (!currentCv) return;
    badge.textContent = state.dirty ? "Unsaved changes" : "Saved";
    badge.dataset.state = state.dirty ? "warn" : "ready";
  }

  function setToolbarEnabled(enabled) {
    const hint = enabled ? "" : "Create or import a CV first";
    [
      "save-version-btn", "suggest-skills-btn", "improve-clarity-btn",
      "cv-version-title", "target-role", "editor-preview-btn", "close-cv-btn",
    ].forEach((id) => {
      $(id).disabled = !enabled;
      if (hint) $(id).title = hint;
      else $(id).removeAttribute("title");
    });
    $("editor-assist-bar").classList.toggle("hidden", !enabled);
    $("editor-section-nav").classList.toggle("hidden", !enabled);
    updateSaveBadge();
  }

  function renderCv(cv) {
    currentCv = cv ? JSON.parse(JSON.stringify(cv)) : null;
    $("editor-empty").classList.toggle("hidden", Boolean(cv));
    $("editor-container").classList.toggle("hidden", !cv);
    setToolbarEnabled(Boolean(cv));
    const basics = (cv && cv.basics) || {};
    $("cv-name").value = basics.name || "";
    $("cv-label").value = basics.label || "";
    $("cv-email").value = basics.email || "";
    $("cv-phone").value = basics.phone || "";
    $("cv-location").value = basics.location || "";
    $("cv-url").value = basics.url || "";
    $("cv-summary").value = basics.summary || "";
    $("cv-skills").value = flattenSkills(cv && cv.skills).join(", ");
    if (cv) {
      renderAllSections();
      validateBasics();
    } else {
      LIST_SECTIONS.forEach((section) => {
        window.CVSections.renderSectionList(`${section}-list`, section, [], scheduleCvSync);
      });
      $("cv-name-error").textContent = "";
      $("cv-email-error").textContent = "";
    }
  }

  function unlockSaveButton() {
    if ($("save-version-btn").dataset.loading === "true") {
      setButtonBusy($("save-version-btn"), false);
      $("save-version-btn").disabled = !currentCv;
    }
  }

  document.querySelectorAll("[data-add]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!currentCv) return;
      const section = btn.dataset.add;
      currentCv[section] = currentCv[section] || [];
      currentCv[section].push(window.CVSections.DEFAULTS[section]());
      renderSection(section, { last: true });
      setDirty(true);
      cancelPendingSync();
      syncTimer = setTimeout(emitFullCvUpdate, SYNC_DELAY_MS);
    });
  });

  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = $(btn.dataset.jump);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  BASIC_FIELDS.forEach((id) => $(id).addEventListener("input", () => scheduleCvSync(true)));
  $("target-role").addEventListener("input", () => {
    $("import-target-role").value = $("target-role").value;
  });
  $("cv-version-title").addEventListener("input", () => setDirty(true));

  $("save-version-btn").addEventListener("click", () => {
    if (!currentCv || state.busy) return;
    const check = validateBasics();
    if (!check.valid) {
      focusSafe(check.firstInvalid);
      return;
    }
    cancelPendingSync();
    setError($("editor-error"), "");
    setButtonBusy($("save-version-btn"), true, "Saving...");
    emitAction("save_cv_version", {
      cv_update: collectCvPayload(),
      title: $("cv-version-title").value,
      target_role: $("target-role").value,
    });
  });
  $("editor-preview-btn").addEventListener("click", () => switchView("preview"));
  $("close-cv-btn").addEventListener("click", async () => {
    if (!currentCv || state.busy || !confirmDiscard()) return;
    cancelPendingSync();
    await emitAction("close_cv");
    switchView("dashboard");
  });
  $("empty-import-btn").addEventListener("click", () => switchView("import"));
  $("empty-blank-btn").addEventListener("click", () => emitAction("new_blank_cv"));

  const sourceModal = $("source-modal");
  $("view-source-btn").addEventListener("click", () => {
    $("source-modal-text").textContent = lastSourceText;
    if (!sourceModal.open) sourceModal.showModal();
  });
  $("close-source-btn").addEventListener("click", () => sourceModal.close());
  sourceModal.addEventListener("click", (event) => {
    if (event.target === sourceModal) sourceModal.close();
  });

  window.addEventListener("cv-studio:dirty", updateSaveBadge);
  window.addEventListener("cv-studio:unlock", unlockSaveButton);
  window.addEventListener("cv-studio:reset", () => {
    cancelPendingSync();
    currentCv = null;
    lastCvRev = -1;
    lastSaveRev = -1;
    lastTitle = null;
    lastSourceText = "";
    renderCv(null);
    setError($("editor-error"), "");
    if (sourceModal.open) sourceModal.close();
  });
  window.addEventListener("cv-studio:render", (event) => {
    unlockSaveButton();
    const args = event.detail;
    lastSourceText = (args.source_text || "").trim();
    $("view-source-btn").classList.toggle("hidden", !lastSourceText);
    if (args.cv_rev !== lastCvRev) {
      lastCvRev = args.cv_rev;
      renderCv(args.cv);
      $("target-role").value = args.target_role || "";
      setDirty(false);
    }
    if (args.save_rev !== lastSaveRev) {
      if (lastSaveRev !== -1) setDirty(false);
      lastSaveRev = args.save_rev;
    }
    if (args.version_title !== lastTitle) {
      lastTitle = args.version_title;
      $("cv-version-title").value = args.version_title || "";
    }
    updateSaveBadge();
  });

  return { collectCvPayload, cancelPendingSync, flushPending, addSkill };
})();
