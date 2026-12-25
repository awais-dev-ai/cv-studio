/* Dashboard: greeting, real KPI cards, active CV spotlight, search, and saved CVs grid. */
(function () {
  const { $, el, button } = window.DOM;
  const { state, emitAction, showLoading, setButtonBusy, switchView, confirmDiscard, openSettings } = window.CVStudio;
  let lastArgs = null;
  let dashboardSig = "";

  function formatDate(stamp) {
    const date = new Date(String(stamp || "").replace(" UTC", "Z").replace(" ", "T"));
    return Number.isNaN(date.getTime())
      ? ""
      : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  }

  function kpiCard(label, value, sub, onClick) {
    const card = el(onClick ? "button" : "div", onClick ? "kpi-card kpi-clickable" : "kpi-card");
    if (onClick) {
      card.type = "button";
      card.addEventListener("click", onClick);
    }
    card.append(el("span", "metric-label", label), el("strong", "kpi-value", value));
    if (sub) card.append(el("span", "kpi-sub", sub));
    return card;
  }

  function renderStats(args) {
    const versions = args.cv_versions || [];
    const hasCv = Boolean(args.cv);
    const missing = args.missing_sections || [];
    const filled = Math.max(0, 5 - missing.length);
    const gap = args.gap;
    const provider = args.provider_status || {};

    $("dashboard-stats").replaceChildren(
      kpiCard(
        "Saved CVs",
        String(versions.length),
        versions.length === 1 ? "1 version stored" : `${versions.length} versions stored`,
        () => {
          const target = !$("versions-search").classList.contains("hidden")
            ? $("versions-search")
            : $("versions-list");
          target.scrollIntoView({ behavior: "smooth", block: "center" });
          if (target.tagName === "INPUT") target.focus({ preventScroll: true });
        }
      ),
      kpiCard(
        "Active CV",
        hasCv ? `${filled} / 5` : "None open",
        hasCv ? "core sections filled" : "Open or create a CV",
        () => switchView("editor")
      ),
      kpiCard(
        "Job fit score",
        gap ? `${Math.round(gap.match_score)}%` : "Not checked",
        gap ? `${gap.present.length} matched · ${gap.missing.length} missing` : "Compare with a job posting",
        () => switchView("job-fit")
      ),
      kpiCard(
        "AI provider",
        provider.ready ? "Ready" : "Setup needed",
        provider.ready ? (provider.label || provider.name) : "Click to add an API key",
        openSettings
      )
    );
  }

  function renderActiveCard(args) {
    const root = $("dashboard-active");
    if (!args.cv) {
      root.classList.add("hidden");
      root.replaceChildren();
      return;
    }
    root.classList.remove("hidden");
    const themeLabels = Object.fromEntries((args.themes || []).map((t) => [t.name, t.label]));
    const title = args.version_title || (args.cv.basics && args.cv.basics.name) || "Untitled CV";
    const meta = [
      args.target_role || "General",
      themeLabels[args.template] || args.template,
    ].filter(Boolean).join(" · ");

    const badge = el("span", "key-badge", state.dirty ? "Unsaved changes" : "Saved");
    badge.dataset.state = state.dirty ? "warn" : "ready";

    const info = el("div");
    const titleRow = el("div", "version-title-row");
    titleRow.append(el("span", "eyebrow", "Currently open"), badge);
    info.append(titleRow, el("h3", "", title), el("p", "field-help", meta));

    const actions = el("div", "toolbar-group");
    actions.append(
      button("Continue editing", "primary-btn", () => switchView("editor")),
      button("Job fit", "ghost-btn", () => switchView("job-fit")),
      button("Preview & export", "ghost-btn", () => switchView("preview")),
      button("Close CV", "ghost-btn", () => {
        if (state.busy || !confirmDiscard()) return;
        emitAction("close_cv");
      }, "x-circle")
    );
    root.replaceChildren(info, actions);
  }

  function versionCard(version, activeId, themeLabels) {
    const isActive = activeId !== null && activeId === version.id;
    const card = el("div", isActive ? "version-card active" : "version-card");
    const meta = [
      version.target_role || "General",
      themeLabels[version.template] || version.template,
      formatDate(version.updated_at),
    ].filter(Boolean).join(" · ");

    const details = el("div", "version-card-body");
    const titleRow = el("div", "version-title-row");
    titleRow.append(el("strong", "", version.title || "Untitled CV"));
    if (isActive) {
      const badge = el("span", "key-badge", "Open");
      badge.dataset.state = "ready";
      titleRow.append(badge);
    }
    details.append(titleRow, el("div", "eyebrow", meta));

    const actions = el("div", "toolbar-group");
    const openBtn = button(isActive ? "Continue" : "Open", "ghost-btn btn-sm", async () => {
      if (state.busy) return;
      if (!isActive && !confirmDiscard()) return;
      setButtonBusy(openBtn, true, "Opening...");
      showLoading("Opening CV version...");
      const data = await emitAction("load_cv_version", { version_id: version.id });
      if (data && data.cv) switchView("editor");
    });
    const dupBtn = button("Duplicate", "ghost-btn btn-sm", () => {
      if (state.busy) return;
      setButtonBusy(dupBtn, true);
      emitAction("duplicate_cv_version", { version_id: version.id });
    });
    const delBtn = button("Delete", "ghost-btn btn-sm danger-btn", () => {
      if (state.busy) return;
      if (window.confirm(`Delete "${version.title || "Untitled CV"}"?`)) {
        setButtonBusy(delBtn, true);
        emitAction("delete_cv_version", { version_id: version.id });
      }
    });
    actions.append(openBtn, dupBtn, delBtn);
    card.append(details, actions);
    return card;
  }

  function renderVersions(args) {
    const versions = args.cv_versions || [];
    const search = $("versions-search");
    if (versions.length <= 1 && search.value) search.value = "";
    search.classList.toggle("hidden", versions.length <= 1);
    const query = search.value.trim().toLowerCase();
    const filtered = query
      ? versions.filter((v) =>
          `${v.title || ""} ${v.target_role || ""}`.toLowerCase().includes(query)
        )
      : versions;

    const themeLabels = Object.fromEntries((args.themes || []).map((t) => [t.name, t.label]));
    const root = $("versions-list");
    if (!versions.length) {
      const empty = el("div", "empty-card");
      const actions = el("div", "toolbar-group empty-actions");
      actions.append(
        button("Import & Improve with AI", "primary-btn", () => switchView("import")),
        button("New blank CV", "ghost-btn", async () => {
          if (state.busy || !confirmDiscard()) return;
          showLoading("Creating blank CV...");
          const data = await emitAction("new_blank_cv");
          if (data && data.cv) switchView("editor");
        })
      );
      empty.append(
        el("h3", "", "No saved CVs yet"),
        el("p", "", "Import an existing CV to improve with AI, or start fresh from a blank template."),
        actions
      );
      root.className = "";
      root.replaceChildren(empty);
      return;
    }
    root.className = "versions-grid";
    if (!filtered.length) {
      root.replaceChildren(el("p", "empty-hint", `No saved CVs match "${search.value.trim()}".`));
      return;
    }
    root.replaceChildren(
      ...filtered.map((version) => versionCard(version, args.active_cv_id ?? null, themeLabels))
    );
  }

  function unlockCardButtons() {
    document.querySelectorAll("#versions-list button[data-loading='true']").forEach((btn) => {
      setButtonBusy(btn, false);
    });
  }

  $("dash-import-btn").addEventListener("click", () => switchView("import"));
  $("new-blank-cv-btn").addEventListener("click", async () => {
    if (state.busy || !confirmDiscard()) return;
    showLoading("Creating blank CV...");
    const data = await emitAction("new_blank_cv");
    if (data && data.cv) switchView("editor");
  });
  $("versions-search").addEventListener("input", () => {
    if (lastArgs) renderVersions(lastArgs);
  });
  window.addEventListener("cv-studio:dirty", () => {
    if (lastArgs) renderActiveCard(lastArgs);
  });
  window.addEventListener("cv-studio:unlock", unlockCardButtons);
  window.addEventListener("cv-studio:reset", () => {
    lastArgs = null;
    dashboardSig = "";
    $("versions-list").replaceChildren();
    $("dashboard-stats").replaceChildren();
    $("dashboard-active").classList.add("hidden");
    $("dashboard-active").replaceChildren();
  });

  window.addEventListener("cv-studio:render", (event) => {
    unlockCardButtons();
    const args = event.detail;
    lastArgs = args;
    const firstName = ((args.user && args.user.name) || "").trim().split(/\s+/)[0];
    $("dashboard-greeting").textContent = firstName ? `Welcome back, ${firstName}` : "Dashboard";

    const sig = JSON.stringify([
      args.cv_versions, args.active_cv_id, args.themes, Boolean(args.cv),
      args.version_title, args.target_role, args.template, args.missing_sections,
      args.gap, args.provider_status, state.dirty,
    ]);
    if (sig === dashboardSig) return;
    dashboardSig = sig;
    renderStats(args);
    renderActiveCard(args);
    renderVersions(args);
  });
})();
