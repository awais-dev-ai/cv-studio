/* Provider settings modal, per-provider key drafts, persistence, and model discovery. */
(function () {
  const { $, el, setError } = window.DOM;
  const { state, emitAction, showLoading, setButtonBusy, focusSafe, openSettings } = window.CVStudio;
  const modal = $("settings-modal");
  const KEY_BADGES = {
    saved: ["Key saved on this device", "ready"],
    session: ["Key active for this session", "ready"],
    env: ["Key from system environment", "ready"],
    none: ["No API key set", "warn"],
  };
  let providerStates = {};
  let providerModels = { gemini: [], openrouter: [] };
  let draftKeys = { gemini: "", openrouter: "" };
  let modelsSignature = "";
  let awaitingSave = false;

  function stateFor(provider) {
    return providerStates[provider] || {
      name: provider,
      label: provider === "openrouter" ? "OpenRouter" : "Google Gemini",
      model: "",
      selected_model: "",
      ready: false,
      has_key: false,
      key_source: "none",
      message: "",
    };
  }

  function renderProviderView(provider) {
    const info = stateFor(provider);
    const [badgeText, badgeState] = KEY_BADGES[info.key_source] || KEY_BADGES.none;
    const badge = $("settings-key-badge");
    badge.textContent = badgeText;
    badge.dataset.state = badgeState;

    const keyInput = $("settings-api-key");
    keyInput.value = draftKeys[provider] || "";
    keyInput.placeholder = info.has_key
      ? "Key is configured — paste a new one to replace it"
      : `Paste your ${info.label} API key`;

    $("settings-remember-key").checked = info.key_source === "saved";

    const envNote = $("settings-env-note");
    envNote.textContent = info.key_source === "env"
      ? "This key comes from your computer's environment settings. Paste a key above to override it temporarily."
      : "";

    const delBtn = $("delete-saved-key-btn");
    const canRemove = info.key_source === "saved" || info.key_source === "session";
    delBtn.disabled = !canRemove;
    delBtn.textContent = info.key_source === "session" ? "Clear session key" : "Remove saved key";
    delBtn.title = info.key_source === "env"
      ? "System environment keys must be removed from your OS settings."
      : (canRemove ? "" : "No saved key to remove");

    const selected = info.selected_model || info.model || "";
    renderModelOptions(provider, selected, info.has_key);
  }

  function renderModelOptions(provider, selectedModel, hasKey) {
    const options = Array.isArray(providerModels[provider]) ? providerModels[provider].slice() : [];
    if (selectedModel && !options.includes(selectedModel)) options.unshift(selectedModel);
    const select = $("settings-model");
    const placeholder = el("option", "", "Select a model");
    placeholder.value = "";
    placeholder.selected = !selectedModel;
    if (!options.length) {
      placeholder.textContent = hasKey
        ? "Select a model (click Load models)"
        : "Paste an API key above, then select a model";
      select.replaceChildren(placeholder);
      return;
    }
    select.replaceChildren(
      placeholder,
      ...options.map((id) => {
        const option = el("option", "", id);
        option.value = id;
        option.selected = id === selectedModel;
        return option;
      })
    );
  }

  function clearKeyFields() {
    draftKeys = { gemini: "", openrouter: "" };
    $("settings-api-key").value = "";
    $("settings-api-key").type = "password";
    $("toggle-key-btn").textContent = "Show";
    $("settings-remember-key").checked = false;
  }

  function clearFeedback() {
    setError($("models-error"), "");
    setError($("settings-error"), "");
    $("models-message").textContent = "";
  }

  function unlockSettingsButtons() {
    setButtonBusy($("fetch-models-btn"), false);
    setButtonBusy($("save-settings-btn"), false);
  }

  $("open-settings-btn").addEventListener("click", () => {
    renderProviderView($("settings-provider").value);
    openSettings();
  });
  $("provider-status-pill").addEventListener("click", () => {
    renderProviderView($("settings-provider").value);
    openSettings();
  });
  $("close-settings-btn").addEventListener("click", () => modal.close());
  modal.addEventListener("click", (event) => {
    if (event.target === modal) modal.close();
  });
  modal.addEventListener("close", clearFeedback);

  $("settings-api-key").addEventListener("input", (event) => {
    draftKeys[$("settings-provider").value] = event.target.value;
  });

  $("toggle-key-btn").addEventListener("click", () => {
    const input = $("settings-api-key");
    const reveal = input.type === "password";
    input.type = reveal ? "text" : "password";
    $("toggle-key-btn").textContent = reveal ? "Hide" : "Show";
  });

  $("settings-provider").addEventListener("change", (event) => {
    setError($("models-error"), "");
    setError($("settings-error"), "");
    $("models-message").textContent = "";
    renderProviderView(event.target.value);
  });

  $("fetch-models-btn").addEventListener("click", () => {
    if (state.busy) return;
    const provider = $("settings-provider").value;
    const info = stateFor(provider);
    const entered = $("settings-api-key").value.trim();
    if (!entered && !info.has_key) {
      setError($("models-error"), `Paste a ${info.label} API key above first, then click Load models.`);
      focusSafe($("settings-api-key"));
      return;
    }
    setError($("models-error"), "");
    $("models-message").textContent = "";
    setButtonBusy($("fetch-models-btn"), true, "Loading...");
    showLoading(`Loading ${info.label} models...`);
    emitAction("fetch_models", {
      provider,
      api_key: entered,
      model: $("settings-model").value.trim(),
    });
  });

  $("save-settings-btn").addEventListener("click", () => {
    if (state.busy) return;
    const provider = $("settings-provider").value;
    const info = stateFor(provider);
    const entered = $("settings-api-key").value.trim();
    const model = $("settings-model").value.trim();
    if (!entered && !info.has_key) {
      setError($("settings-error"), `Enter an API key for ${info.label} before saving.`);
      focusSafe($("settings-api-key"));
      return;
    }
    if (!model) {
      setError($("settings-error"), `Select a ${info.label} model before saving.`);
      focusSafe($("settings-model"));
      return;
    }
    setError($("settings-error"), "");
    awaitingSave = true;
    setButtonBusy($("save-settings-btn"), true, "Saving...");
    emitAction("save_settings", {
      provider,
      model,
      api_key: entered,
      remember_key: $("settings-remember-key").checked,
    });
  });

  $("delete-saved-key-btn").addEventListener("click", () => {
    if (state.busy) return;
    const provider = $("settings-provider").value;
    const info = stateFor(provider);
    const prompt = info.key_source === "session"
      ? `Clear the active ${info.label} API key for this session?`
      : `Remove the saved ${info.label} API key from this device?`;
    if (window.confirm(prompt)) {
      draftKeys[provider] = "";
      emitAction("delete_saved_key", { provider });
    }
  });

  window.addEventListener("cv-studio:unlock", () => {
    awaitingSave = false;
    unlockSettingsButtons();
  });

  window.addEventListener("cv-studio:reset", () => {
    awaitingSave = false;
    modelsSignature = "";
    providerStates = {};
    providerModels = { gemini: [], openrouter: [] };
    clearKeyFields();
    unlockSettingsButtons();
    setError($("models-error"), "");
    setError($("settings-error"), "");
    $("models-message").textContent = "";
    if (modal.open) modal.close();
  });

  window.addEventListener("cv-studio:render", (event) => {
    unlockSettingsButtons();
    const args = event.detail;
    const status = args.provider_status || {};
    providerStates = args.provider_states || {};
    providerModels = args.provider_models || { gemini: [], openrouter: [] };

    if (!args.user) {
      clearKeyFields();
      if (modal.open) modal.close();
    }

    if (modal.open || args.models_error) setError($("models-error"), args.models_error || "");
    if (modal.open || args.settings_error) setError($("settings-error"), args.settings_error || "");
    if (modal.open || args.models_message) $("models-message").textContent = args.models_message || "";

    $("provider-dot").classList.toggle("ready", Boolean(status.ready));
    const pillText = status.ready
      ? `${status.label || status.name} · ${status.model || "Ready"}`
      : (status.has_key ? "Select model in Settings" : "Add API key in Settings");
    $("provider-status-text").textContent = pillText;
    $("provider-status-pill").title = status.ready
      ? `${pillText} — click to open Settings`
      : (status.message || "Open Settings to configure an AI provider");

    if (awaitingSave) {
      awaitingSave = false;
      if (args.settings_error) {
        openSettings();
      } else {
        clearKeyFields();
        modal.close();
      }
    }

    const sig = JSON.stringify([providerStates, providerModels, status.name]);
    if (sig !== modelsSignature) {
      modelsSignature = sig;
      if (!modal.open && status.name && status.name !== "unknown") {
        $("settings-provider").value = status.name;
      }
      renderProviderView($("settings-provider").value);
    }
  });
})();
