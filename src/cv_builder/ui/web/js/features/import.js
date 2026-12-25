/* Import & AI Rewrite view: paste or upload PDF CV, native SSE step progress, redirect to Editor. */
(function () {
  const { $, setError } = window.DOM;
  const {
    state, emitAction, streamBuild, uploadPdf, loadInitialState, showLoading, setButtonBusy, focusSafe,
    showNotice, switchView, confirmDiscard, openSettings,
  } = window.CVStudio;
  const MIN_SOURCE_CHARS = 50;
  const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
  const STEP_ORDER = ["read", "organize", "polish", "verify"];
  const SECTION_MARKERS = [
    ["work", "experience"],
    ["education", "education"],
    ["skills", "skills"],
    ["projects", "projects"],
    ["certifications", "certifications"],
    ["languages", "languages"],
    ["customSections", "additional sections"],
  ];

  let streamController = null;
  let streamElapsedTimer = null;
  let lastSourceRev = -1;
  let lastCvRev = -1;
  let awaitingBuild = false;
  let streamBuffer = "";
  let streamPercent = 12;

  function updateCharCount() {
    const count = $("source-text").value.trim().length;
    $("source-count").textContent = count === 0
      ? `Paste your CV or upload a PDF (at least ${MIN_SOURCE_CHARS} characters).`
      : (count < MIN_SOURCE_CHARS
          ? `${count} / ${MIN_SOURCE_CHARS} minimum characters`
          : `${count.toLocaleString()} characters ready`);
  }

  function setProgress(stepKey, stageText, percent) {
    const activeIdx = Math.max(0, STEP_ORDER.indexOf(stepKey));
    streamPercent = Math.max(8, Math.min(100, percent));
    $("stream-stage").textContent = stageText;
    $("stream-bar").style.width = `${streamPercent}%`;
    document.querySelectorAll("#stream-steps li").forEach((item) => {
      const idx = STEP_ORDER.indexOf(item.dataset.step);
      item.dataset.state = idx < activeIdx ? "done" : (idx === activeIdx ? "active" : "pending");
    });
  }

  function stopElapsedTimer() {
    if (streamElapsedTimer) {
      clearInterval(streamElapsedTimer);
      streamElapsedTimer = null;
    }
    $("stream-elapsed").textContent = "";
  }

  function startElapsedTimer() {
    stopElapsedTimer();
    const started = Date.now();
    $("stream-elapsed").textContent = "0s";
    streamElapsedTimer = setInterval(() => {
      $("stream-elapsed").textContent = `${Math.floor((Date.now() - started) / 1000)}s`;
    }, 1000);
  }

  function handleStageEvent(stage, message) {
    if (stage === "repair") {
      setProgress("verify", message || "Restoring missing details...", Math.max(streamPercent, 88));
    } else if (stage === "summary") {
      setProgress("polish", message || "Refining your professional summary...", Math.max(streamPercent, 92));
    } else if (stage === "verify") {
      setProgress("verify", message || "Checking details and accuracy...", Math.max(streamPercent, 95));
    } else if (stage === "rewrite" && streamBuffer.length === 0) {
      setProgress("read", message || "Rewriting and polishing your CV...", 14);
    }
  }

  function updateProgressFromBuffer() {
    const found = SECTION_MARKERS
      .filter(([key]) => streamBuffer.includes(`"${key}"`))
      .map(([, label]) => label);
    if (found.length >= 5 || streamBuffer.includes('"summary"')) {
      setProgress("verify", "Checking details and preparing your draft...", 86);
    } else if (found.length >= 3) {
      setProgress("polish", `Polishing ${found.slice(-2).join(" & ")}...`, 64);
    } else if (found.length >= 1) {
      setProgress("organize", `Organizing ${found[found.length - 1]}...`, 38);
    } else if (streamBuffer.length > 20) {
      setProgress("read", "Analyzing your contact details and sections...", 22);
    }
  }

  function resetProgressPanel() {
    if (streamController) {
      streamController.abort();
      streamController = null;
    }
    stopElapsedTimer();
    streamBuffer = "";
    $("stream-panel").classList.add("hidden");
    setProgress("read", "Reading your CV details...", 12);
  }

  function unlockBuildButton() {
    setButtonBusy($("improve-cv-btn"), false);
  }

  function unlockUploadButton() {
    setButtonBusy($("upload-cv-btn"), false);
  }

  $("load-template-btn").addEventListener("click", () => {
    setError($("build-error"), "");
    emitAction("load_template");
  });
  $("load-sample-btn").addEventListener("click", () => {
    setError($("build-error"), "");
    emitAction("load_sample");
  });
  $("upload-cv-btn").addEventListener("click", () => {
    if (!state.busy && !awaitingBuild) $("upload-cv-input").click();
  });
  $("upload-cv-input").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    event.target.value = "";
    if (!file || state.busy || awaitingBuild) return;
    const isPdf = file.type === "application/pdf" || /\.pdf$/i.test(file.name || "");
    if (!isPdf) {
      setError($("build-error"), "Please upload a PDF (.pdf) file.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError($("build-error"), "PDF file is too large. Upload a CV under 5 MB.");
      return;
    }
    setError($("build-error"), "");
    setButtonBusy($("upload-cv-btn"), true, "Reading...");
    showLoading("Extracting text from your PDF...");
    try {
      const result = await uploadPdf(file);
      if (result.ok) {
        showNotice(`Loaded ${file.name}`);
      } else {
        setError($("build-error"), result.error || "Could not read that PDF.");
      }
    } finally {
      unlockUploadButton();
    }
  });

  $("source-text").addEventListener("input", () => {
    updateCharCount();
    if ($("source-text").value.trim().length >= MIN_SOURCE_CHARS) setError($("build-error"), "");
  });
  $("import-target-role").addEventListener("input", () => {
    $("target-role").value = $("import-target-role").value;
  });

  $("improve-cv-btn").addEventListener("click", async () => {
    if (awaitingBuild || state.busy) return;
    const source = $("source-text").value;
    if (source.trim().length < MIN_SOURCE_CHARS) {
      setError(
        $("build-error"),
        `Paste your CV text first (at least ${MIN_SOURCE_CHARS} characters), upload a PDF, or click Load sample.`
      );
      focusSafe($("source-text"));
      return;
    }
    if (!state.providerStatus.ready) {
      setError(
        $("build-error"),
        state.providerStatus.message || "Add an API key in Settings before improving your CV.",
        { label: "Open Settings", onClick: openSettings }
      );
      return;
    }
    if (!confirmDiscard()) return;

    setError($("build-error"), "");
    setButtonBusy($("improve-cv-btn"), true, "Improving...");
    awaitingBuild = true;
    resetProgressPanel();
    $("stream-panel").classList.remove("hidden");
    startElapsedTimer();
    const controller = new AbortController();
    streamController = controller;

    try {
      await streamBuild(
        { source_text: source, target_role: $("import-target-role").value },
        (data) => {
          if (data.stage) handleStageEvent(data.stage, data.message);
          if (data.chunk) {
            streamBuffer += String(data.chunk);
            updateProgressFromBuffer();
          }
          if (data.done) {
            if (data.error && !data.state) {
              const needsSettings = /Settings|API key|model/i.test(data.error);
              setError(
                $("build-error"),
                data.error,
                needsSettings ? { label: "Open Settings", onClick: openSettings } : null
              );
            } else if (!data.error) {
              setProgress("verify", "Finishing up your improved CV...", 98);
            }
          }
        },
        controller.signal
      );
    } catch (error) {
      if (error && error.name !== "AbortError") {
        if (/sign in/i.test(error.message || "")) {
          loadInitialState();
          return;
        }
        setError($("build-error"), error.message || "Could not rewrite the CV. Please try again.");
      }
    } finally {
      if (streamController === controller) streamController = null;
      stopElapsedTimer();
      awaitingBuild = false;
      $("stream-panel").classList.add("hidden");
      unlockBuildButton();
    }
  });

  $("cancel-stream-btn").addEventListener("click", () => {
    if (!streamController) return;
    awaitingBuild = false;
    const active = streamController;
    streamController = null;
    active.abort();
    stopElapsedTimer();
    $("stream-panel").classList.add("hidden");
    unlockBuildButton();
    showNotice("CV rewrite cancelled.");
  });

  window.addEventListener("cv-studio:unlock", () => {
    unlockUploadButton();
    if (!awaitingBuild) unlockBuildButton();
  });

  window.addEventListener("cv-studio:reset", () => {
    awaitingBuild = false;
    lastSourceRev = -1;
    lastCvRev = -1;
    resetProgressPanel();
    unlockUploadButton();
    unlockBuildButton();
    setError($("build-error"), "");
    updateCharCount();
  });

  window.addEventListener("cv-studio:render", (event) => {
    const args = event.detail;
    const sourceChanged = args.source_rev !== lastSourceRev;
    const cvChanged = args.cv_rev !== lastCvRev;
    if (sourceChanged) {
      $("source-text").value = args.source_text || "";
      updateCharCount();
    }
    if (sourceChanged || cvChanged) {
      $("import-target-role").value = args.target_role || "";
    }
    lastSourceRev = args.source_rev;
    lastCvRev = args.cv_rev;

    const buildError = args.build_error || "";
    const needsSettings = /Settings|API key|model/i.test(buildError);
    setError(
      $("build-error"),
      buildError,
      needsSettings ? { label: "Open Settings", onClick: openSettings } : null
    );

    if (awaitingBuild && !buildError && cvChanged && args.cv) {
      awaitingBuild = false;
      $("stream-panel").classList.add("hidden");
      unlockBuildButton();
      switchView("editor");
      showNotice("CV improved — review and edit your sections below.");
    }
  });
})();
