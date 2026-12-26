/* Job fit view: job description validation, analysis trigger, and skill chips. */
(function () {
  const { $, chips, setError } = window.DOM;
  const { state, emitAction, showLoading, setButtonBusy, focusSafe, switchView } = window.CVStudio;
  const MIN_JOB_CHARS = 40;

  function unlockButton() {
    setButtonBusy($("analyze-fit-btn"), false);
  }

  $("job-description").addEventListener("input", () => {
    setError($("job-error"), "");
  });

  $("analyze-fit-btn").addEventListener("click", () => {
    if (state.busy) return;
    const description = $("job-description").value.trim();
    const sourceText = $("source-text").value.trim();
    if (description.length < MIN_JOB_CHARS) {
      setError($("job-error"), `Paste a fuller job description (at least ${MIN_JOB_CHARS} characters).`);
      focusSafe($("job-description"));
      return;
    }
    if (!state.hasCv && sourceText.length < MIN_JOB_CHARS) {
      setError(
        $("job-error"),
        "Add or paste your CV in Import or Editor before analyzing job fit.",
        { label: "Go to Import", onClick: () => switchView("import") }
      );
      return;
    }
    if (window.CVEditor) window.CVEditor.cancelPendingSync();
    setError($("job-error"), "");
    setButtonBusy($("analyze-fit-btn"), true, "Analyzing...");
    showLoading("Comparing your skills with the job description...");
    emitAction("analyze_gap", {
      job_description: description,
      source_text: sourceText,
      cv_update: window.CVEditor ? window.CVEditor.collectCvPayload() : null,
    });
  });

  window.addEventListener("cv-studio:unlock", unlockButton);
  window.addEventListener("cv-studio:reset", () => {
    unlockButton();
    setError($("job-error"), "");
    $("gap-score").textContent = "0%";
    $("gap-found-count").textContent = "0";
    $("gap-missing-count").textContent = "0";
    $("gap-present-list").replaceChildren();
    $("gap-missing-list").replaceChildren();
    $("gap-results").classList.add("hidden");
    $("gap-empty").classList.remove("hidden");
  });

  window.addEventListener("cv-studio:render", (event) => {
    unlockButton();
    const args = event.detail;
    setError($("job-error"), args.job_error || "");
    const gap = args.gap;
    $("gap-empty").classList.toggle("hidden", Boolean(gap));
    $("gap-results").classList.toggle("hidden", !gap);
    if (!gap) return;
    $("gap-score").textContent = `${Math.round(gap.match_score)}%`;
    $("gap-found-count").textContent = gap.present.length;
    $("gap-missing-count").textContent = gap.missing.length;
    chips($("gap-present-list"), gap.present, "No matching skills detected yet.");
    chips($("gap-missing-list"), gap.missing, "No missing skills detected for this posting.");
  });
})();
