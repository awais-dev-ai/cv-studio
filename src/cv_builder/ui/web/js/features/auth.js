/* Authentication gate: sign-in, account creation, and full session reset on logout. */
(function () {
  const { $, setError } = window.DOM;
  const {
    state, emitAction, showLoading, setButtonBusy, focusSafe,
    switchView, getSavedView, clearSavedView, confirmDiscard,
  } = window.CVStudio;
  const EMAIL_RE = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/;
  let authMode = "login";
  let wasAuthenticated = false;

  function setAuthMode(mode) {
    authMode = mode;
    const signup = mode === "signup";
    $("tab-login").classList.toggle("active", !signup);
    $("tab-signup").classList.toggle("active", signup);
    $("tab-login").setAttribute("aria-pressed", String(!signup));
    $("tab-signup").setAttribute("aria-pressed", String(signup));
    $("auth-name-field").classList.toggle("hidden", !signup);
    $("auth-name").required = signup;
    $("auth-password").autocomplete = signup ? "new-password" : "current-password";
    if (signup) {
      $("auth-password").minLength = 8;
      $("auth-password-label").textContent = "Password (at least 8 characters)";
    } else {
      $("auth-password").removeAttribute("minlength");
      $("auth-password-label").textContent = "Password";
    }
    $("auth-submit-btn").textContent = signup ? "Create account" : "Sign in";
    setError($("auth-error"), "");
  }

  function unlockButton() {
    setButtonBusy($("auth-submit-btn"), false);
    $("auth-submit-btn").textContent = authMode === "signup" ? "Create account" : "Sign in";
  }

  $("tab-login").addEventListener("click", () => setAuthMode("login"));
  $("tab-signup").addEventListener("click", () => setAuthMode("signup"));

  $("auth-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) return;
    const email = $("auth-email").value.trim();
    const name = $("auth-name").value.trim();
    const password = $("auth-password").value;
    if (!email || !EMAIL_RE.test(email)) {
      setError($("auth-error"), "Enter a valid email address.");
      focusSafe($("auth-email"));
      return;
    }
    if (authMode === "signup" && name.length < 2) {
      setError($("auth-error"), "Enter your full name (at least 2 characters).");
      focusSafe($("auth-name"));
      return;
    }
    if (authMode === "signup" && password.length < 8) {
      setError($("auth-error"), "Password must be at least 8 characters long.");
      focusSafe($("auth-password"));
      return;
    }
    if (!password) {
      setError($("auth-error"), "Enter your password.");
      focusSafe($("auth-password"));
      return;
    }
    setError($("auth-error"), "");
    setButtonBusy($("auth-submit-btn"), true, authMode === "signup" ? "Creating..." : "Signing in...");
    showLoading(authMode === "signup" ? "Creating your account..." : "Signing in...");
    emitAction(authMode, { email, name, password });
  });

  $("logout-btn").addEventListener("click", () => {
    if (state.busy || !confirmDiscard()) return;
    showLoading("Logging out...");
    emitAction("logout");
  });

  window.addEventListener("cv-studio:unlock", unlockButton);
  window.addEventListener("cv-studio:render", (event) => {
    const args = event.detail;
    const user = args.user || null;
    unlockButton();
    $("auth-screen").classList.toggle("hidden", Boolean(user));
    $("app-shell").classList.toggle("hidden", !user);
    setError($("auth-error"), args.auth_error || "");
    if (user) {
      $("user-badge").textContent = user.name || user.email || "";
      ["auth-password", "auth-name"].forEach((id) => { $(id).value = ""; });
      if (!wasAuthenticated) switchView(getSavedView());
    } else if (wasAuthenticated) {
      [
        "auth-email", "auth-name", "auth-password", "job-description",
        "import-target-role", "target-role", "cv-version-title", "versions-search",
      ].forEach((id) => { $(id).value = ""; });
      clearSavedView();
      setAuthMode("login");
      switchView("dashboard", false);
      window.dispatchEvent(new CustomEvent("cv-studio:reset"));
    }
    wasAuthenticated = Boolean(user);
  });
})();
