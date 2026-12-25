/* Repeatable CV section editor with add, remove, and reorder controls. */
window.CVSections = (function () {
  const { $, el, button } = window.DOM;
  const DATE_HINT = "YYYY-MM or Present";
  let fieldId = 0;

  const DEFAULTS = {
    education: () => ({ institution: "", studyType: "", area: "", startDate: "", endDate: "" }),
    work: () => ({ name: "", position: "", location: "", startDate: "", endDate: "", highlights: [] }),
    projects: () => ({ name: "", description: "", highlights: [], keywords: [] }),
    certifications: () => ({ name: "", issuer: "", date: "" }),
    achievements: () => "",
  };

  function inputField(labelText, value, onInput, multiline, placeholder) {
    const wrap = el("div", "field");
    const id = `section-field-${++fieldId}`;
    const label = el("label", "", labelText);
    label.htmlFor = id;
    const input = document.createElement(multiline ? "textarea" : "input");
    input.id = id;
    input.className = multiline ? "text-area-sm" : "text-input";
    if (!multiline) input.type = "text";
    input.value = value || "";
    if (placeholder) input.placeholder = placeholder;
    input.addEventListener("input", (event) => onInput(event.target.value));
    wrap.append(label, input);
    return wrap;
  }

  function actionBar(section, items, index, onChange) {
    const bar = el("div", "repeatable-actions");
    const up = button("", "ghost-btn btn-sm", () => {
      [items[index - 1], items[index]] = [items[index], items[index - 1]];
      onChange(false, { index: index - 1, role: "up" });
    }, "arrow-up");
    const down = button("", "ghost-btn btn-sm", () => {
      [items[index], items[index + 1]] = [items[index + 1], items[index]];
      onChange(false, { index: index + 1, role: "down" });
    }, "arrow-down");
    const del = button("Remove", "ghost-btn btn-sm danger-btn", () => {
      items.splice(index, 1);
      onChange(false, { index: Math.min(index, items.length - 1), role: "remove" });
    }, "trash");
    up.dataset.role = "up";
    down.dataset.role = "down";
    del.dataset.role = "remove";
    up.setAttribute("aria-label", `Move ${section} item ${index + 1} up`);
    down.setAttribute("aria-label", `Move ${section} item ${index + 1} down`);
    del.setAttribute("aria-label", `Remove ${section} item ${index + 1}`);
    up.disabled = index === 0;
    down.disabled = index === items.length - 1;
    bar.append(up, down, del);
    return bar;
  }

  function cardBody(section, items, item, index, onChange) {
    if (section === "achievements") {
      return [inputField("Achievement", item, (v) => { items[index] = v; onChange(true); })];
    }
    if (section === "education") {
      const grid = el("div", "grid-2");
      grid.append(
        inputField("Institution", item.institution, (v) => { item.institution = v; onChange(true); }),
        inputField("Degree (e.g. BS)", item.studyType, (v) => { item.studyType = v; onChange(true); }),
        inputField("Field of study", item.area, (v) => { item.area = v; onChange(true); }),
        inputField("Start date", item.startDate, (v) => { item.startDate = v; onChange(true); }, false, DATE_HINT),
        inputField("End date", item.endDate, (v) => { item.endDate = v; onChange(true); }, false, DATE_HINT)
      );
      return [grid];
    }
    if (section === "work") {
      const grid = el("div", "grid-2");
      grid.append(
        inputField("Role / title", item.position, (v) => { item.position = v; onChange(true); }),
        inputField("Company / organization", item.name, (v) => { item.name = v; onChange(true); }),
        inputField("Location", item.location, (v) => { item.location = v; onChange(true); }),
        inputField("Start date", item.startDate, (v) => { item.startDate = v; onChange(true); }, false, DATE_HINT),
        inputField("End date", item.endDate, (v) => { item.endDate = v; onChange(true); }, false, DATE_HINT)
      );
      const bullets = inputField(
        "Highlights (one per line)",
        (item.highlights || []).join("\n"),
        (v) => { item.highlights = v.split("\n").map((s) => s.trim()).filter(Boolean); onChange(true); },
        true
      );
      return [grid, bullets];
    }
    if (section === "projects") {
      return [
        inputField("Project name", item.name, (v) => { item.name = v; onChange(true); }),
        inputField("Description", item.description, (v) => { item.description = v; onChange(true); }),
        inputField(
          "Highlights (one per line)",
          (item.highlights || []).join("\n"),
          (v) => { item.highlights = v.split("\n").map((s) => s.trim()).filter(Boolean); onChange(true); },
          true
        ),
      ];
    }
    const grid = el("div", "grid-2");
    grid.append(
      inputField("Certification", item.name, (v) => { item.name = v; onChange(true); }),
      inputField("Issuer", item.issuer, (v) => { item.issuer = v; onChange(true); }),
      inputField("Date", item.date, (v) => { item.date = v; onChange(true); }, false, "YYYY-MM")
    );
    return [grid];
  }

  function renderSectionList(containerId, section, items, onChange, focusHint) {
    const root = $(containerId);
    if (!root) return;
    if (!items || !items.length) {
      root.replaceChildren(el("p", "empty-hint", "No entries yet. Click Add to create one."));
      if (focusHint && focusHint.role === "remove") {
        const addBtn = document.querySelector(`[data-add="${section}"]`);
        if (addBtn) addBtn.focus({ preventScroll: true });
      }
      return;
    }
    const cards = items.map((item, index) => {
      const card = el("div", "repeatable-card");
      card.append(actionBar(section, items, index, onChange), ...cardBody(section, items, item, index, onChange));
      return card;
    });
    root.replaceChildren(...cards);
    if (!focusHint || !cards.length) return;
    if (focusHint.last) {
      const firstInput = cards[cards.length - 1].querySelector("input, textarea");
      if (firstInput) firstInput.focus();
      return;
    }
    const targetCard = cards[Math.max(0, Math.min(focusHint.index ?? 0, cards.length - 1))];
    const preferred = targetCard.querySelector(`button[data-role="${focusHint.role}"]:not(:disabled)`);
    const fallback = targetCard.querySelector("button:not(:disabled)");
    (preferred || fallback)?.focus({ preventScroll: true });
  }

  return { DEFAULTS, renderSectionList };
})();
