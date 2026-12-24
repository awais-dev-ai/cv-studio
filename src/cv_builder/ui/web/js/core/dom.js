/* Shared DOM helpers for all CV Studio web modules. */
window.DOM = (function () {
  function $(id) {
    return document.getElementById(id);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ICON_PATHS = {
    plus: '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>',
    close: '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
    "arrow-up": '<polyline points="18 15 12 9 6 15"/>',
    "arrow-down": '<polyline points="6 9 12 15 18 9"/>',
    "arrow-left": '<line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/>',
    "arrow-right": '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>',
    trash: '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "x-circle": '<circle cx="12" cy="12" r="9"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
  };

  function icon(name, className = "icon") {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", className);
    svg.innerHTML = ICON_PATHS[name] || "";
    return svg;
  }

  function button(label, className, onClick, iconName) {
    const node = el("button", className);
    node.type = "button";
    if (iconName) node.append(icon(iconName));
    if (label) node.append(document.createTextNode(label));
    node.addEventListener("click", onClick);
    return node;
  }

  function chips(root, items, emptyText, onClickItem) {
    if (!items || !items.length) {
      root.replaceChildren(emptyText ? el("span", "empty-hint", emptyText) : document.createTextNode(""));
      return;
    }
    root.replaceChildren(
      ...items.map((item) => {
        if (!onClickItem) return el("span", "chip", item);
        const chip = button(item, "chip chip-action", () => onClickItem(item), "plus");
        const svg = chip.querySelector("svg");
        if (svg) svg.setAttribute("class", "icon icon-sm");
        chip.title = `Add ${item} to your skills`;
        return chip;
      })
    );
  }

  function setError(element, message, action) {
    if (!element) return;
    if (!message) {
      element.replaceChildren();
      return;
    }
    const text = el("span", "", message);
    if (action) {
      element.replaceChildren(text, button(action.label, "ghost-btn btn-sm", action.onClick));
    } else {
      element.replaceChildren(text);
    }
  }

  async function copyText(text) {
    const value = String(text ?? "");
    const fallbackCopy = () => {
      const helper = document.createElement("textarea");
      helper.value = value;
      helper.setAttribute("readonly", "");
      helper.style.cssText = "position:fixed;top:-9999px;left:-9999px;opacity:0;";
      document.body.appendChild(helper);
      helper.focus({ preventScroll: true });
      helper.select();
      let ok = false;
      try {
        ok = document.execCommand("copy");
      } catch {
        ok = false;
      }
      helper.remove();
      return ok;
    };
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
      return fallbackCopy();
    }
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch {
      return fallbackCopy();
    }
  }

  return { $, el, icon, button, chips, setError, copyText };
})();
