"""Registry of vendored CV themes."""

from __future__ import annotations

from dataclasses import dataclass

THEMES_DIR_NAME = "themes"


@dataclass(frozen=True)
class Theme:
    """A vendored theme with its layout family and print page size."""

    name: str
    label: str
    kind: str
    page_size: str = "A4"


THEMES: dict[str, Theme] = {
    "ats": Theme(name="ats", label="ATS Friendly", kind="single"),
    "modern": Theme(name="modern", label="Modern Sidebar", kind="sidebar"),
}


def get_theme(name: str) -> Theme:
    """Return a registered theme or raise a KeyError naming the valid options."""
    try:
        return THEMES[name]
    except KeyError as error:
        raise KeyError(
            f"Unknown theme '{name}'. Available themes: {', '.join(sorted(THEMES))}."
        ) from error


def list_themes() -> list[Theme]:
    """Return themes in display order."""
    return list(THEMES.values())
