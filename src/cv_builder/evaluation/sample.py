"""Create a deterministic sample of CVs for LLM pipeline evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cv_builder.config import ROOT_DIR, load_config, resolve_path


def create_sample(
    config: dict[str, Any] | None = None, size: int | None = None
) -> Path:
    """Write a deterministic evaluation sample from local example CVs."""
    cfg = config or load_config()
    eval_cfg = cfg.get("eval", {})
    sample_size = int(size or eval_cfg.get("sample_size", 12))
    examples_dir = ROOT_DIR / "data" / "examples"
    files = sorted(examples_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No example CV text files found in {examples_dir}.")
    target = resolve_path(str(cfg["paths"]["eval_sample"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for index, path in enumerate(files[:sample_size]):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                handle.write(json.dumps({"id": f"cv-{index:03d}", "text": text}) + "\n")
    return target


def load_sample(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load the evaluation sample, creating it when absent."""
    cfg = config or load_config()
    target = resolve_path(str(cfg["paths"]["eval_sample"]))
    if not target.exists():
        target = create_sample(cfg)
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    """Create the evaluation sample and report its path."""
    target = create_sample()
    print(f"Wrote evaluation sample to {target}")


if __name__ == "__main__":
    main()
