

---

## 1. Mandatory Planning & Approval Gate
- **No Direct Edits Without a Plan:** Nothing should be implemented or modified directly without first presenting a plan and verifying it against these standards.
- **Change-Plan Specification:** Whenever a correction, addition, or refactor is requested, first produce a plan that explicitly lists:
  1. **Exact files and line ranges** that will be created, modified, or removed.
  2. **How each file/line is affected** (what changes and why).
  3. **Expected impact** — how the change improves (or does not improve) correctness, modularity, maintainability, or compliance with these rules.
- **Standards Check:** Every planned step must be checked against the engineering, ML/MLOps, and assignment requirements before execution.

---

## 2. Software Engineering, ML & MLOps Principles
- **No Over-Engineering:** Keep solutions clean, practical, and proportional to the problem. Avoid unnecessary abstractions, frameworks, or premature complexity.
- **Single Source of Truth (SSOT):** Configuration, paths, constants, hyperparameters, and schemas must live in one authoritative place—never duplicated across scripts or notebooks.
- **Modularity & DRY (Don't Repeat Yourself):** Break logic into small, single-purpose, reusable functions/modules. Extract shared logic instead of duplicating code.
- **Consistency:** Follow uniform naming conventions, directory layouts, formatting, and interfaces across the entire repository.
- **No Dead Code or Bloat:** Remove unused variables, imports, functions, files, or experimental leftovers immediately.
- **Industry-Standard Project Structure:** Maintain a clean, standard Python/ML project layout (e.g., `src/`, `configs/`, `data/`, `notebooks/`, `tests/`, `reports/`, `docs/`).

---

## 3. Comments & Docstrings & file sizes
- **Clean Comments & Docstrings:** Every public module, class, and function must have a clear, concise docstring. Inline comments should explain *why* something non-obvious is done, not *what* the code literally says.
- **No Historical References:** Never include historical notes, changelogs, "previously this was...", "updated from...", or past-tense/version-history remarks in comments or docstrings. Describe only the current behaviour and purpose.
- **file sizes:** individual files should be kept about 300 lines of code (LOC) where possible. If a file exceeds this, consider splitting it into smaller modules or classes.
---

## 4. Environment & Dependency Management
- **Dual Requirements Files:** Both `requirements.txt` (direct, clean top-level dependencies) and `requirements.lock.txt` (exact pinned environment lockfile) must be maintained and kept in sync at all times.
- **Zero Unused Libraries:** Any library or package that is not actively used by the project must be uninstalled from the virtual environment and removed from both `requirements.txt` and `requirements.lock.txt`.
- **Reproducibility:** Use fixed random seeds, deterministic splits, and documented environment setup so results are reproducible end-to-end.
