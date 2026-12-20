"""Reproducible downloader for the Hugging Face resume-job-description-fit dataset."""

from __future__ import annotations

import concurrent.futures
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cv_builder.config import load_config, resolve_path

_REQUIRED_COLUMNS = {"resume_text", "job_description_text", "label"}
_FILES = {
    "train.parquet": "train.parquet",
    "test.parquet": "test.parquet",
}


def _resolve_url_and_size(url: str) -> tuple[str, int]:
    """Follow redirects over TLS 1.2 and return the effective URL and Content-Length."""
    output = subprocess.check_output(
        [
            "curl.exe", "-sS", "-I", "-L", "--tlsv1.2", "--tls-max", "1.2",
            "--http1.1", "-w", "\nFINAL_URL:%{url_effective}\n", url,
        ],
        text=True,
    )
    final_url = url
    total_size = 0
    for line in output.splitlines():
        if line.startswith("FINAL_URL:"):
            final_url = line.split("FINAL_URL:", 1)[1].strip()
        elif line.lower().startswith("content-length:"):
            total_size = int(line.split(":", 1)[1].strip())
    return final_url, total_size


def _download_chunked(url: str, dest: Path, chunk_size: int = 384 * 1024) -> None:
    """Download a file using resilient parallel HTTP Range chunks over TLS 1.2."""
    final_url, total = _resolve_url_and_size(url)
    if dest.exists() and total > 0 and dest.stat().st_size == total:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if total <= chunk_size:
        subprocess.check_call(
            ["curl.exe", "-sS", "-L", "--tlsv1.2", "--tls-max", "1.2", "--http1.1", "-o", str(dest), final_url]
        )
        return

    ranges = [(s, min(s + chunk_size - 1, total - 1)) for s in range(0, total, chunk_size)]
    part_dir = dest.parent / f".parts_{dest.name}"
    part_dir.mkdir(exist_ok=True)

    def _fetch_part(item: tuple[int, tuple[int, int]]) -> Path:
        idx, (start, end) = item
        expected = end - start + 1
        part = part_dir / f"{idx:05d}.part"
        if part.exists() and part.stat().st_size == expected:
            return part
        for attempt in range(8):
            result = subprocess.run(
                [
                    "curl.exe", "-sS", "--tlsv1.2", "--tls-max", "1.2", "--http1.1",
                    "--connect-timeout", "10", "--max-time", "25",
                    "-r", f"{start}-{end}", "-o", str(part), final_url,
                ],
                capture_output=True,
            )
            if result.returncode == 0 and part.exists() and part.stat().st_size == expected:
                return part
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading chunk {idx} ({start}-{end}) for {dest.name}.")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(_fetch_part, enumerate(ranges)))

    with dest.open("wb") as handle:
        for part in parts:
            handle.write(part.read_bytes())
    for part in parts:
        part.unlink(missing_ok=True)
    part_dir.rmdir()
    if dest.stat().st_size != total:
        raise RuntimeError(f"Size mismatch for {dest.name}: {dest.stat().st_size} != {total}.")


def _verify_parquet(path: Path) -> int:
    """Validate Parquet readability and required columns; return row count."""
    table = pq.read_table(path)
    missing = _REQUIRED_COLUMNS - set(table.column_names)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
    return table.num_rows


def download_dataset(config: dict[str, Any] | None = None) -> dict[str, int]:
    """Download and verify train.parquet and test.parquet into the configured ML data directory."""
    cfg = config or load_config()
    repo = str(cfg.get("ml", {}).get("dataset_repo", "cnamuangtoun/resume-job-description-fit"))
    data_dir = resolve_path(str(cfg.get("paths", {}).get("ml_data_dir", "data/ml")))
    data_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    base_url = f"https://huggingface.co/datasets/{repo}/resolve/main"
    for remote_name, local_name in _FILES.items():
        dest = data_dir / local_name
        if not dest.exists():
            _download_chunked(f"{base_url}/{remote_name}", dest)
        counts[local_name] = _verify_parquet(dest)
    return counts


def main() -> None:
    """CLI entry point to download and verify the Job Fit dataset."""
    counts = download_dataset()
    for name, rows in counts.items():
        print(f"Verified {name}: {rows:,} rows")


if __name__ == "__main__":
    main()
