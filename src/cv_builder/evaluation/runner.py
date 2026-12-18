"""Run the LLM rewrite over the evaluation sample and report metrics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from cv_builder.config import load_config, resolve_path
from cv_builder.evaluation.metrics import aggregate_metrics, evaluate_prediction
from cv_builder.evaluation.sample import load_sample
from cv_builder.llm.base import LLMProvider
from cv_builder.llm.cache import ResponseCache
from cv_builder.llm.factory import build_provider
from cv_builder.llm.pipeline import build_cv


def run_evaluation(
    provider_name: str | None = None,
    limit: int | None = None,
    use_cache: bool = True,
    config: dict[str, Any] | None = None,
    provider: LLMProvider | None = None,
) -> dict[str, Any]:
    """Rewrite every evaluation sample and write aggregate metrics and predictions."""
    cfg = config or load_config()
    rows = load_sample(cfg)
    if limit:
        rows = rows[:limit]
    if provider is None:
        provider = build_provider(cfg, provider_name)
    cache = ResponseCache(
        resolve_path(str(cfg.get("llm", {}).get("cache_dir", ".cache/llm"))),
        enabled=use_cache,
    )

    predictions: list[dict[str, Any]] = []
    metric_records: list[dict[str, Any]] = []
    errors = 0
    fallback_records = 0
    latencies: list[float] = []

    for row in rows:
        started = time.perf_counter()
        try:
            result = build_cv(
                str(row["text"]),
                provider=provider,
                config=cfg,
                cache=cache,
            )
        except Exception as error:  # noqa: BLE001 - evaluation must record failures
            errors += 1
            predictions.append({"id": row["id"], "error": str(error)})
            continue
        latency = time.perf_counter() - started
        latencies.append(latency)
        metrics = evaluate_prediction(str(row["text"]), result.cv)
        metric_records.append(metrics)
        if result.fallbacks:
            fallback_records += 1
        predictions.append(
            {
                "id": row["id"],
                "metrics": metrics,
                "warnings": result.warnings,
                "fallbacks": result.fallbacks,
                "latency_sec": round(latency, 3),
                "cached_calls": result.cache_hits,
            }
        )

    report = aggregate_metrics(metric_records)
    report.update(
        {
            "records": len(rows),
            "successful_records": len(metric_records),
            "errors": errors,
            "error_rate": errors / len(rows) if rows else 0.0,
            "fallback_rate": (
                fallback_records / len(metric_records) if metric_records else 0.0
            ),
            "mean_latency_sec": (
                round(sum(latencies) / len(latencies), 3) if latencies else 0.0
            ),
            "provider": provider.name,
            "model": provider.model,
        }
    )
    _write_outputs(cfg, report, predictions)
    return report


def _write_outputs(
    config: dict[str, Any],
    report: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> None:
    reports_dir = resolve_path(str(config["paths"]["reports_dir"]))
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eval_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with open(reports_dir / "eval_predictions.jsonl", "w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Run evaluation from the command line and fail on an excessive error rate."""
    parser = argparse.ArgumentParser(description="Evaluate the CV rewrite pipeline.")
    parser.add_argument("--provider", choices=["gemini", "openrouter"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = load_config()
    report = run_evaluation(
        provider_name=args.provider,
        limit=args.limit,
        use_cache=not args.no_cache,
        config=config,
    )
    print(f"Provider: {report['provider']} ({report['model']})")
    print(f"Schema-valid rate: {report['schema_valid_rate']:.3f}")
    print(f"Numeric recall: {report['numeric_recall']:.3f}")
    print(f"Invented-number rate: {report['invented_number_rate']:.3f}")
    print(f"Contact preservation: {report['contact_preservation_rate']:.3f}")
    print(f"Section coverage: {report['section_coverage']:.3f}")
    print(f"Summary compliance: {report['summary_compliance_rate']:.3f}")
    print(f"Error rate: {report['error_rate']:.3f}")
    threshold = float(config.get("eval", {}).get("max_error_rate", 0.2))
    if report["error_rate"] > threshold:
        print(f"Error rate exceeds the configured threshold of {threshold:.2f}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
