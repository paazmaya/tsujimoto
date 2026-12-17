#!/usr/bin/env python3
"""Compare Tsujimoto experiment summaries on an identical split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


def load_summaries(experiments_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(experiments_dir.glob("*/summary.json"))
    if not paths:
        raise FileNotFoundError(f"No experiment summaries found in {experiments_dir}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def compare(
    summaries: list[dict[str, Any]],
    baseline: str | None = None,
) -> list[dict[str, Any]]:
    fingerprints = {(item["dataset"], item["split_fingerprint"]) for item in summaries}
    if len(fingerprints) != 1:
        raise ValueError("Cannot compare runs from different datasets or split fingerprints")
    by_name = {
        item.get("run_name") or Path(item["config"]["results_dir"]).name: item for item in summaries
    }
    baseline_name = baseline or next(iter(by_name))
    if baseline_name not in by_name:
        raise ValueError(f"Unknown baseline run: {baseline_name}")
    reference = by_name[baseline_name]
    reference_metrics = reference["final_validation_metrics"]
    rows = []
    for summary in summaries:
        metrics = summary["final_validation_metrics"]
        prototype = (summary.get("prototype_validation_metrics") or {}).get("metrics", {})
        rows.append(
            {
                "run_name": summary.get("run_name") or "unnamed",
                "enhancements": ",".join(summary.get("enhancements", [])) or "baseline",
                "top_1": metrics["top_1_accuracy"],
                "top_1_delta": metrics["top_1_accuracy"] - reference_metrics["top_1_accuracy"],
                "top_5": metrics.get("top_5_accuracy", 0.0),
                "macro_recall": metrics.get("macro_recall", 0.0),
                "macro_f1": metrics.get("macro_f1", 0.0),
                "prototype_top_1": prototype.get("top_1_accuracy"),
                "prototype_macro_recall": prototype.get("macro_recall"),
                "parameters": summary.get("parameters", 0),
                "checkpoint_mb": summary.get("checkpoint_bytes", 0) / (1024 * 1024),
                "latency_ms": summary.get("inference_latency_ms", 0.0),
                "seal_macro_recall": summary.get("evaluation_profiles", {})
                .get("seal", {})
                .get("macro_recall"),
            }
        )
    return sorted(rows, key=lambda row: (-row["macro_recall"], -row["top_1"]))


def write_comparison(
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(rows, indent=2, default=str),
        encoding="utf-8",
    )
    if rows:
        with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def print_table(rows: list[dict[str, Any]]) -> None:
    headers = [
        "run_name",
        "enhancements",
        "top_1",
        "top_1_delta",
        "macro_f1",
        "seal_macro_recall",
        "latency_ms",
        "checkpoint_mb",
    ]
    widths = {
        header: max(
            len(header),
            *(len(_format(row.get(header, ""))) for row in rows),
        )
        for header in headers
    }
    sys.stdout.write("  ".join(header.ljust(widths[header]) for header in headers) + "\n")
    sys.stdout.write("  ".join("-" * widths[header] for header in headers) + "\n")
    for row in rows:
        sys.stdout.write(
            "  ".join(_format(row.get(header, "")).ljust(widths[header]) for header in headers)
            + "\n"
        )


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments_dir", type=Path)
    parser.add_argument("--baseline", help="Experiment run name used for deltas")
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiment_comparison"))
    return parser


def main() -> None:
    args = create_parser().parse_args()
    rows = compare(load_summaries(args.experiments_dir), args.baseline)
    write_comparison(rows, args.output_dir)
    print_table(rows)


if __name__ == "__main__":
    main()
