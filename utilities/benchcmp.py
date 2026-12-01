#!/usr/bin/env python3
"""Compare benchmark metrics from a run log against benchspec.yml."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Optional

import yaml


def read_text(path: str) -> str:
    return Path(path).read_text(errors="replace")


def parse_number(line: str, key: str) -> Optional[float]:
    match = re.search(
        rf"{re.escape(key)}\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)",
        line,
    )
    return float(match.group(1)) if match else None


def result_row(metric: str, role: str, value: float, *, step: int = 0, **extra):
    row = {
        "metric": metric,
        "role": role,
        "step": int(step or 0),
        "value": float(value),
    }
    row.update({k: v for k, v in extra.items() if v is not None})
    return row


def parse_samples(log: str, metric: dict) -> list[dict]:
    rows = []

    for line in log.splitlines():
        if metric["lines"] not in line:
            continue

        value = parse_number(line, metric["value"])
        if value is None:
            continue
        if not math.isfinite(value):
            raise ValueError(f"non-finite sample for metric {metric['value']!r}")

        step = 0
        if metric.get("step"):
            parsed_step = parse_number(line, metric["step"])
            step = int(parsed_step) if parsed_step is not None else 0

        rows.append({"step": step, "value": value})

    return rows


def baseline_for(metric: dict, workload: str) -> Optional[float]:
    if metric.get("baseline") is not None:
        return float(metric["baseline"])

    key = workload.replace("-", "_").replace(".", "_")
    baselines = metric.get("baselines") or {}
    baseline = baselines.get(key)

    if baseline is None:
        return None

    return float(baseline)


def aggregate(values: list[float], metric: dict) -> float:
    values = values[int(metric.get("skip_first", 0)) :]

    if not values:
        raise ValueError("no values available for aggregation")

    op = metric["op"]
    if op == "median":
        return float(statistics.median(values))
    if op == "mean":
        return float(statistics.mean(values))
    if op == "min":
        return float(min(values))
    if op == "max":
        return float(max(values))

    raise ValueError(f"unknown aggregate op: {op}")


def regression_percent(value: float, baseline: float) -> float:
    if baseline == 0:
        raise ValueError("baseline must be non-zero")
    return abs((value - baseline) / baseline) * 100.0


def is_regression(value: float, baseline: float, better: str) -> bool:
    if better == "lower":
        return value > baseline
    if better == "higher":
        return value < baseline
    raise ValueError(f"unknown direction: {better}")


def better_from_chain(spec: dict, from_name: str) -> Optional[str]:
    name = from_name
    seen = set()

    while name and name not in seen:
        seen.add(name)
        metric = spec["metrics"][name]

        if metric.get("better"):
            return metric["better"]

        if metric["role"] == "sample":
            break

        name = metric.get("from")

    return None


def calculate_baseline(spec: dict, workload: str, references: list[str]) -> None:
    if len(references) != 3:
        raise ValueError("exactly three reference results are required")
    comparisons = [
        (name, metric) for name, metric in spec["metrics"].items()
        if metric["role"] == "comparison"
    ]
    if not comparisons:
        raise ValueError("no comparison metrics configured")
    reference_results = [json.loads(read_text(path)) for path in references]
    if any(result["cmp_code"] != 0 for result in reference_results):
        raise ValueError("reference metric extraction failed")
    # Validate every metric before changing the specification.
    updates = []
    for name, metric in comparisons:
        values = []
        for result in reference_results:
            matches = [
                row["value"] for row in result["results"]
                if row["metric"] == metric["from"]
            ]
            if len(matches) != 1 or not math.isfinite(matches[0]) or matches[0] <= 0:
                raise ValueError(f"invalid reference metric for {name!r}")
            values.append(matches[0])
        updates.append((metric, statistics.median(values)))
    key = workload.replace("-", "_").replace(".", "_")
    for metric, value in updates:
        if metric.get("baseline") is not None:
            metric["baseline"] = value
            continue
        if metric.get("baselines") is None:
            metric["baselines"] = {}
        metric["baselines"][key] = value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare benchmark log metrics against benchspec.yml"
    )
    parser.add_argument("--benchspec", required=True)
    parser.add_argument("--workload", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--log")
    mode.add_argument("--calculate-baseline", nargs=3, metavar="JSON")
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Emit sample and aggregate metrics without comparison metrics",
    )
    args = parser.parse_args()

    spec = yaml.safe_load(read_text(args.benchspec)) or {}
    if args.calculate_baseline:
        calculate_baseline(spec, args.workload, args.calculate_baseline)
        path = Path(args.benchspec)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(yaml.safe_dump(spec, sort_keys=False))
        temporary.replace(path)
        return 0
    log = read_text(args.log)

    values = {}
    results = []
    cmp_code = 0

    for name, metric in spec["metrics"].items():
        role = metric["role"]

        if role == "sample":
            rows = parse_samples(log, metric)
            values[name] = [row["value"] for row in rows]

            if not rows:
                raise ValueError(f"no samples found for metric {name!r}")

            for row in rows:
                results.append(
                    result_row(
                        name,
                        role,
                        row["value"],
                        step=row["step"],
                        better=metric.get("better"),
                    )
                )

        elif role == "aggregate":
            value = aggregate(values[metric["from"]], metric)
            values[name] = [value]

            better = metric.get("better") or better_from_chain(spec, metric["from"])
            results.append(result_row(name, role, value, better=better))

        elif role == "comparison":
            if args.skip_comparison:
                continue

            from_name = metric["from"]
            measured = values[from_name][-1]
            baseline = baseline_for(metric, args.workload)
            if baseline is None:
                raise ValueError(
                    f"missing baseline for comparison {name!r}, workload {args.workload!r}"
                )
            if not math.isfinite(baseline) or baseline <= 0:
                raise ValueError(f"invalid baseline for comparison {name!r}: {baseline}")
            better = metric.get("better") or better_from_chain(spec, from_name)

            if not better:
                raise ValueError(f"no better direction for comparison {name!r}")

            pct = regression_percent(measured, baseline)
            if is_regression(measured, baseline, better) and pct > float(
                metric["threshold"]
            ):
                cmp_code = 1

            values[name] = [pct]
            results.append(
                result_row(
                    name,
                    role,
                    pct,
                    better=better,
                    observed_value=measured,
                    baseline_value=baseline,
                    baseline_metric=from_name,
                    threshold_pct=float(metric["threshold"]),
                )
            )

        else:
            raise ValueError(f"unknown metric role: {role}")

    print(json.dumps({"cmp_code": cmp_code, "results": results}, indent=2))
    return cmp_code


if __name__ == "__main__":
    raise SystemExit(main())
