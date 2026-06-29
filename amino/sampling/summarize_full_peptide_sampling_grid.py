import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np


ENERGY_TERMS = ["LJForce", "CoulombForce", "PeriodicTorsionForce"]
RUN_PATTERN = re.compile(r"lr(?P<lr>[^_]+)_steps(?P<steps>\d+)$")


def finite_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def summarize_run(dataset, run_dir):
    match = RUN_PATTERN.match(run_dir.name)
    if match is None:
        return None

    summary_path = run_dir / "summary.tsv"
    if not summary_path.exists():
        return None

    with summary_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    valid_rows = [row for row in rows if row.get("valid") == "True"]
    result = {
        "dataset": dataset,
        "lr": float(match.group("lr")),
        "steps": int(match.group("steps")),
        "total_generated": len(rows),
        "num_valid": len(valid_rows),
        "num_discarded": sum(row.get("valid") != "True" for row in rows),
        "num_bonded_clashes": sum(
            int(row.get("has_bonded_clash", 0)) for row in rows
        ),
        "num_unbonded_clashes": sum(
            int(row.get("has_unbonded_clash", 0)) for row in rows
        ),
        "bonded_violations": sum(
            int(row.get("bonded_violations", 0)) for row in rows
        ),
        "unbonded_violations": sum(
            int(row.get("unbonded_violations", 0)) for row in rows
        ),
    }
    total = max(1, result["total_generated"])
    result["valid_percent"] = 100.0 * result["num_valid"] / total
    result["discard_percent"] = 100.0 * result["num_discarded"] / total

    for term in ENERGY_TERMS:
        absolute_errors = []
        for row in valid_rows:
            predicted = finite_float(row.get(f"pred_{term}"))
            openmm = finite_float(row.get(f"openmm_{term}"))
            if predicted is not None and openmm is not None:
                absolute_errors.append(abs(predicted - openmm))

        result[f"{term}_count"] = len(absolute_errors)
        if absolute_errors:
            result[f"{term}_mae"] = float(np.mean(absolute_errors))
            result[f"{term}_abs_error_std"] = float(
                np.std(absolute_errors, ddof=1)
            ) if len(absolute_errors) > 1 else 0.0
        else:
            result[f"{term}_mae"] = math.nan
            result[f"{term}_abs_error_std"] = math.nan

    return result


def main(args):
    root = Path(args.root)
    results = []
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for run_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            result = summarize_run(dataset_dir.name, run_dir)
            if result is not None:
                results.append(result)

    results.sort(key=lambda row: (row["dataset"], row["lr"], row["steps"]))
    if not results:
        raise ValueError(f"No completed sampling summaries found under {root}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(results)

    print(f"Wrote {len(results)} configurations to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Summarize validity, clash counts, and predicted-vs-OpenMM energy "
            "MAEs for the full-peptide sampling grid."
        )
    )
    parser.add_argument(
        "--root",
        default="pdbs/low_energy/full_peptide_cv_best_sampling",
    )
    parser.add_argument(
        "--output",
        default=(
            "pdbs/low_energy/full_peptide_cv_best_sampling/"
            "sampling_grid_summary.tsv"
        ),
    )
    main(parser.parse_args())
