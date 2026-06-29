import argparse
import csv
import shutil
from pathlib import Path


DEFAULT_COMPONENTS = [
    "openmm_PeriodicTorsionForce",
    "openmm_LJForce",
    "openmm_CoulombForce",
]


def read_summary(summary_path):
    with open(summary_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


def score_row(row, components):
    return sum(float(row[name]) for name in components)


def main(args):
    sample_root = Path(args.sample_root)
    summary_path = sample_root / "summary.tsv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    rows = read_summary(summary_path)
    if not rows:
        raise ValueError(f"No rows found in summary file: {summary_path}")

    components = args.energy_components
    missing = [name for name in components if name not in rows[0]]
    if missing:
        raise KeyError(f"Missing requested energy columns in summary: {missing}")

    valid_rows = rows
    if "valid" in rows[0]:
        valid_rows = [row for row in rows if str(row["valid"]).lower() in ("1", "true")]
    ranked = sorted(valid_rows, key=lambda row: score_row(row, components))
    top_rows = ranked[: args.top_k]

    out_dir = sample_root / args.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking_path = out_dir / "ranking.tsv"
    with open(ranking_path, "w", encoding="utf-8", newline="") as handle:
        fieldnames = ["rank", "sample_idx", "score"]
        fieldnames.extend(components)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()

        for rank, row in enumerate(top_rows, start=1):
            sample_idx = int(row["sample_idx"])
            sample_dir = sample_root / f"sample_{sample_idx:03d}"
            src = sample_dir / "final.pdb"
            score = score_row(row, components)
            dst = out_dir / f"rank_{rank:02d}_sample_{sample_idx:03d}_score_{score:.3f}.pdb"
            shutil.copy2(src, dst)

            writer.writerow(
                {
                    "rank": rank,
                    "sample_idx": sample_idx,
                    "score": score,
                    **{name: row[name] for name in components},
                }
            )

    print(f"Wrote top-{args.top_k} lowest-energy peptide PDBs to {out_dir}")
    print(f"Ranking table written to {ranking_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Select the lowest-energy peptide PDBs from a sampled peptide run."
    )
    parser.add_argument("--sample_root", required=True, type=str)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--output_subdir", type=str, default="top5_openmm")
    parser.add_argument(
        "--energy_components",
        nargs="+",
        default=DEFAULT_COMPONENTS,
    )
    args = parser.parse_args()
    main(args)
