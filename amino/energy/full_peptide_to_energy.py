import argparse
import io
import os
import threading
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from pathlib import Path

import numpy as np
import torch
from openmm.app import ForceField
from tqdm import tqdm

from amino.energy.energy import pdb_to_energy

_worker_globals = {
    "forcefield": ForceField("charmm36.xml"),
    "platform": "CPU",
}


def extract_chain_records(pdb_text, chain_id):
    records = []
    residue_ids = []
    sequence = []
    seen_residue = set()

    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM", "TER")):
            continue
        if len(line) <= 21:
            continue

        line_chain = line[21].strip()
        if line_chain != chain_id:
            continue

        records.append(line)
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 27:
            residue_key = (line[17:20].strip(), line[22:27])
            if residue_key not in seen_residue:
                seen_residue.add(residue_key)
                residue_ids.append(line[22:27])
                sequence.append(line[17:20].strip())

    return records, residue_ids, sequence


def build_chain_pdb(records):
    pdb_lines = [line if len(line) >= 80 else line.ljust(80) for line in records]
    if not pdb_lines or not pdb_lines[-1].startswith("TER"):
        pdb_lines.append("TER".ljust(80))
    pdb_lines.append("END".ljust(80))
    return "\n".join(pdb_lines) + "\n"


def list_matching_members(zip_path, chain_id, peptide_length):
    members = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".pdb"):
                continue
            pdb_text = zf.read(member).decode("utf-8", errors="ignore")
            records, residue_ids, sequence = extract_chain_records(pdb_text, chain_id)
            if len(records) == 0:
                continue
            if len(residue_ids) != peptide_length:
                continue
            members.append(
                {
                    "member": member,
                    "sequence_3": "-".join(sequence),
                    "sequence_len": len(residue_ids),
                    "pdb_text": build_chain_pdb(records),
                }
            )
    return members


def shard_items(items, shard_index, shard_count):
    if shard_count < 1:
        raise ValueError("shard_count must be at least 1")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")
    return items[shard_index::shard_count]


def process_single_arg(arg):
    idx, item, minimize_steps = arg
    try:
        energy = pdb_to_energy(
            pdbfile=io.StringIO(item["pdb_text"]),
            forcefield=_worker_globals["forcefield"],
            platform=_worker_globals["platform"],
            minimize_steps=minimize_steps,
        )
        return idx, energy, None
    except Exception as exc:
        return idx, None, str(exc)


def process_chunks(args, queue, worker_id):
    chunk_results = []
    for arg in args:
        chunk_results.append(process_single_arg(arg))
        queue.put(("progress", worker_id))
    queue.put(("done", worker_id))
    return chunk_results


def calculate_energy(items, max_workers=None, minimize_steps=0, platform="CPU"):
    if len(items) == 0:
        raise ValueError("No peptide entries matched the requested filter.")

    _worker_globals["platform"] = platform
    args = [(i, item, minimize_steps) for i, item in enumerate(items)]
    num_workers = max_workers if max_workers is not None else os.cpu_count()
    num_workers = max(1, min(num_workers, len(args)))
    chunks = np.array_split(np.asarray(args, dtype="object"), num_workers)
    chunks = [chunk.tolist() for chunk in chunks if len(chunk) > 0]

    print(f"Matched {len(items)} peptide structures")
    print(f"Using: {num_workers} processes")

    with Manager() as manager:
        queue = manager.Queue()
        with tqdm(total=len(args), desc="Total progress") as main_pbar:

            def listen_progress():
                active_workers = len(chunks)
                while active_workers > 0:
                    msg = queue.get()
                    if msg[0] == "progress":
                        main_pbar.update(1)
                    elif msg[0] == "done":
                        active_workers -= 1

            listener = threading.Thread(target=listen_progress)
            listener.start()
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(process_chunks, chunk, queue, worker_id)
                    for worker_id, chunk in enumerate(chunks)
                ]
                results = []
                for future in as_completed(futures):
                    results.extend(future.result())
            listener.join()

    results.sort(key=lambda x: x[0])
    successful = [result for result in results if result[1] is not None]
    if len(successful) == 0:
        raise RuntimeError("All peptide energy evaluations failed.")

    key_order = list(successful[0][1].keys())
    key_to_col = {key: idx for idx, key in enumerate(key_order)}
    energy_tensor = torch.full((len(results), len(key_order)), torch.inf, dtype=torch.float32)
    failures = []

    for idx, energy_dict, error in results:
        if energy_dict is None:
            failures.append((idx, error))
            continue
        energy_tensor[idx] = torch.tensor(
            [energy_dict[key] for key in key_order], dtype=torch.float32
        )

    return key_to_col, energy_tensor, failures


def write_metadata(items, failures, output_path):
    failure_map = {idx: error for idx, error in failures}
    meta_path = output_path.with_suffix(output_path.suffix + ".meta.tsv")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("index\tmember\tsequence_3\tstatus\terror\n")
        for idx, item in enumerate(items):
            status = "failed" if idx in failure_map else "ok"
            error = failure_map.get(idx, "")
            f.write(
                f"{idx}\t{item['member']}\t{item['sequence_3']}\t{status}\t{error}\n"
            )
    return meta_path


def main():
    parser = argparse.ArgumentParser(
        description="Calculate OpenMM energies for full peptide structures in a PDB zip."
    )
    parser.add_argument(
        "--zip_path",
        type=str,
        default="dataset/pdb.zip",
        help="Path to the zip archive containing full peptide PDB files.",
    )
    parser.add_argument(
        "--chain_id",
        type=str,
        default="P",
        help="Chain identifier for the peptide chain inside each PDB.",
    )
    parser.add_argument(
        "--peptide_length",
        type=int,
        default=9,
        help="Only process peptide chains with this residue count.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/full_peptides/energy/peptides_len9.pt",
        help="Output file to save (key_to_col, energy_tensor).",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--minimize_steps",
        type=int,
        default=0,
        help="OpenMM minimization steps before evaluating energies.",
    )
    parser.add_argument(
        "--platform",
        type=str,
        default="CPU",
        help="OpenMM platform name.",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="Index of this shard when splitting the matched peptides across array jobs.",
    )
    parser.add_argument(
        "--shard_count",
        type=int,
        default=1,
        help="Total number of shards when splitting the matched peptides across array jobs.",
    )
    args = parser.parse_args()

    items = list_matching_members(
        zip_path=args.zip_path,
        chain_id=args.chain_id,
        peptide_length=args.peptide_length,
    )
    items = shard_items(
        items=items,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    key_to_col, energy_tensor, failures = calculate_energy(
        items=items,
        max_workers=args.max_workers,
        minimize_steps=args.minimize_steps,
        platform=args.platform,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((key_to_col, energy_tensor), output_path)
    meta_path = write_metadata(items, failures, output_path)

    print(f"Saved energies to {output_path}")
    print(f"Saved metadata to {meta_path}")
    print(f"Failures: {len(failures)} / {len(items)}")


if __name__ == "__main__":
    main()
