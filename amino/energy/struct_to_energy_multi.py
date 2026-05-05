import argparse
import io
import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from pathlib import Path

import numpy as np
import torch
from openmm import Vec3
from openmm.app import Element, ForceField, PDBFile, Topology
from tqdm import tqdm

from amino.data.datasets import SidechainDataset
from amino.energy.energy import pdb_to_energy
from amino.visualize.energy_dist import plot_energy_dist

# Worker-process global variables
_worker_globals = {
    "forcefield": ForceField("charmm36.xml"),
    "amino_acid": None,
    "atom_names": None,
    "platform": "CPU",
}


class CoordinateDataset:
    """
    Minimal dataset wrapper for direct coordinate tensors such as peptide backbones.
    """

    def __init__(self, positions, atom_order, amino_acid="GLY"):
        self.sidechain_positions = positions
        self.atom_order = atom_order
        self.amino_acid = amino_acid

    def __len__(self):
        return self.sidechain_positions.shape[0]


def init_worker(atom_names, amino_acid):
    """Initialize worker process with shared read-only resources"""
    if atom_names is not None:
        _worker_globals["elements"] = [
            Element.getBySymbol(name[0]) for name in atom_names
        ]
        _worker_globals["atom_names"] = atom_names
    if amino_acid is not None:
        _worker_globals["amino_acid"] = amino_acid


def build_topology(coord):
    coord = coord.numpy() if hasattr(coord, "numpy") else coord
    # Rebuild topology using worker globals
    topology = Topology()
    chain = topology.addChain()

    for i, (name, elem) in enumerate(
        zip(_worker_globals["atom_names"], _worker_globals["elements"])
    ):
        if (_worker_globals["amino_acid"] == "GLY" and i % 4 == 0) or i == 0:
            residue = topology.addResidue(_worker_globals["amino_acid"], chain)
        topology.addAtom(name, elem, residue)

    positions = [Vec3(*pos) for pos in coord]
    return topology, positions


def process_single_arg(arg):
    """Process one coordinate set with preserved index"""
    idx, coord, minimize_steps = arg
    file = False
    if type(coord) == str:
        file = True
    try:
        if not file:
            topology, positions = build_topology(coord)
            # PDB processing
            with io.StringIO() as pdb_io:
                PDBFile.writeFile(topology, positions, pdb_io)
                pdb_io.seek(0)
                energy = pdb_to_energy(
                    pdbfile=pdb_io,
                    forcefield=_worker_globals["forcefield"],
                    platform=_worker_globals["platform"],
                    minimize_steps=minimize_steps,
                    # write=[f"pdbs/backbones/", f"{idx}"],
                )
        else:
            energy = pdb_to_energy(
                pdbfile=coord,
                forcefield=_worker_globals["forcefield"],
                platform=_worker_globals["platform"],
                minimize_steps=minimize_steps,
                # write=[f"pdbs/weird_energy/{idx}", f"{ minimize_steps}"],
            )
        return idx, energy

    except Exception as e:
        print(f"Error processing index {idx}: {str(e)}")
        return idx, float("inf")


def process_chunks(args, queue, worker_id):
    chunk_results = []
    for arg in args:
        result = process_single_arg(arg)
        chunk_results.append(result)
        queue.put(("progress", worker_id))
    queue.put(("done", worker_id))
    return chunk_results


def calculate_energy(
    dataset, idxs=None, max_workers=None, minimize_steps=0, files=False
):
    """
    Main function with index-preserving parallel processing, returns energy given by order in idxs
    meaning if idxs is unsorted resutling energy is also unsorted

    """

    if not files:
        if idxs is None:
            idxs = list(range(len(dataset)))
        atom_names = dataset.atom_order
        args = [
            (i, dataset.sidechain_positions[idx].numpy(), minimize_steps)
            for i, idx in enumerate(idxs)
        ]
    else:
        assert idxs is None, "If working with files idxs should be none"
        args = [(i, f, minimize_steps) for i, f in enumerate(dataset)]

    num_workers = max_workers if max_workers is not None else os.cpu_count()
    num_chunks = min(num_workers, len(args))
    chunks = np.array_split(np.asarray(args, dtype="object"), num_chunks)
    chunks = [chunk.tolist() for chunk in chunks]  # Convert numpy chunks to lists
    print(f"Using: {num_workers} processes")
    with Manager() as manager:
        queue = manager.Queue()
        with tqdm(total=len(args), desc="Total progress") as main_pbar:
            # Start progress listener thread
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
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=init_worker,
                initargs=(
                    (atom_names, dataset.amino_acid) if not files else (None, None)
                ),
            ) as executor:
                futures = [
                    executor.submit(process_chunks, chunk, queue, worker_id)
                    for worker_id, chunk in enumerate(chunks)
                ]
                results = []
                for future in as_completed(futures):
                    results.extend(future.result())

            # Cleanup
            listener.join()

    # Reorder results by original index
    results.sort(key=lambda x: x[0])
    energy = [energy for _, energy in results]
    energy_dict = {}
    for key in energy[0]:
        energy_dict[key] = []
        for d in energy:
            if type(d) is not dict:
                energy_dict[key].append(torch.inf)
            else:
                energy_dict[key].append(d[key])
    return energy_dict


def load_coordinate_dataset(data_path, amino_acid="GLY"):
    """
    Load either a SidechainDataset-style directory or a direct tensor file.
    """
    if os.path.isdir(data_path):
        return SidechainDataset(amino_acid, data_path, fixed_O=(amino_acid != "GLY"))

    positions = torch.load(data_path, weights_only=True).cpu()
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(
            f"Expected coordinate tensor of shape [N, A, 3], got {tuple(positions.shape)}"
        )

    if amino_acid == "GLY":
        if positions.shape[1] % 4 != 0:
            raise ValueError(
                "Backbone tensors must contain 4 atoms per residue in N, CA, C, O order"
            )
        num_residues = positions.shape[1] // 4
        atom_order = ["N", "CA", "C", "O"] * num_residues
    else:
        raise ValueError(
            "Direct tensor loading currently supports backbone-style GLY datasets only"
        )

    return CoordinateDataset(positions=positions, atom_order=atom_order, amino_acid=amino_acid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run kmeans_energy for given amino acids."
    )

    # Add arguments
    parser.add_argument(
        "--amino_idx", type=int, default=-1, help="Index of amino to proces"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/synth/data",
        help="Directory with <AMINO>.pt files or a direct coordinate tensor file",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output file to save (key_to_col, energy_tensor)",
    )
    parser.add_argument(
        "--amino_acid",
        type=str,
        default=None,
        help="Amino acid / residue label. Use GLY for peptide backbone tensors.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help="Number of worker processes",
    )
    parser.add_argument(
        "--minimize_steps",
        type=int,
        default=0,
        help="OpenMM energy minimization steps before evaluating energies",
    )

    # Parse arguments
    args = parser.parse_args()

    # Keep the original amino-index path for sidechain datasets, but allow
    # direct backbone tensor files such as dataset/backbone_tensors/peptides_len9.pt.
    if args.amino_acid is not None:
        amino = args.amino_acid.upper()
    else:
        amino_idx = args.amino_idx
        aminos = ["ARG", "LYS", "MET", "GLU", "GLN", "GLY"]
        amino = aminos[amino_idx]

    print(amino)

    dataset = load_coordinate_dataset(args.data_path, amino_acid=amino)
    energies = calculate_energy(
        dataset,
        max_workers=args.max_workers,
        minimize_steps=args.minimize_steps,
    )
    tensor = torch.tensor(list(energies.values()), dtype=torch.float32).T
    key_to_col = {key: idx for idx, key in enumerate(energies.keys())}
    if args.output_path is None:
        output_path = f"dataset/synth/energy/{amino}.pt"
    else:
        output_path = args.output_path

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save((key_to_col, tensor), output_path)

    labels = [None]
    fig = plot_energy_dist(key_to_col, [tensor], labels, iqr=True)
    title_stem = Path(args.data_path).stem
    fig.suptitle(f"{amino} Energy Distribution {title_stem}", fontsize=14)
    results_path = Path("results") / "energy"
    results_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_path / f"energy_dist_{title_stem}.pdf", bbox_inches="tight")
