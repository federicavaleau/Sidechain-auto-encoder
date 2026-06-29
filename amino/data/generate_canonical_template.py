import argparse
import zipfile
from collections import OrderedDict


AA_ORDER = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
]


def parse_residues(pdb_text):
    residues = []
    current_key = None
    current = None

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if len(line) < 54:
            continue

        altloc = line[16].strip()
        if altloc not in ("", "A"):
            continue

        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain_id = line[21].strip()
        resid = line[22:27].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        try:
            occupancy = float(line[54:60])
        except ValueError:
            occupancy = 0.0

        key = (chain_id, resid, resname)
        if key != current_key:
            if current is not None:
                residues.append(current)
            current_key = key
            current = {
                "resname": resname,
                "chain_id": chain_id,
                "resid": resid,
                "atoms": OrderedDict(),
                "occupancy": {},
            }

        prev_occ = current["occupancy"].get(atom_name, -1.0)
        if occupancy >= prev_occ:
            current["atoms"][atom_name] = (x, y, z)
            current["occupancy"][atom_name] = occupancy

    if current is not None:
        residues.append(current)
    return residues


def collect_first_occurrences(zip_path):
    found = {}
    sources = {}

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".pdb"):
                continue
            pdb_text = zf.read(member).decode("utf-8", errors="ignore")
            for residue in parse_residues(pdb_text):
                resname = residue["resname"]
                if resname in AA_ORDER and resname not in found:
                    found[resname] = residue
                    sources[resname] = member
            if all(resname in found for resname in AA_ORDER):
                break
    return found, sources


def write_template(output_path, residues, sources):
    serial = 1
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("REMARK Canonical residue template generated from dataset/pdb.zip\n")
        for idx, resname in enumerate(AA_ORDER, start=1):
            residue = residues[resname]
            handle.write(f"REMARK {resname} source {sources[resname]}\n")
            for atom_name, coord in residue["atoms"].items():
                x, y, z = coord
                element = atom_name[0]
                line = (
                    f"ATOM  {serial:5d} {atom_name:4s} "
                    f"{resname:3s} A"
                    f"{idx:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00  0.00          {element:>2s}\n"
                )
                handle.write(line)
                serial += 1
            handle.write("TER\n")
        handle.write("END\n")


def main(args):
    residues, sources = collect_first_occurrences(args.zip_path)
    missing = [resname for resname in AA_ORDER if resname not in residues]
    if missing:
        raise ValueError(f"Missing residue types in archive: {missing}")
    write_template(args.output_path, residues, sources)
    print(f"Wrote canonical template to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a canonical one-residue-per-type template from dataset/pdb.zip."
    )
    parser.add_argument("--zip_path", default="dataset/pdb.zip")
    parser.add_argument("--output_path", default="dataset/template_full_aa.pdb")
    args = parser.parse_args()
    main(args)
