"""Hemoglobin for the home page picture, from the measured structure PDB 4HHB (Fermi and others, 1984).

Writes web/public/data/hemoglobin.json: for each of the four chains, the alpha carbons, the direction
of each peptide's oxygen (which way the ribbon faces) and which residues are in a helix, then the four hemes.
Positions are centred, turned so the molecule's two-fold axis points up, and scaled so the farthest point is 1.
"""

import gzip
import json
import shlex
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://pdbsnapshots.s3.us-west-2.amazonaws.com/20240101/pub/pdb/data/structures/divided/mmCIF/hh/4hhb.cif.gz"
OUT = Path(__file__).resolve().parents[1] / "web/public/data/hemoglobin.json"


def table(text: str, name: str) -> list[dict]:
    """One mmCIF loop as a list of rows."""
    block = next(b for b in text.split("\n# \n") if f"\n_{name}." in f"\n{b}" and "loop_" in b)
    lines = block.splitlines()
    keys = [x.strip().split(".")[1] for x in lines if x.startswith(f"_{name}.")]
    words = [w for x in lines if x and not x.startswith(("_", "loop_", "#")) for w in shlex.split(x, posix=True)]
    return [dict(zip(keys, words[i : i + len(keys)])) for i in range(0, len(words), len(keys))]


def superpose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation that best turns a onto b (Kabsch)."""
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def main() -> None:
    text = gzip.decompress(urllib.request.urlopen(URL, timeout=60).read()).decode()
    atoms = table(text, "atom_site")
    place = lambda a: [float(a["Cartn_x"]), float(a["Cartn_y"]), float(a["Cartn_z"])]
    helix = {
        (h["beg_auth_asym_id"], i)
        for h in table(text, "struct_conf") if h["conf_type_id"].startswith("HELX")
        for i in range(int(h["beg_auth_seq_id"]), int(h["end_auth_seq_id"]) + 1)
    }
    chains, hemes = [], []
    for c in "ABCD":
        protein = [a for a in atoms if a["auth_asym_id"] == c and a["group_PDB"] == "ATOM"]
        ca = {int(a["auth_seq_id"]): place(a) for a in protein if a["label_atom_id"] == "CA"}
        o = {int(a["auth_seq_id"]): place(a) for a in protein if a["label_atom_id"] == "O"}
        car = {int(a["auth_seq_id"]): place(a) for a in protein if a["label_atom_id"] == "C"}
        ids = sorted(ca)
        chains.append((np.array([ca[i] for i in ids]), np.array([np.subtract(o[i], car[i]) for i in ids]), [int((c, i) in helix) for i in ids]))
        hem = [a for a in atoms if a["auth_asym_id"] == c and a["label_comp_id"] == "HEM"]
        hemes.append((np.array([place(a) for a in hem]), [a["type_symbol"] for a in hem]))

    centre = np.concatenate([c[0] for c in chains]).mean(0)
    # A onto C and B onto D is a half turn about the two-fold axis.
    turn = superpose(np.concatenate([chains[0][0], chains[1][0], chains[2][0], chains[3][0]]), np.concatenate([chains[2][0], chains[3][0], chains[0][0], chains[1][0]]))
    values, vectors = np.linalg.eig(turn)
    up = np.real(vectors[:, np.argmin(abs(values - 1))])
    side = np.cross(up, [1.0, 0, 0]); side /= np.linalg.norm(side)
    frame = np.array([side, up, np.cross(side, up)])
    move = lambda p: (p - centre) @ frame.T
    size = max(np.linalg.norm(move(c[0]), axis=1).max() for c in chains)

    short = lambda p, k=4: np.round(p, k).ravel().tolist()
    out = {"source": "PDB 4HHB", "angstrom": round(1 / size, 6), "chains": [], "hemes": []}
    for ca, oxygen, coil in chains:
        out["chains"].append({"ca": short(move(ca) / size), "o": short(oxygen @ frame.T / np.linalg.norm(oxygen, axis=1, keepdims=True), 2), "helix": "".join(map(str, coil))})
    for xyz, kind in hemes:
        gap = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        bonds = [[i, j] for i in range(len(xyz)) for j in range(i) if gap[i, j] < (2.3 if "FE" in (kind[i], kind[j]) else 1.95)]
        group = list(range(len(xyz)))  # a heme is one molecule, so join any part a long measured bond left apart
        merge = lambda i, j: [group[j] if g == group[i] else g for g in group]
        for i, j in bonds:
            group = merge(i, j)
        while len(set(group)) > 1:
            apart = np.where(np.not_equal.outer(group, group), gap, np.inf)
            i, j = map(int, np.unravel_index(apart.argmin(), gap.shape))
            bonds.append([i, j])
            group = merge(i, j)
        out["hemes"].append({"xyz": short(move(xyz) / size), "iron": kind.index("FE"), "bonds": bonds})
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB,", [len(c[0]) for c in chains], "residues,", f"{size:.1f} angstrom radius, helix share {np.mean([h for c in chains for h in c[2]]):.2f}, turn {np.degrees(np.arccos((np.trace(turn) - 1) / 2)):.1f} degrees")
    print("extent", [np.round(np.ptp(np.concatenate([move(c[0]) for c in chains]), axis=0) / size, 2)], [len(h["bonds"]) for h in out["hemes"]])


if __name__ == "__main__":
    main()
