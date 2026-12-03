#!/usr/bin/env python3
"""Check numbered vasprun production-file joins from first/last ionic structures."""
import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def vector_array(parent, name):
    """Read a named VASP XML varray (such as basis or positions) as NumPy."""
    varray = parent.find(f".//varray[@name='{name}']")
    if varray is None:
        return None
    return np.asarray([[float(x) for x in v.text.split()] for v in varray.findall("v")])


def extract_ends(path):
    """Stream a production XML file and retain its first/last ionic snapshots.

    Returns both snapshots and the frame count. Only the ends are needed to
    decide whether adjacent files represent a continuous trajectory segment.
    """
    first = last = None
    nframes = 0
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "structure" and "name" not in elem.attrib:
            lattice = vector_array(elem, "basis")
            frac = vector_array(elem, "positions")
            if lattice is not None and frac is not None:
                snap = (frac, lattice)
                if first is None:
                    first = snap
                last = snap
                nframes += 1
            elem.clear()
        elif elem.tag == "calculation":
            elem.clear()
    if first is None:
        raise ValueError(f"No ionic structures found in {path}")
    return first, last, nframes


def natural_key(path):
    """Return a filename sort key that handles embedded numbers naturally."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def main():
    """Measure periodic RMS displacement at every neighboring file join."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trajectory_dir", type=Path)
    ap.add_argument("--pattern", default="vasprun_prod_*.xml")
    ap.add_argument("--rms-cutoff", type=float, default=0.1,
                    help="RMS displacement cutoff in Angstrom for a continuous join")
    ap.add_argument("--output", type=Path, default=Path("trajectory_join_check.csv"))
    args = ap.parse_args()
    files = sorted(args.trajectory_dir.glob(args.pattern), key=natural_key)
    if not files:
        raise SystemExit(f"No files match {args.trajectory_dir / args.pattern}")
    previous = None
    first_snapshots = []
    rows = []
    for i, path in enumerate(files, 1):
        first, last, nframes = extract_ends(path)
        first_snapshots.append(first)
        if previous is not None:
            old_frac, _ = previous
            new_frac, new_lattice = first
            # Minimum-image wrapping prevents boundary-crossing atoms from
            # appearing to move by an entire lattice vector.
            delta = new_frac - old_frac
            delta -= np.rint(delta)
            cart = delta @ new_lattice
            atom_disp = np.linalg.norm(cart, axis=1)
            rms = float(np.sqrt(np.mean(atom_disp ** 2)))
            max_disp = float(np.max(atom_disp))
            rows.append((files[i-2].name, path.name, rms, max_disp,
                         "continuous" if rms <= args.rms_cutoff else "break"))
        previous = last
        print(f"[{i}/{len(files)}] {path.name}: {nframes} ionic frames", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["previous_file", "next_file", "rms_displacement_A",
                    "max_atom_displacement_A", "classification"])
        w.writerows(rows)
    breaks = [r for r in rows if r[4] == "break"]
    print(f"Join checks: {len(rows)}; continuous: {len(rows)-len(breaks)}; breaks: {len(breaks)}")
    for r in breaks:
        print(f"Break: {r[0]} -> {r[1]}, RMS {r[2]:.3f} A, max {r[3]:.3f} A")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
