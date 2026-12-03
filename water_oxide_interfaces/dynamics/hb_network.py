#!/usr/bin/env python3
"""Hydrogen-bond network analysis for VASP vasprun.xml trajectories.

Oxygen atoms are network nodes. A directed edge O_donor -> O_acceptor is
present in a frame when an O-H...O geometry passes the selected cutoffs.
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from pymatgen.io.vasp.outputs import Vasprun


def mic_vectors(delta_cart: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Minimum-image vectors. The bundled cell is orthorhombic; handle
    general cells by testing nearby translations around rounded fractional deltas.
    """
    # Convert Cartesian differences to fractional coordinates so periodic
    # lattice translations can be selected consistently.
    inv = np.linalg.inv(lattice)
    frac = delta_cart @ inv
    # Fast, exact minimum image for orthogonal simulation cells.
    if np.allclose(lattice @ lattice.T - np.diag(np.diag(lattice @ lattice.T)), 0.0,
                   atol=1e-8):
        return (frac - np.rint(frac)) @ lattice
    center = np.rint(frac)
    best = delta_cart - center @ lattice
    best2 = np.einsum("...i,...i->...", best, best)
    # Nearby image search makes this correct for the mildly skewed cells too.
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                shift = center + np.array([a, b, c])
                cand = delta_cart - shift @ lattice
                d2 = np.einsum("...i,...i->...", cand, cand)
                take = d2 < best2
                best = np.where(take[..., None], cand, best)
                best2 = np.minimum(d2, best2)
    return best


def frame_bonds(structure, h_cut: float, oo_cut: float, angle_cut: float):
    """Detect all directed donor-O -> acceptor-O bonds in one structure."""
    species = np.array([str(s) for s in structure.species])
    xyz = np.asarray(structure.cart_coords)
    lattice = np.asarray(structure.lattice.matrix)
    oi = np.flatnonzero(species == "O")
    hi = np.flatnonzero(species == "H")
    oxy = xyz[oi]
    hyd = xyz[hi]
    # Covalent donor assignment: every H is assigned to its nearest O if close.
    ohv = mic_vectors(hyd[:, None, :] - oxy[None, :, :], lattice)
    ohd = np.linalg.norm(ohv, axis=2)
    nearest = np.argmin(ohd, axis=1)
    donor_oxy = oxy[nearest]
    donor_atoms = oi[nearest]
    # Evaluate all H-to-acceptor geometries in arrays rather than looping over
    # every hydrogen; this matters for the 100,000-frame combined analysis.
    d_to_a = mic_vectors(oxy[None, :, :] - donor_oxy[:, None, :], lattice)
    h_to_a = mic_vectors(oxy[None, :, :] - hyd[:, None, :], lattice)
    h_to_d = mic_vectors(donor_oxy - hyd, lattice)
    oo = np.linalg.norm(d_to_a, axis=2)
    ha = np.linalg.norm(h_to_a, axis=2)
    denom = np.linalg.norm(h_to_d, axis=1)[:, None] * ha
    cosang = np.divide(np.sum(h_to_d[:, None, :] * h_to_a, axis=2), denom,
                       out=np.ones_like(ha), where=denom > 0)
    angle = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    valid = ((ohd[np.arange(len(hi)), nearest] <= h_cut)[:, None]
             & (oo <= oo_cut) & (angle >= angle_cut)
             & (oi[None, :] != donor_atoms[:, None]))
    h_idx, acceptor_idx = np.where(valid)
    bonds = set(zip(donor_atoms[h_idx].astype(int), oi[acceptor_idx].astype(int)))
    return oi, bonds


def oxygen_metadata(structure, oxygen_ids):
    """Classify oxygen nodes and record their z positions for plotting/export."""
    species = np.array([str(s) for s in structure.species])
    xyz = np.asarray(structure.cart_coords)
    lattice = np.asarray(structure.lattice.matrix)
    h_ids = np.flatnonzero(species == "H")
    si_ids = np.flatnonzero(species == "Si")
    records = {}
    for atom_id in oxygen_ids:
        pos = xyz[atom_id]
        h_count = int(np.count_nonzero(np.linalg.norm(
            mic_vectors(xyz[h_ids] - pos, lattice), axis=1) <= 1.25))
        si_count = int(np.count_nonzero(np.linalg.norm(
            mic_vectors(xyz[si_ids] - pos, lattice), axis=1) <= 2.0))
        if h_count >= 2 and si_count == 0:
            group = "water"
        elif h_count >= 1 or si_count < 2:
            group = "surface oxide"
        else:
            group = "bulk oxide"
        records[int(atom_id)] = {
            "z_A": float(pos[2]), "oxygen_class": group,
            "H_neighbors": h_count, "Si_neighbors": si_count,
        }
    return records


def draw_z_network(graph, metadata, path, min_occupancy, frame_count):
    """Draw an aggregate network with z-height and color-coded oxygen classes."""
    colors = {"bulk oxide": "#3b82a0", "surface oxide": "#e89b3c",
              "water": "#55a868"}
    layout = {}
    for atom_id in graph.nodes:
        # Keep every oxygen in the same narrow column; z remains the vertical
        # coordinate and labels distinguish sites at similar heights.
        dx = (((atom_id * 37) % 101) / 100 - 0.5) * 0.8
        layout[atom_id] = (dx, metadata[atom_id]["z_A"])

    fig, ax = plt.subplots(figsize=(12, 14))
    edges = [(u, v) for u, v, d in graph.edges(data=True)
             if float(d["occupancy"]) >= min_occupancy]
    if edges:
        nx.draw_networkx_edges(
            graph, layout, edgelist=edges, ax=ax, arrows=True, alpha=0.18,
            width=[0.35 + 1.8 * float(graph[u][v]["occupancy"]) for u, v in edges],
            arrowsize=7, connectionstyle="arc3,rad=0.06")
    for group in ("bulk oxide", "surface oxide", "water"):
        sites = [n for n in graph.nodes if metadata[n]["oxygen_class"] == group]
        nx.draw_networkx_nodes(graph, layout, nodelist=sites, node_size=115,
                               node_color=colors[group], edgecolors="white",
                               linewidths=0.45, ax=ax, label=group.title())
    nx.draw_networkx_labels(graph, layout, font_size=5.5, ax=ax)
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.set_ylabel("Oxygen z position in cell (Å)")
    ax.set_title(f"Hydrogen-bond network by oxygen z position ({frame_count} frames)\n"
                 f"Shown edges: occupancy ≥ {min_occupancy:.0%}")
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.set_xlim(-0.9, 0.9)
    ax.legend(title="Oxygen type", loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main():
    """Read trajectories, accumulate directed edges, and write network outputs.

    The edge summary is aggregated over all selected frames; the per-frame
    event table preserves the data required for continuous-lifetime analysis.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="glob for vasprun XML files")
    ap.add_argument("--output", default="hb_analysis", help="output directory")
    ap.add_argument("--h-cutoff", type=float, default=1.25, help="O-H covalent cutoff (A)")
    ap.add_argument("--oo-cutoff", type=float, default=3.50, help="O...O cutoff (A)")
    ap.add_argument("--angle-cutoff", type=float, default=150.0, help="minimum D-H...A angle (degrees)")
    ap.add_argument("--stride", type=int, default=1, help="analyze every Nth ionic frame")
    ap.add_argument("--plot-min-occupancy", type=float, default=0.05,
                    help="show aggregate edges with occupancy at least this fraction")
    args = ap.parse_args()
    files = sorted(glob.glob(args.input), key=lambda p: [int(x) if x.isdigit() else x.lower()
                                                         for x in re.split(r"(\d+)", p)])
    if not files:
        raise SystemExit(f"No files matched: {args.input}")
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    edge_frames = Counter()
    node_ids = None
    reference_structure = None
    frame_no = 0
    with (out / "hbonds_by_frame.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["global_frame", "source_file", "frame_in_file", "donor_O_atom_index_zero_based",
                    "acceptor_O_atom_index_zero_based"])
        for file_no, filename in enumerate(files, 1):
            print(f"[{file_no}/{len(files)}] {filename}", flush=True)
            # Parse one file at a time; write bond events immediately to bound memory.
            vr = Vasprun(filename, parse_potcar_file=False, parse_dos=False,
                         parse_eigen=False, parse_projected_eigen=False)
            steps = vr.ionic_steps
            for local_i in range(0, len(steps), args.stride):
                structure = steps[local_i]["structure"]
                oxy, bonds = frame_bonds(structure, args.h_cutoff, args.oo_cutoff,
                                         args.angle_cutoff)
                if node_ids is None:
                    node_ids = [int(i) for i in oxy]
                    reference_structure = structure.copy()
                # Count each directed pair at most once per frame (frame_bonds
                # returns a set), then write its event-level record.
                frame_no += 1
                edge_frames.update(bonds)
                w.writerows((frame_no, Path(filename).name, local_i, donor, acceptor)
                            for donor, acceptor in sorted(bonds))
            del steps, vr
    if frame_no == 0:
        raise SystemExit("No ionic frames found")

    with (out / "edge_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["donor_O_atom_index_zero_based", "acceptor_O_atom_index_zero_based",
                    "frames_present", "occupancy_fraction"])
        for (d, a), n in sorted(edge_frames.items()):
            w.writerow([d, a, n, n / frame_no])

    graph = nx.DiGraph()
    metadata = oxygen_metadata(reference_structure, node_ids or [])
    graph.add_nodes_from((n, {"element": "O", **metadata[n]}) for n in (node_ids or []))
    for (d, a), n in edge_frames.items():
        graph.add_edge(d, a, frames=int(n), occupancy=float(n / frame_no))
    nx.write_graphml(graph, out / "hb_network.graphml")

    with (out / "node_classification.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["oxygen_atom_index_zero_based", "z_A", "oxygen_class",
                    "H_neighbors_reference_frame", "Si_neighbors_reference_frame"])
        for atom_id in node_ids or []:
            m = metadata[atom_id]
            w.writerow([atom_id, m["z_A"], m["oxygen_class"],
                        m["H_neighbors"], m["Si_neighbors"]])

    shown = [(d, a, n) for (d, a), n in edge_frames.items()
             if n / frame_no >= args.plot_min_occupancy]
    plot_graph = nx.DiGraph()
    plot_graph.add_nodes_from(node_ids or [])
    plot_graph.add_edges_from((d, a, {"weight": n / frame_no}) for d, a, n in shown)
    draw_z_network(graph, metadata, out / "hb_network.png",
                   args.plot_min_occupancy, frame_no)
    summary = (f"Files: {len(files)}\nFrames analyzed: {frame_no}\n"
               f"Oxygen nodes: {len(node_ids or [])}\nDistinct directed edges: {len(edge_frames)}\n"
               f"Node classes from first frame: "
               f"{dict(Counter(m['oxygen_class'] for m in metadata.values()))}\n"
               f"H-bond definition: O-H <= {args.h_cutoff:g} A; O...O <= {args.oo_cutoff:g} A; "
               f"D-H...A >= {args.angle_cutoff:g} deg\nStride: {args.stride}\n")
    (out / "analysis_summary.txt").write_text(summary)
    print(summary, end="")
    print(f"Outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
