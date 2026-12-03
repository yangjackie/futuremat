#!/usr/bin/env python3
"""Batch water-water and water-surface H-bond dynamics across oxide systems.

Site types are fixed from the first ten ionic frames of each local vasprun_*equ_1.xml.
Production frames are streamed from files containing ``_prod`` only.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.spatial import cKDTree

SYSTEMS = [
    "H2O-SiO2-mp-554089",
    "H2O-MgO-mp-1265",
    "H2O-CaO-mp-2605",
    "H2O-Al2O3-O-term-mp-1143",
    "H2O-Al2O3-Al-term-mp-1143",
]
# Geometric criteria used throughout the analysis (distances in Angstrom,
# angle in degrees). The metal--oxygen cutoffs below are only used to assign
# fixed water/surface/bulk oxygen identities from the equilibrium reference.
H_CUT = 1.25
OO_CUT = 3.50
ANGLE_CUT = 150.0
METAL_O_CUT = {"Si": 2.15, "Mg": 2.65, "Ca": 3.10, "Al": 2.45}


def natural_key(path: Path):
    """Sort numbered filenames naturally (file_2 before file_10)."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def discover(root: Path):
    """Find eligible systems, production folders, XML segments, and references.

    SiO2 is deliberately restricted to the six base functional/condition
    folders and Anderson reruns. For every selected folder, only production
    XML files are returned; the matching equilibrium file is kept for site
    classification, not for dynamics.
    """
    selected = []
    for system in SYSTEMS:
        sysdir = root / system
        if not sysdir.is_dir():
            print(f"WARNING: missing system directory {sysdir}")
            continue
        data_dirs = {p.parent for p in sysdir.rglob("*_prod*.xml")
                     if p.is_file() and "_prod" in p.name and "_equ" not in p.name
                     and not any("_equ" in part.lower() for part in p.relative_to(sysdir).parts[:-1])}
        for d in sorted(data_dirs, key=lambda p: natural_key(p)):
            rel = d.relative_to(sysdir)
            if system == SYSTEMS[0]:
                exact = {"GGA-acidic", "GGA-basic", "GGA-neutral",
                         "meta-GGA-acidic", "meta-GGA-basic", "meta-GGA-neutral"}
                include = len(rel.parts) == 1 and d.name in exact
                include |= "rerun" in d.name.lower() and "andersen" in d.name.lower()
                if not include:
                    continue
            prod = sorted([p for p in d.glob("*_prod*.xml")
                           if p.is_file() and "_prod" in p.name and "_equ" not in p.name],
                          key=natural_key)
            if not prod:
                continue
            eqs = sorted([p for p in d.glob("*equ_1.xml") if p.is_file()], key=natural_key)
            selected.append({"system": system, "directory": d, "relative": str(rel),
                             "prod": prod, "equ": eqs[0] if eqs else None})
    return selected


def iter_vasprun(path: Path):
    """Stream ionic structures from VASP XML without loading the full file.

    Each yielded record is ``(species, fractional_coordinates, lattice, POTIM)``.
    Streaming keeps memory use manageable for the large production XML files.
    """
    species = None
    potim = None
    with path.open("rb") as stream:
        for _, elem in ET.iterparse(stream, events=("end",)):
            if elem.tag == "array" and elem.attrib.get("name") == "atoms":
                species = []
                for rc in elem.findall(".//rc"):
                    cells = rc.findall("c")
                    if cells and cells[0].text:
                        species.append(cells[0].text.strip())
                elem.clear()
            elif elem.tag == "i" and elem.attrib.get("name") == "POTIM":
                try:
                    potim = float(elem.text)
                except (TypeError, ValueError):
                    pass
                elem.clear()
            elif elem.tag == "structure" and "name" not in elem.attrib:
                basis = elem.find("./crystal/varray[@name='basis']")
                positions = elem.find("./varray[@name='positions']")
                if basis is not None and positions is not None:
                    lattice = np.asarray([[float(x) for x in v.text.split()]
                                          for v in basis.findall("v")], dtype=float)
                    frac = np.asarray([[float(x) for x in v.text.split()]
                                       for v in positions.findall("v")], dtype=float)
                    if species is None:
                        raise ValueError(f"Missing atom species before ionic structures in {path}")
                    yield species, frac, lattice, potim
                elem.clear()
            elif elem.tag == "calculation":
                elem.clear()


def minimum_image(frac_delta: np.ndarray, lattice: np.ndarray):
    """Wrap fractional displacements into the nearest image, then go Cartesian.

    This component-wise wrapping is exact for the orthogonal cells used here.
    """
    wrapped = frac_delta - np.rint(frac_delta)
    return wrapped @ lattice


def sample_classification(eq_path: Path, sample_count: int = 10):
    """Assign each oxygen a fixed water, surface-oxide, or bulk-oxide label.

    Mean O--H and metal--O coordination is measured over the first
    ``sample_count`` equilibrium frames. Water oxygens have essentially no
    metal neighbours; under-coordinated or protonated oxide oxygens are
    surface sites. Labels remain fixed during the production trajectory.
    """
    frames = []
    it = iter_vasprun(eq_path)
    try:
        for item in it:
            frames.append(item)
            if len(frames) >= sample_count:
                break
    finally:
        it.close()
    if not frames:
        raise ValueError(f"No ionic frames in equilibrium file {eq_path}")
    species = frames[0][0]
    species = np.asarray(species)
    oxygen_ids = np.flatnonzero(species == "O")
    hydrogen_ids = np.flatnonzero(species == "H")
    metal_ids = np.flatnonzero(~np.isin(species, ["H", "O"]))
    if len(oxygen_ids) == 0 or len(metal_ids) == 0:
        raise ValueError(f"Could not identify oxide/water atoms in {eq_path}")
    metals = sorted(set(species[metal_ids]))
    metal = metals[0]
    if len(metals) != 1:
        raise ValueError(f"Expected one oxide cation species, found {metals} in {eq_path}")
    metal_cut = METAL_O_CUT[metal]
    h_counts, m_counts = [], []
    for frame_species, frac, lattice, _ in frames:
        if frame_species != species.tolist():
            raise ValueError(f"Atom order changes within equilibrium trajectory {eq_path}")
        o_frac = frac[oxygen_ids]
        h_frac = frac[hydrogen_ids]
        m_frac = frac[metal_ids]
        oh = np.linalg.norm(minimum_image(h_frac[:, None, :] - o_frac[None, :, :], lattice), axis=2)
        mo = np.linalg.norm(minimum_image(m_frac[:, None, :] - o_frac[None, :, :], lattice), axis=2)
        h_counts.append(np.sum(oh <= H_CUT, axis=0))
        m_counts.append(np.sum(mo <= metal_cut, axis=0))
    h_mean = np.mean(h_counts, axis=0)
    m_mean = np.mean(m_counts, axis=0)
    is_water = m_mean < 0.5
    framework = np.flatnonzero(~is_water)
    bulk_cn = float(np.max(m_mean[framework]))
    classes = {}
    details = {}
    for j, atom_id in enumerate(oxygen_ids):
        hcn, mcn = float(h_mean[j]), float(m_mean[j])
        if is_water[j]:
            group = "water"
        elif hcn >= 0.25 or mcn < bulk_cn - 0.5:
            group = "surface oxide"
        else:
            group = "bulk oxide"
        classes[int(atom_id)] = group
        details[int(atom_id)] = (hcn, mcn)
    counts = Counter(classes.values())
    return species.tolist(), classes, details, metal, metal_cut, bulk_cn, len(frames), counts


def frame_bonds(species, frac, lattice, classes):
    """Return directed H-bond edges in a single frame.

    Hydrogens are assigned to their nearest oxygen. Candidate O pairs must
    meet the O...O distance cutoff and one donor hydrogen must also meet the
    O--H and donor--H...acceptor angle cutoffs. Results are tuples of
    ``(bond_category, donor_O_index, acceptor_O_index)``.
    """
    species = np.asarray(species)
    oxygen_ids = np.flatnonzero(species == "O")
    hydrogen_ids = np.flatnonzero(species == "H")
    o_frac = frac[oxygen_ids] % 1.0
    h_frac = frac[hydrogen_ids] % 1.0
    lengths = np.linalg.norm(lattice, axis=1)
    # All inspected benchmark cells are orthogonal; fractional wrapping is exact.
    cart_box_o = o_frac * lengths
    cart_box_h = h_frac * lengths
    tree = cKDTree(cart_box_o, boxsize=lengths)
    oh_distance, nearest_o = tree.query(cart_box_h, k=1)
    valid_h = oh_distance <= H_CUT
    oo_pairs = tree.query_pairs(OO_CUT, output_type="ndarray")
    if oo_pairs.size == 0:
        return set()
    local_classes = [classes[int(i)] for i in oxygen_ids]
    i, j = oo_pairs.T
    ci = np.asarray([local_classes[k] for k in i])
    cj = np.asarray([local_classes[k] for k in j])
    ww = (ci == "water") & (cj == "water")
    ws = ((ci == "water") & (cj == "surface oxide")) | \
         ((ci == "surface oxide") & (cj == "water"))
    allowed = ww | ws
    i, j, ww, ws, ci = i[allowed], j[allowed], ww[allowed], ws[allowed], ci[allowed]
    if not len(i):
        return set()
    # Include both donor directions for each eligible O...O pair.
    pair_d = np.concatenate([i, j])
    pair_a = np.concatenate([j, i])
    pair_ww = np.concatenate([ww, ww])
    pair_group = np.where(pair_ww, "water-water", "water-surface oxide")

    # Map each covalently assigned H to a padded donor-O hydrogen list.
    h_owner = nearest_o[valid_h]
    h_indices = np.flatnonzero(valid_h)
    h_per_o = np.bincount(h_owner, minlength=len(oxygen_ids))
    max_h = max(1, int(h_per_o.max()))
    h_map = np.full((len(oxygen_ids), max_h), -1, dtype=int)
    filled = np.zeros(len(oxygen_ids), dtype=int)
    for h_id, donor in zip(h_indices, h_owner):
        h_map[donor, filled[donor]] = h_id
        filled[donor] += 1
    pair_h = h_map[pair_d]
    h_valid = pair_h >= 0
    safe_h = np.maximum(pair_h, 0)
    h_coords = cart_box_h[safe_h]
    d_to_h = cart_box_o[pair_d, None, :] - h_coords
    a_to_h = cart_box_o[pair_a, None, :] - h_coords
    d_to_h -= lengths * np.rint(d_to_h / lengths)
    a_to_h -= lengths * np.rint(a_to_h / lengths)
    denom = np.linalg.norm(d_to_h, axis=2) * np.linalg.norm(a_to_h, axis=2)
    cosine = np.divide(np.sum(d_to_h * a_to_h, axis=2), denom,
                       out=np.ones_like(denom), where=denom > 0)
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    passes = np.any((angles >= ANGLE_CUT) & h_valid, axis=1)
    present = set()
    for k in np.flatnonzero(passes):
        present.add((pair_group[k], int(oxygen_ids[pair_d[k]]), int(oxygen_ids[pair_a[k]])))
    return present


def edge_group(group, donor, acceptor):
    """Package a category and ordered atom pair as the active-edge key."""
    return group, donor, acceptor


def classify_run(path: Path):
    """Infer functional, acid/base condition, and base/rerun label from folder name."""
    low = path.name.lower()
    method = "meta-GGA" if low.startswith("meta-gga") else "GGA"
    condition = next((c for c in ("acidic", "basic", "neutral") if c in low), "unspecified")
    rerun = "andersen" if "andersen" in low else ("rerun" if "rerun" in low else "base")
    return method, condition, rerun


def percentile(values, p):
    """Return the nearest-rank percentile; empty input produces zero."""
    if not values:
        return 0.0
    values = sorted(values)
    return float(values[min(len(values) - 1, math.ceil(p * len(values)) - 1)])


def analyze_dataset(item, outdir, summary_writer, edge_writer, node_writer, join_writer,
                    sample_count=10, join_rms_cutoff=0.1):
    """Analyze one directory and write its rows into the four batch outputs.

    Edge occupancy counts how many frames each directed pair is present.
    Lifetimes count uninterrupted consecutive presence, with file boundaries
    checked by RMS coordinate displacement before an episode can continue.
    """
    dataset = item["directory"]
    eq_path = item["equ"]
    if eq_path is None:
        raise FileNotFoundError(f"Missing *equ_1.xml in {dataset}")
    species, classes, details, metal, metal_cut, bulk_cn, n_ref, class_counts = sample_classification(eq_path, sample_count)
    system = item["system"]
    method, condition, run_type = classify_run(dataset)
    run_name = dataset.name
    dataset_id = f"{system}/{run_name}"
    for atom_id, group in classes.items():
        hcn, mcn = details[atom_id]
        node_writer.writerow([dataset_id, atom_id, group, f"{hcn:.3f}", f"{mcn:.3f}"])

    edge_frames = {"water-water": Counter(), "water-surface oxide": Counter()}
    episodes = {"water-water": [], "water-surface oxide": []}
    active = {}
    total_presence = Counter()
    total_frames = 0
    file_joins = []
    previous_last = None
    dt_values = []
    actual_files = 0
    for file_no, xml_path in enumerate(item["prod"], 1):
        first = None
        last = None
        nfile = 0
        it = iter_vasprun(xml_path)
        try:
            for frame_species, frac, lattice, potim in it:
                if frame_species != species:
                    raise ValueError(f"Atom order/composition differs from equilibrium file: {xml_path}")
                if potim is not None:
                    dt_values.append(float(potim))
                if first is None:
                    first = (frac.copy(), lattice.copy())
                current = (frac.copy(), lattice.copy())
                if previous_last is not None and nfile == 0:
                    pfrac, _ = previous_last
                    delta = frac - pfrac
                    cart = minimum_image(delta, lattice)
                    rms = float(np.sqrt(np.mean(np.sum(cart ** 2, axis=1))))
                    max_disp = float(np.max(np.linalg.norm(cart, axis=1)))
                    continuous = rms <= join_rms_cutoff
                    file_joins.append((item["prod"][file_no-2].name, xml_path.name,
                                       rms, max_disp, continuous))
                    join_writer.writerow([dataset_id, item["prod"][file_no-2].name,
                                          xml_path.name, rms, max_disp,
                                          "continuous" if continuous else "break"])
                    if not continuous:
                        for key, length in active.items():
                            episodes[key[0]].append(length * (dt_values[-1] if dt_values else 1.0))
                        active.clear()
                # Compare this frame's edge set with the previous one: a missing
                # edge closes its continuous episode; a new edge starts one.
                present = frame_bonds(frame_species, frac, lattice, classes)
                for key in list(active):
                    if key not in present:
                        episodes[key[0]].append(active.pop(key) * (potim or 1.0))
                for key in present:
                    group, donor, acceptor = key
                    edge_frames[group][(donor, acceptor)] += 1
                    total_presence[group] += 1
                    active[key] = active.get(key, 0) + 1
                total_frames += 1
                nfile += 1
                last = current
        finally:
            it.close()
        if nfile == 0:
            raise ValueError(f"No ionic structures in production XML {xml_path}")
        actual_files += 1
        previous_last = last
    # End-of-trajectory censors any episodes still active.
    last_dt = dt_values[-1] if dt_values else 1.0
    for key, length in active.items():
        episodes[key[0]].append(length * last_dt)
    dt = Counter(round(x, 6) for x in dt_values).most_common(1)[0][0] if dt_values else 1.0
    join_breaks = sum(not j[4] for j in file_joins)
    base = [system, item["relative"], run_name, method, condition, run_type,
            actual_files, total_frames, dt, str(eq_path), n_ref,
            class_counts.get("water", 0), class_counts.get("surface oxide", 0),
            class_counts.get("bulk oxide", 0), metal, metal_cut, bulk_cn,
            join_breaks]
    for group in ("water-water", "water-surface oxide"):
        counts = edge_frames[group]
        occs = [n / total_frames for n in counts.values()] if total_frames else []
        lifes = episodes[group]
        row = base + [group, len(counts), total_presence[group] / total_frames if total_frames else 0,
                      mean(occs) if occs else 0, median(occs) if occs else 0,
                      len(lifes), mean(lifes) if lifes else 0, median(lifes) if lifes else 0,
                      percentile(lifes, .95), max(lifes) if lifes else 0,
                      sum(x == 1.0 for x in lifes) / len(lifes) if lifes else 0]
        summary_writer.writerow(row)
        for (donor, acceptor), n in sorted(counts.items()):
            group_life = [life for life in []]  # episode details are in the summary lifetime distribution
            edge_writer.writerow([dataset_id, group, donor, acceptor, n,
                                  n / total_frames if total_frames else 0])
    return {"dataset": dataset_id, "files": actual_files, "frames": total_frames,
            "dt": dt, "oxygen_classes": dict(class_counts), "breaks": join_breaks,
            "edges": {g: len(edge_frames[g]) for g in edge_frames},
            "mean_active": {g: total_presence[g] / total_frames for g in edge_frames}}


def main():
    """Parse options, discover datasets, and stream results to CSV outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/Volumes/Expansion/Jack_work_data/explicit-solvent-benchmarks"))
    ap.add_argument("--output", type=Path, default=Path("outputs/explicit-solvent-hbonds"))
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--equilibrium-frames", type=int, default=10)
    ap.add_argument("--join-rms-cutoff", type=float, default=0.1)
    args = ap.parse_args()
    datasets = discover(args.root)
    print(f"Selected datasets: {len(datasets)}")
    for item in datasets:
        method, condition, run_type = classify_run(item["directory"])
        print(f"{item['system']}/{item['relative']}: {len(item['prod'])} prod files; "
              f"equilibrium={'yes' if item['equ'] else 'MISSING'}; {method} {condition} {run_type}")
    if args.list_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "hbond_summary_by_dataset.csv"
    edge_path = args.output / "edge_occupancy_details.csv"
    node_path = args.output / "oxygen_classification.csv"
    join_path = args.output / "production_file_joins.csv"
    base_fields = ["system", "subdirectory", "run_name", "functional", "condition", "run_type",
                   "production_files", "frames", "POTIM_fs", "classification_equilibrium_file",
                   "classification_frames", "water_oxygen_count", "surface_oxide_oxygen_count",
                   "bulk_oxide_oxygen_count", "oxide_cation", "M_O_cutoff_A", "bulk_M_coordination",
                   "file_join_breaks"]
    group_fields = ["bond_class", "distinct_directed_edges", "mean_edges_per_frame",
                    "mean_edge_occupancy_fraction", "median_edge_occupancy_fraction",
                    "continuous_episodes", "mean_lifetime_fs", "median_lifetime_fs",
                    "p95_lifetime_fs", "max_lifetime_fs", "single_frame_episode_fraction"]
    with summary_path.open("w", newline="") as sf, edge_path.open("w", newline="") as ef, \
            node_path.open("w", newline="") as nf, join_path.open("w", newline="") as jf:
        sw, ew, nw, jw = csv.writer(sf), csv.writer(ef), csv.writer(nf), csv.writer(jf)
        sw.writerow(base_fields + group_fields)
        ew.writerow(["dataset", "bond_class", "donor_O_atom_index_zero_based",
                     "acceptor_O_atom_index_zero_based", "frames_present", "occupancy_fraction"])
        nw.writerow(["dataset", "oxygen_atom_index_zero_based", "oxygen_class",
                     "mean_H_neighbors_reference_frames", "mean_metal_neighbors_reference_frames"])
        jw.writerow(["dataset", "previous_file", "next_file", "rms_displacement_A",
                     "max_atom_displacement_A", "join_classification"])
        for i, item in enumerate(datasets, 1):
            print(f"\nDATASET {i}/{len(datasets)}: {item['system']}/{item['relative']}", flush=True)
            result = analyze_dataset(item, args.output, sw, ew, nw, jw,
                                     args.equilibrium_frames, args.join_rms_cutoff)
            print(f"  done: {result['files']} files, {result['frames']} frames, "
                  f"WW edges {result['edges']['water-water']}, WS edges {result['edges']['water-surface oxide']}, "
                  f"join breaks {result['breaks']}", flush=True)
    print(f"\nSummary written: {summary_path}")
    print(f"Edge details written: {edge_path}")
    print(f"Site classifications written: {node_path}")
    print(f"File join checks written: {join_path}")


if __name__ == "__main__":
    main()
