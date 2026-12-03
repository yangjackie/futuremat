#!/usr/bin/env python3
"""Summarize hydrogen-bond edge occupancy and continuous lifetimes.

Uses the frame-event table and node_classification.csv produced by hb_network.py.
Consecutive chunks are stitched unless a measured coordinate discontinuity is
explicitly marked with --break-before.
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median


def edge_group(a, b, classes):
    """Classify a donor--acceptor pair from fixed oxygen-site labels."""
    ca, cb = classes[a], classes[b]
    if ca == cb == "water":
        return "water-water"
    if "water" in (ca, cb) and "surface oxide" in (ca, cb):
        return "water-surface"
    if ca != "water" and cb != "water":
        return "oxide-oxide"
    if "water" in (ca, cb):
        return "water-bulk oxide"
    return "other"


def flush_active(active, classes, episodes):
    """Close all open bond episodes, for example at a trajectory break."""
    for (donor, acceptor), data in active.items():
        start_global, start_file, start_local, end_global, end_file, end_local, nframes = data
        episodes.append((start_file, start_local, end_file, end_local,
                         start_global, end_global, donor, acceptor,
                         edge_group(donor, acceptor, classes), nframes, float(nframes)))
    active.clear()


def main():
    """Convert frame-level bond events into edge occupancies and lifetimes.

    Consecutive frames containing the same directed edge form one episode.
    A missing frame closes it. Optional ``--break-before`` filenames force
    all open episodes to close at a known discontinuous file join.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis_dir", type=Path, help="hb_analysis output directory")
    ap.add_argument("--break-before", action="append", default=[],
                    help="source filename that begins a separate trajectory; may be repeated")
    ap.add_argument("--boundary-note", default="File-join coordinate continuity was not checked.",
                    help="describe the measured continuity of trajectory-file joins")
    args = ap.parse_args()
    root = args.analysis_dir
    classes = {}
    with (root / "node_classification.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            classes[int(row["oxygen_atom_index_zero_based"])] = row["oxygen_class"]

    edge_rows = []
    edge_counts = Counter()
    with (root / "edge_summary.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            d, a = int(row["donor_O_atom_index_zero_based"]), int(row["acceptor_O_atom_index_zero_based"])
            group = edge_group(d, a, classes)
            count, occupancy = int(row["frames_present"]), float(row["occupancy_fraction"])
            edge_rows.append((d, a, group, count, occupancy))
            edge_counts[group] += count
    total_frames = int((root / "analysis_summary.txt").read_text().split("Frames analyzed: ")[1].splitlines()[0])

    episodes = []
    active = {}
    prev_source = None
    prev_local = None
    with (root / "hbonds_by_frame.csv").open(newline="") as f:
        rows = csv.DictReader(f)
        current_key = None
        present = set()

        def process_frame(source, local, global_frame, bonds):
            """Update open episode records using one frame's set of edges."""
            nonlocal prev_source, prev_local, prev_global
            if prev_global is not None and (global_frame != prev_global + 1 or
                    (source != prev_source and source in break_before)):
                flush_active(active, classes, episodes)
            for edge in list(active):
                if edge not in bonds:
                    episodes.append(make_episode(edge, active.pop(edge), classes))
            for edge in bonds:
                if edge in active:
                    start_global, start_file, start_local, _, _, _, nframes = active[edge]
                    active[edge] = (start_global, start_file, start_local,
                                    global_frame, source, local, nframes + 1)
                else:
                    active[edge] = (global_frame, source, local, global_frame,
                                    source, local, 1)
            prev_source, prev_local, prev_global = source, local, global_frame

        def make_episode(edge, data, class_map):
            """Format one completed episode for output and group statistics."""
            d, a = edge
            sg, sf, sl, eg, ef, el, n = data
            return (sf, sl, ef, el, sg, eg, d, a,
                    edge_group(d, a, class_map), n, float(n))

        break_before = set(args.break_before)
        prev_global = None

        for row in rows:
            # The existing event CSV was previously assembled from per-file
            # chunks, so each chunk after the first repeats its header.
            if row["frame_in_file"] == "frame_in_file":
                continue
            key = (row["source_file"], int(row["frame_in_file"]), int(row["global_frame"]))
            if current_key is None:
                current_key = key
            if key != current_key:
                process_frame(current_key[0], current_key[1], current_key[2], present)
                current_key, present = key, set()
            present.add((int(row["donor_O_atom_index_zero_based"]),
                         int(row["acceptor_O_atom_index_zero_based"])))
        if current_key is not None:
            process_frame(current_key[0], current_key[1], current_key[2], present)
        flush_active(active, classes, episodes)

    with (root / "edge_occupancy_by_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bond_class", "donor_O", "acceptor_O", "frames_present",
                    "occupancy_fraction", "donor_class", "acceptor_class"])
        for d, a, group, count, occ in sorted(edge_rows, key=lambda x: (x[2], -x[4], x[0], x[1])):
            w.writerow([group, d, a, count, occ, classes[d], classes[a]])

    with (root / "bond_lifetime_episodes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_source_file", "start_frame_in_file", "end_source_file",
                    "end_frame_in_file", "start_global_frame", "end_global_frame",
                    "donor_O", "acceptor_O", "bond_class", "consecutive_frames", "lifetime_fs"])
        w.writerows(sorted(episodes, key=lambda x: (x[4], x[6], x[7])))

    groups = sorted(set(["water-water", "water-surface", "water-bulk oxide", "oxide-oxide"] +
                        [r[2] for r in edge_rows] + [e[8] for e in episodes]))
    lines = [f"Analyzed frames: {total_frames}",
             "Lifetime convention: consecutive-frame count × 1 fs; continuous file joins are stitched, with specified breaks reset.",
             "Edges are directed donor O → acceptor O; class uses first-frame oxygen classification.", ""]
    lines.insert(3, args.boundary_note)
    lines.insert(4, "Sub-1 fs interruptions cannot be resolved at this trajectory sampling interval.")
    lines.insert(5, "Lifetime reset before: " + (", ".join(args.break_before) if args.break_before else "none") + ".")
    with (root / "bond_dynamics_by_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bond_class", "directed_edges", "edge_frame_events", "mean_edges_per_frame",
                    "mean_edge_occupancy", "median_edge_occupancy", "episodes", "mean_lifetime_fs",
                    "median_lifetime_fs", "p90_lifetime_fs", "p95_lifetime_fs", "max_lifetime_fs",
                    "single_frame_episode_fraction"])
        for group in groups:
            occ = [r[4] for r in edge_rows if r[2] == group]
            life = [e[10] for e in episodes if e[8] == group]
            vals = sorted(life)
            def percentile(p):
                return vals[min(len(vals)-1, math.ceil(len(vals)*p)-1)] if vals else 0
            n_edges, n_events, n_ep = len(occ), edge_counts[group], len(life)
            row = [group, n_edges, n_events, n_events / total_frames,
                   mean(occ) if occ else 0, median(occ) if occ else 0, n_ep,
                   mean(life) if life else 0, median(life) if life else 0,
                   percentile(.90), percentile(.95), max(life) if life else 0,
                   sum(x == 1 for x in life) / n_ep if n_ep else 0]
            w.writerow(row)
            lines.append(f"{group}: {n_edges} directed edges; {n_events/total_frames:.3f} mean simultaneous edges/frame; "
                         f"mean edge occupancy {mean(occ):.3f}, median {median(occ):.3f}; "
                         f"{n_ep} continuous episodes; lifetime mean {mean(life):.2f} fs, "
                         f"median {median(life):.1f} fs, p90 {percentile(.90):.0f} fs, "
                         f"p95 {percentile(.95):.0f} fs, max {max(life):.0f} fs; "
                         f"single-frame episodes {sum(x == 1 for x in life)/n_ep:.1%}." if life and occ else
                         f"{group}: {n_edges} directed edges; no lifetime episodes.")
            top = sorted((r for r in edge_rows if r[2] == group), key=lambda x: -x[4])[:5]
            for d, a, _, count, frac in top:
                lines.append(f"  Most occupied: O{d}→O{a}, {frac:.1%} occupancy ({count} frames).")
    (root / "bond_dynamics_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
