# Hydrogen-bond network workflow

`hb_network.py` reads one or more VASP `vasprun.xml` trajectories and treats
each oxygen atom as a node. It detects directed donor-O → acceptor-O edges in
each ionic frame using periodic distances and the following default geometric
definition:

- donor O–H distance ≤ 1.25 Å (each H is assigned to its nearest O)
- donor–acceptor O···O distance ≤ 3.50 Å
- O–H···O angle ≥ 150°

The defaults are exposed as command-line options. For this data, the XML files
contain 1 fs ionic steps, so each adjacent frame is nominally 1 fs apart.
Files are processed in natural numeric order (`..._1.xml`, `..._2.xml`, etc.).

## Run

From this folder:

```sh
python hb_network.py \
  --input '/Volumes/Expansion/Jack_work_data/explicit-solvent-benchmarks/H2O-SiO2-mp-554089/GGA-neutral/vasprun_prod_*xml' \
  --output outputs/hb_analysis
```

Required Python packages: `pymatgen`, `numpy`, `networkx`, and `matplotlib`.

## Outputs

- `hb_network.png`: aggregate directed network; vertical position is oxygen z
  in the reference cell, and color indicates water, surface oxide, or bulk oxide.
- `hb_network.graphml`: all directed edges and oxygen nodes, loadable in Gephi
  or Cytoscape; nodes include reference z and coordination-based class.
- `node_classification.csv`: reference z, oxygen class, and local H/Si neighbor
  counts used for coloring.
- `edge_summary.csv`: number and fraction of analyzed frames for each directed
  edge.
- `hbonds_by_frame.csv`: each individual donor/acceptor event with source file
  and frame index.
- `analysis_summary.txt`: inputs, frame count, network size, and criteria.
- `bond_dynamics_report.txt` and `bond_dynamics_by_class.csv`: grouped edge
  occupancy and continuous lifetime statistics.
- `edge_occupancy_by_class.csv` and `bond_lifetime_episodes.csv`: per-edge
  occupancy and per-episode lifetimes.

Atom indices in the CSV and GraphML are zero-based VASP site indices, allowing
each oxygen node to be mapped back to the structure. The PNG hides edges below
5% occupancy by default; the CSV and GraphML retain every observed edge.
Classification uses the first analyzed frame: water O has two nearby H atoms
and no Si neighbor; surface oxide O has an attached H or fewer than two Si
neighbors; bulk oxide O has two Si neighbors and no attached H.

Optional controls include `--h-cutoff`, `--oo-cutoff`, `--angle-cutoff`,
`--stride` (sample every Nth ionic frame), and `--plot-min-occupancy`.

After the network pass, calculate edge occupancy and continuous lifetimes with:

```sh
python analyze_hb_dynamics.py outputs/hb_analysis --break-before vasprun_prod_7.xml
```

The file joins were checked by comparing periodic coordinate displacements:
48 of 49 joins are continuous, while the join from file 6 to file 7 is reset
as a trajectory discontinuity. Lifetimes count consecutive saved frames × 1 fs;
sub-femtosecond breaks cannot be resolved.
