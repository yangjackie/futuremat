# CAUTION: This code stack and associated documentations are generated with ChatGPT! 
# Guide to the hydrogen-bond analysis code

This guide explains what each Python script does, how the scripts relate to
one another, and how to interpret the files they create. The explanations
describe the existing calculations; they do not change the analysis criteria.

## Which script should I use?

| Script | Purpose | Typical use |
|---|---|---|
| `batch_hbond_analysis.py` | Analyze the selected oxide benchmark directories in one batch, using equilibrium frames to classify oxygen atoms and production frames for dynamics. | Main multi-system comparison used for the summary tables. |
| `hb_network.py` | Build an aggregate directed network and event-level records from a supplied trajectory glob. | Inspect or visualize one trajectory/network. |
| `analyze_hb_dynamics.py` | Calculate per-edge occupancy and uninterrupted episode lifetimes from `hb_network.py` event output. | Analyze detailed dynamics after a network pass. |
| `check_trajectory_joins.py` | Compare the last structure in each XML segment with the first structure in the next segment. | Decide whether continuous lifetimes can cross file boundaries. |

The two main routes are:

```text
Batch route:
vasprun_equ_1.xml + vasprun_prod_*.xml
  -> batch_hbond_analysis.py
  -> summary, edge occupancy, oxygen classes, and file-join CSVs

Single-trajectory route:
vasprun XML files
  -> hb_network.py
  -> frame events + network outputs
  -> analyze_hb_dynamics.py
  -> lifetime episodes + dynamics summaries
```

## Shared hydrogen-bond definition

The scripts identify directional donor-oxygen to acceptor-oxygen edges. A
hydrogen is assigned to its nearest oxygen, and a bond is present in a frame
when the donor O–H distance is at most 1.25 Å, the donor–acceptor O···O
distance is at most 3.50 Å, and the O–H···O angle is at least 150°. Periodic
minimum-image geometry is used. An edge is ordered: O( donor ) → O( acceptor ).

In the batch workflow, the two reported categories are water–water and
water–surface oxide. Oxygen identities are classified from the first ten
frames of the matching equilibrium reference and then held fixed during
production. This means later proton transfers do not change an atom's label
in the analysis.

## `batch_hbond_analysis.py`

This is the batch workflow for the five benchmark systems. Its main stages are:

1. `discover()` finds eligible production directories. For SiO₂ it includes
   the six specified GGA/meta-GGA acidic, basic, and neutral directories, plus
   directories whose names contain both `rerun` and `andersen`. It excludes
   equilibrium directories and files not named as production files.
2. `iter_vasprun()` reads one ionic structure at a time from XML, which avoids
   holding a complete large trajectory in memory.
3. `sample_classification()` measures O–H and metal–O coordination in the
   first ten frames of `vasprun_equ_1.xml` and assigns fixed oxygen classes.
4. `frame_bonds()` finds qualifying directed edges for each production frame.
5. `analyze_dataset()` accumulates per-edge frame counts, active-edge counts,
   and continuous episodes. It checks coordinates at every production-file
   join; a join with RMS displacement above 0.10 Å closes active episodes.
6. `main()` writes the results and prints one progress line per dataset.

Run it with the default benchmark input and output folders:

```sh
python batch_hbond_analysis.py
```

Useful options are `--root` for the benchmark directory, `--output` for the
destination folder, `--list-only` to preview discovered datasets without
analyzing them, `--equilibrium-frames` to change the classification sample
size, and `--join-rms-cutoff` to change the coordinate-discontinuity threshold.

The principal outputs are:

- `hbond_summary_by_dataset.csv`: one row per dataset and bond category,
  including mean/median edge occupancy and mean/median continuous lifetime.
- `edge_occupancy_details.csv`: one row per observed directed edge, with the
  number and fraction of frames in which that edge was present.
- `oxygen_classification.csv`: fixed atom-index labels and mean coordination
  used to assign each oxygen class.
- `production_file_joins.csv`: RMS/max displacement and continuity label for
  each neighboring production-file pair.

## `hb_network.py`

This script makes a detailed analysis for a user-supplied glob of VASP
trajectory XML files. It uses `pymatgen` to read ionic structures, counts each
directed edge once per analyzed frame, and creates an aggregate NetworkX graph.
It can skip frames with `--stride` and hides low-occupancy edges in the PNG
according to `--plot-min-occupancy`; all observed edges remain in the data
outputs.

Example:

```sh
python hb_network.py \
  --input '/path/to/run/vasprun_prod_*.xml' \
  --output outputs/my_run_network \
  --plot-min-occupancy 0.05
```

Outputs include `hb_network.png`, `hb_network.graphml` (for tools such as
Gephi/Cytoscape), `node_classification.csv`, `edge_summary.csv`,
`hbonds_by_frame.csv`, and `analysis_summary.txt`. Atom indices are zero-based
VASP site indices. `hbonds_by_frame.csv` is the event-level input expected by
the lifetime summarizer.

## `analyze_hb_dynamics.py`

This script groups the event-level edges by oxygen class and calculates:

- **Edge occupancy:** for each directed edge, frames present divided by total
  analyzed frames. Category mean and median are calculated over distinct
  observed edges.
- **Continuous lifetime:** each uninterrupted run of consecutive frames for
  one edge is one episode. A frame where the edge is absent ends that episode;
  a later reappearance starts a new one. Episode durations are pooled within
  each category to calculate mean, median, percentiles, and maximum.

Example:

```sh
python analyze_hb_dynamics.py outputs/my_run_network \
  --break-before vasprun_prod_7.xml \
  --boundary-note 'The join from file 6 to 7 is discontinuous.'
```

The `--break-before` option can be repeated. It closes any episode when the
named source file begins. Use it when a join check shows the files are not
continuous. Outputs include `edge_occupancy_by_class.csv`,
`bond_lifetime_episodes.csv`, `bond_dynamics_by_class.csv`, and
`bond_dynamics_report.txt`.

## `check_trajectory_joins.py`

This script streams each production file but retains only its first and last
ionic configurations. For each consecutive file pair, it applies periodic
wrapping to fractional-coordinate differences, converts the displacement
through the incoming cell, and reports RMS and maximum atom displacement. RMS
at or below the default 0.10 Å threshold is labeled continuous; a larger RMS
is labeled a break.

Example:

```sh
python check_trajectory_joins.py /path/to/run \
  --pattern 'vasprun_prod_*.xml' \
  --rms-cutoff 0.1 \
  --output outputs/my_run_network/trajectory_join_check.csv
```

The CSV helps decide which filenames to supply to
`analyze_hb_dynamics.py --break-before`. It does not itself calculate
hydrogen bonds or lifetimes.

## Reading the statistics carefully

Mean edge occupancy and mean episode lifetime use different observations.
Occupancy averages one value per distinct observed directed edge. Lifetime
statistics average uninterrupted episodes, so the same edge can contribute
multiple episodes. Episodes from a single trajectory are not independent
simulation replicates; use independent runs as the basis for statistical
inference. Results also depend on the geometric cutoffs, fixed oxygen-site
classification, saved-frame interval, and file-join handling.
