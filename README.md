# Shortest paths on the Accra road network

This project compares exact shortest-path algorithms on the drivable road network of Accra, Ghana. The algorithms are Dijkstra, A*, bidirectional Dijkstra, ALT, and Contraction Hierarchies, plus NetworkX baselines. Each query is checked against the Dijkstra distance and path cost.

Two edge weights are timed: `length` (metres) and `travel_time` (seconds).

## Setup

Python 3.11 or newer is required.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `venv\Scripts\activate`.

## Check that it runs

This builds a small synthetic road grid and does not need a network download or an internet connection.

```bash
python accra_sp_benchmark.py --synthetic 40 --n-queries 60 --out results_test
```

Results are written to `results_test/`. The run prints a summary table and a correctness count. Every row should match the Dijkstra reference.

## Run the Accra experiment

```bash
python accra_sp_benchmark.py --place "Accra, Ghana" --n-queries 300 --out results_accra
```

The first run downloads the road network. Later runs reuse `accra_drive.graphml` and do not download it again.

The script asks the public Overpass API for the network. If those servers are busy, it downloads the Geofabrik Ghana extract into `cache/` and builds the Accra drive graph from that file. Hospital and fire-station locations, used for the emergency trips, come from the same extract when Overpass is unavailable.

A full run with the default 300 queries per set takes several minutes. The cached graph has about 19,000 nodes and 47,000 edges.

## Useful options

| Option | Default | Purpose |
|---|---|---|
| `--place` | `Accra, Ghana` | Place passed to OSMnx |
| `--cache` | `accra_drive.graphml` | Saved road graph |
| `--out` | `results` | Output directory |
| `--n-queries` | `300` | Queries in each set |
| `--nx-queries` | `50` | Queries used for the NetworkX baselines |
| `--weights` | `length travel_time` | Edge weights to benchmark |
| `--landmarks` | `8` | ALT landmarks |
| `--ch-settle-limit` | `300` | Contraction Hierarchies contraction limit |
| `--repeats` | `1` | Timed repetitions per query; the fastest is kept |
| `--seed` | `42` | Random seed for queries and algorithm order |
| `--memory` | off | Also record peak preprocessing memory |
| `--skip-ch` | off | Skip Contraction Hierarchies |
| `--skip-nx` | off | Skip the NetworkX baselines |
| `--no-emergency` | off | Skip hospital and fire-station trips |
| `--synthetic N` | off | Offline grid with `N` rows and columns |

NetworkX is run only on the first `--nx-queries` trips of each set. In `summary_by_algorithm.csv`, its speed-up is computed against Dijkstra on those same trips, not against Dijkstra’s mean over the full set.

Example of a shorter Accra run:

```bash
python accra_sp_benchmark.py --place "Accra, Ghana" --n-queries 50 --skip-nx --out results_quick
```

## Output files

Each run writes these files to the directory given by `--out`:

| File | Contents |
|---|---|
| `network_stats.json` | Nodes, edges, length, mean degree, and circuity |
| `queries.csv` | Origin and destination of every trip |
| `raw_results.csv` | One row per algorithm and query: time, distance, settled nodes, correctness |
| `summary_by_algorithm.csv` | Mean, median, and 95th percentile time, plus speed-up against Dijkstra |
| `wilcoxon_vs_dijkstra.csv` | Paired Wilcoxon tests against Dijkstra |
| `preprocessing.csv` | ALT and Contraction Hierarchies build time |
| `break_even.csv` | Queries needed before preprocessing is faster than plain Dijkstra |
| `fig_time_settled_*.png` | Query time and settled nodes on the random trips |
| `fig_time_vs_distance_*.png` | Query time against straight-line distance |

Query sets are `random`, `short`, `medium`, `long`, and `emergency`. The emergency set sends trips from hospitals and fire stations. If both Overpass and the Ghana extract are unavailable, that set is skipped and the other sets still run.

`INCORRECT_RESULTS.csv` is written only when a result disagrees with Dijkstra.
