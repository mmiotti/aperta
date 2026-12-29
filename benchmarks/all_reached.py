"""Benchmark: pairs that the cutoff defines (`od.all_reached`), on a large network.

`routing.route` finds these pairs by routing some origins at a time to all destinations, with
memory reserved for every pair of them (a block of origins x destinations). Only the pairs
reached are written there and copied out. This benchmark records the time of the whole call, the
share of it that the blocks cost on top of the searches, how many cells they have for each pair
reached, and the peak memory.

Usage:
    python benchmarks/all_reached.py --edges <edges.csv> --weight <col>
        [--cutoffs 600 3600] [--origins 1000] [--seed 0] [--reps 3]

`--edges`: as in `bluecity_routing.py`. The origins are drawn at random from the eligible nodes,
and every node is a destination. Writes a JSON record to `benchmarks/runs/`.
"""

import argparse

import numba
import numpy as np
import pandas as pd
from _common import (
    as_network,
    best_of,
    edges_record,
    load_network,
    peak_rss_gb,
    run_record,
    write_record,
)

from aperta import _kernel, od, routing


def run(net, nodes, origins, unreached, cutoff, reps):
    """The fastest of `reps` calls: of `route`, of the kernel in it, and of the searches alone."""
    pairs = od.all_reached(pd.Series(index=origins), nodes)
    args = {"edge_weight": "weight", "cutoff": cutoff}
    from_pos, to_all = net.node_pos(origins), np.flatnonzero(nodes["eligible"])
    # To one target that none of the searches finds, they run to the cutoff and write nothing
    to_none = net.node_pos([unreached])
    # Only numbers of pairs are kept: a table that is still there would add to the peak memory
    seconds, n_pairs = best_of(
        lambda: len(routing.route(net, pairs, max_pairs=None, **args).dest_pos), reps
    )
    peak_gb = peak_rss_gb()
    kernel, _ = best_of(
        lambda: sum(len(part.cost) for part in _kernel.reached(net, **args)(from_pos, to_all)),
        reps,
    )
    searching, _ = best_of(
        lambda: _kernel.search(net, origins=from_pos, targets=to_none, **args), reps
    )
    return {
        "cutoff": cutoff,
        "seconds": seconds,
        "seconds_kernel": kernel,
        "seconds_searching": searching,
        "block_share": (kernel - searching) / seconds,
        "pairs": n_pairs,
        "block_cells_per_pair": len(origins) * len(to_all) / n_pairs,
        "peak_rss_gb": peak_gb,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edges", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--cutoffs", type=float, nargs="+", default=[600.0, 3600.0])
    ap.add_argument("--origins", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3, help="the fastest run counts")
    args = ap.parse_args()
    record = run_record("all_reached", "aperta._kernel")

    node_id, head, tail, w, _ = load_network(args.edges, args.weight)
    # A node without edges, for the searches alone. Ids are all strings or all integers
    unreached = "unreached" if node_id.dtype == object else -1
    net = as_network(np.append(node_id, unreached), tail, head, weight=w)
    nodes = net.nodes
    # Sorted, so that the draw does not depend on how `Network` orders its nodes
    eligible = np.sort(nodes.index[nodes["eligible"]])
    origins = np.random.default_rng(args.seed).choice(eligible, args.origins, replace=False)
    loaded_gb = peak_rss_gb()
    print(
        f"graph: {len(node_id):,} nodes, {len(w):,} directed edges; {args.origins:,} origins x "
        f"{len(eligible):,} destinations; peak memory so far {loaded_gb:.1f} GB"
    )

    # Compiles what is not compiled yet
    run(net, nodes, origins[:20], unreached, min(args.cutoffs), 1)
    runs = []
    for cutoff in sorted(args.cutoffs):  # ascending: the peak memory only ever rises
        result = run(net, nodes, origins, unreached, cutoff, args.reps)
        runs.append(result)
        print(
            f"cutoff {cutoff:g}: {result['seconds']:.2f} s, of which searching "
            f"{result['seconds_searching']:.2f} s and {result['block_share']:.0%} on the blocks; "
            f"{result['pairs']:,} pairs, {result['block_cells_per_pair']:.1f} cells of the blocks "
            f"for each; peak memory {result['peak_rss_gb']:.1f} GB"
        )

    record |= {
        "input": {
            **edges_record(args.edges),
            "weight": args.weight,
            "nodes": len(node_id),
            "directed_edges": len(w),
            "origins": args.origins,
            "dests": len(eligible),
            "seed": args.seed,
            "threads": numba.get_num_threads(),
            "block_bytes": _kernel._BLOCK,
            "reps": args.reps,
        },
        "peak_rss_gb_loaded": loaded_gb,
        "runs": runs,
    }
    write_record(record)


if __name__ == "__main__":
    main()
