"""Benchmark: aperta's routing on an OD set shaped like a request of bluecity-viz.

307 origins with 249 destinations each, drawn from the largest strongly connected component of
the network. Every task runs on one thread and on all threads. Three of them call the kernel
itself:

- `costs`: costs only;
- `sums_counts`: two sums along each route, and the number of routes over each edge;
- `routes`: the edges of every route.

The others are the public functions that a request goes through, with the way from node ids to
positions and back: `route` without and with the two sums, `edge_volumes` and `route_set`.

Usage:
    python benchmarks/bluecity_routing.py --edges <edges.csv> [--weight travel_time]
        [--feature <col>] [--origins 307] [--dests 249] [--seed 0] [--reps 3]

`--edges`: a CSV with either an atlas-style `edge_id` column (`u:v:k`) or `u` and `v` columns,
plus the weight column. `--feature`: a second per-edge column to sum along routes (default: the
number of edges per route). Writes a JSON record to `benchmarks/runs/`, and the node ids of the
OD set next to it.
"""

import argparse

import numba
import numpy as np
import pandas as pd
from _common import (
    as_network,
    best_of,
    edges_record,
    largest_scc,
    load_network,
    od_workload,
    peak_rss_gb,
    run_record,
    write_od,
    write_record,
)

from aperta import _kernel, flows, routing
from aperta.od import ODTable
from aperta.routing import RouteFeature


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edges", required=True)
    ap.add_argument("--weight", default="travel_time")
    ap.add_argument("--feature", default=None)
    ap.add_argument("--origins", type=int, default=307)
    ap.add_argument("--dests", type=int, default=249)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3, help="the best one counts; at least 2")
    args = ap.parse_args()
    if args.reps < 2:
        ap.error("--reps must be at least 2: the first call of a task may compile")
    record = run_record("bluecity_routing", "aperta._kernel")

    node_id, head, tail, w, f = load_network(args.edges, args.weight, args.feature)
    n = len(node_id)
    origins, t_ptr, t_nodes = od_workload(
        largest_scc(n, tail, head), args.origins, args.dests, args.seed
    )
    print(
        f"graph: {n:,} nodes, {len(w):,} directed edges; workload: {args.origins} origins x "
        f"{args.dests} destinations = {len(t_nodes):,} pairs"
    )

    net = as_network(node_id, tail, head, weight=w, feature=f)
    # The OD set in the three forms the functions take: positions, a table of pairs, and trips
    pairs = net.node_pos(node_id[origins]), net.node_pos(node_id[t_nodes]), t_ptr
    dests, dest_pos = np.unique(t_nodes, return_inverse=True)
    table = ODTable.from_arrays(node_id[origins], node_id[dests], t_ptr, dest_pos)
    trips = pd.DataFrame(
        {"orig": np.repeat(node_id[origins], args.dests), "dest": node_id[t_nodes], "weight": 1}
    )
    both = [RouteFeature("weight"), RouteFeature("feature")]
    summed = [_kernel.Feature(net.edges[name]) for name in ("weight", "feature")]
    one_each = np.ones(len(t_nodes))
    tasks = {
        "costs": lambda k: _kernel.search(net, "weight", *pairs, threads=k),
        "sums_counts": lambda k: _kernel.search(
            net, "weight", *pairs, features=summed, target_weight=one_each, threads=k
        ),
        "routes": lambda k: _kernel.routes(net, "weight", *pairs, threads=k),
        "route": lambda k: routing.route(net, table, edge_weight="weight", threads=k),
        "route with 2 sums": lambda k: routing.route(
            net, table, edge_weight="weight", features=both, threads=k
        ),
        "edge_volumes": lambda k: flows.edge_volumes(net, trips, edge_weight="weight", threads=k),
        "route_set": lambda k: routing.route_set(net, table, edge_weight="weight", threads=k),
    }
    all_threads = numba.config.NUMBA_NUM_THREADS
    t_first, _ = best_of(lambda: tasks["sums_counts"](all_threads), 1)
    # The best of several calls, so a first one that compiles does not count. All threads first:
    # a laptop gets slower once it is hot
    ms = {
        threads: {
            name: best_of(lambda task=task: task(threads), args.reps)[0] * 1000
            for name, task in tasks.items()
        }
        for threads in sorted({1, all_threads}, reverse=True)
    }

    print(f"\n{'task':18}" + "".join(f"{f'{t} thr':>12}" for t in ms))
    for name in tasks:
        print(f"{name:18}" + "".join(f"{ms[t][name]:9.0f} ms" for t in ms))
    print(f"first call in this process: {t_first:.2f} s")

    record |= {
        "input": {
            **edges_record(args.edges),
            "weight": args.weight,
            "feature": args.feature,
            "nodes": n,
            "directed_edges": len(w),
            "origins": args.origins,
            "dests": args.dests,
            "pairs": len(t_nodes),
            "seed": args.seed,
            "od_ids": write_od(trips[["orig", "dest"]]),
            "reps": args.reps,
        },
        "kernel_ms": ms,
        "kernel_first_call_s": t_first,
        "peak_rss_gb": peak_rss_gb(),
    }
    write_record(record)


if __name__ == "__main__":
    main()
