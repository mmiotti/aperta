"""Benchmark: Pandana vs the prototype of aperta's routing kernel, by workload category.

Pandana builds a contraction hierarchy when its network is created: it ranks nodes and adds
shortcut edges. It answers OD pairs with one point-to-point query each (`shortest_path_lengths`)
and "everything within a horizon" with a range query from every node (`aggregate`). The kernel runs
one Dijkstra search per origin, stopped at the horizon or once all of the origin's destinations
are reached. It has no preprocessing, so new edge weights cost it nothing, while Pandana rebuilds
its network.

Categories (the benchmarks README explains why each comes out the way it does):

- few or many destinations per origin (`--few`, `--many`), far away (anywhere in the network) or
  nearby (within the small horizon), from `--od-origins` origins;
- everything within the small or large horizon (`--small-horizon`, `--large-horizon`): the sum of
  node weights within the horizon, from every node;
- a subset of origins at both horizons (`--subset`, share of nodes), aperta's typical case:
  origins are the nodes that cells in the area of interest snap to. The kernel computes the subset,
  Pandana always computes every node.

Pandana is timed twice: with its contraction hierarchy reused (queries or `aggregate` only, as on
unchanged edge weights), and including its build (a one-off run, or any re-run after new edge
weights).

The large horizon from every node is the slowest category; for a quick run, use a smaller network.

The kernel renumbers its nodes for cache locality, the way `Network` does. Pandana runs without
`precompute`, which would hold every node's range in memory (too much on a national network); it
computes the same ranges inside `aggregate`, in the same total time. Both tools run on all threads
(OpenMP, numba); for a single-thread comparison, run with `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.
The kernel's results are checked against Pandana and SciPy.

Usage:
    python benchmarks/pandana_accessibility.py --edges <edges.csv> [--weight travel_time]
        [--small-horizon 900] [--large-horizon 3600] [--few 10] [--many 1000]
        [--od-origins 307] [--subset 0.1] [--seed 0] [--reps 3]

`--edges`: as in `bluecity_routing.py`. Node weights are random integers 0-9 (seeded), the same
for both sides. Writes a JSON record to `benchmarks/runs/`.
"""

import argparse
import os
import time

import numba
import numpy as np
import pandana
import pandas as pd
from _common import (
    best_of,
    edges_record,
    largest_scc,
    load_network,
    od_workload,
    peak_rss_gb,
    run_record,
    write_record,
)
from _prototype_kernel import Router
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def cheapest_edges(tail, head, w):
    """One edge per (tail, head), the cheapest: shortest distances are unchanged, and SciPy's
    sparse matrices would otherwise sum parallel edges."""
    df = pd.DataFrame({"from": tail, "to": head, "w": w})
    return df.groupby(["from", "to"], as_index=False)["w"].min()


def pandana_network(n, edges):
    """Pandana network on node ids 0..n-1, directed. Coordinates are zeros: Pandana only uses
    them for nearest-node lookups, which this benchmark doesn't make."""
    xy = pd.Series(np.zeros(n))
    return pandana.Network(
        node_x=xy,
        node_y=xy,
        edge_from=edges["from"],
        edge_to=edges["to"],
        edge_weights=edges[["w"]],
        twoway=False,
    )


def pandana_aggregate(net, n, node_w, horizon):
    net.set(pd.Series(np.arange(n)), variable=node_w, name="w")
    res = net.aggregate(horizon, type="sum", decay="flat", name="w")
    return res.reindex(np.arange(n)).to_numpy()


def pandana_run(n, edges, node_w, horizons):
    """One run on a fresh Pandana network: the build time, then the time and sums of
    `aggregate` for each horizon. No `precompute`: it holds every node's range in memory, and a
    second call on the same network doubles every sum (Pandana 0.8)."""
    t0 = time.perf_counter()
    net = pandana_network(n, edges)
    times, sums = [time.perf_counter() - t0], []
    for h in horizons:
        t0 = time.perf_counter()
        sums.append(pandana_aggregate(net, n, node_w, h))
        times.append(time.perf_counter() - t0)
    return np.array(times), sums, net


def od_sets(scc, A, n_orig, counts, horizon, seed):
    """OD workloads for each destination count: far away (anywhere in the largest strongly
    connected component), then nearby (within `horizon` of the origin, all of them where fewer
    exist, with their SciPy costs). Every workload has the same origins: `od_workload` draws them
    first from `seed`."""
    od = []
    for k in counts:
        origins, t_ptr, t_nodes = od_workload(scc, n_orig, k, seed)
        od.append({"where": "far away", "dests": k, "t_ptr": t_ptr, "t_nodes": t_nodes})
    near = []
    for chunk in np.array_split(origins, -(-n_orig // 32)):
        for o, row in zip(chunk, dijkstra(A, indices=chunk, limit=horizon)):
            cand = np.flatnonzero(np.isfinite(row))
            cand = cand[cand != o]
            near.append((cand, row[cand]))
    rng = np.random.default_rng(seed + 1)
    for k in counts:
        picks = [rng.choice(len(c), min(k, len(c)), replace=False) for c, _ in near]
        t_ptr = np.concatenate([[0], np.cumsum([len(p) for p in picks])]).astype(np.int64)
        t_nodes = np.concatenate([c[p] for (c, _), p in zip(near, picks)]).astype(np.int64)
        costs = np.concatenate([d[p] for (_, d), p in zip(near, picks)])
        od.append(
            {"where": "nearby", "dests": k, "t_ptr": t_ptr, "t_nodes": t_nodes, "scipy": costs}
        )
    for q in od:
        q["origins"] = origins
        q["sources"] = np.repeat(origins, np.diff(q["t_ptr"]))  # one per pair, for Pandana
    return od


def faster(t_pd, t_k):
    r = t_pd / t_k
    if 1 / 1.1 < r < 1.1:
        return "about equal"
    return f"kernel {r:.1f}×" if r > 1 else f"Pandana {1 / r:.1f}×"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edges", required=True)
    ap.add_argument("--weight", default="travel_time")
    ap.add_argument("--small-horizon", type=float, default=900.0, help="in units of --weight")
    ap.add_argument("--large-horizon", type=float, default=3600.0, help="in units of --weight")
    ap.add_argument("--few", type=int, default=10, help="destinations per origin")
    ap.add_argument("--many", type=int, default=1000, help="destinations per origin")
    ap.add_argument("--od-origins", type=int, default=307)
    ap.add_argument("--subset", type=float, default=0.1, help="share of nodes as origins")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    record = run_record(
        "pandana_accessibility",
        "benchmarks/_prototype_kernel.py",
        pandana=getattr(pandana, "__version__", "unknown"),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
    )
    horizons = [args.small_horizon, args.large_horizon]

    def fmt_h(h):
        return f"{h / 60:g} min" if args.weight == "travel_time" else f"{h:g}"

    node_id, head, tail, w, _ = load_network(args.edges, args.weight)
    n = len(node_id)
    edges = cheapest_edges(tail, head, w)
    A = csr_matrix((edges["w"], (edges["from"], edges["to"])), shape=(n, n))
    rng = np.random.default_rng(args.seed)
    node_w = rng.integers(0, 10, n).astype(np.float64)
    subset = np.sort(rng.choice(n, round(args.subset * n), replace=False)).astype(np.int64)
    sample = rng.choice(n, 50, replace=False)
    scc = largest_scc(n, tail, head)
    od = od_sets(scc, A, args.od_origins, [args.few, args.many], args.small_horizon, args.seed)
    print(
        f"graph: {n:,} nodes, {len(w):,} directed edges; horizons {fmt_h(horizons[0])} and "
        f"{fmt_h(horizons[1])}; OD lists from {args.od_origins} origins"
    )

    # Pandana: best time per step over the repetitions (network, aggregate per horizon), then
    # point-to-point queries for the OD lists
    runs = [pandana_run(n, edges, node_w, horizons) for _ in range(args.reps)]
    t_pd = np.min([t for t, _, _ in runs], axis=0)
    _, pd_sums, net = runs[-1]
    pd_od = [
        best_of(
            lambda q=q: np.asarray(net.shortest_path_lengths(q["sources"], q["t_nodes"])),
            args.reps,
        )
        for q in od
    ]

    # Kernel, nodes renumbered
    t0 = time.perf_counter()
    router = Router(n, head, tail, w)
    t_prep = time.perf_counter() - t0
    q0 = od[0]
    t0 = time.perf_counter()
    router.costs(q0["origins"][:1], q0["t_ptr"][:2], q0["t_nodes"][: q0["t_ptr"][1]])
    t_first = time.perf_counter() - t0
    router.cumulative(sample[:2], horizons[0], node_w)  # warm up
    everyone = np.arange(n, dtype=np.int64)
    k_sums = [
        best_of(lambda h=h: router.cumulative(everyone, h, node_w), args.reps) for h in horizons
    ]
    k_subsets = [
        best_of(lambda h=h: router.cumulative(subset, h, node_w), args.reps) for h in horizons
    ]
    k_od = [
        best_of(lambda q=q: router.costs(q["origins"], q["t_ptr"], q["t_nodes"]), args.reps)
        for q in od
    ]
    reach = [float(router.cumulative(q0["origins"], h, np.ones(n)).mean()) for h in horizons]

    # Checks: kernel vs SciPy (sample of sums, nearby OD costs) and vs Pandana
    sp = (np.isfinite(dijkstra(A, indices=sample, limit=horizons[0])) * node_w).sum(axis=1)
    diffs = [np.max(np.abs(k_sums[0][1][sample] - sp))]
    diffs += [np.max(np.abs(k[1] - q["scipy"])) for k, q in zip(k_od, od) if "scipy" in q]
    checks = {
        "max_diff_vs_scipy": float(max(diffs)),
        "equal_to_pandana_share_small": float(
            np.mean(np.isclose(k_sums[0][1], pd_sums[0], rtol=1e-9, atol=1e-9))
        ),
        "p99_rel_diff_vs_pandana": float(
            max(
                np.percentile(np.abs(k[1] - p) / np.maximum(k[1], 1), 99)
                for k, p in zip(k_sums, pd_sums)
            )
        ),
        "max_od_cost_diff_vs_pandana": float(
            max(np.max(np.abs(k[1] - p[1])) for k, p in zip(k_od, pd_od))
        ),
        "subset_matches_all_nodes": all(
            np.array_equal(k[1], ks[1][subset]) for k, ks in zip(k_subsets, k_sums)
        ),
    }
    print(
        "checks:",
        ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in checks.items()
        ),
    )

    # Report: Pandana with its contraction hierarchy reused (queries or aggregate only, as on
    # unchanged edge weights) and including its build (a one-off run, or after new edge weights)
    pd_threads = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count())
    k_threads = numba.get_num_threads()
    t_build = t_pd[0]
    rows = [
        (
            f"{('Few', 'Many')[i % 2]} destinations per origin ({q['dests']:,}), {q['where']}",
            pd_od[i][0],
            k_od[i][0],
        )
        for i, q in enumerate(od)
    ]
    # Each horizon: from all nodes, then from the subset. Pandana always computes every node, so
    # the subset row gets its all-nodes time
    for j, h in enumerate(horizons):
        everything = f"Everything within {fmt_h(h)}"
        rows += [(f"{everything}, from all nodes", t_pd[1 + j], k_sums[j][0])]
        rows += [(f"{everything}, from {args.subset:.0%} of nodes", t_pd[1 + j], k_subsets[j][0])]

    def cell(t_p, t_k):
        return f"{t_p * 1000:,.0f} ms ({faster(t_p, t_k)})"

    print(
        f"\n{'category':47} {f'kernel {k_threads} thr':>13}   "
        f"{f'Pandana {pd_threads} thr, CH reused':27} Pandana, incl. CH build"
    )
    for name, t_p, t_k in rows:
        print(
            f"{name:47} {f'{t_k * 1000:,.0f} ms':>13}   {cell(t_p, t_k):27} "
            + cell(t_p + t_build, t_k)
        )
    print(
        f"\nFar away: anywhere in the network; nearby: within {fmt_h(horizons[0])}.\n"
        f"CH reused: Pandana's queries or aggregate only, as on unchanged edge weights. "
        f"Incl. CH build: plus\nPandana's network build ({t_build:.1f} s), as in a one-off run "
        f"or after new edge weights. The kernel has\nno build; its one-time node renumbering "
        f"took {t_prep:.2f} s.\nThe kernel's time for a subset of origins scales with its share.\n"
        f"Nodes within reach of an origin, on average: "
        f"{reach[0]:,.0f} within {fmt_h(horizons[0])} and {reach[1]:,.0f} within "
        f"{fmt_h(horizons[1])}, of {n:,}."
    )
    if pd_threads != k_threads:
        print("Pandana and the kernel ran on different thread counts: not a like-for-like run.")

    record |= {
        "input": {
            **edges_record(args.edges),
            "weight": args.weight,
            "nodes": n,
            "directed_edges": len(w),
            "pandana_edges": len(edges),
            "small_horizon": args.small_horizon,
            "large_horizon": args.large_horizon,
            "mean_nodes_within": {"small": reach[0], "large": reach[1]},
            "few": args.few,
            "many": args.many,
            "od_origins": args.od_origins,
            "subset": args.subset,
            "pandana_threads": pd_threads,
            "kernel_threads": k_threads,
            "seed": args.seed,
            "reps": args.reps,
        },
        "pandana_ms": {
            "network": t_pd[0] * 1000,
            "aggregate_small": t_pd[1] * 1000,
            "aggregate_large": t_pd[2] * 1000,
        },
        "rows": [
            {
                "category": name,
                "kernel_ms": t_k * 1000,
                "pandana_ch_reused_ms": t_p * 1000,
                "pandana_incl_build_ms": (t_p + t_build) * 1000,
            }
            for name, t_p, t_k in rows
        ],
        "kernel_renumbering_s": t_prep,
        "kernel_first_call_s": t_first,
        "peak_rss_gb": peak_rss_gb(),
        "checks": checks,
    }
    write_record(record)


if __name__ == "__main__":
    main()
