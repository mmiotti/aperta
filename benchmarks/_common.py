"""Helpers shared by the benchmark scripts: network loading, workloads, timing and run records."""

import datetime
import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from aperta.network import Network, _largest_component

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load_network(path, weight, feature=None):
    """Directed graph from an edge table.

    The table has an atlas-style `edge_id` column (`u:v:k`) or `u` and `v` columns, plus the
    `weight` column and optionally a `feature` column (default: ones). Self-loops and edges with
    a non-positive or non-finite weight are dropped, but none for its feature: the graph is the
    same whatever is summed. Returns the ids of the nodes, then head, tail, w, f per edge, in
    which a node is its position among the ids."""
    df = pd.read_csv(path, usecols=lambda c: c in {"edge_id", "u", "v", weight, feature})
    if "edge_id" in df:
        uvk = df["edge_id"].astype(str).str.split(":", expand=True)
        u_id, v_id = uvk[0].to_numpy(), uvk[1].to_numpy()
    else:
        u_id, v_id = df["u"].to_numpy(), df["v"].to_numpy()
    w = df[weight].to_numpy(dtype=np.float64)
    f = df[feature].to_numpy(dtype=np.float64) if feature else np.ones(len(df))
    keep = np.isfinite(w) & (w > 0) & (u_id != v_id)
    u_id, v_id, w, f = u_id[keep], v_id[keep], w[keep], f[keep]
    node_id, node = np.unique(np.concatenate([u_id, v_id]), return_inverse=True)
    tail, head = np.split(node, 2)
    return node_id, head, tail, w, f


def as_network(node_id, tail, head, **edge_columns):
    """The graph of `load_network` as aperta's `Network`. The edge tables have no coordinates and
    routing needs none, so they are zeros."""
    zeros = np.zeros(len(node_id))
    return Network.from_arrays(
        node_id, zeros, zeros, node_id[tail], node_id[head], edge_columns=edge_columns
    )


def largest_scc(n, tail, head):
    """Nodes of the largest strongly connected component, ascending."""
    return np.flatnonzero(_largest_component(tail, head, n))


def od_workload(scc, n_orig, n_dest, seed):
    """bluecity-shaped OD set: `n_orig` origins with `n_dest` destinations each, all drawn from
    `scc` (so every pair is connected), no origin among its own destinations. Returns the
    origins and their targets as CSR (`t_ptr`, `t_nodes`)."""
    rng = np.random.default_rng(seed)
    origins = rng.choice(scc, n_orig, replace=False).astype(np.int64)
    dests = [rng.choice(scc[scc != o], n_dest, replace=False) for o in origins]
    t_ptr = np.arange(n_orig + 1, dtype=np.int64) * n_dest
    return origins, t_ptr, np.concatenate(dests).astype(np.int64)


def best_of(fn, reps):
    """Best wall time over `reps` calls, and the last call's result."""
    best, res = np.inf, None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t0)
    return best, res


@numba.njit(cache=True)
def _loop(n):
    x = 1.0
    for _ in range(n):
        x = x * 1.0000001 + 1e-9
    return x


def reference_loop_ms():
    """Time of a fixed loop on one thread. Taken before and after a run, it shows a machine that
    was slowed down, by other work or by heat: the load average does not always."""
    _loop(1)  # compiled, or loaded, before it is timed
    return best_of(lambda: _loop(150_000_000), 2)[0] * 1000


def peak_rss_gb():
    """The most memory this process has held at once so far."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9  # macOS gives bytes, Linux KB


def git_sha():
    """The commit that is checked out, with `-dirty` after it if a tracked file was changed."""
    try:
        return subprocess.run(
            ["git", "-C", str(HERE), "describe", "--always", "--dirty", "--exclude=*"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_record(benchmark, kernel, **versions):
    """Header of a run record: time, git sha, machine (with its load) and library versions."""
    return {
        "benchmark": benchmark,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "aperta_git_sha": git_sha(),
        "kernel": kernel,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "load_avg_1min": os.getloadavg()[0],  # before the run
            "reference_loop_ms": [reference_loop_ms()],  # `write_record` adds the one after it
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            **versions,
        },
    }


def edges_record(path):
    """Which edge table a run read: the end of its path (scenario/folder/file) and its hash."""
    path = Path(path).resolve()
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"edges": "/".join(path.parts[-3:]), "edges_sha256": digest}


def write_od(od):
    """Writes a table of node ids (`orig`, `dest`) to `runs/od_<hash>.csv.gz`, unless that file
    is there, and returns its name. The hash is that of the ids: records that name the same file
    ran on the same pairs."""
    text = od.to_csv(index=False).encode()
    out = RUNS / f"od_{hashlib.sha256(text).hexdigest()[:12]}.csv.gz"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(gzip.compress(text, mtime=0))
    return out.name


def write_record(record):
    """Writes `record` to `runs/<date>-<HHMMSS>_<git sha>_<machine>_<benchmark>.json`, with the
    reference loop once more."""
    loop_ms = record["machine"]["reference_loop_ms"]
    loop_ms.append(reference_loop_ms())
    print(f"reference loop before and after: {loop_ms[0]:.0f} and {loop_ms[1]:.0f} ms")
    machine = f"{platform.machine()}-{os.cpu_count()}cpu"  # no hostname: records go into git
    stamp = record["time"].replace("T", "-").replace(":", "")
    name = f"{stamp}_{record['aperta_git_sha']}_{machine}_{record['benchmark']}.json"
    RUNS.mkdir(exist_ok=True)
    (RUNS / name).write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nwrote {(RUNS / name).relative_to(HERE.parent)}")
