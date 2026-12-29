"""
Routing: network costs, what is collected along the routes, and the routes themselves.

Three functions work on a `Network`. They route alike and differ in what they take and return:

  - `route`: a table of costs between nodes, for the pairs of a builder in `od`.
  - `one_to_one`: a row of costs for each pair of nodes in two lists, such as trips.
  - `route_set`: the edges of each route, as a `RouteSet`, for a table of trips or of pairs.

The other functions work on a `networkx.Graph` (and its multi/directed variants).
Two engines, picked by query shape:

  - **one-to-many / many-to-many**: scipy CSR Dijkstra (with optional cutoff).
    `tiered_path_costs`, `tiered_path_aggregate`. Scipy's per-origin SSSP
    amortizes across all targets sharing that origin and supports a
    Dijkstra `limit=` to bound the frontier expansion.

  - **one-to-one**: networkx bidirectional Dijkstra. Empirically faster
    than scipy CSR for unique-source per-trip queries (bidirectional
    pruning halves the explored node count; no per-call C-boundary
    overhead). `shortest_path_metrics_one_to_one` (with edge-feature
    aggregation), `shortest_path_costs_one_to_one` (cost-only, lean).

The module also exposes the edge-weighting layer used by both engines:
`apply_edge_weights` runs a user-supplied callable on each edge and writes
the result to a named edge attribute. `mask_excluded_edges` wraps a weight
callable to return cost = ∞ for edges flagged by
`routing_prep.prepare_network` as non-traversable for a given mode.

Why no contraction-hierarchy backend (Pandana / OSRM): aperta's routing
workflow is one-shot Dijkstra on a *live* graph whose edge weights are
routinely mutated (calibration loop, scenario comparison, time-of-day
variants). Preprocess-once-reuse-many fights this pattern.

A future `RoutingProfile` class will bundle the duration callable +
parameters + graph into one object; for now, callers compose the pieces.
"""

import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, NamedTuple, TypeVar

import networkx as nx
import numpy as np
import pandas as pd

from aperta import _kernel
from aperta.errors import DataError
from aperta.network import Network, _as_numbers, _check_length
from aperta.od import (
    ODTable,
    _add_by_row,
    _AllReached,
    _check_size,
    _merged,
    _node_layers,
    _node_pairs,
    _rows_of,
    _sum_by_row,
)
from aperta.od_pairs import TieredODNodePairs, TieredODPairs

# ---------------------------------------------------------------------------
# Routing on a `Network`
# ---------------------------------------------------------------------------

# The pairs of `od.all_reached` are found by routing some origins at a time to all destinations.
# About how many bytes the costs and features of these origins take: on 700,000 nodes, a tenth of
# it doubles the time, and twice as much saves none
_BLOCK = 500_000_000
# The number of origins from which the number of pairs is estimated
_SAMPLE = 100
# What an error advises
_REACH_LESS = "Lower the `cutoff`, pass fewer places"


@dataclass(frozen=True)
class RouteFeature:
    """A network column to reduce along each route, such as its length or its steepest edge.

        RouteFeature("length")                              # meters traveled
        RouteFeature("stress", agg="mean")                  # per meter traveled
        RouteFeature("stress", agg="mean", weight="time")   # per second traveled
        RouteFeature("signal", on="node")                   # signals passed on the way

    Where there is nothing to reduce, a sum is 0 and a mean, minimum or maximum is missing (NaN):
    on the route from a node to itself, for a feature of the nodes on a route of one edge, and
    for a mean whose weights add up to 0.

    Attributes:
        column: The column, of numbers or booleans.
        agg: "sum", "mean", "min" or "max".
        on: "edge": the column is one of the edges, reduced over all edges of the route. "node":
            it is one of the nodes, reduced over those between the two ends of the route.
        weight: The edge column that weights a mean along edges. Nodes count equally.
        name: Name of the result. None: the column's for a sum, else `<column>_<agg>`.
    """

    column: str
    agg: str = "sum"
    on: str = "edge"
    weight: str = "length"
    name: str | None = None

    def __post_init__(self):
        if self.agg not in _kernel._AGG or self.on not in ("edge", "node"):
            raise DataError(
                "`agg` must be sum, mean, min or max, and `on` edge or node: "
                f"not {self.agg!r} on {self.on!r}."
            )

    @property
    def _out(self) -> str:
        default = self.column if self.agg == "sum" else f"{self.column}_{self.agg}"
        return self.name or default

    def _values(self, net: Network) -> _kernel.Feature:
        """The columns this feature needs, in the form the kernel reads."""
        is_weighted = self.agg == "mean" and self.on == "edge"
        return _kernel.Feature(
            net._numbers(self.column, "edges" if self.on == "edge" else "nodes"),
            self.agg,
            self.on,
            weight=net._numbers(self.weight, "edges") if is_weighted else None,
        )


def route(
    net: Network,
    pairs,
    *,
    edge_weight,
    snap=None,
    cutoff: float | None = None,
    features: Iterable[RouteFeature] = (),
    out: str = "time_net",
    max_pairs: float | None = 1e9,
    threads: int | None = None,
) -> ODTable:
    """Costs on the network for pairs of places, and what is collected along the routes.

    Routes run from node to node, so the result is a table between nodes. `snap` says which node
    each place has. The table lists each origin node once, with every node that a pair of one of
    its places leads to. Without a `snap`, its rows are the pairs, a repeated one once. The costs
    are those on the network alone, without the ways between a place and its node:
    `costs.door_to_door` adds them and returns the pairs of places.

    **What is not routed.**

    - An id that the snap or the network does not hold raises.
    - A place without a node (a missing value in the snap) is not in the table.
    - A node outside the network's node column `eligible` raises as an origin. As a destination
      it is in the table, with a missing cost (NaN), and is not searched for.

    That column does not depend on the weights, so a snap stays valid when they change, and a
    closed edge never makes a route raise. A destination that no way leads to, or none within the
    cutoff, has a cost of `inf`. Where the cost is missing or infinite, the features are missing.

    **Pairs that the cutoff defines.** With the pairs of `od.all_reached`, the table holds the
    destination nodes that each origin node reaches within the `cutoff`, itself included if it is
    one of them, and no others: neither those further away nor those that are not eligible. So
    other edge weights give other rows. To route them on the same rows, pass the table as `pairs`.

    **The way back.** The same pairs, routed on a network built with `u` and `v` swapped, give the
    cost from each destination to its origin.

    **Threads.** Calls on more than one thread queue at a lock and run one after the other: two at
    once could end the process. The lock covers aperta's own calls only, not other numba code
    that runs in parallel in the same process. Calls with `threads=1` take no lock and start no
    thread, so they can run at the same time in several Python threads.

    Args:
        net: The network.
        pairs: What to route: a pairs object (`od.flat`, `od.all_reached`), or a table of your own
            (`ODTable`), of which only the pairs are read. A table that `route` returned serves
            for further routes on the same network, without a `snap`: its ids are node ids.
        edge_weight: Name of an edge column, or one value per edge in the order of `net.edges`:
            the cost of passing it, from 0 up. `inf` closes an edge.
        snap: The node of each place: a Series of node ids indexed by the ids of the places, or a
            table with a column `node_id` and that index. One that holds the places of both
            layers, or a dict with one for each, keyed `orig` and `dest`. None: the ids of the
            places are node ids.
        cutoff: Highest cost to search to, inclusive. None: search until every destination that
            can be reached is found. The pairs of `od.all_reached` need one; `np.inf` gives
            every pair that has a way.
        features: What to collect along the routes, a column for each.
        out: Name of the cost column.
        max_pairs: Raise if the result has more pairs of nodes than this; each takes 4 bytes, and
            4 more per column. Listed pairs are counted before anything is routed, those beyond
            the cutoff too. For `od.all_reached`, if there could be more, the number is first
            estimated from the routes of 100 origins, and then counted as the table grows.
            None: no limit.
        threads: Threads to use; None: as many as numba does. The result does not depend on it.

    Returns:
        A table between nodes, with costs and features as float32. It keeps the fingerprints of
        the network, the pairs and the snap it was routed for; with a routed table as `pairs`,
        those of the pairs and the snap that table was routed for.

    Raises:
        DataError: on ids and origins that cannot be routed (above); on edge weights that are
            negative or missing, or that add up to more than a float32 holds; on a feature whose
            column is missing or holds text, and two columns of one name; on a cutoff below 0,
            and on none for `od.all_reached`; on a table between nodes that comes with a `snap`
            or belongs to another network; and on more pairs than `max_pairs`.
    """
    names, search = _prepared(net, edge_weight, features, out, cutoff=cutoff, threads=threads)
    pair_size = 4 + 4 * len(names)  # bytes: the destination, and a float32 for each column
    table, orig_nodes, dest_nodes, orig_row, dest_col = _node_layers(net, pairs, snap)
    is_eligible = net._eligible[dest_nodes]
    if isinstance(pairs, _AllReached):
        if cutoff is None:
            raise DataError(
                "The pairs of `od.all_reached` need a `cutoff`: they are those within it. "
                "`cutoff=np.inf` gives every pair that has a way."
            )
        offsets, dest_pos, *found_columns = _all_reached(
            search, orig_nodes, dest_nodes, is_eligible, max_pairs, pair_size
        )
        columns = dict(zip(names, found_columns))
        return replace(table, offsets=offsets, dest_pos=dest_pos, _columns=columns)

    table = _merged(table, pairs, orig_row, dest_col, max_pairs, pair_size)
    is_eligible = is_eligible[table.dest_pos]
    searched = table if is_eligible.all() else table.filter(is_eligible)
    targets = dest_nodes.astype(np.int32)[searched.dest_pos]  # one per pair, so int32
    found = search(orig_nodes, targets, searched.offsets)
    columns = dict(zip(names, [found.cost, *found.features]))
    if searched is not table:
        for name, values in columns.items():
            columns[name] = np.full(len(is_eligible), np.nan, np.float32)
            columns[name][is_eligible] = values
    return replace(table, _columns=columns)


def _prepared(
    net: Network, edge_weight, features: Iterable[RouteFeature], out: str, **kwargs
) -> tuple[list[str], Callable[..., _kernel.Found]]:
    """The names of the columns a route returns, that of the cost first, and the search that finds
    their values. It has read the network's columns, so a wrong one raises here: before the pairs
    are listed, which can take long."""
    features = list(features)  # read more than once
    for feature in features:
        if not isinstance(feature, RouteFeature):
            raise DataError(f"`features` takes RouteFeatures, not {feature!r}.")
    names = [out, *(feature._out for feature in features)]
    if len(set(names)) < len(names):
        raise DataError(f"Two columns of the result would have the same name: {names}.")
    weight = net._edge_weight(edge_weight)
    collected = [feature._values(net) for feature in features]
    return names, partial(_kernel.search, net, weight, features=collected, **kwargs)


def _all_reached(
    search: Callable[..., _kernel.Found],
    orig_nodes: np.ndarray,
    dest_nodes: np.ndarray,
    is_eligible: np.ndarray,
    max_pairs: float | None,
    pair_size: int,
) -> list[np.ndarray]:
    """The pairs of origins and destinations that `search` reaches: offsets, the position of each
    pair's destination in `dest_nodes`, its cost, and its features. Raises if there are more than
    `max_pairs` (see `_check_size`).

    Some origins at a time are routed to all destinations, which fills a block of origins x
    destinations for the costs and for each feature. Of these, the pairs reached are kept."""
    dest_pos = np.flatnonzero(is_eligible).astype(np.int32)
    targets = dest_nodes[dest_pos]
    row_size = (pair_size - 4) * max(1, len(targets))  # bytes: a block has no destinations
    step = max(1, _BLOCK // row_size)

    def reached_from(origins: np.ndarray) -> Iterator[list[np.ndarray]]:
        for some in np.split(origins, np.arange(step, len(origins), step)):
            # In a variable, a block would still be there while the next one is filled
            yield _reached(search(some, targets), dest_pos)

    n_origins = len(orig_nodes)
    if max_pairs is not None and n_origins * len(targets) > max_pairs and n_origins > _SAMPLE:
        _check_estimate(reached_from, orig_nodes, max_pairs, pair_size)

    n_pairs, parts = 0, []
    for kept in reached_from(orig_nodes):
        parts.append(kept)
        n_pairs += len(kept[1])
        _check_size(n_pairs, max_pairs, pair_size, "at least ", _REACH_LESS)
    sizes, *columns = [_next_column(parts) for _ in range(len(parts[0]))]
    return [np.append(0, np.cumsum(sizes)), *columns]


def _reached(found: _kernel.Found, dest_pos: np.ndarray) -> list[np.ndarray]:
    """What is kept of a search from some origins to shared targets: the number of targets that
    each origin reaches, and for each of these its value in `dest_pos`, its cost and features."""
    is_reached = np.isfinite(found.cost)
    blocks = np.broadcast_to(dest_pos, is_reached.shape), found.cost, *found.features
    return [np.count_nonzero(is_reached, axis=1), *(block[is_reached] for block in blocks)]


def _next_column(parts: list[list[np.ndarray]]) -> np.ndarray:
    """The first arrays of all parts as one. Each is taken out of its part and let go once it is
    copied: with `np.concatenate`, the whole column would be there twice."""
    column = np.empty(sum(len(part[0]) for part in parts), parts[0][0].dtype)
    end = 0
    for part in parts:
        values = part.pop(0)
        start, end = end, end + len(values)
        column[start:end] = values
    return column


def _check_estimate(
    reached_from: Callable[[np.ndarray], Iterator[list[np.ndarray]]],
    origins: np.ndarray,
    max_pairs: float,
    pair_size: int,
) -> None:
    """Raises if the origins reach more pairs than `max_pairs`, going by a sample of them."""
    sample = np.random.default_rng(0).choice(origins, _SAMPLE, replace=False)
    # Not timed: the first search may compile the kernel. Two origins, since only a search from
    # more than one runs on numba's threads, and the first of these compiles more
    list(reached_from(sample[:2]))
    scale = len(origins) / _SAMPLE
    start = time.perf_counter()
    n_pairs = scale * sum(len(kept[1]) for kept in reached_from(sample))
    minutes = scale * (time.perf_counter() - start) / 60
    takes = f"about {minutes:,.1f} minutes (estimated from {_SAMPLE} origins)"
    advice = f"The routes would take {takes}. {_REACH_LESS}"
    _check_size(n_pairs, max_pairs, pair_size, "about ", advice)
    logging.info(f"Routing about {n_pairs:,.0f} pairs, which takes {takes}.")


def one_to_one(
    net: Network,
    orig,
    dest,
    *,
    edge_weight,
    features: Iterable[RouteFeature] = (),
    out: str = "time_net",
    threads: int | None = None,
) -> pd.DataFrame:
    """Costs on the network for single pairs of nodes, such as trips, and what is collected along
    their routes: a row for each pair, in their order.

    The i-th origin goes with the i-th destination, whatever the index of a Series. A pair can be
    there twice, and there is one search per distinct origin.

    What is not routed is as in `route`: a node that the network does not hold raises, and so does
    an origin that is not eligible. A pair with a missing node (None or NaN), or to a destination
    that is not eligible, has a missing cost (NaN); one without a way has a cost of `inf`. Either
    way, its features are missing.

    Args:
        net: The network.
        orig, dest: Node ids, as many origins as destinations. For trips between places, the
            nodes come from their snap: `trips["orig"].map(nodes)` keeps the index of the trips.
        edge_weight, features, out, threads: As in `route`.

    Returns:
        A table with the cost and a column for each feature, as float32. Its index is that of
        `orig` if this is a Series, else the row number.

    Raises:
        DataError: on two inputs of unequal length, on nodes that cannot be routed (above), and on
            edge weights and features as in `route`.
    """
    _check_length(dest, len(orig), "dest", "origins")
    names, search = _prepared(net, edge_weight, features, out, threads=threads)
    trips = pd.DataFrame({"orig": pd.Index(orig), "dest": pd.Index(dest)}, copy=False)
    *node_pairs, of_row = _node_pairs(net, trips, snap=None)
    found = search(*node_pairs)
    table = pd.DataFrame(dict(zip(names, [found.cost, *found.features])))
    index = orig.index if isinstance(orig, pd.Series) else range(len(orig))
    # A row that is not searched asks for a pair after the last one, so its values are missing
    return table.reindex(of_row).set_axis(index)


@dataclass(frozen=True, eq=False, repr=False)
class RouteSet:
    """The routes of single pairs, each as the edges it passes. `route_set` returns one.

    There is one route per pair, in the order of the pairs. The edges of the i-th route, from its
    origin to its destination, are rows of `Network.edges`:

        edges = routes.edges[routes.offsets[i] : routes.offsets[i + 1]]
        net.edges.iloc[edges]

    A route set belongs to the network it was routed on, and it does not change: its arrays are
    read-only. The class follows the one of the same name in bluecity-viz.

    Attributes:
        edges: The edges of all routes, one route after the other.
        offsets: Where each route starts in `edges`, and at last where they end.
        found: Whether the pair has a route. One without has no edges, and neither has the route
            from a node to itself.
    """

    edges: np.ndarray
    offsets: np.ndarray
    found: np.ndarray
    _net: Network

    def __post_init__(self):
        for array in (self.edges, self.offsets, self.found):
            array.flags.writeable = False

    def __repr__(self) -> str:
        return (
            f"RouteSet: {len(self.found):,} pairs, {self.found.sum():,} of them with a route, "
            f"over {len(self.edges):,} edges in all"
        )

    def edge_counts(self, weight=None) -> pd.Series:
        """The number of routes over each edge, or the trips on it.

        Args:
            weight: One number per pair, in their order: how many trips it stands for. None: each
                counts once. That of a pair without a route counts nowhere.

        Returns:
            A Series on the index of `Network.edges`.
        """
        if weight is None:
            weight = np.ones(len(self.found), np.int64)
        else:
            _check_length(weight, len(self.found), "weight", "pairs")
            weight = _as_numbers(weight, "weight")
        return pd.Series(_add_by_row(self.offsets, self.edges, weight, len(self._net._key)))

    def sum_over(self, values) -> np.ndarray:
        """The sum of a value of the edges along each route, such as its length.

        It equals the sum that `route` and `one_to_one` collect along the same route, which they
        round to float32.

        Args:
            values: Name of an edge column, or one value per edge in the order of `Network.edges`.
                A name is read from the network that the routes were found on, as it was then.
                The values of a column that `Network.with_edge_columns` has added or replaced
                since go in themselves, as `net.edges[name]` of the new network.

        Returns:
            One number per pair, in their order: 0 for the route from a node to itself, and
            missing (NaN) without a route.
        """
        total = _sum_by_row(self.offsets, self.edges, self._net._edge_values(values, "values"))
        total[~self.found] = np.nan
        return total


def route_set(
    net: Network,
    pairs,
    *,
    edge_weight,
    snap=None,
    max_edges: float | None = 1e9,
    threads: int | None = None,
) -> RouteSet:
    """The routes themselves, for single pairs of places: one for each row of a table.

    They are the routes that `route` and `one_to_one` go by. To add something up along each route,
    use the features of these two, and to add up the trips on each edge `flows.edge_volumes`: they
    do not write the routes out. Written out, a route takes 4 bytes for each of its edges, and
    twice that while the set is built.

    What is not routed is as in `route`: an id that the snap or the network does not hold raises,
    and so does an origin whose node is not eligible. A pair has no route (`RouteSet.found`) if
    one of its ids is missing or its place has no node, if the node of its destination is not
    eligible, or if there is no way.

    Args:
        net: The network.
        pairs: A table of trips with the columns `orig` and `dest`, in any order, where a pair
            can be there twice; or an `ODTable`, such as `route` and `costs.door_to_door` return.
        edge_weight, snap, threads: As in `route`.
        max_edges: Raise if the routes of all rows have more edges than this in total. They are
            counted in a first search, about half of the run, before a route is written. None: no
            limit.

    Raises:
        DataError: on ids and origins that cannot be routed (above), on edge weights as in
            `route`, on a table between nodes that comes with a `snap` or belongs to another
            network, on pairs without rows, such as those of `od.flat`, and on routes with more
            edges than `max_edges`.
    """
    *node_pairs, of_row = _node_pairs(net, pairs, snap)

    def check(n_edges: np.ndarray) -> None:
        # By row: a repeated pair counts each time, and a row that is not searched has no edges
        _check_size(np.append(n_edges, 0)[of_row].sum(), max_edges, 4, what="edges")

    edges, offsets, found = _kernel.routes(
        net, edge_weight, *node_pairs, check=check, threads=threads
    )
    # After the last pair, an empty route for the rows that are not searched
    offsets, found = np.append(offsets, offsets[-1]), np.append(found, False)
    offsets, edges = _rows_of(offsets, edges, of_row)
    return RouteSet(edges, offsets, found[of_row], net)


# ---------------------------------------------------------------------------
# Edge weighting
# ---------------------------------------------------------------------------


def apply_edge_weights(graph: nx.Graph, weight_fn: Callable, weight: str, **fn_kwargs) -> None:
    """Apply `weight_fn` to each edge of `graph` (mutates `graph` in place).

    `weight_fn` receives the edge data dict plus any extra `fn_kwargs`. The
    dict supports `row['key']` access just like a pandas Series, so callables
    written against a GeoDataFrame edge-row pattern work without modification.
    """
    if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
        for _u, _v, _k, data in graph.edges(keys=True, data=True):
            data[weight] = weight_fn(data, **fn_kwargs)
    else:
        for _u, _v, data in graph.edges(data=True):
            data[weight] = weight_fn(data, **fn_kwargs)


def mask_excluded_edges(weight_fn: Callable, cost_excluded_flag: str) -> Callable:
    """Wrap `weight_fn` so edges flagged `cost_excluded_flag=True` get cost = ∞.

    Companion to `routing_prep.prepare_network`, which writes the per-edge
    boolean flag based on a mode's `cost_excluded_tags`. The flag name is
    recorded on `PreparedGraph.cost_excluded_flag`; pass it here to bake
    the mode-specific edge exclusion into a routing-weight callable.

    Typical use:

        prepared = prepare_network(graph, "walk")
        weight_fn = mask_excluded_edges(duration_walk_fn, prepared.cost_excluded_flag)
        apply_edge_weights(prepared.graph, weight_fn, "duration_walk_s")

    Edges with the flag missing or `False` flow through to `weight_fn`
    unchanged.
    """

    def masked(edge_data, **kwargs):
        if edge_data.get(cost_excluded_flag, False):
            return float("inf")
        return weight_fn(edge_data, **kwargs)

    return masked


# ---------------------------------------------------------------------------
# Cutoff semantics — opt-in via `cutoff=` on tiered routing.
#
# When the caller passes `cutoff=T` to `tiered_path_costs` /
# `tiered_path_aggregate`, the per-origin Dijkstra is run via
# scipy.sparse.csgraph.dijkstra with `limit=T`. This truncates the
# Dijkstra at network distance T (in weight units): destinations beyond
# T return `inf` cost / `nan` aggregations, and the inner loop exits
# early instead of exploring the full settled-set. The speed-up grows
# as T shrinks relative to graph diameter (most pronounced for walk on
# country-scale networks with short cumulative-opportunity bins, where
# T can be 1-2 orders of magnitude below diameter).
# ---------------------------------------------------------------------------


def _graph_to_csr(graph: nx.Graph, weight: str, return_parallel_keys: bool = False):
    """Build a scipy CSR matrix from `graph` using `weight` as edge cost.

    For MultiGraph / MultiDiGraph parallels, keeps the minimum-weight edge
    per (u, v) — matches igraph's `distances()` choice.

    Undirected graphs (`nx.Graph` / `nx.MultiGraph`) are emitted as symmetric
    CSR so callers can use scipy's default `directed=True` dijkstra. For
    parallel-edge multigraphs the per-direction min is taken independently,
    so an undirected MultiGraph with one parallel weighted 3 in (u, v) and
    another weighted 5 still gets `csr[u, v] = csr[v, u] = 3` (the user's
    intent for "undirected" is symmetric).

    Args:
        graph: networkx graph (any variant).
        weight: edge attribute name used as the per-edge routing cost.
        return_parallel_keys: when `True`, also return a `parallel_keys`
            dict mapping `(u_seq, v_seq) -> nx_edge_key` for MultiGraph
            inputs (the key of the parallel edge whose weight was kept).
            For non-Multi graphs the dict is empty. Use this when the
            caller needs to attribute path edges back to specific
            MultiGraph edge IDs (e.g. edge betweenness on a MultiDiGraph
            where output keys are `(u, v, k)` triples).

    Returns:
        `(csr, nx_to_seq, seq_to_nx)` by default, or
        `(csr, nx_to_seq, seq_to_nx, parallel_keys)` when
        `return_parallel_keys=True`.
    """
    import scipy.sparse

    node_ids = list(graph.nodes())
    nx_to_seq = {n: i for i, n in enumerate(node_ids)}
    # fromiter, not np.array: keeps tuple node ids (e.g. grid graphs) as 1-D elements.
    seq_to_nx = np.fromiter(node_ids, dtype=object, count=len(node_ids))
    is_multi = isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph))
    is_directed = graph.is_directed()
    track_keys = return_parallel_keys and is_multi

    min_weight: dict[tuple[int, int], float] = {}
    parallel_keys: dict[tuple[int, int], object] = {} if track_keys else {}

    def _update(key_uv: tuple[int, int], w: float, k=None) -> None:
        if key_uv not in min_weight or min_weight[key_uv] > w:
            min_weight[key_uv] = w
            if track_keys:
                parallel_keys[key_uv] = k

    if is_multi:
        for u, v, k, data in graph.edges(keys=True, data=True):
            w = float(data[weight])
            ui, vi = nx_to_seq[u], nx_to_seq[v]
            _update((ui, vi), w, k)
            if not is_directed:
                _update((vi, ui), w, k)
    else:
        for u, v, data in graph.edges(data=True):
            w = float(data[weight])
            ui, vi = nx_to_seq[u], nx_to_seq[v]
            _update((ui, vi), w)
            if not is_directed:
                _update((vi, ui), w)
    n = len(node_ids)
    if min_weight:
        rows = np.fromiter(
            (u for u, _v in min_weight.keys()), dtype=np.int64, count=len(min_weight)
        )
        cols = np.fromiter(
            (v for _u, v in min_weight.keys()), dtype=np.int64, count=len(min_weight)
        )
        data = np.fromiter(min_weight.values(), dtype=float, count=len(min_weight))
    else:
        rows = cols = np.empty(0, dtype=np.int64)
        data = np.empty(0, dtype=float)
    csr = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=float)
    if return_parallel_keys:
        return csr, nx_to_seq, seq_to_nx, parallel_keys
    return csr, nx_to_seq, seq_to_nx


def _walk_predecessors_to_path(
    predecessors_row: np.ndarray, origin_seq: int, target_seq: int, seq_to_nx: np.ndarray
) -> list:
    """Reconstruct path (as list of nx node IDs) from scipy's predecessor row.

    Returns `[]` if `target_seq` is unreachable (predecessor chain hits -9999
    before reaching origin). Returns `[origin_id]` if target == origin.
    """
    if target_seq == origin_seq:
        return [seq_to_nx[origin_seq]]
    path_seq = [target_seq]
    while path_seq[-1] != origin_seq:
        p = predecessors_row[path_seq[-1]]
        if p < 0:
            return []  # unreachable
        path_seq.append(int(p))
    path_seq.reverse()
    return [seq_to_nx[s] for s in path_seq]


# ---------------------------------------------------------------------------
# Routing primitives — all backed by `scipy.sparse.csgraph.dijkstra`. The
# input is always an `nx.Graph` (or a multi/directed variant); aperta
# converts to a scipy CSR matrix internally via `_graph_to_csr`.
# ---------------------------------------------------------------------------


def shortest_path_metrics_one_to_one(
    graph: nx.Graph,
    trip_ids: list | pd.Series | np.ndarray,
    origins: list | pd.Series | np.ndarray,
    destinations: list | pd.Series | np.ndarray,
    weight: str,
    length_attr: str = "length",
    edge_features: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Paired (origin, destination) routing via `nx.bidirectional_dijkstra`,
    with edge-feature aggregation along each realised path.

    `edge_features` maps an edge attribute name to an aggregation:
      - 'sum'              : element-wise sum along the path
      - 'length_weighted'  : average weighted by edge length
      - 'duration_weighted': average weighted by per-edge `weight` (i.e.
        the routing cost — typically duration)

    Returns a DataFrame indexed by trip_id with columns:
      - `distance` (sum of `length_attr` along the path)
      - `cost`     (sum of `weight`     along the path)
      - one column per requested edge feature

    Trips with no path (`NetworkXNoPath`) or missing endpoints
    (`NodeNotFound`) are silently dropped from the output (so output
    length ≤ input length). Self-pairs yield zero for every column.

    Why bidirectional Dijkstra: aperta's one-to-one workloads (calibration
    against ground-truth trips, validation against measured times) tend to
    have unique origins per trip, so origin-batching can't be exploited.
    Bidirectional pruning halves the explored node count per query and
    runs entirely in Python without per-call C-boundary overhead — beats
    scipy CSR and igraph empirically on country-scale graphs.

    For cost-only callers, use `shortest_path_costs_one_to_one` — same
    routing engine, no path-walk or feature-aggregation overhead.

    Raises `DataError` if 'distance' or 'cost' appear in `edge_features`.
    """
    if not (len(trip_ids) == len(origins) == len(destinations)):
        raise DataError("trip_ids, origins, and destinations must have equal lengths.")
    edge_features = edge_features or {}
    reserved = {"distance", "cost"} & set(edge_features)
    if reserved:
        raise DataError(f"edge_features may not include reserved column names: {sorted(reserved)}")

    is_multi = isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph))
    rows = {}
    for trip_id, origin, dest in zip(trip_ids, origins, destinations):
        try:
            _, path = nx.bidirectional_dijkstra(graph, origin, dest, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if len(path) < 2:
            # Self-pair (origin == dest): no edges along the path.
            rows[trip_id] = {"distance": 0.0, "cost": 0.0, **{f: 0.0 for f in edge_features}}
            continue
        edge_data = [
            _pick_min_weight_edge(graph, u, v, weight, is_multi)
            for u, v in zip(path[:-1], path[1:])
        ]
        lengths = np.array([ed.get(length_attr, 0.0) for ed in edge_data])
        durations = np.array([ed.get(weight, 0.0) for ed in edge_data])
        costs = np.array([ed[weight] for ed in edge_data])
        row = {"distance": float(lengths.sum()), "cost": float(costs.sum())}
        for feature, agg in edge_features.items():
            values = np.array([ed.get(feature, 0.0) for ed in edge_data])
            row[feature] = _aggregate(values, lengths, durations, agg, feature)
        rows[trip_id] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def shortest_path_costs_one_to_one(
    graph: nx.Graph,
    trip_ids: list | pd.Series | np.ndarray,
    origins: list | pd.Series | np.ndarray,
    destinations: list | pd.Series | np.ndarray,
    weight: str,
) -> pd.Series:
    """Cost-only one-to-one routing — lean variant of `shortest_path_metrics_one_to_one`.

    Skips path reconstruction and per-edge feature aggregation entirely:
    uses the path-cost value `nx.bidirectional_dijkstra` already returns.
    ~2-3× faster end-to-end than the full-metrics function for callers
    that only want the routed cost (e.g. calibration / validation against
    measured durations).

    Same per-trip drop semantics as the full-metrics function: trips with
    no path (`NetworkXNoPath`) or endpoints not in the graph
    (`NodeNotFound`) are silently absent from the output Series.
    Self-pairs (origin == dest) yield 0.0.

    Args:
        graph: networkx graph; edges carry `weight`.
        trip_ids: per-trip identifier, becomes the output Series index.
        origins, destinations: per-trip node-id arrays. Must be the same
            length as `trip_ids`.
        weight: edge attribute name to use as routing cost.

    Returns:
        `pd.Series[float]` indexed by `trip_id`, named `'cost'`. Output
        length ≤ input length (unreachable / unknown-endpoint trips
        dropped).
    """
    if not (len(trip_ids) == len(origins) == len(destinations)):
        raise DataError("trip_ids, origins, and destinations must have equal lengths.")
    costs: dict = {}
    for trip_id, origin, dest in zip(trip_ids, origins, destinations):
        try:
            cost, _ = nx.bidirectional_dijkstra(graph, origin, dest, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        costs[trip_id] = float(cost)
    return pd.Series(costs, name="cost", dtype=float)


def _pick_min_weight_edge(graph: nx.Graph, u, v, weight: str, is_multi: bool) -> dict:
    """For a (multi)graph, return the edge data dict for the cheapest parallel edge."""
    data = graph.get_edge_data(u, v)
    if data is None:
        raise DataError(f"No edge between {u} and {v}.")
    if is_multi:
        return min(data.values(), key=lambda d: d[weight])
    return data


def _aggregate(
    values: np.ndarray,
    length_weights: np.ndarray,
    duration_weights: np.ndarray,
    agg: str,
    feature: str,
) -> float:
    """Aggregate per-edge `values` along one realised path.

    Supported aggregations: `'sum'` (plain sum) and `'length_weighted'`
    (weighted average using `weights`, typically per-edge length). Raises
    `DataError` for unknown `agg`, naming `feature` so the error points at
    the offending route-feature specification.
    """
    if agg == "sum":
        return float(values.sum())
    if agg == "length_weighted":
        if length_weights.sum() == 0:
            return float("nan")
        return float(np.average(values, weights=length_weights))
    if agg == "duration_weighted":
        if duration_weights.sum() == 0:
            return float("nan")
        return float(np.average(values, weights=duration_weights))
    raise DataError(f"Unknown aggregation `{agg}` for feature `{feature}`.")


# ---------------------------------------------------------------------------
# Tiered OD routing
# ---------------------------------------------------------------------------


def tiered_path_costs(
    graph: nx.Graph,
    pairs: TieredODPairs,
    weight: str,
    *,
    mask: TieredODPairs | None = None,
    cutoff: float | None = None,
    dtype: np.dtype | type = np.float32,
) -> TieredODPairs:
    """Shortest-path cost (sum of edge `weight` along the path) for every OD pair
    in `pairs`, across all tiers.

    Single-process. This is the hot path for almost every aperta application —
    the closure-based inner loop is on purpose, not a refactor candidate (a
    module-level worker pattern adds per-origin dict lookups that measurably
    slow down single-process routing).

    Every tier is routed across the same `graph`. All node IDs referenced
    anywhere in `pairs` — cell nodes (cells_to_cells keys + values), zone
    nodes (cells_to_zones values, zones_to_zones keys + values) — must
    therefore be present in `graph`.

    Args:
        graph: networkx routable graph containing every node referenced in
            `pairs`. Converted internally to a scipy CSR matrix.
        pairs: TieredODPairs of destination IDs (typically from `od_pairs.get_pairs`).
        weight: edge attribute name used as the per-edge routing cost (e.g.
            `'duration_naive'`, `'duration_traffic_iterative'`).
        mask: optional boolean `TieredODPairs` (build via `od_pairs.make_mask`).
            Destinations where the mask is `False` are skipped and stored as
            `np.inf` in the output (same convention as unreachable). Output
            arrays keep the same length as the input pairs (position-wise
            alignment is preserved); use the mask itself to distinguish
            "masked-out" from "unreachable" if you care. Missing origins or
            missing tiers in the mask are treated as "no filter".
        cutoff: optional network-distance cutoff in weight units (e.g. seconds
            for time-weighted edges, metres for length-weighted). Passed through
            to `scipy.sparse.csgraph.dijkstra` as `limit=cutoff`, truncating
            each per-origin Dijkstra at the cutoff. Big speed-up when the
            cutoff is small relative to graph diameter (e.g. walk accessibility
            on a country-scale graph). Destinations beyond cutoff are stored
            as `np.inf` — same convention as unreachable, so downstream metrics
            (`cumulative_opportunities` etc.) handle them naturally. Default `None` = no
            cutoff (`limit=np.inf`).
        dtype: dtype of returned cost arrays (default `np.float32` — halves
            memory + on-disk size vs `float64`, with seconds-resolution
            precision more than sufficient for travel costs). Pass
            `np.float64` if downstream arithmetic needs the extra range
            (e.g. logsum with very small scale parameter).

    Returns:
        `TieredODPairs` of cost arrays paired position-wise with `pairs`. Each
        unreachable, masked-out, or beyond-cutoff destination is stored as
        `np.inf`.
    """
    import scipy.sparse.csgraph as csg

    csr, nx_to_seq, _seq_to_nx = _graph_to_csr(graph, weight)
    zero_edge = csr.nnz == 0
    limit = cutoff if cutoff is not None else np.inf

    def _route_subset(orig, sub_dests):
        origin_seq = nx_to_seq[orig]
        dist_row = csg.dijkstra(csr, indices=[origin_seq], limit=limit, return_predecessors=False)[
            0
        ]
        seq_dests = np.fromiter(
            (nx_to_seq[d] for d in sub_dests), dtype=np.int64, count=len(sub_dests)
        )
        return dist_row[seq_dests]

    def _per_origin(orig, dests, dest_mask):
        n = len(dests)
        if n == 0:
            return np.empty(0, dtype=dtype)
        if zero_edge:
            return np.array([0.0 if d == orig else np.inf for d in dests], dtype=dtype)
        if dest_mask is None:
            return _route_subset(orig, dests).astype(dtype, copy=False)
        true_idx = np.where(dest_mask)[0]
        out = np.full(n, np.inf, dtype=dtype)
        if len(true_idx) > 0:
            out[true_idx] = _route_subset(orig, dests[true_idx])
        return out

    logging.info(
        f"tiered_path_costs: routing single-process "
        f"(scipy, cutoff={'none' if cutoff is None else cutoff})..."
    )

    def _process(tier_name: str, tier: dict | None, mask_tier: dict | None) -> dict | None:
        if tier is None:
            return None
        n = len(tier)
        # Per-tier counter and progress step: long-distance tiers (zone-to-zone)
        # typically take much longer per origin than cell-tier ones, so
        # tracking a single global counter would compress the early-tier
        # progress into one big jump and stretch the later tiers' updates.
        log_every = max(1, n // 10)
        out: dict = {}
        for i, (orig, dests) in enumerate(tier.items(), start=1):
            dest_mask = mask_tier.get(orig) if mask_tier is not None else None
            out[orig] = _per_origin(orig, dests, dest_mask)
            if i % log_every == 0 or i == n:
                logging.info(f"  {tier_name}: {i:,} of {n:,} origins routed")
        return out

    cells_mask = mask.cells_to_cells if mask is not None else None
    c2z_mask = mask.cells_to_zones if mask is not None else None
    zones_mask = mask.zones_to_zones if mask is not None else None
    return TieredODNodePairs(
        cells_to_cells=_process("cells_to_cells", pairs.cells_to_cells, cells_mask),
        cells_to_zones=_process("cells_to_zones", pairs.cells_to_zones, c2z_mask),
        zones_to_zones=_process("zones_to_zones", pairs.zones_to_zones, zones_mask),
    )


class PathAggregation(NamedTuple):
    """Named per-edge feature aggregation along realised shortest paths.

    `name` labels the corresponding output column in `tiered_path_aggregate`'s
    return dict. `attribute` extracts a per-edge value; `aggregator` combines
    those values into one scalar per OD pair.

    `attribute`:
        - `str`: name of an edge attribute on the graph; the per-edge value is
          `edge_data[attribute]`.
        - `Callable[(u, v, data) -> float]`: arbitrary per-edge function.

    `aggregator`:
        - `'sum'`: sum across path edges (returns 0 for an empty path).
        - `'mean'`: arithmetic mean (returns NaN for an empty path).
        - `'min'`, `'max'`: respective extremes (NaN for an empty path).
        - `Callable[(np.ndarray) -> float]`: arbitrary callable on the
          per-edge value array.
    """

    name: str
    attribute: str | Callable
    aggregator: str | Callable = "sum"


class NodeAggregation(NamedTuple):
    """Named per-node feature aggregation along realised shortest paths.

    Parallel to `PathAggregation` but for node attributes (e.g. counting
    traffic signals encountered, or finding the highest-elevation node
    along a route). The node sequence of a path is `[u₀, u₁, ..., uₙ]`;
    `include_endpoints` controls whether the route's origin (u₀) and
    destination (uₙ) nodes contribute.

    `name`, `aggregator`: as in `PathAggregation`.

    `attribute`:
        - `str`: name of a node attribute on the graph; the per-node value
          is `node_data[attribute]`.
        - `Callable[(node, data) -> float]`: arbitrary per-node function.

    `include_endpoints`:
        - `True` (default): all `n+1` nodes contribute, including origin
          and destination. Risk: endpoints shared across many routes get
          amplified weight in cross-route counts.
        - `False`: interior nodes only (`u₁ .. uₙ₋₁`). Self-pair `[u]` and
          single-edge path `[u, v]` both yield an empty array → aggregator
          empty-path semantics apply (`'sum'` → 0; `'mean'/'min'/'max'`
          → NaN).
    """

    name: str
    attribute: str | Callable
    aggregator: str | Callable = "sum"
    include_endpoints: bool = True


def _resolve_attribute(attr: str | Callable) -> Callable:
    """Normalise an edge `attribute` spec into `(u, v, data) -> value`."""
    if isinstance(attr, str):
        return lambda u, v, data: data[attr]
    if callable(attr):
        return attr
    raise ValueError(f"`attribute` must be a string or callable, got {type(attr).__name__}.")


def _resolve_node_attribute(attr: str | Callable) -> Callable:
    """Normalise a node `attribute` spec into `(node, data) -> value`."""
    if isinstance(attr, str):
        return lambda node, data: data[attr]
    if callable(attr):
        return attr
    raise ValueError(f"`attribute` must be a string or callable, got {type(attr).__name__}.")


def _resolve_aggregator(agg: str | Callable) -> Callable:
    """Normalise an `aggregator` spec into `(np.ndarray) -> float`.

    Empty-path semantics: `'sum'` returns 0.0 (the additive identity);
    `'mean'` / `'min'` / `'max'` return NaN.
    """
    if agg == "sum":
        return lambda arr: float(arr.sum()) if arr.size else 0.0
    if agg == "mean":
        return lambda arr: float(arr.mean()) if arr.size else np.nan
    if agg == "min":
        return lambda arr: float(arr.min()) if arr.size else np.nan
    if agg == "max":
        return lambda arr: float(arr.max()) if arr.size else np.nan
    if callable(agg):
        return agg
    raise ValueError(
        f"Unknown aggregator {agg!r}; expected 'sum', 'mean', 'min', 'max', or a callable."
    )


def aggregate_along_paths(
    graph: nx.Graph,
    paths: list[list],
    weight: str,
    *,
    edge_aggregations: Sequence[PathAggregation] = (),
    node_aggregations: Sequence[NodeAggregation] = (),
    dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Walk realised paths and aggregate per-edge / per-node features along each.

    Pure path walker — no routing involved. Use this directly
    when you already have a list of paths (Strava traces, prebuilt routes,
    calibration targets, etc.). `tiered_path_aggregate` is the wrapper that
    routes shortest paths on a `TieredODPairs` and scatters results back
    into per-tier `TieredODPairs` outputs.

    For each path:
      - `cost`     = sum of `weight` along the path's edges
      - each `PathAggregation` reduces per-edge attribute values
      - each `NodeAggregation` reduces per-node attribute values

    `paths` semantics:
      - `[]`           → unreachable: cost=`inf`, all aggs=`NaN`
      - `[u]`          → self-pair: cost=0, edge aggs follow empty-array
                         semantics, node aggs follow each spec's
                         `include_endpoints` setting
      - `[u, v, ...]`  → multi-node path; cost + aggs walked normally

    Args:
        graph: networkx graph used for edge / node attribute lookup. For
            MultiGraph / MultiDiGraph the min-`weight` parallel edge is
            used (matches the router's choice).
        paths: list of node-id sequences (lists). Node IDs must match
            `graph` keys.
        weight: edge attribute name used as the per-edge cost.
        edge_aggregations: list of `PathAggregation` specs (per-edge).
        node_aggregations: list of `NodeAggregation` specs (per-node).
            At least one of `edge_aggregations` / `node_aggregations` must
            be non-empty. Names must be unique across both lists.
        dtype: dtype of returned arrays (default `np.float32`).

    Returns:
        `(costs, aggregations_by_name)`:
            - `costs`: ndarray of shape `(len(paths),)`. `inf` for
              unreachable; `0.0` for self-pairs.
            - `aggregations_by_name`: dict `{name -> ndarray}` with one
              entry per spec across both lists. Unreachable destinations
              are `NaN`.
    """
    if not edge_aggregations and not node_aggregations:
        raise ValueError(
            "At least one of `edge_aggregations` / `node_aggregations` must be "
            "non-empty. For cost-only routing, use `tiered_path_costs` instead."
        )
    edge_aggregations = list(edge_aggregations)
    node_aggregations = list(node_aggregations)
    names = [a.name for a in edge_aggregations] + [a.name for a in node_aggregations]
    if len(set(names)) != len(names):
        raise ValueError(f"Aggregation names must be unique across edge + node specs; got {names}.")

    # Precompute per-edge / per-node arrays once, then walk paths using
    # numpy fancy-indexing. Big win when there are many paths and/or
    # per-edge attribute extraction is a Python callable (e.g. derived
    # quietness scores) — the callable runs once per graph edge instead
    # of once per (path, edge) traversal.
    edge_cache = _precompute_edge_arrays(graph, weight, edge_aggregations, dtype)
    node_cache = (
        _precompute_node_arrays(graph, node_aggregations, dtype) if node_aggregations else None
    )
    return _walk_paths_with_arrays(
        paths,
        edge_cache,
        node_cache,
        edge_aggregations,
        node_aggregations,
        dtype,
    )


# ---------------------------------------------------------------------------
# Path-walking with precomputed per-edge / per-node arrays
# ---------------------------------------------------------------------------
def _precompute_edge_arrays(
    graph: nx.Graph,
    weight: str,
    edge_aggregations: Sequence["PathAggregation"],
    dtype: np.dtype | type,
) -> tuple[dict, np.ndarray, list[np.ndarray]]:
    """Build `(u, v) -> edge_index` map + per-edge weight array + per-spec
    feature arrays. For MultiGraph / MultiDiGraph parallels, collapses to
    the min-`weight` edge per `(u, v)` — matches the router's choice in
    `_graph_to_csr`.

    For undirected graphs, `edge_index` carries BOTH orientations of every
    edge pointing at the same array slot, mirroring `_graph_to_csr`'s
    symmetric emission. Without this, a reconstructed path that traverses
    an edge v→u (originally iterated as u→v) would miss the index lookup
    in `_walk_paths_with_arrays` and the whole path would be marked invalid
    (cost=inf, aggregations=NaN) even though it routes fine.

    Each per-edge attribute extractor runs *once* here (per graph edge),
    not once per (path, edge) traversal. That's the optimisation that lets
    callable attributes (e.g. derived per-edge quietness scores) stop
    dominating the inner loop.
    """
    is_multi = isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph))
    is_directed = graph.is_directed()
    edge_attr_fns = [_resolve_attribute(a.attribute) for a in edge_aggregations]

    chosen: dict = {}  # (u, v) -> (weight, data)
    if is_multi:
        for u, v, _k, data in graph.edges(keys=True, data=True):
            w = float(data.get(weight, np.inf))
            prev = chosen.get((u, v))
            if prev is None or prev[0] > w:
                chosen[(u, v)] = (w, data)
    else:
        for u, v, data in graph.edges(data=True):
            chosen[(u, v)] = (float(data.get(weight, np.inf)), data)

    n_edges = len(chosen)
    edge_index: dict = {}
    weight_arr = np.empty(n_edges, dtype=dtype)
    feat_arrs = [np.empty(n_edges, dtype=dtype) for _ in edge_aggregations]
    for i, ((u, v), (w, data)) in enumerate(chosen.items()):
        edge_index[(u, v)] = i
        if not is_directed:
            edge_index[(v, u)] = i  # both orientations → same edge slot
        weight_arr[i] = w
        for j, attr_fn in enumerate(edge_attr_fns):
            feat_arrs[j][i] = float(attr_fn(u, v, data))
    return edge_index, weight_arr, feat_arrs


def _precompute_node_arrays(
    graph: nx.Graph,
    node_aggregations: Sequence["NodeAggregation"],
    dtype: np.dtype | type,
) -> tuple[dict, list[np.ndarray]]:
    """Build `node_id -> node_index` map + per-spec node-feature arrays.
    Each per-node attribute extractor runs once here, not once per
    (path, node) traversal."""
    node_attr_fns = [_resolve_node_attribute(a.attribute) for a in node_aggregations]
    node_ids = list(graph.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n_nodes = len(node_ids)
    node_attr_arrs = [np.empty(n_nodes, dtype=dtype) for _ in node_aggregations]
    for i, n in enumerate(node_ids):
        data = graph.nodes[n]
        for j, attr_fn in enumerate(node_attr_fns):
            node_attr_arrs[j][i] = float(attr_fn(n, data))
    return node_index, node_attr_arrs


def _walk_paths_with_arrays(
    paths: list[list],
    edge_cache: tuple[dict, np.ndarray, list[np.ndarray]],
    node_cache: tuple[dict, list[np.ndarray]] | None,
    edge_aggregations: Sequence["PathAggregation"],
    node_aggregations: Sequence["NodeAggregation"],
    dtype: np.dtype | type,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Walk paths using precomputed arrays. The inner loop is a single
    numpy fancy-index per path per spec, not a Python iteration over edges.
    See `_precompute_edge_arrays` for cache shape."""
    edge_index, weight_arr, feat_arrs = edge_cache
    edge_agg_fns = [_resolve_aggregator(a.aggregator) for a in edge_aggregations]
    if node_cache is not None:
        node_index, node_attr_arrs = node_cache
        node_agg_fns = [_resolve_aggregator(a.aggregator) for a in node_aggregations]
        node_include_endpoints = [a.include_endpoints for a in node_aggregations]
    else:
        node_index = {}
        node_attr_arrs = []
        node_agg_fns = []
        node_include_endpoints = []

    n = len(paths)
    n_edge = len(edge_aggregations)
    n_node = len(node_aggregations)
    costs = np.full(n, np.inf, dtype=dtype)
    edge_out = [np.full(n, np.nan, dtype=dtype) for _ in range(n_edge)]
    node_out = [np.full(n, np.nan, dtype=dtype) for _ in range(n_node)]
    empty = np.empty(0, dtype=dtype)

    for i, path in enumerate(paths):
        if not path:
            continue  # unreachable: cost=inf, aggs=NaN (both preallocated)

        n_edges = len(path) - 1
        if n_edges == 0:
            # Self-pair: cost=0, edge aggs follow empty-array semantics.
            costs[i] = 0.0
            for j, agg_fn in enumerate(edge_agg_fns):
                edge_out[j][i] = float(agg_fn(empty))
        else:
            # Resolve every (u, v) pair to its edge index; bail to
            # "unreachable" if any edge is missing from the graph
            # (defensive — paths from the router should always be valid).
            edge_idx = np.empty(n_edges, dtype=np.int64)
            valid = True
            for k in range(n_edges):
                e = edge_index.get((path[k], path[k + 1]))
                if e is None:
                    valid = False
                    break
                edge_idx[k] = e
            if not valid:
                continue
            sub_weights = weight_arr[edge_idx]
            costs[i] = float(sub_weights.sum())
            for j, agg_fn in enumerate(edge_agg_fns):
                edge_out[j][i] = float(agg_fn(feat_arrs[j][edge_idx]))

        if n_node:
            for j in range(n_node):
                nodes = path if node_include_endpoints[j] else path[1:-1]
                if nodes:
                    node_idx = np.fromiter(
                        (node_index[n_] for n_ in nodes),
                        dtype=np.int64,
                        count=len(nodes),
                    )
                    node_vals = node_attr_arrs[j][node_idx]
                else:
                    node_vals = empty
                node_out[j][i] = float(node_agg_fns[j](node_vals))

    aggs: dict[str, np.ndarray] = {}
    for edge_spec, arr in zip(edge_aggregations, edge_out):
        aggs[edge_spec.name] = arr
    for node_spec, arr in zip(node_aggregations, node_out):
        aggs[node_spec.name] = arr
    return costs, aggs


def tiered_path_aggregate(
    graph: nx.Graph,
    pairs: TieredODPairs,
    weight: str,
    *,
    edge_aggregations: Sequence[PathAggregation] = (),
    node_aggregations: Sequence[NodeAggregation] = (),
    mask: TieredODPairs | None = None,
    cutoff: float | None = None,
    dtype: np.dtype | type = np.float32,
) -> tuple[TieredODNodePairs, dict[str, TieredODNodePairs]]:
    """Route shortest paths and aggregate per-edge / per-node features along each.

    Wraps `aggregate_along_paths` with routing on every tier of `pairs`.
    Memory cost matches `tiered_path_costs` for the cost component —
    paths are processed per-origin and discarded.

    For the cost-only case (no aggregations needed), use `tiered_path_costs`
    directly: it can skip path retrieval (more expensive than distance
    retrieval) and is faster.

    Args:
        pairs, graph, weight, mask, cutoff, dtype: as in `tiered_path_costs`.
            Paths are retrieved via `scipy.sparse.csgraph.dijkstra(
            return_predecessors=True)` and reconstructed by walking the
            predecessor chain back from each target to the origin.
        edge_aggregations: list of `PathAggregation` specs (per-edge).
        node_aggregations: list of `NodeAggregation` specs (per-node).
            At least one of the two must be non-empty. Names must be unique
            across both lists.

    Returns:
        `(costs, aggregations_by_name)`:
            - `costs`: `TieredODPairs` of routing costs (sum of `weight`
              along the realised path). Same shape and conventions as
              `tiered_path_costs`. Unreachable / masked-out / beyond-cutoff
              destinations are `np.inf`.
            - `aggregations_by_name`: `dict[name -> TieredODPairs]`. One
              entry per spec (edge + node), keyed by spec name. Unreachable
              / masked-out / beyond-cutoff destinations are `np.nan` (not
              `inf`, since aggregations may be signed or already use `inf`
              semantics).

    For OSMnx-style MultiDiGraphs with multiple parallel edges between the
    same `(u, v)` pair, the edge with the lowest `weight` is used for both
    cost computation and attribute extraction (matching the router's choice).

    For self-pairs (origin == destination, path length 0): cost is 0.0,
    edge aggregations follow each aggregator's empty-array semantics
    (`'sum'` → 0.0; `'mean'`/`'min'`/`'max'` → NaN), node aggregations
    depend on each spec's `include_endpoints` setting.
    """
    if not edge_aggregations and not node_aggregations:
        raise ValueError(
            "At least one of `edge_aggregations` / `node_aggregations` must be "
            "non-empty. For cost-only routing, use `tiered_path_costs` instead."
        )
    edge_aggregations = list(edge_aggregations)
    node_aggregations = list(node_aggregations)
    names = [a.name for a in edge_aggregations] + [a.name for a in node_aggregations]
    if len(set(names)) != len(names):
        raise ValueError(f"Aggregation names must be unique across edge + node specs; got {names}.")

    # Per-origin path retrieval via scipy dijkstra. Path reconstruction
    # walks the predecessor chain from each target back to the origin.
    import scipy.sparse.csgraph as csg

    csr, nx_to_seq, seq_to_nx = _graph_to_csr(graph, weight)
    zero_edge = csr.nnz == 0
    limit = cutoff if cutoff is not None else np.inf

    # Precompute per-edge / per-node feature arrays ONCE — they're invariant
    # across origins. Per-origin path walking then becomes numpy
    # fancy-indexing instead of a Python loop over edges. For path-first
    # workloads (utility, logsum, road stress) this is the dominant
    # speed-up vs the pre-vectorisation per-origin path walker.
    edge_cache = _precompute_edge_arrays(graph, weight, edge_aggregations, dtype)
    node_cache = (
        _precompute_node_arrays(graph, node_aggregations, dtype) if node_aggregations else None
    )

    def _paths(orig, sub_dests):
        if zero_edge:
            return [[orig] if d == orig else [] for d in sub_dests]
        origin_seq = nx_to_seq[orig]
        dist, pred = csg.dijkstra(csr, indices=[origin_seq], limit=limit, return_predecessors=True)
        paths = []
        for d in sub_dests:
            target_seq = nx_to_seq[d]
            if not np.isfinite(dist[0, target_seq]):
                paths.append([])  # unreachable or beyond cutoff
            else:
                paths.append(_walk_predecessors_to_path(pred[0], origin_seq, target_seq, seq_to_nx))
        return paths

    def _per_origin(orig, dests, dest_mask):
        n = len(dests)
        cost_arr = np.full(n, np.inf, dtype=dtype)
        agg_arrs = {name: np.full(n, np.nan, dtype=dtype) for name in names}
        if n == 0:
            return cost_arr, agg_arrs
        if dest_mask is None:
            active_idx = np.arange(n)
            active_dests = dests
        else:
            active_idx = np.where(dest_mask)[0]
            if len(active_idx) == 0:
                return cost_arr, agg_arrs
            active_dests = dests[active_idx]

        paths = _paths(orig, active_dests)
        sub_costs, sub_aggs = _walk_paths_with_arrays(
            paths,
            edge_cache,
            node_cache,
            edge_aggregations,
            node_aggregations,
            dtype,
        )
        cost_arr[active_idx] = sub_costs
        for name in names:
            agg_arrs[name][active_idx] = sub_aggs[name]
        return cost_arr, agg_arrs

    logging.info(
        f"tiered_path_aggregate: routing (scipy, cutoff={'none' if cutoff is None else cutoff})..."
    )

    def _process(
        tier_name: str, tier: dict | None, mask_tier: dict | None
    ) -> tuple[dict, dict[str, dict]] | None:
        if tier is None:
            return None
        n = len(tier)
        log_every = max(1, n // 10)
        cost_out: dict = {}
        agg_outs: dict[str, dict] = {name: {} for name in names}
        for i, (orig, dests) in enumerate(tier.items(), start=1):
            dest_mask = mask_tier.get(orig) if mask_tier is not None else None
            cost_arr, agg_arrs = _per_origin(orig, dests, dest_mask)
            cost_out[orig] = cost_arr
            for name in names:
                agg_outs[name][orig] = agg_arrs[name]
            if i % log_every == 0 or i == n:
                logging.info(f"  {tier_name}: {i:,} of {n:,} origins routed")
        return cost_out, agg_outs

    cells_mask = mask.cells_to_cells if mask is not None else None
    c2z_mask = mask.cells_to_zones if mask is not None else None
    zones_mask = mask.zones_to_zones if mask is not None else None

    cells_res = _process("cells_to_cells", pairs.cells_to_cells, cells_mask)
    c2z_res = _process("cells_to_zones", pairs.cells_to_zones, c2z_mask)
    zones_res = _process("zones_to_zones", pairs.zones_to_zones, zones_mask)

    costs = TieredODNodePairs(
        cells_to_cells=cells_res[0] if cells_res is not None else {},
        cells_to_zones=c2z_res[0] if c2z_res is not None else None,
        zones_to_zones=zones_res[0] if zones_res is not None else None,
    )
    aggregations_by_name = {
        name: TieredODNodePairs(
            cells_to_cells=cells_res[1][name] if cells_res is not None else {},
            cells_to_zones=c2z_res[1][name] if c2z_res is not None else None,
            zones_to_zones=zones_res[1][name] if zones_res is not None else None,
        )
        for name in names
    }
    return costs, aggregations_by_name


_TOD = TypeVar("_TOD", bound=TieredODPairs)


def floor_intrazonal_costs(
    costs: _TOD,
    min_cost: float | dict | pd.Series,
) -> _TOD:
    """Floor cell-tier costs at `min_cost` — applied uniformly to every entry.

    Routing on a graph returns 0 for the trivial origin-to-origin path. That's
    fine for cumulative-opportunity output (cost 0 falls in the smallest bin),
    but degenerate for decay-based metrics like gravity: `exp(-β·0) = 1` puts
    the maximum possible decay weight on the cell itself, and `c^(-β)` at c = 0
    diverges outright.

    The floor is applied uniformly to every cell-tier entry, not just self-
    pairs. Setting only the self-pair to a non-zero floor would create an
    inconsistency: a cell would route to itself at, say, 120 s while a
    different (very close) cell could route at 60 s, implying you can travel
    further faster than you can travel zero distance. The min-cost
    interpretation is the physical floor on per-trip cost — no trip can take
    less than `min_cost`, regardless of distance — and it handles the
    intrazonal-cost-0 case as a side effect.

    Non-finite entries (`np.inf` for unreachable destinations, `np.nan` for
    missing observations) are passed through unchanged — the floor is applied
    only to finite costs. Flooring `inf` would erase reachability information
    (an unreachable destination would become reachable in `min_cost` seconds),
    and flooring `nan` would silently invent data; both behaviours would be
    incorrect.

    All three tiers are floored uniformly. Earlier revisions floored only
    `cells_to_cells` on the argument that the higher tiers can't contain
    self-pairs — but that's only true when all three tiers are populated.
    When a scenario uses only `zones_to_zones` (or has a zone→same-zone
    entry there), the same zero-self-cost degeneracy applies. Flooring
    uniformly is safer and matches the "physical floor on any trip"
    interpretation. Tiers that are `None` pass through unchanged.

    Args:
        costs: TieredODPairs of cost arrays.
        min_cost: floor value. Either a scalar `float` (same floor for every
            origin), a `dict[origin_node -> float]` (per-origin floor;
            origins absent from the dict get no floor and their costs pass
            through unchanged), or a `pd.Series` indexed by origin_node
            (same semantics as the dict form).

    Returns:
        New `TieredODPairs` with `cost = max(cost, min_cost)` applied per
        origin to finite entries in every tier; non-finite entries
        (`inf`, `nan`) pass through unchanged.
    """
    if isinstance(min_cost, pd.Series):
        cost_lookup: dict = min_cost.to_dict()
        scalar_floor: float | None = None
    elif isinstance(min_cost, dict):
        cost_lookup = dict(min_cost)
        scalar_floor = None
    else:
        cost_lookup = {}
        scalar_floor = float(min_cost)

    def _floor_tier(tier: dict | None) -> dict | None:
        if tier is None:
            return None
        out: dict = {}
        for origin, cost_arr in tier.items():
            # Preserve input dtype (typically FP32).
            new_arr = np.asarray(cost_arr).copy()
            floor = scalar_floor if scalar_floor is not None else cost_lookup.get(origin)
            if floor is None:
                out[origin] = new_arr
                continue
            # Apply max() only to finite entries; inf/nan are left as-is.
            finite_mask = np.isfinite(new_arr)
            new_arr[finite_mask] = np.maximum(new_arr[finite_mask], float(floor))
            out[origin] = new_arr
        return out

    if costs.cells_to_cells is None:
        raise ValueError(
            "`costs.cells_to_cells` is None; cell-tier is required for this transform."
        )
    return type(costs)(
        cells_to_cells=_floor_tier(costs.cells_to_cells),
        cells_to_zones=_floor_tier(costs.cells_to_zones),
        zones_to_zones=_floor_tier(costs.zones_to_zones),
    )
