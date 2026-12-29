"""The routing kernel: cheapest routes from many origins, each to its own targets.

Everything aperta routes goes through `search` (costs, features along the routes, volumes per
edge), `reached` (costs and features for the targets within a cutoff only) and `routes` (the
edges of each route). They work on positions, the rows of `Network.nodes` and `Network.edges`;
the functions that call them translate ids and leave out nodes that are not eligible.

**The search.** Dijkstra's algorithm on the network's edges, sorted by tail, with a heap that
knows where each node is, so that a node is in it once and moves up when a cheaper way is
found. The heap has four children per node and holds the costs next to the nodes, which takes
fewer and closer reads than a binary heap of nodes alone. There is one search per origin,
whatever the number of its targets. It ends when all of them are settled, or when nothing is
left within the cutoff. An edge of infinite weight is closed.

**Ties.** Among the edges that reach a node at equal cost before it is settled, the one that
comes first in `Network.edges` wins, and a settled node keeps the edge it was reached by. Of
the nodes in the heap at equal cost, the one that comes first in `Network.nodes` is settled
first. So a route, and all that is collected along it, depends only on the edges of the
cheapest ways from its origin: not on the cutoff, the other targets, edges elsewhere that are
closed, or the number of threads. The order of the nodes matters only where an edge can leave a
cost as it is: with a weight of 0, such as a free turn, or one too small to change the cost it
is added to. If even the smallest weight changes any cost there can be, the heap leaves the
order out, which saves about a third of the time.

**After the search.** The search leaves the settled nodes in order, each with the edge it was
reached by: a tree, in which every node comes after the one its way comes from. One pass
forward reduces a feature along all ways at once. One pass backward adds up the volumes, each
node passing on what ends at it and what goes on from it. Neither slows the search down, and
no route is written out for it.

**Threads.** The origins are dealt out in turn to one worker per thread. A worker has its own
work arrays, made for the call. With `threads=1` the worker is called directly and numba's
threads are not involved, so such calls can run at the same time in several Python threads.
Other calls queue at a lock. It covers aperta's own calls only, not other numba code that runs
in parallel in the same process.

**Precision.** Costs, features and volumes are added up in float64. Costs and features are
returned as float32. So that every cost fits into one, the weights of the open edges may not
add up to more than float32's highest value (3.4e38).
"""

import threading
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import numba
import numpy as np
from numba import njit, prange

from aperta.errors import DataError
from aperta.network import Network, _as_offsets, _as_positions

# What `_Work.pos` says of a node that is not in the heap
_UNSEEN, _SETTLED = -1, -2

_SUM, _MEAN, _MIN, _MAX = 0, 1, 2, 3
_AGG = {"sum": _SUM, "mean": _MEAN, "min": _MIN, "max": _MAX}

# About how many bytes `reached` reserves for the results of the origins it searches from at a
# time. On 700,000 nodes and with a short cutoff, 200 MB take up to twice as long and 2 GB about
# half as long; with a long cutoff, or on 100,000 nodes, the size hardly matters
_BLOCK = 500_000_000

# Two parallel calls at once, from two Python threads, end the process where numba has only its
# built-in threading layer. So they queue here; calls on one thread do not.
_ONE_PARALLEL_CALL = threading.Lock()


class Feature(NamedTuple):
    """What to collect along each route: a reduction of its edges' or its nodes' values.
    `RouteFeature`, which callers pass, checks `agg` and `on`."""

    values: np.ndarray  # one number per edge of the network, or per node, in their order
    agg: str = "sum"  # or "mean", "min", "max"
    on: str = "edge"  # or "node": the nodes between the two ends of the route
    weight: np.ndarray | None = None  # one per edge, for a mean along edges; nodes count equally


class Found(NamedTuple):
    """What `search` returns. The rows are the listed targets, in the order they were passed, or
    for targets shared by all origins an array of origins x targets."""

    cost: np.ndarray  # inf: not reached
    features: np.ndarray  # an array like `cost` for each feature; NaN: not reached
    volume: np.ndarray | None  # per edge of the network, if weights were passed


class Reached(NamedTuple):
    """What `reached` finds from some of its origins. The rows are the targets that the first of
    them reaches, in the order they were passed, then those of the second, and so on."""

    n_reached: np.ndarray  # the number of rows of each origin
    target: np.ndarray  # which of the targets passed
    cost: np.ndarray
    features: list[np.ndarray]


class _Graph(NamedTuple):
    indptr: np.ndarray  # the edges that leave node u: indptr[u] to indptr[u + 1]
    head: np.ndarray
    tail: np.ndarray
    weight: np.ndarray
    by_node: bool  # whether the order of nodes at equal cost can change a route


class _Query(NamedTuple):
    origins: np.ndarray
    targets: np.ndarray  # of each origin, one after the other; if `shared`: of every origin
    offsets: np.ndarray  # the rows of origin i in the results: offsets[i] to offsets[i + 1]
    shared: bool
    limit: float
    volumes: bool  # whether volumes are wanted
    target_weight: np.ndarray  # per row of the results, if `volumes`


class _Reductions(NamedTuple):
    """The features in the form the compiled code reads, one row each. Every value sits on an
    edge: a node's on the edges that lead to it."""

    values: np.ndarray  # features x edges; of a mean: times its weight
    weight: np.ndarray  # features x edges; filled for means only
    agg: np.ndarray  # _SUM, _MEAN, _MIN or _MAX
    between: np.ndarray  # whether the target is left out, and with it the last edge


class _Out(NamedTuple):
    """What the searches write. Each of them writes to the rows of its own origin only."""

    cost: np.ndarray
    features: np.ndarray
    volume: np.ndarray  # one row of edges per worker, to be added up
    edges: np.ndarray  # the edges of all routes, one route after the other; empty: not wanted
    route_offsets: np.ndarray  # read: the route of row r in `edges`, from its r-th value on
    reached: np.ndarray  # if only targets reached get a row, which one it has; else empty
    n_reached: np.ndarray  # per origin, how many of its rows are then filled, from the first on
    repeated: np.ndarray  # per worker, the first origin that lists a target twice


class _Work(NamedTuple):
    """The arrays one search works in, with one entry per node."""

    dist: np.ndarray  # cost of the best way found so far; inf: none yet
    pos: np.ndarray  # where the node is in the heap, or _UNSEEN, or _SETTLED
    heap: np.ndarray  # the nodes seen but not settled; the children of i: 4 * i + 1 to 4 * i + 4
    heap_cost: np.ndarray  # the `dist` of each node in `heap`
    pred: np.ndarray  # the edge the best way so far arrives by
    order: np.ndarray  # the settled nodes, in the order they were settled
    slot: np.ndarray  # which of the origin's rows in the results the node has; -1: not a target
    carried: np.ndarray  # a value carried along the ways after the search
    carried_weight: np.ndarray


def search(
    net: Network,
    edge_weight,
    origins: np.ndarray,
    targets: np.ndarray,
    offsets: np.ndarray | None = None,
    *,
    cutoff: float | None = None,
    features: Sequence[Feature] = (),
    target_weight: np.ndarray | None = None,
    threads: int | None = None,
) -> Found:
    """Costs from each origin to its targets, and what is collected along the routes.

    Args:
        net: The network.
        edge_weight: Name of an edge column, or one value per edge; `inf` closes an edge.
        origins: Node positions.
        targets: Node positions, no node twice for one origin: the targets of the first
            origin, then those of the second, and so on.
        offsets: Where the targets of each origin start, and at last where they end
            (`len(origins) + 1` values). None: all origins share all targets.
        cutoff: Highest cost to search to, inclusive. None: no limit.
        features: What to reduce along each route. The sum of nothing is 0; the mean, minimum
            and maximum of nothing are NaN, as is a mean whose weights add up to 0.
        target_weight: Trips per row of the result, to add up on the edges of its route; for
            shared targets in the shape of the result (origins x targets) or flat.
        threads: None: as many as numba uses. The results do not depend on it, except for the
            rounding of volumes from weights that are not whole numbers.

    Raises:
        DataError: on edge weights that are negative or missing, or that add up to more than
            a float32 holds; on positions that are not in the network; on a cutoff that is
            negative or not a number; on offsets, feature values or target weights that do
            not fit the other arguments; and on a target listed twice.
    """
    query = _query(net, origins, targets, offsets, cutoff, target_weight)
    out = _run(net, _graph(net, edge_weight), query, threads, _reductions(net, features))
    shape = (len(origins), len(targets)) if offsets is None else (len(targets),)
    return Found(
        cost=out.cost.reshape(shape),
        features=out.features.reshape(len(features), *shape),
        volume=out.volume.sum(axis=0) if query.volumes else None,
    )


def reached(
    net: Network,
    edge_weight,
    *,
    cutoff: float | None = None,
    features: Sequence[Feature] = (),
    threads: int | None = None,
) -> Callable[[np.ndarray, np.ndarray], Iterator[Reached]]:
    """What `search` finds for targets that all origins share, without those not reached: as a
    function of the origins and the targets, for which the weights and features are prepared once.

    The arguments are those of `search`. How many targets an origin reaches shows only once it is
    searched from, so there is room for all of them, for some origins at a time (`_BLOCK`). What
    these reach is copied out of it and comes as one item, so a caller can stop in between.
    """
    graph, reductions = _graph(net, edge_weight), _reductions(net, features)
    row_size = 4 * (2 + len(features))  # bytes: the target, its cost and its features

    def search_from(origins: np.ndarray, targets: np.ndarray) -> Iterator[Reached]:
        step = max(1, _BLOCK // (row_size * max(1, len(targets))))
        for some in np.split(origins, np.arange(step, len(origins), step)):
            query = _query(net, some, targets, None, cutoff)
            # In a variable, the room of these origins would still be there while the next get
            # theirs
            yield _filled_rows(
                query.offsets, _run(net, graph, query, threads, reductions, only_reached=True)
            )

    return search_from


def _filled_rows(offsets: np.ndarray, out: _Out) -> Reached:
    """Copies the rows that were filled out of the room for all targets."""
    target, cost, *features = (
        _filled(column, offsets, out.n_reached) for column in (out.reached, out.cost, *out.features)
    )
    return Reached(out.n_reached, target, cost, features)


def routes(
    net: Network,
    edge_weight,
    origins: np.ndarray,
    targets: np.ndarray,
    offsets: np.ndarray,
    *,
    check: Callable[[np.ndarray], None] | None = None,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The edges of the route from each origin to each of its targets, without a cutoff.

    The arguments are those of `search`. It searches twice: to count the edges of the routes,
    then to write them. In between, `check` gets the number of edges of each route, and can raise
    if they are too many.

    Returns:
        edges: Edge positions, one route after the other, each from its origin to its target.
        offsets: Where each route starts in `edges`, and at last where they end.
        found: Whether there is a route. An origin's route to itself is found and has no edge.
    """
    graph, query = _graph(net, edge_weight), _query(net, origins, targets, offsets)
    one_per_edge = Feature(np.ones(len(net._head)))
    counted = _run(net, graph, query, threads, _reductions(net, [one_per_edge]))
    n_edges = np.nan_to_num(counted.features[0]).astype(np.int64)  # float32 is exact up to 2**24
    if check is not None:
        check(n_edges)
    route_offsets = np.append(0, np.cumsum(n_edges))
    out = _run(net, graph, query, threads, _reductions(net, []), route_offsets=route_offsets)
    return out.edges, route_offsets, np.isfinite(out.cost)


def _graph(net: Network, edge_weight) -> _Graph:
    """The network under the weights of one call."""
    weight = net._edge_weight(edge_weight)
    # No cost can pass the sum of the open edges
    highest = weight.sum(where=np.isfinite(weight))
    if highest > np.finfo(np.float32).max:
        raise DataError(
            "The weights of the open edges add up to more than a float32 holds (3.4e38), so "
            "the cost of a route could come back as infinite. Close an edge with `inf`, not "
            "with a large number."
        )
    # A weight within the float spacing there can be too small to change a cost it is added to
    by_node = weight.min(initial=np.inf) <= np.spacing(highest)
    return _Graph(net._indptr, net._head, net._tail, weight, by_node)


def _query(net: Network, origins, targets, offsets, cutoff=None, target_weight=None) -> _Query:
    """The pairs of one call, checked, in the types the compiled code is made for. The arrays
    are copies, since numba compiles once more for one that is read-only or not contiguous."""
    n = len(net._node_id)
    origins = _as_positions(origins, n, "origins", np.int32)
    targets = _as_positions(targets, n, "targets", np.int32)
    shared = offsets is None
    if shared:
        offsets = np.arange(len(origins) + 1, dtype=np.int64) * len(targets)
    else:
        offsets = _as_offsets(offsets, len(origins), len(targets))
    volumes = target_weight is not None
    target_weight = np.array(target_weight if volumes else [], np.float64)
    if volumes:
        # Flattened unchecked, a matrix of targets x origins would count on the wrong routes
        result = (len(origins), len(targets)) if shared else (len(targets),)
        if target_weight.shape not in (result, (offsets[-1],)):
            raise DataError(
                f"`target_weight` has the shape {target_weight.shape}; it needs one value per "
                f"row of the result, in its shape {result}" + (" or flat." if shared else ".")
            )
    limit = np.asarray(np.inf if cutoff is None else cutoff)
    # Not `>= 0` is also true of NaN, which no cost is within
    if limit.ndim or limit.dtype.kind not in "iuf" or not limit >= 0:
        raise DataError(
            f"`cutoff` must be a number from 0 up, or None for no limit, not {cutoff!r}."
        )
    return _Query(origins, targets, offsets, shared, float(limit), volumes, target_weight.ravel())


def _run(
    net: Network, graph, query, threads, reductions, *, route_offsets=None, only_reached=False
) -> _Out:
    """Makes the arrays the searches write to, and runs them on up to `threads` workers."""
    if route_offsets is None:
        route_offsets = np.zeros(1, np.int64)
    n_origins, size = len(query.origins), query.offsets[-1]
    # `threads=1` does not ask numba: that alone would start its threads
    n_workers = max(1, min(threads or numba.get_num_threads(), n_origins))
    out = _Out(
        cost=np.empty(size, np.float32),
        features=np.empty((len(reductions.agg), size), np.float32),
        volume=np.zeros((n_workers, len(graph.head) if query.volumes else 0)),
        edges=np.empty(route_offsets[-1], np.int32),
        route_offsets=route_offsets,
        reached=np.empty(size if only_reached else 0, np.int32),
        n_reached=np.zeros(n_origins, np.int64),
        repeated=np.full(n_workers, n_origins),
    )
    args = graph, query, reductions, out
    if n_workers == 1:
        _worker(0, 1, *args)
    else:
        with _ONE_PARALLEL_CALL:
            _parallel(n_workers, *args)
    if (out.repeated < n_origins).any():
        origin = net._node_id[query.origins[out.repeated.min()]]
        raise DataError(f"The origin at node {origin} lists a target node twice.")
    return out


def _reductions(net: Network, features: Sequence[Feature]) -> _Reductions:
    """The features of one call, checked. Values and weights are read by position."""
    head = net._head
    values = np.empty((len(features), len(head)))
    weight = np.empty_like(values)
    for f, feature in enumerate(features):
        on_nodes = feature.on == "node"
        net._check_order(feature.values, "Feature.values", "nodes" if on_nodes else "edges")
        values[f] = np.asarray(feature.values)[head] if on_nodes else feature.values
        if feature.agg == "mean":
            if on_nodes or feature.weight is None:
                weight[f] = 1
            else:
                net._check_order(feature.weight, "Feature.weight", "edges")
                weight[f] = feature.weight
                with np.errstate(invalid="ignore"):  # 0 * inf, on an edge closed in a time column
                    values[f] *= weight[f]
    return _Reductions(
        values=values,
        weight=weight,
        agg=np.array([_AGG[feature.agg] for feature in features], np.int64),
        between=np.array([feature.on == "node" for feature in features], np.bool_),
    )


@njit(parallel=True, nogil=True, cache=True)
def _parallel(n_workers, graph, query, reductions, out):
    for k in prange(n_workers):
        _worker(k, n_workers, graph, query, reductions, out)


@njit(nogil=True, cache=True)
def _worker(k, n_workers, graph, query, reductions, out):
    """Searches from every `n_workers`-th origin, starting with the k-th, and writes what was
    asked for. It has its own work arrays, so workers share nothing they write to."""
    n = len(graph.indptr) - 1
    work = _Work(
        dist=np.full(n, np.inf),
        pos=np.full(n, _UNSEEN, np.int32),
        heap=np.empty(n, np.int32),
        heap_cost=np.empty(n),
        pred=np.empty(n, np.int32),
        order=np.empty(n, np.int32),
        slot=np.full(n, -1, np.int32),
        carried=np.empty(n),
        carried_weight=np.empty(n),
    )
    own = query.targets
    if query.shared and not _mark(own, work.slot):
        out.repeated[k] = 0
        return
    for i in range(k, len(query.origins), n_workers):
        first, last = query.offsets[i], query.offsets[i + 1]
        if first == last:
            continue
        if not query.shared:
            own = query.targets[first:last]
            if not _mark(own, work.slot):
                out.repeated[k] = i
                return
        n_settled, n_open = _settle(graph, query.origins[i], len(own), query.limit, work)
        settled = work.order[:n_settled]
        if len(out.reached):
            out.n_reached[i] = _close_up(settled, own, work, out.reached[first:last])
            last = first + out.n_reached[i]
        out.cost[first:last] = np.inf
        for v in settled:
            if work.slot[v] >= 0:
                out.cost[first + work.slot[v]] = work.dist[v]
        for f in range(len(reductions.agg)):
            _reduce(graph, work, settled, reductions, f, out.features[f, first:last])
        if query.volumes:
            _add_volume(graph, work, settled, query.target_weight[first:last], out.volume[k])
        if len(out.edges):
            for v in settled:
                if work.slot[v] >= 0:
                    _trace(graph, work, v, out.edges, out.route_offsets[first + work.slot[v] + 1])
        for v in settled:
            work.dist[v], work.pos[v] = np.inf, _UNSEEN
        for v in work.heap[:n_open]:
            work.dist[v], work.pos[v] = np.inf, _UNSEEN
        if len(out.reached):  # each target's row among all of them again, as `_mark` left it
            for j in out.reached[first:last]:
                work.slot[own[j]] = j
        if not query.shared:
            for v in own:
                work.slot[v] = -1


@njit(nogil=True, cache=True)
def _mark(targets, slot):
    """Notes in `slot` which target each node is. Returns False if a node is there twice."""
    for j in range(len(targets)):
        if slot[targets[j]] >= 0:
            return False
        slot[targets[j]] = j
    return True


@njit(nogil=True, cache=True)
def _close_up(settled, targets, work, reached):
    """Gives the settled targets the rows 0, 1, 2, ... in `work.slot`, so that their results lie
    side by side, and writes to `reached` which of the `targets` each of them is. Returns their
    number.

    They stay in the order of the targets. In the order they were settled, the rows would change
    with the weights and among equal costs with the cutoff, and with the rows what is drawn from
    the table with a given seed."""
    n = 0
    if 64 * len(settled) < len(targets):  # then sorting takes less than going through the targets
        for v in settled:
            if work.slot[v] >= 0:
                reached[n] = work.slot[v]
                n += 1
        reached[:n].sort()
    else:
        for j in range(len(targets)):
            reached[n] = j  # stays only if `n` moves on; no branch, which would be hard to predict
            n += work.pos[targets[j]] == _SETTLED
    for row in range(n):
        work.slot[targets[reached[row]]] = row
    return n


@njit(nogil=True, cache=True)
def _filled(column, offsets, n_filled):
    """Of the room that each origin has in a column, the first values, `n_filled` of them."""
    out = np.empty(n_filled.sum(), column.dtype)
    end = 0
    for i in range(len(n_filled)):
        start, end = end, end + n_filled[i]
        out[start:end] = column[offsets[i] : offsets[i] + n_filled[i]]
    return out


@njit(nogil=True, cache=True)
def _settle(graph, origin, n_targets, limit, work):
    """Dijkstra's algorithm: settles nodes in the order of their cost from `origin`, until all
    targets are settled or nothing is left within `limit`. Returns the numbers of nodes
    settled and of nodes left in the heap."""
    dist, pos, heap, heap_cost, pred = work.dist, work.pos, work.heap, work.heap_cost, work.pred
    dist[origin] = 0.0
    heap[0], heap_cost[0] = origin, 0.0
    n_open, n_settled = 1, 0
    while n_open > 0:
        u = heap[0]
        n_open -= 1
        _sift_down(heap, heap_cost, pos, heap[n_open], heap_cost[n_open], n_open, graph.by_node)
        pos[u] = _SETTLED
        work.order[n_settled] = u
        n_settled += 1
        if work.slot[u] >= 0:
            n_targets -= 1
            if n_targets == 0:
                break
        for e in range(graph.indptr[u], graph.indptr[u + 1]):
            v = graph.head[e]
            cost = dist[u] + graph.weight[e]
            # Never true of a settled node, nor of a closed edge, whose cost is inf
            if cost < dist[v] and cost <= limit:
                dist[v], pred[v] = cost, e
                if pos[v] == _UNSEEN:
                    pos[v] = n_open
                    n_open += 1
                _sift_up(heap, heap_cost, pos, v, cost, pos[v])
            elif cost == dist[v] and e < pred[v] and pos[v] != _SETTLED:
                pred[v] = e
    return n_settled, n_open


@njit(nogil=True, cache=True)
def _sift_up(heap, heap_cost, pos, node, cost, i):
    """Puts `node` at `i` of the heap or, while it comes before its parent there, higher up."""
    while i > 0:
        parent = (i - 1) // 4
        if heap_cost[parent] < cost or (heap_cost[parent] == cost and heap[parent] < node):
            break
        heap[i], heap_cost[i] = heap[parent], heap_cost[parent]
        pos[heap[i]] = i
        i = parent
    heap[i], heap_cost[i], pos[node] = node, cost, i


@njit(nogil=True, cache=True)
def _sift_down(heap, heap_cost, pos, node, cost, size, by_node):
    """Puts `node` at the top of the heap or, while a child there comes before it, lower down.
    Children of equal cost are taken in the order of the nodes if `by_node`, else in any."""
    i = 0
    while 4 * i + 1 < size:
        child = 4 * i + 1
        lowest = heap_cost[child]
        for other in range(child + 1, min(child + 4, size)):
            c = heap_cost[other]
            if c < lowest or (by_node and c == lowest and heap[other] < heap[child]):
                child, lowest = other, c
        if cost < lowest or (cost == lowest and node < heap[child]):
            break
        heap[i], heap_cost[i] = heap[child], lowest
        pos[heap[i]] = i
        i = child
    heap[i], heap_cost[i], pos[node] = node, cost, i


@njit(nogil=True, cache=True)
def _reduce(graph, work, settled, reductions, f, out):
    """Writes feature `f` of the routes to the targets of one origin."""
    out[:] = np.nan
    agg = reductions.agg[f]
    _carry(graph, work, settled, reductions.values[f], agg, work.carried)
    if agg == _MEAN:
        _carry(graph, work, settled, reductions.weight[f], _SUM, work.carried_weight)
    origin = settled[0]
    for v in settled:
        j = work.slot[v]
        if j < 0:
            continue
        if reductions.between[f] and v != origin:
            v = graph.tail[work.pred[v]]  # what was collected up to the node before the target
        if agg == _SUM:
            out[j] = work.carried[v]
        elif agg == _MEAN:
            if work.carried_weight[v] != 0:
                out[j] = work.carried[v] / work.carried_weight[v]
        elif v != origin:
            out[j] = work.carried[v]


@njit(nogil=True, cache=True)
def _carry(graph, work, settled, values, agg, carried):
    """Reduces edge values along the way to every settled node. The node a way comes from is
    settled before the node it leads to, so one pass in that order is enough."""
    carried[settled[0]] = np.inf if agg == _MIN else -np.inf if agg == _MAX else 0.0
    for v in settled[1:]:
        e = work.pred[v]
        so_far = carried[graph.tail[e]]
        if agg == _MIN:
            carried[v] = np.minimum(so_far, values[e])  # NaN if either of them is
        elif agg == _MAX:
            carried[v] = np.maximum(so_far, values[e])
        else:
            carried[v] = so_far + values[e]


@njit(nogil=True, cache=True)
def _add_volume(graph, work, settled, weight, volume):
    """Adds the weight of each target to every edge on the route to it. From the last settled
    node to the first, each passes on what ends at it and what goes on from it."""
    carried = work.carried
    for v in settled:
        carried[v] = weight[work.slot[v]] if work.slot[v] >= 0 else 0.0
    for v in settled[:0:-1]:  # without the origin
        if carried[v] != 0:
            e = work.pred[v]
            volume[e] += carried[v]
            carried[graph.tail[e]] += carried[v]


@njit(nogil=True, cache=True)
def _trace(graph, work, v, edges, end):
    """Writes the edges of the way to `v` into `edges`, the last one just before `end`."""
    while v != work.order[0]:
        end -= 1
        edges[end] = work.pred[v]
        v = graph.tail[edges[end]]
