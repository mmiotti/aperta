"""Traffic flows: a sample of the trips between places, how it changes with the network, and how
many trips pass each edge.

`sample_origins` draws where trips start, `sample_destinations` where they go, and
`move_destinations` which of them go elsewhere when the costs change:

    origins = flows.sample_origins(places["trips"], 10_000, seed=1)
    pairs = od.all_reached(places.loc[origins["orig"].unique()], places)
    routed = routing.route(net, pairs, edge_weight="time", snap=places, cutoff=bins[-1])
    table = costs.door_to_door(routed, pairs, "time_net", access=places)
    demand = {"dest_weight": places["attraction"], "bins": bins, "seed": 1}
    trips = flows.sample_destinations(table, "time_gross", origins=origins, **demand)
    trips_closed = flows.move_destinations(trips, table, table_closed, "time_gross", **demand)

**The sample** is a plain table with a row for each trip drawn: `orig`, `dest` and `weight`, the
number of trips it stands for. A pair that is drawn twice has two rows. Samples drawn at different
rates, say more densely in a study area than around it, can be put into one table.

**Bins of observed costs.** Trips are drawn so that their costs follow observed ones, such as the
travel times of a survey. `bins` are the edges of intervals that hold equally many of the observed
trips: `np.quantile(times, np.linspace(0, 1, 26))` gives 25 of them. Each is as likely as the
others, and within it a destination is drawn in proportion to its weight. A bin starts at its
lower edge and ends below its upper one. Destinations outside of all bins are never drawn.

**Bins without a destination.** An origin may have no destination with a weight in a bin. How far
it reaches decides what happens to the trips that belong there:

- If a longer bin has one, they go to the next that does. Such a bin lies nearer than the first
  destination, for example, or between two equal edges, where it is empty for everyone.
- If no longer bin has one, there is nowhere for them to go, and they leave the sample. The other
  trips of the origin are drawn from the bins it reaches, and their weight is lower by the share
  that left. If the last two edges are equal, as with observed costs that are capped, this takes
  the share of that bin from every origin.

What left is the weight of the origin draws less that of their trips.

**How far to route.** The table has to hold the destinations up to the end of the last bin. If the
`cutoff` of the routes, or the radius of `od.flat`, cuts through a bin, the trips of the bin all go
to the destinations before the cut: they come out too short, and their weights do not show it.
`cutoff=bins[-1]` is far enough, unless costs from door to door can be below those on the network.

**Trips within a place.** A place that the table lists as a destination of its own can be drawn as
one, if the cost of that pair lies in a bin. `ODTable.filter` drops such pairs.

**Random numbers.** Each of these three functions has a random stream of its own, so one seed can
go to all of them. Two calls of the same function with one seed use the same numbers: draws that
are to be independent, such as the origins of an area and of its surroundings, need two seeds.
What a row draws depends on the seed and the row's position, not on the rows after it.

**Volumes.** Two functions route a sample and add up its trips on every edge. With `edge_volumes`,
each trip takes its cheapest route, whatever the others do. With `assign`, the trips slow each
other down and are routed again. By how much is up to the caller, for example with a model of
travel times in which `congestion_index` is a feature.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numba import njit

from aperta import _kernel
from aperta.errors import DataError
from aperta.network import Network, _as_numbers, _check_count, _positions
from aperta.od import ODTable, _node_pairs, _place_ids

# The random stream of each function
_ORIGINS, _DESTINATIONS, _MOVES = 0, 1, 2


def sample_origins(orig_weight: pd.Series, n: int, *, seed: int) -> pd.DataFrame:
    """Draw the origins of a sample of trips, each place in proportion to its weight.

    This comes before routing, which is needed from the drawn places only:
    `places.loc[origins["orig"].unique()]`.

    Args:
        orig_weight: The trips that start at each place, say in a day: a Series indexed by the ids
            of the places.
        n: Number of draws.
        seed: A whole number from 0 up (see the module on random numbers).

    Returns:
        A table with a row for each draw, in the order drawn: `orig`, the place, and `weight`, the
        trips that the draw stands for, which is the sum of `orig_weight` over `n`. A place that
        is drawn twice has two rows. The first k rows are a smaller sample, once their weights are
        multiplied by n / k.

    Raises:
        DataError: on weights that are negative, missing, infinite or all 0; on ids that are
            repeated or missing; on an `n` below 1; and on a `seed` that is not a whole number
            from 0 up.
    """
    ids = _place_ids(orig_weight, "orig_weight")
    cumulative = np.cumsum(_as_weights(orig_weight, "orig_weight", ids))
    if not (len(ids) and cumulative[-1] > 0):
        raise DataError("`orig_weight` has no place with a weight above 0.")
    _check_count(n, "n")
    drawn = ids[_drawn(cumulative, _random(seed, _ORIGINS, n))]
    return pd.DataFrame({"orig": drawn, "weight": cumulative[-1] / n})


def sample_destinations(
    table: ODTable,
    column: str,
    *,
    origins: pd.DataFrame,
    dest_weight: pd.Series,
    bins,
    n_dest: int = 1,
    seed: int,
) -> pd.DataFrame:
    """Draw destinations for the origins of a sample, so that the costs of the trips follow bins
    of observed ones (see the module).

    Args:
        table: Costs between places, such as `costs.door_to_door` returns, with the pairs of every
            origin drawn, up to the end of the last bin (see the module on how far to route). A
            pair that it does not hold, or whose cost is missing or infinite, is not drawn.
        column: The column of `table` with the costs. They must be of the kind that `bins` were
            observed for: surveyed travel times are mostly from door to door.
        origins: The origin draws: what `sample_origins` returned, or several of its tables in
            one.
        dest_weight: The weight of each place as a destination, such as its jobs or shops: a
            Series indexed by the ids of the places. It can hold more places than the table does.
        bins: The edges of the bins, each at or above the one before, in the unit of the costs.
            The last one can be `inf`.
        n_dest: Number of trips drawn for each origin draw.
        seed: A whole number from 0 up (see the module on random numbers).

    Returns:
        A table with a row for each trip: `orig`, `dest` and `weight`, that of the origin draw
        over `n_dest`, times the share of the bins up to the last one that the origin reaches. The
        trips of an origin draw follow each other, in the order of the draws. An origin draw that
        reaches no bin has no trips.

        On the first k rows of `origins`, the function returns the same trips for them as on all
        rows. If one `sample_origins` call drew all n rows, these are a smaller sample, once their
        weights are multiplied by n / k. Several tables in one are cut and scaled one by one.

    Raises:
        DataError: on an origin that is not in the table, or a destination of the table that is
            not in `dest_weight`; on weights that are negative, missing or infinite; on `bins`
            that fall, or fewer than two edges; on an `n_dest` below 1; on a `seed` that is not a
            whole number from 0 up; and where the table lists a pair of one of the origins twice.
    """
    _check_columns(origins, "origins", ["orig", "weight"])
    _check_count(n_dest, "n_dest")
    edges = _as_bins(bins)
    row = _positions(table.orig_ids, origins["orig"], "origin", "the table")
    weight = _as_weights(origins["weight"], 'origins["weight"]', origins["orig"])
    rows, first, members = _grouped(row)
    u = _random(seed, _DESTINATIONS, (len(row), n_dest))
    pos, reach = _draw(_read(table, column, rows, dest_weight), first, members, edges, u)
    draw = np.flatnonzero(reach).repeat(n_dest)  # the origin draw of each trip
    return pd.DataFrame(
        {
            "orig": table.orig_ids[row[draw]],
            "dest": table.dest_ids[pos[reach > 0].ravel()],
            "weight": weight[draw] * (reach[draw] / (len(edges) - 1)) / n_dest,
        }
    )


def move_destinations(
    trips: pd.DataFrame,
    base: ODTable,
    scenario: ODTable,
    column: str,
    *,
    dest_weight: pd.Series,
    bins,
    seed: int,
) -> pd.DataFrame:
    """Let trips react to a change of the costs: each keeps its destination or moves to another.

    The result is a sample for the costs of the scenario, with as few changes as there can be. For
    each origin, `sample_destinations` gives every destination a probability, before the change
    and after it. A trip whose destination has become less likely keeps it with the chance new
    over old probability. Otherwise it moves to a destination that has become more likely, in
    proportion to what these have gained. All other trips stay as they are. This keep-or-move rule
    follows the one of bluecity-viz.

    An origin can come to reach fewer bins, or more. This changes the weight of its trips, as in
    `sample_destinations`. The trips of an origin that reaches no bin anymore are dropped. One that
    is cut off may still reach itself (see the module on trips within a place): then its trips
    stay there. An origin without trips gets none, even if it now reaches a bin. What left is the
    difference between `trips` and the result, in rows and in weight.

    Args:
        trips: The sample: what `sample_destinations` returned for `base`, or a part of it.
        base: The costs between places that `trips` were drawn on.
        scenario: The costs after the change, again up to the end of the last bin. Places are
            matched by their ids, and the table can hold other pairs than `base`, as with the
            pairs of `od.all_reached`.
        column: The column with the costs, in both tables.
        dest_weight, bins: Those that `trips` were drawn with.
        seed: A whole number from 0 up (see the module on random numbers). To change trips twice in
            a row, take two seeds.

    Returns:
        `trips` with new values in `dest` and `weight`, without the rows that were dropped. The
        others keep their order, their index and their other columns.

    Raises:
        DataError: on an origin that is not in both tables; on a trip that cannot have been drawn
            on `base`, since its destination has no probability there; and on weights, bins,
            tables and a seed as in `sample_destinations`.
    """
    _check_columns(trips, "trips", ["orig", "dest", "weight"])
    edges = _as_bins(bins)
    row = _positions(base.orig_ids, trips["orig"], "origin", "`base`")
    weight = _as_weights(trips["weight"], 'trips["weight"]', trips["orig"])
    rows, first, members = _grouped(row)
    u = _random(seed, _MOVES, (len(trips), 2))
    rows_after = _positions(scenario.orig_ids, base.orig_ids[rows], "origin", "`scenario`")
    places = _place_ids(dest_weight, "dest_weight")
    pos, factor = _keep_or_move(
        _positions(places, trips["dest"], "destination", "`dest_weight`"),
        len(places),
        _read(base, column, rows, dest_weight),
        _read(scenario, column, rows_after, dest_weight),
        first,
        members,
        edges,
        u,
    )
    impossible = np.isnan(factor)
    if impossible.any():
        one = trips[impossible].iloc[0]
        raise DataError(
            f"{impossible.sum()} trips cannot have been drawn on `base`, where their destination "
            f"has no probability, e.g. {one['orig']!r} to {one['dest']!r}. Pass the table, the "
            "`dest_weight` and the `bins` that the trips were drawn with."
        )
    dest, moves = trips["dest"].copy(), pos >= 0
    dest.iloc[moves] = scenario.dest_ids[pos[moves]].to_numpy()
    return trips.assign(dest=dest, weight=weight * factor)[factor > 0]


def edge_volumes(
    net: Network,
    trips: pd.DataFrame,
    *,
    edge_weight,
    snap=None,
    threads: int | None = None,
) -> pd.Series:
    """The volume of each edge, when all trips take their cheapest routes on given weights.

    Each trip counts with its weight on every edge of its route, the one that `routing.route_set`
    returns. Here the routes are not written out, which takes less time and memory.

    A trip loads no edge if it has no way, if it stays within a node, or if `routing.route_set`
    does not route it, for example because one of its places has no node. An unknown id and an
    origin whose node is not eligible raise, as they do there.

    Args:
        net: The network.
        trips: A table with a row for each trip: `orig`, `dest` and `weight`, the number of trips
            it stands for, such as `sample_destinations` returns. A pair can be there twice.
        edge_weight, snap, threads: As in `routing.route`. The volumes do not depend on the
            number of threads, except for rounding where the weights of the trips are not whole
            numbers.

    Returns:
        A Series on the index of `Network.edges`, in the unit of the trips' weights: vehicles per
        day, for example, if these are car trips per day. `Network.with_edge_columns` takes it as
        a column.

    Raises:
        DataError: on ids and origins that cannot be routed (above); on weights of trips that are
            negative, missing or infinite; and on edge weights and `threads` as in
            `routing.route`.
    """
    _check_columns(trips, "trips", ["orig", "dest", "weight"])
    weight = _as_weights(trips["weight"], 'trips["weight"]', trips["orig"])
    *node_pairs, of_row = _node_pairs(net, trips, snap)
    # The trips that are not searched have the number after the last pair
    pair_weight = np.bincount(of_row, weight, minlength=len(node_pairs[1]) + 1)[:-1]
    found = _kernel.search(
        net, edge_weight, *node_pairs, target_weight=pair_weight, threads=threads
    )
    return pd.Series(found.volume)


def congestion_index(volumes, capacity, *, beta: float, max_vc: float | None = None) -> pd.Series:
    """How congested each edge is: its volume over its capacity, to the power of `beta`.

    As an edge column, it can be a feature of a model of travel times.

    Args:
        volumes: The volume of each edge, such as `edge_volumes` returns: a Series on the index of
            `Network.edges`, or one value per edge in their order.
        capacity: The capacity of each edge, in the same forms and in the unit of the volumes:
            above 0, and `inf` for an edge without a limit.
        beta: The power, above 0. The higher it is, the less an edge counts that is far from full.
        max_vc: The highest volume over capacity to go by; what is above it counts as this. In a
            sample of trips on a coarse network, single edges can come out at many times their
            capacity. None: no cap.

    Returns:
        A Series on the index of the two inputs.

    Raises:
        DataError: on volumes and capacities on two different indexes; on volumes that are
            negative, missing or infinite; on capacities that are missing or not above 0; and on a
            `beta` or `max_vc` that is not above 0.
    """
    highest = np.inf if max_vc is None else max_vc
    if not (beta > 0 and highest > 0):
        raise DataError(f"`beta` and `max_vc` must be above 0, not {beta!r} and {max_vc!r}.")
    volumes, capacity = pd.Series(volumes), pd.Series(capacity)
    edges = capacity.index
    if not volumes.index.equals(edges):
        raise DataError(
            f"`volumes` ({len(volumes)} values) and `capacity` ({len(capacity)} values) need the "
            "same index, that of `net.edges`, or one value for each of its rows."
        )
    volume, limit = _as_weights(volumes, "volumes", edges), _as_numbers(capacity, "capacity")
    invalid = ~(limit > 0)
    if invalid.any():
        raise DataError(
            f"`capacity` is missing or not above 0 on {invalid.sum()} edges, e.g. "
            f"{list(edges[invalid][:3])}. Use `inf` for an edge without a limit."
        )
    return pd.Series(np.minimum(volume / limit, highest) ** beta, edges)


def assign(
    net: Network,
    trips: pd.DataFrame,
    *,
    edge_weight,
    update: Callable[[pd.Series], Any],
    iterations: int,
    snap=None,
    threads: int | None = None,
) -> tuple[pd.Series, pd.Series]:
    """The volume of each edge, when trips avoid the edges that other trips slow down.

    The trips are routed several times, and each time all of them. The first pass goes by the
    weights given, like `edge_volumes`. Each further one goes by the weights that belong to the
    mean volumes of the passes before it, and its own volumes then enter the mean (the method of
    successive averages). `update` is the rule that makes weights of volumes:

        edges = net.edges

        def update(volumes):
            vc = flows.congestion_index(volumes, edges["capacity"], beta=2, max_vc=2)
            return edges["time"] * (1 + 0.3 * vc)

        volumes, times = flows.assign(
            net, trips, edge_weight="time", update=update, iterations=4, snap=nodes
        )

    The more passes there were, the less a further one can change the mean. Where the weight of an
    edge rises with its own volume, the volumes approach an equilibrium in the long run, in which
    no trip has a cheaper way than the one it takes. On the way there, one more pass can also lead
    away from it.

    **Closed edges.** An edge that is closed at the start (a weight of `inf`) stays closed in
    every pass, whatever `update` returns for it. An `inf` from `update` on another edge closes it
    for the pass that goes by these weights. A trip that then has no way loads no edge in this
    pass, which lowers the mean.

    Args:
        net: The network.
        trips: As in `edge_volumes`, which also says which trips load no edge.
        edge_weight: The weights of the first pass, mostly those without traffic, in the forms
            that `routing.route` takes.
        update: A function that is given the volume of each edge, as a Series on the index of
            `Network.edges`, and returns the weights of the edges under this load: a Series on
            that index, or one value per edge in their order. It is called after every pass, the
            last one included.
        iterations: The number of passes after the first one, from 0 up.
        snap: As in `routing.route`.
        threads: As in `edge_volumes`. If two ways are equally cheap under load, the rounding there
            can decide which of them the trips of a pass take.

    Returns:
        The mean volumes over all passes, and the weights that belong to them: what `update`
        returns for these volumes, with `inf` on the edges closed at the start. Both are Series on
        the index of `Network.edges`.

    Raises:
        DataError: on trips, edge weights and `threads` as in `edge_volumes`; on weights from
            `update` that are negative or missing on an edge that was open at the start, that do
            not fit the edges, or that add up to more than a float32 holds when a pass goes by
            them; and on `iterations` that are not a whole number from 0 up.
    """
    _check_count(iterations, "iterations", least=0)
    weight = net._edge_weight(edge_weight)
    is_closed = np.isinf(weight)
    mean = pd.Series(np.zeros(len(weight)))
    for n_passes in range(1, iterations + 2):
        volumes = edge_volumes(net, trips, edge_weight=weight, snap=snap, threads=threads)
        mean = mean + (volumes - mean) / n_passes
        # A copy, so that `update` can write to it without changing the mean
        updated = update(mean.copy())
        # Not `_edge_values`, which reads a string as the name of a column of `net`
        net._check_order(updated, "update(volumes)", "edges")
        updated = _as_numbers(updated, "update(volumes)")
        weight = net._edge_weight(np.where(is_closed, np.inf, updated), "update(volumes)")
    return mean, pd.Series(weight)


class _Rows(NamedTuple):
    """Some rows of a table, one for each of the origins at hand, as the compiled code reads
    them."""

    row: np.ndarray
    offsets: np.ndarray
    dest_pos: np.ndarray
    cost: np.ndarray
    place: np.ndarray  # of each destination, its position in `dest_weight`
    weight: np.ndarray  # of each destination


def _read(table: ODTable, column: str, rows: np.ndarray, dest_weight: pd.Series) -> _Rows:
    """Reads the rows of a table; raises if one of them lists a destination twice."""
    places = _place_ids(dest_weight, "dest_weight")
    place = _positions(places, table.dest_ids, "destination", "`dest_weight`")
    weight = _as_weights(dest_weight.iloc[place], "dest_weight", table.dest_ids)
    if _repeats(rows, table.offsets, table.dest_pos, len(table.dest_ids)):
        raise DataError(
            "The table lists a pair of places more than once, which would make it more likely. "
            "Keep one row of each."
        )
    return _Rows(rows, table.offsets, table.dest_pos, table[column], place, weight)


def _grouped(row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct values of `row`, and where they are: the i-th of them at the positions
    `members[first[i] : first[i + 1]]`."""
    members = np.argsort(row)
    rows, first = np.unique(row[members], return_index=True)
    return rows, np.append(first, len(row)), members


def _random(seed: int, stream: int, shape) -> np.ndarray:
    """Random numbers from 0 to below 1. The first rows are the same for any number of rows.
    Raises on a seed that is not a whole number from 0 up: numpy would take `None` for a new
    seed on every call."""
    _check_count(seed, "seed", least=0)
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream,))).random(shape)


@njit(cache=True)
def _repeats(rows, offsets, dest_pos, n_dests):
    """Whether one of the rows of a table lists a destination twice."""
    last_row = np.full(n_dests, -1)
    for row in rows:
        for j in dest_pos[offsets[row] : offsets[row + 1]]:
            if last_row[j] == row:
                return True
            last_row[j] = row
    return False


@njit(cache=True)
def _shares(table, i, bins):
    """The destinations of the i-th origin, their probabilities, and the origin's reach: the
    number of bins up to the last one that counts.

    A bin counts if it holds a destination with a weight. It has its own probability and that of
    the bins just before it that do not count, and splits it in proportion to the weights. Without
    a bin that counts, the probabilities and the reach are 0."""
    pairs = slice(table.offsets[table.row[i]], table.offsets[table.row[i] + 1])
    dest, cost = table.dest_pos[pairs], table.cost[pairs]
    n_bins = len(bins) - 1
    in_bin, total = np.full(len(dest), -1), np.zeros(n_bins)
    for j in range(len(dest)):
        if bins[0] <= cost[j] < bins[-1]:  # not true of a missing or an infinite cost
            in_bin[j] = np.searchsorted(bins, cost[j], side="right") - 1
            total[in_bin[j]] += table.weight[dest[j]]
    per_weight = np.zeros(n_bins)  # the number of bins whose trips a weight of 1 gets
    waiting = 0  # bins whose trips go to the next one that counts
    for b in range(n_bins):
        waiting += 1
        if total[b] > 0:
            per_weight[b], waiting = waiting / total[b], 0
    reach = n_bins - waiting
    share = np.zeros(len(dest))
    for j in range(len(dest)):
        if reach > 0 and in_bin[j] >= 0:
            share[j] = table.weight[dest[j]] * per_weight[in_bin[j]] / reach
    return dest, share, reach


@njit(cache=True)
def _drawn(cumulative, u):
    """The position that each random number falls on, in proportion to the weights whose running
    total is `cumulative`. One without weight is never drawn."""
    return np.searchsorted(cumulative, u * cumulative[-1], side="right")


@njit(cache=True)
def _draw(table, first, members, bins, u):
    """For each draw of an origin, the positions of its destinations, one for each number in its
    row of `u`, and the reach of the origin. The draws of the i-th origin of the table are
    `members[first[i] : first[i + 1]]`."""
    pos, reach = np.empty(u.shape, np.int32), np.zeros(len(u), np.int64)
    for i in range(len(table.row)):
        dest, share, reached = _shares(table, i, bins)
        if reached > 0:
            cumulative = np.cumsum(share)
            for draw in members[first[i] : first[i + 1]]:
                pos[draw] = dest[_drawn(cumulative, u[draw])]
                reach[draw] = reached
    return pos, reach


@njit(cache=True)
def _keep_or_move(place, n_places, base, scenario, first, members, bins, u):
    """For each trip, the position in `scenario` of the destination it moves to, or -1 if it
    stays, and the factor on its weight. The factor is 0 where the origin reaches nothing, and
    missing where `base` rules the trip out. `place` has the position in `dest_weight` of each
    trip's destination, which tells the destinations of both tables apart. The trips of the i-th
    origin are `members[first[i] : first[i + 1]]`."""
    pos, factor = np.full(len(place), -1), np.full(len(place), np.nan)
    old, new = np.zeros(n_places), np.zeros(n_places)  # the probabilities from one origin
    for i in range(len(base.row)):
        dest, share, reach_before = _shares(base, i, bins)
        before = base.place[dest]
        old[before] = share
        dest, share, reach_after = _shares(scenario, i, bins)
        after = scenario.place[dest]
        new[after] = share
        gained = np.cumsum(np.maximum(share - old[after], 0))
        for trip in members[first[i] : first[i + 1]]:
            p, q = old[place[trip]], new[place[trip]]
            if p == 0:
                continue
            factor[trip] = reach_after / reach_before
            # Nothing has gained where the origin reaches nothing anymore, or where a lower `q`
            # is a matter of rounding: then there is nowhere to move to
            if u[trip, 0] * p >= q and len(gained) > 0 and gained[-1] > 0:
                pos[trip] = dest[_drawn(gained, u[trip, 1])]
        old[before] = 0
        new[after] = 0
    return pos, factor


def _as_weights(values, name: str, ids: pd.Index | pd.Series) -> np.ndarray:
    """`values` as weights; raises on one that is negative, missing or infinite. `ids` are those
    of the places or edges they belong to."""
    weight = _as_numbers(values, name)
    invalid = ~((weight >= 0) & (weight < np.inf))
    if invalid.any():
        raise DataError(
            f"`{name}` has {invalid.sum()} values that are negative, missing or infinite, e.g. "
            f"for {list(ids[invalid].unique()[:3])}."
        )
    return weight


def _as_bins(bins) -> np.ndarray:
    edges = _as_numbers(bins, "bins")
    if len(edges) < 2 or not (edges[1:] >= edges[:-1]).all():  # not true of a missing one
        raise DataError("`bins` must hold two edges or more, none of them below the one before.")
    return edges


def _check_columns(table: pd.DataFrame, name: str, columns: list[str]) -> None:
    if not isinstance(table, pd.DataFrame) or not set(columns) <= set(table):
        raise DataError(f"`{name}` must be a table with the columns `{'`, `'.join(columns)}`.")
