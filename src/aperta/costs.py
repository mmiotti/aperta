"""Costs between places, made from the costs on a network.

`routing.route` gives costs from node to node. `door_to_door` adds what the ways between the
places and their nodes take, and returns the pairs of places.
"""

import numpy as np
import pandas as pd
from numba import njit

from aperta.errors import DataError
from aperta.network import _as_numbers, _positions, _unique_ids
from aperta.od import ODTable, _access_points, _AllReached, _check_size, _chunks, _Joined


def door_to_door(
    table: ODTable,
    pairs,
    column: str,
    *,
    access=None,
    orig_overhead: pd.Series | None = None,
    dest_overhead: pd.Series | None = None,
    alpha: float = 1.0,
    out: str = "time_gross",
    max_pairs: float | None = 1e9,
) -> ODTable:
    """Costs from door to door for pairs of places: first mile, network and last mile.

    Each place has its **overhead**, the cost between its door and its node: walking to the car
    or to the stop, waiting, looking for parking. A pair of places costs

        orig_overhead + alpha * cost between the two nodes + dest_overhead

    For example, with a table `homes` that has the columns `node_id` and `access_time`:

        pairs = od.flat(homes, homes, 3000)
        table = routing.route(net, pairs, edge_weight="time", snap=homes)
        time = homes["access_time"]
        door_to_door(table, pairs, "time_net", access=homes, orig_overhead=time, dest_overhead=time)

    The rows are those of the pairs, in their order. Places that share a node share its costs on
    the network and have rows and overheads of their own. The pairs of `od.all_reached` are those
    that the table holds: every two places whose nodes are a pair in it, with the destinations of
    an origin in the order of their layer.

    **Costs that are missing or infinite.**

    - The cost is missing (NaN) where one of the two places has no node or a missing overhead,
      and where it is missing in the table.
    - It is `inf` where it is so in the table, and for a pair of nodes that the table does not
      hold: one that was dropped with `filter` or, in a table of your own, one without a
      connection.
    - With `od.all_reached`, a place without a node and a pair of nodes that the table does not
      hold have no rows instead.

    **Which table goes with which pairs.** A table that `route` returned remembers the pairs and
    the snap it was routed for, also after `filter`, and hands them on to a table that is routed
    with it as the pairs, say with other edge weights. A table of your own, such as the times
    between transit stops, remembers neither: with the wrong pairs or snap it raises only if it
    lacks one of their nodes (or stops).

    Args:
        table: Costs between nodes: what `routing.route` returned, or a table of your own that
            lists each pair of nodes once.
        pairs: The pairs of places, those that the table was routed for.
        column: The column of `table` with the costs on the network.
        access: The node of each place: the snap that the table was routed with, in any of the
            forms that `route` takes. None: the ids of the places are node ids.
        orig_overhead: The overhead of each place as an origin, in the unit of the costs: a
            Series indexed by the ids of the places. It can hold more places than the pairs do.
            None: no overhead.
        dest_overhead: The same for each place as a destination.
        alpha: Factor on the costs on the network: a finite number above 0.
        out: Name of the column with the costs from door to door.
        max_pairs: Raise if there are more pairs than this, before anything is built. The result
            takes at least 8 bytes per pair. None: no limit.

    Returns:
        A table between places with the costs, as float32, and the other columns of `table`, as
        floats. Those are missing where `table` does not hold the pair of nodes.

    Raises:
        DataError: on a table that was routed for other pairs or with another snap; on a node
            that is not in the table; on a pair of nodes that it lists more than once; on a
            place that is not in `access` or in an overhead; on overheads that are not numbers;
            on an `alpha` that is not a finite number above 0; on two columns of one name; and
            on more pairs than `max_pairs`.
    """
    if not 0 < alpha < np.inf:
        # 0 times an infinite cost, or an infinite factor on a cost of 0, would be missing
        raise DataError(f"`alpha` must be a finite number above 0, not {alpha!r}.")
    net_cost = table[column]
    others = {name: values for name, values in table._columns.items() if name != column}
    if out in others:
        raise DataError(f"The table has a column `{out}` already. Name the costs with `out=`.")
    row, col = _access_points(table, pairs, access)
    # A place without a node has no cost, whatever the other place is
    before = np.where(row < 0, np.nan, _overhead(orig_overhead, pairs.orig_ids, "orig_overhead"))
    after = np.where(col < 0, np.nan, _overhead(dest_overhead, pairs.dest_ids, "dest_overhead"))

    if isinstance(pairs, _AllReached):
        pairs = _Joined(pairs, table, row, col)
    offsets = np.append(0, np.cumsum(pairs._sizes))
    n_pairs = offsets[-1]
    # Bytes per pair: 4 for the destination and 4 for the cost, and the other columns
    size = 8 + sum(np.result_type(values, np.float32).itemsize for values in others.values())
    _check_size(n_pairs, max_pairs, size)

    # A pair of nodes that the table does not hold has the entry -1, and finds the last value
    net_cost = np.append(net_cost, np.float32(np.inf))
    others = {name: np.append(values, np.float32(np.nan)) for name, values in others.items()}
    dest_pos = np.empty(n_pairs, np.int32)
    columns = {name: np.empty(n_pairs, values.dtype) for name, values in others.items()}
    cost = np.empty(n_pairs, np.float32)
    n_filled = 0
    for origins in _chunks(np.arange(len(pairs.orig_ids)), pairs._sizes):
        sizes, dest = pairs._listed(origins)
        entry = _entries(
            row[origins], sizes, col, dest, table.offsets, table.dest_pos, len(table.dest_ids)
        )
        filled = slice(n_filled, n_filled + len(dest))
        n_filled = filled.stop
        dest_pos[filled] = dest
        cost[filled] = np.repeat(before[origins], sizes) + alpha * net_cost[entry] + after[dest]
        for name, values in others.items():
            columns[name][filled] = values[entry]
    return ODTable(pairs.orig_ids, pairs.dest_ids, offsets, dest_pos, {out: cost, **columns})


def _overhead(values: pd.Series | None, ids: pd.Index, name: str) -> np.ndarray:
    """The overhead of each place of a layer; 0 if there are no `values`."""
    if values is None:
        return np.zeros(len(ids))
    if not isinstance(values, pd.Series):
        raise DataError(
            f"`{name}` must be a Series indexed by the ids of the places, not a "
            f"{type(values).__name__}."
        )
    places = _unique_ids(values.index, name)
    return _as_numbers(values.iloc[_positions(places, ids, "place", f"`{name}`")], name)


@njit(cache=True)
def _entries(row, sizes, col, dest, offsets, dest_pos, n_cols):
    """Where a table holds each of some pairs: its position in `dest_pos`, or -1 where it does
    not hold it. The pairs come origin by origin, `sizes` of them each, to the destinations
    `dest`. `row` is the row of the table that each origin has, and `col` the column that each
    destination has (-1: none). Raises if a row that is read holds a column twice."""
    entry = np.full(len(dest), -1)
    entry_of = np.full(n_cols, -1)  # for each column, its entry in the row read last
    pair = 0
    for i in range(len(row)):
        if row[i] >= 0:
            first, end = offsets[row[i]], offsets[row[i] + 1]
            if i == 0 or row[i] != row[i - 1]:
                # What other rows have left in `entry_of` lies outside this one
                for k in range(first, end):
                    if first <= entry_of[dest_pos[k]] < k:
                        raise DataError(
                            "The table lists a pair of nodes more than once. Keep one row of each."
                        )
                    entry_of[dest_pos[k]] = k
            for p in range(pair, pair + sizes[i]):
                c = col[dest[p]]
                if c >= 0 and first <= entry_of[c] < end:
                    entry[p] = entry_of[c]
        pair += sizes[i]
    return entry
