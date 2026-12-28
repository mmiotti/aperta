"""Origin-destination structures: tables of pairs, and the builders that say which pairs to route.

A **layer** is a set of places with unique ids: cells, homes, shops, or the nodes of a network.
A pair joins a place of the origin layer to one of the destination layer.

**Pairs of places.** A builder returns a pairs object: the two layers and a rule. That of `flat`
follows from geometry alone, so the same pairs serve every mode and every set of edge weights.
It lists its pairs only when they are needed, for some origins at a time. `all_reached` leaves
it to the route which pairs there are: those within its cutoff.

**Tables.** An `ODTable` lists pairs and holds values for them, such as travel times. It is what
`routing.route` returns: there the origins and destinations are the network's nodes, and nodes
that several places share are in it once. `costs.door_to_door` makes a table of the pairs of
places from it. A table of your own (`ODTable.from_arrays`) can take the place of a pairs object.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import KDTree

from aperta.errors import DataError
from aperta.network import (
    Network,
    _as_numbers,
    _as_offsets,
    _as_positions,
    _check_length,
    _crs_name,
    _positions,
    _unique_ids,
)

# About how many pairs of places are listed at a time, on the way to pairs of nodes
_CHUNK = 5_000_000


@dataclass(frozen=True, eq=False, repr=False)
class ODTable:
    """Pairs from an origin layer to a destination layer, with columns of values.

    The pairs are stored origin by origin. Those of the i-th origin, `orig_ids[i]`, are the rows
    `offsets[i]` to `offsets[i + 1]`, and `dest_pos` says which destination each row leads to:

        rows = slice(table.offsets[i], table.offsets[i + 1])
        table.dest_ids[table.dest_pos[rows]]        # the destinations of origin i
        table["time_net"][rows]                     # a column for them

    An origin may have no pairs. A table does not change: its arrays are read-only, and `filter`
    returns a new one. Build one with `ODTable.from_arrays`, which checks and copies its input.

    Attributes:
        orig_ids: Ids of the origins, those without pairs included.
        dest_ids: Ids of the destinations, those that no pair leads to included.
        offsets: Where the pairs of each origin start, and at last where they end.
        dest_pos: For each pair, the position of its destination in `dest_ids`.
    """

    orig_ids: pd.Index
    dest_ids: pd.Index
    offsets: np.ndarray
    dest_pos: np.ndarray
    _columns: dict[str, np.ndarray]
    # Of a table between nodes: the fingerprint of their network, and those of the pairs and the
    # snap it was routed for
    _network: str | None = None
    _routed_for: tuple[str, str] | None = None

    def __post_init__(self):
        for array in (self.offsets, self.dest_pos, *self._columns.values()):
            array.flags.writeable = False

    @classmethod
    def from_arrays(
        cls,
        orig_ids,
        dest_ids,
        offsets,
        dest_pos,
        columns: Mapping[str, Any] | pd.DataFrame | None = None,
    ) -> "ODTable":
        """Build a table from the ids of the two layers and the pairs of each origin.

        Everything is read by position and copied.

        Args:
            orig_ids, dest_ids: Unique ids of the origins and of the destinations.
            offsets: Where the pairs of each origin start, and at last where they end: one value
                per origin and one more, rising from 0 to the number of pairs.
            dest_pos: For each pair, the position of its destination in `dest_ids`.
            columns: Values per pair, by name: numbers or booleans.

        Raises:
            DataError: on offsets that do not fit the pairs, on positions outside `dest_ids`, on
                ids that are missing or repeated, and on columns of another length.
        """
        orig_ids = _unique_ids(pd.Index(orig_ids, copy=True), "orig_ids")
        dest_ids = _unique_ids(pd.Index(dest_ids, copy=True), "dest_ids")
        dest_pos = _as_positions(dest_pos, len(dest_ids), "dest_pos", np.int32)
        own = {}
        for name, values in ({} if columns is None else columns).items():
            _check_length(values, len(dest_pos), name, "pairs")
            own[name] = _as_numbers(values, name, dtype=None)
        offsets = _as_offsets(offsets, len(orig_ids), len(dest_pos))
        return cls(orig_ids, dest_ids, offsets, dest_pos, own)

    def __repr__(self) -> str:
        return (
            f"ODTable: {len(self.orig_ids):,} origins x {len(self.dest_ids):,} destinations "
            f"({self.orig_layer} x {self.dest_layer}), {len(self.dest_pos):,} pairs\n"
            f"  columns: {', '.join(self._columns) or 'none'}"
        )

    @property
    def orig_layer(self) -> str:
        """What the origins are: "nodes" of a network, or "orig", places of the caller."""
        return "orig" if self._network is None else "nodes"

    @property
    def dest_layer(self) -> str:
        """What the destinations are: "nodes" of a network, or "dest", places of the caller."""
        return "dest" if self._network is None else "nodes"

    def __getitem__(self, column: str) -> np.ndarray:
        """The values of a column, one per pair."""
        if column not in self._columns:
            raise DataError(f"No column `{column}`; the table has {list(self._columns)}.")
        return self._columns[column]

    def filter(self, mask) -> "ODTable":
        """A new table with the pairs where `mask` is True.

        The layers stay as they are: an origin that loses all its pairs is kept, without any. To
        drop the pairs that a route did not reach:

            table.filter(np.isfinite(table["time_net"]))

        Pairs dropped this way are gone for whatever uses the table as its pairs. Where several
        sets of edge weights share the pairs, drop only what none of them reaches: with the
        weights that reach farthest, or with the union over all of them.

        Args:
            mask: One boolean per pair.
        """
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != self.dest_pos.shape:
            raise DataError(
                f"`mask` must hold one boolean for each of the {len(self.dest_pos)} pairs, not "
                f"{mask.dtype} values in the shape {mask.shape}."
            )
        kept = np.flatnonzero(mask)
        return replace(
            self,
            offsets=np.searchsorted(kept, self.offsets),
            dest_pos=self.dest_pos[kept],
            _columns={name: values[kept] for name, values in self._columns.items()},
        )

    @property
    def _sizes(self) -> np.ndarray:
        """Number of pairs per origin."""
        return np.diff(self.offsets)

    _at_most = _sizes  # for `_Flat`, a number that is quicker to get

    def _listed(self, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of some origins, one origin after the other: their number per origin, and
        the position of each one's destination."""
        offsets, dest_pos = _rows_of(self.offsets, self.dest_pos, origins)
        return np.diff(offsets), dest_pos

    @cached_property
    def _fingerprint(self) -> str:
        return _hash(self.orig_ids, self.dest_ids, self.offsets, self.dest_pos)


class _Flat:
    """The pairs of `flat`. It has what a function that takes pairs reads of an `ODTable` too:
    the ids of the two layers, `_network`, `_routed_for`, `_sizes`, `_at_most`, `_listed` and
    `_fingerprint`."""

    _network = _routed_for = None

    def __init__(
        self,
        orig_ids: pd.Index,
        orig_xy: np.ndarray,
        dest_ids: pd.Index,
        dest_xy: np.ndarray,
        r: float,
        include_self: bool,
    ):
        self.orig_ids, self.dest_ids = orig_ids, dest_ids
        self._orig_xy, self._dest_xy, self._r = orig_xy, dest_xy, r
        self._tree = KDTree(dest_xy)
        # SciPy's tree computes distances in its own way, so their last digits can differ from
        # those of `_is_nearer`, which decides. The tree is trusted outside this band around the
        # radius, far wider than any rounding; a distance inside it is measured.
        self._inner, self._outer = r * (1 - 1e-9), r * (1 + 1e-9)
        # The destination that is the origin itself, where it is left out; -1: none
        self._itself = np.full(len(orig_ids), -1)
        if not include_self:
            self._itself = dest_ids.get_indexer(orig_ids)

    def __repr__(self) -> str:
        return (
            f"od.flat: {len(self.orig_ids):,} origins x {len(self.dest_ids):,} destinations "
            f"(orig x dest), {self._sizes.sum():,} pairs nearer than {self._r:,g}"
        )

    @cached_property
    def _at_most(self) -> np.ndarray:
        """At least the number of pairs per origin, and little more: those up to the outer edge
        of the band around the radius. Counted on the tree, without listing them."""
        return self._n_within(self._outer)

    def _n_within(self, r: float) -> np.ndarray:
        n = self._tree.query_ball_point(self._orig_xy, r, return_length=True)
        return n.astype(np.int64)

    @cached_property
    def _sizes(self) -> np.ndarray:
        """Number of pairs per origin. Counted on the tree, except for the origins that have a
        destination in the band around the radius: their pairs are listed."""
        sizes = self._n_within(self._inner)
        unsure = np.flatnonzero(self._at_most > sizes)
        left_out = np.flatnonzero(self._itself >= 0)
        itself_xy = self._dest_xy[self._itself[left_out]]
        sizes[left_out] -= _is_nearer(self._orig_xy[left_out], itself_xy, self._r)
        for some in _chunks(unsure, self._at_most[unsure]):
            sizes[some] = self._listed(some)[0]
        return sizes

    def _listed(self, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of some origins, one origin after the other: their number per origin, and
        the position of each one's destination, ascending."""
        xy = self._orig_xy[origins]
        near = KDTree(xy).sparse_distance_matrix(self._tree, self._outer, output_type="ndarray")
        unsure = np.flatnonzero(near["v"] >= self._inner)
        is_nearer = _is_nearer(xy[near["i"][unsure]], self._dest_xy[near["j"][unsure]], self._r)
        if not is_nearer.all():  # else no copy
            near = np.delete(near, unsure[~is_nearer])
        return _by_origin(near["i"], near["j"], self._itself[origins], len(self.dest_ids))

    @cached_property
    def _fingerprint(self) -> str:
        layers = self.orig_ids, self._orig_xy, self.dest_ids, self._dest_xy
        return _hash(*layers, np.array(self._r), self._itself)


def _chunks(origins: np.ndarray, sizes: np.ndarray) -> list[np.ndarray]:
    """The origins in pieces of about `_CHUNK` pairs, given the number of pairs of each."""
    return np.split(origins, np.flatnonzero(np.diff(np.cumsum(sizes) // _CHUNK)) + 1)


def _is_nearer(a_xy: np.ndarray, b_xy: np.ndarray, r: float) -> np.ndarray:
    """Whether each point of `a_xy` is nearer than `r` to the point of `b_xy` in its row: the
    rule of `flat`. The distance is the root of dx² + dy², as floats give it."""
    apart = a_xy - b_xy
    return np.sqrt(apart[:, 0] ** 2 + apart[:, 1] ** 2) < r


@njit(cache=True)
def _by_origin(orig, dest, itself, n_dests):
    """Pairs in any order, as their number per origin and the destination of each, by origin and
    then by destination. Leaves out the destination `itself` of each origin (-1: none).

    Two passes of a counting sort, by destination and then by origin: a general sort would take
    longer than finding the pairs."""
    n_orig, start = np.zeros(len(itself), np.int64), np.zeros(n_dests + 1, np.int64)
    for i, j in zip(orig, dest):
        if j != itself[i]:
            n_orig[i] += 1
            start[j] += 1
    start = np.cumsum(start)  # where each destination's pairs end, until they are filled in
    by_dest = np.empty(start[-1], np.int32)  # the origins of destination 0, then those of 1, ...
    for i, j in zip(orig, dest):
        if j != itself[i]:
            start[j] -= 1
            by_dest[start[j]] = i
    listed, row = np.empty(len(by_dest), np.int32), np.cumsum(n_orig) - n_orig
    for j in range(n_dests):
        for i in by_dest[start[j] : start[j + 1]]:
            listed[row[i]] = j
            row[i] += 1
    return n_orig, listed


def flat(orig, dest, r: float, *, include_self: bool = True) -> _Flat:
    """Pairs of each origin with every destination nearer than a radius, in a straight line.

    Args:
        orig, dest: The two layers: GeoDataFrames or GeoSeries, indexed by unique ids, in the
            same projected coordinate system. Lines and polygons count from their centroid. For
            pairs within one layer, pass it twice.
        r: The radius, in the units of the coordinate system. A destination exactly at this
            distance is not in. Where coordinates are not whole numbers, a distance that equals
            the radius on paper can round to either side of it: on a regular grid, choose a
            radius between two of its distances.
        include_self: Whether a place is paired with itself (the same id in both layers).

    Returns:
        A pairs object, for `routing.route` and `costs.door_to_door`. It holds the layers and the
        radius and lists its pairs when they are needed. An origin without a destination in the
        radius stays in it.

    Raises:
        DataError: on coordinates in degrees or in two different systems, on ids that are
            repeated or missing, on a place without a geometry, and on a radius that is not
            above 0.
    """
    if not r > 0:
        raise DataError(f"`r` must be a distance above 0, not {r!r}.")
    orig_ids, orig_xy = _places(orig, "orig")
    dest_ids, dest_xy = _places(dest, "dest")
    if orig.crs != dest.crs:
        raise DataError(
            f"`orig` is in {_crs_name(orig.crs)} and `dest` in {_crs_name(dest.crs)}. Bring them "
            "into one coordinate system with `to_crs`."
        )
    return _Flat(orig_ids, orig_xy, dest_ids, dest_xy, float(r), include_self)


class _AllReached:
    """The pairs of `all_reached`. It lists none: `routing.route` finds them, between nodes."""

    _network = _routed_for = None

    def __init__(self, orig_ids: pd.Index, dest_ids: pd.Index):
        self.orig_ids, self.dest_ids = orig_ids, dest_ids

    def __repr__(self) -> str:
        return (
            f"od.all_reached: {len(self.orig_ids):,} origins x {len(self.dest_ids):,} "
            "destinations (orig x dest), those within the cutoff of the route"
        )

    @cached_property
    def _fingerprint(self) -> str:
        return _hash(self.orig_ids, self.dest_ids)


_Pairs = ODTable | _Flat | _AllReached  # what a function that takes pairs accepts


class _Joined:
    """The pairs of places of `all_reached`, once a table between nodes says which nodes are
    reached: every two places whose nodes are a pair in it. It lists them as `_Flat` does its
    own. `row` and `col` are those of the places in the table (see `_access_points`)."""

    def __init__(self, pairs: _AllReached, table: ODTable, row: np.ndarray, col: np.ndarray):
        self.orig_ids, self.dest_ids = pairs.orig_ids, pairs.dest_ids
        self._table, self._row = table, row
        # The places at destination node j are `_places[_first[j] : _first[j + 1]]`
        self._places = np.argsort(col, kind="stable")[np.count_nonzero(col < 0) :]
        n_places = np.bincount(col[self._places], minlength=len(table.dest_ids))
        self._first = np.append(0, np.cumsum(n_places))

    @cached_property
    def _sizes(self) -> np.ndarray:
        """Number of pairs per origin, counted without listing them."""
        per_row = _sum_by_row(self._table.offsets, self._table.dest_pos, np.diff(self._first))
        return np.append(per_row, 0)[self._row]  # a place without a node finds the 0

    def _listed(self, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of some origins, one origin after the other: their number per origin, and
        the position of each one's destination, ascending."""
        orig, dest = _join(
            self._row[origins],
            self._table.offsets,
            self._table.dest_pos,
            self._first,
            self._places,
            self._sizes[origins].sum(),
        )
        return _by_origin(orig, dest, np.full(len(origins), -1), len(self.dest_ids))


@njit(cache=True)
def _sum_by_row(offsets, pos, value):
    """For each row of a ragged array of positions, the sum of a value that is given by position:
    of a table, the destinations of each origin; of a route set, the edges of each route."""
    total = np.zeros(len(offsets) - 1, value.dtype)
    for i in range(len(total)):
        for j in pos[offsets[i] : offsets[i + 1]]:
            total[i] += value[j]
    return total


@njit(cache=True)
def _add_by_row(offsets, pos, value, size):
    """The reverse of `_sum_by_row`: for each of `size` positions, the sum of a value that the
    rows have, over the rows it is in."""
    total = np.zeros(size, value.dtype)
    for i in range(len(value)):
        for j in pos[offsets[i] : offsets[i + 1]]:
            total[j] += value[i]
    return total


@njit(cache=True)
def _rows_of(offsets, pos, rows):
    """Some rows of a ragged array, in the order of `rows`, which can repeat: as offsets and
    positions, like those it is taken from."""
    taken = np.zeros(len(rows) + 1, np.int64)
    for i in range(len(rows)):
        taken[i + 1] = taken[i] + offsets[rows[i] + 1] - offsets[rows[i]]
    out = np.empty(taken[-1], pos.dtype)
    for i in range(len(rows)):
        out[taken[i] : taken[i + 1]] = pos[offsets[rows[i]] : offsets[rows[i] + 1]]
    return taken, out


@njit(cache=True)
def _join(row, offsets, dest_pos, first, places, n_pairs):
    """The `n_pairs` pairs of `_Joined` from origins in some rows of the table (-1: none): the
    number of each pair's origin in `row`, and the position of its destination."""
    orig, dest = np.empty(n_pairs, np.int32), np.empty(n_pairs, np.int32)
    n = 0
    for i in range(len(row)):
        if row[i] >= 0:
            for j in dest_pos[offsets[row[i]] : offsets[row[i] + 1]]:
                for place in places[first[j] : first[j + 1]]:
                    orig[n], dest[n] = i, place
                    n += 1
    return orig, dest


def all_reached(orig, dest=None) -> _AllReached:
    """Pairs of each origin with every destination that it reaches within the cutoff of a route.

    Which these are follows from the network and its edge weights, so there is no radius to
    choose, and other weights give other pairs. The cutoff goes where its unit is known:

        pairs = od.all_reached(homes, shops)
        table = routing.route(net, pairs, edge_weight="time", snap=nodes, cutoff=1800)

    To compare sets of weights on the same pairs, route the others with the first `table` as
    their pairs.

    Args:
        orig, dest: The two layers: tables or Series, indexed by unique ids. Only the ids are
            read. None for `dest`: the same layer.

    Returns:
        A pairs object, for `routing.route` and `costs.door_to_door`. It holds the ids of the two
        layers and no pairs.

    Raises:
        DataError: on ids that are repeated or missing, and on a layer that is not a table or a
            Series.
    """
    orig_ids = _layer_ids(orig, "orig")
    return _AllReached(orig_ids, orig_ids if dest is None else _layer_ids(dest, "dest"))


def _layer_ids(layer: pd.DataFrame | pd.Series, end: str) -> pd.Index:
    """The ids of a layer: a copy of its index."""
    if not isinstance(layer, (pd.DataFrame, pd.Series)):
        raise DataError(
            f"`{end}` must be a table or a Series indexed by the ids of the places, not a "
            f"{type(layer).__name__}."
        )
    return _unique_ids(pd.Index(layer.index, copy=True), end)


def _place_ids(values: pd.Series, name: str) -> pd.Index:
    """The ids of the places that a Series has a value for."""
    if not isinstance(values, pd.Series):
        raise DataError(
            f"`{name}` must be a Series indexed by the ids of the places, not a "
            f"{type(values).__name__}."
        )
    return _unique_ids(values.index, name)


def _places(layer, end: str) -> tuple[pd.Index, np.ndarray]:
    """Ids and coordinates (one row per place) of a layer."""
    if not isinstance(layer, (gpd.GeoDataFrame, gpd.GeoSeries)):
        raise DataError(
            f"`{end}` must be a GeoDataFrame or a GeoSeries, not a {type(layer).__name__}."
        )
    if layer.crs is not None and layer.crs.is_geographic:
        raise DataError(
            f"`{end}` is in {_crs_name(layer.crs)}, in degrees, which are no distances. Project "
            "it with `to_crs`."
        )
    ids = _layer_ids(layer, end)
    centroids = layer.geometry.centroid
    xy = np.column_stack([centroids.x.to_numpy(float), centroids.y.to_numpy(float)])
    nowhere = ~np.isfinite(xy).all(axis=1)
    if nowhere.any():
        raise DataError(
            f"{nowhere.sum()} places of `{end}` have no geometry, e.g. {list(ids[nowhere][:3])}."
        )
    return ids, xy


def _snapped(
    node_ids: pd.Index, ids: pd.Index, snap, end: str, where: str = "the network"
) -> tuple[np.ndarray, np.ndarray]:
    """Which node each place of a layer has, as a number (-1: it has none), and the positions in
    `node_ids` of the nodes numbered this way, in the order in which they first appear. `snap` in
    the forms that `routing.route` takes, `end` the layer's key in a dict of them. `where` says
    in an error what holds `node_ids`."""
    if snap is None:
        where += " (without a snap, they must be node ids)"
        return np.arange(len(ids)), _positions(node_ids, ids, end, where)
    if isinstance(snap, Mapping):
        if set(snap) != {"orig", "dest"}:
            raise DataError(f"A dict of snaps needs the keys 'orig' and 'dest', not {list(snap)}.")
        snap = snap[end]
    if isinstance(snap, pd.DataFrame):
        if "node_id" not in snap:
            raise DataError(f"A snap needs a column `node_id`; this one has {list(snap)}.")
        snap = snap["node_id"]
    if not isinstance(snap, pd.Series):
        raise DataError(
            "A snap must be a Series of node ids or a table with a `node_id` column, indexed by "
            f"the ids of the places, not a {type(snap).__name__}."
        )
    places = _unique_ids(snap.index, "snap")
    number, nodes = pd.factorize(snap.iloc[_positions(places, ids, end, "the snap")])
    return number, _positions(node_ids, nodes, "node", where)


def _nodes_of(
    net: Network, orig_ids: pd.Index, dest_ids: pd.Index, snap, network: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The nodes of two layers: what `_snapped` returns for the origins, then for the
    destinations. `network` is the fingerprint that a table between nodes records, else None.
    Raises on an origin node that is not eligible, and on a table between nodes that comes with a
    snap or belongs to another network."""
    if network is not None:
        if snap is not None:
            raise DataError(
                "The pairs are a table between nodes, as `route` returns it: its ids are node "
                "ids, so it takes no `snap`."
            )
        if network != net.fingerprint:
            raise DataError("The pairs are between the nodes of another network than this one.")
    orig_row, orig_nodes = _snapped(net._node_id, orig_ids, snap, "orig")
    dest_col, dest_nodes = _snapped(net._node_id, dest_ids, snap, "dest")
    ineligible = net._node_id[orig_nodes[~net._eligible[orig_nodes]]]
    if len(ineligible):
        raise DataError(
            f"{len(ineligible)} origin nodes are not eligible, so they cannot reach, or be "
            f"reached from, most of the network: e.g. {list(ineligible[:3])}. Snap to the nodes "
            "that are (node column `eligible`), or to a network without the others "
            "(`Network.prune`)."
        )
    return orig_row, orig_nodes, dest_col, dest_nodes


def _node_pairs(
    net: Network, pairs: ODTable | pd.DataFrame, snap
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of nodes behind the rows of a table, each of them once: origins, targets and
    offsets, as the kernel takes them. Then, for each row, the number of its pair. A row that is
    not searched, since a place has no node or the destination is not eligible, has the number
    after the last pair.

    The table is an `ODTable`, or one of trips with the columns `orig` and `dest`, in any order
    and with repeated rows."""
    if isinstance(pairs, ODTable):
        orig_ids, dest_ids, network = pairs.orig_ids, pairs.dest_ids, pairs._network
        orig, dest = np.repeat(np.arange(len(orig_ids)), pairs._sizes), pairs.dest_pos
    elif isinstance(pairs, pd.DataFrame) and {"orig", "dest"} <= set(pairs):
        orig, orig_ids = pd.factorize(pairs["orig"])
        dest, dest_ids = pd.factorize(pairs["dest"])
        network = None
    else:
        raise DataError(
            "The routes of single pairs need a table with a row for each: one with the columns "
            "`orig` and `dest`, or an ODTable, such as `route` and `costs.door_to_door` return."
        )
    orig_row, orig_nodes, dest_col, dest_nodes = _nodes_of(net, orig_ids, dest_ids, snap, network)
    # The node of each row's two places. A missing id has the number -1, which finds the -1 at the
    # end: that of a place without a node
    orig, dest = np.append(orig_row, -1)[orig], np.append(dest_col, -1)[dest]
    is_searched = (orig >= 0) & np.append(net._eligible[dest_nodes], False)[dest]
    n_dests = len(dest_nodes)
    number = orig[is_searched] * n_dests + dest[is_searched]  # by origin, then by destination
    distinct, number = np.unique(number, return_inverse=True)
    of_row = np.full(len(orig), len(distinct))
    of_row[is_searched] = number
    offsets = np.searchsorted(distinct, np.arange(len(orig_nodes) + 1) * n_dests)
    return orig_nodes, dest_nodes[distinct % n_dests], offsets, of_row


def _node_layers(
    net: Network, pairs: _Pairs, snap
) -> tuple[ODTable, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The table between nodes that a route fills: each node of the two layers once, and no pairs
    or columns yet. With it, the positions in `net` of its origins and of its destinations, and
    the row and the column that each place has in it (-1: a place without a node)."""
    _check_pairs(pairs)
    orig_row, orig_nodes, dest_col, dest_nodes = _nodes_of(
        net, pairs.orig_ids, pairs.dest_ids, snap, pairs._network
    )
    orig_ids, dest_ids = net._node_id[orig_nodes], net._node_id[dest_nodes]
    # The snap as the node ids and which of them each place has. The table alone does not show it
    # when two places swap their nodes. Pairs that are themselves a routed table have the same
    # rows as this one, so what those were listed for holds here too.
    routed_for = pairs._routed_for or (
        pairs._fingerprint,
        _hash(orig_ids, orig_row, dest_ids, dest_col),
    )
    no_pairs = np.zeros(len(orig_ids) + 1, np.int64), np.empty(0, np.int32)
    table = ODTable(orig_ids, dest_ids, *no_pairs, {}, net.fingerprint, routed_for)
    return table, orig_nodes, dest_nodes, orig_row, dest_col


def _access_points(table: ODTable, pairs: _Pairs, access) -> tuple[np.ndarray, np.ndarray]:
    """The row that each origin of the pairs has in a table between nodes, and the column that
    each destination has (-1: a place without a node). `access` in the forms of `snap`. Raises on
    a table that was routed for other pairs or with another snap (see `_node_layers`)."""
    _check_pairs(pairs)
    for_pairs, for_snap = table._routed_for or (None, None)
    if for_pairs is not None and for_pairs != pairs._fingerprint:
        raise DataError(
            "The table was routed for other pairs. Pass those, or route these. If it was routed "
            "with another routed table as its pairs, pass the pairs and the snap of the first "
            "route."
        )
    where = "the table" if for_snap is None else "the table, which was routed with another snap"
    orig, orig_nodes = _snapped(table.orig_ids, pairs.orig_ids, access, "orig", where)
    dest, dest_nodes = _snapped(table.dest_ids, pairs.dest_ids, access, "dest", where)
    # A place without a node is numbered -1 and finds the -1 at the end
    row, col = np.append(orig_nodes, -1)[orig], np.append(dest_nodes, -1)[dest]
    if for_snap is not None and for_snap != _hash(table.orig_ids, row, table.dest_ids, col):
        raise DataError(
            "The table was routed with another snap: some places have another node in `access`. "
            "Pass the snap it was routed with, or route with this one."
        )
    return row, col


def _check_pairs(pairs) -> None:
    if not isinstance(pairs, _Pairs):
        raise DataError(
            "`pairs` must come from a builder such as `od.flat`, or be an ODTable, not a "
            f"{type(pairs).__name__}."
        )


def _check_size(
    n: float,
    limit: float | None,
    item_size: int,
    how_exact: str = "",
    advice: str = "Pass fewer pairs",
    what: str = "pairs",
) -> None:
    """Raises if a result has more pairs, or more of another `what`, than the limit of the call,
    its argument `max_<what>`. `item_size` is the number of bytes for each, and `how_exact` a word
    before the numbers, such as "about "."""
    if limit is not None and n > limit:
        raise DataError(
            f"The result would have {how_exact}{n:,.0f} {what} and take {how_exact}"
            f"{n * item_size / 1e9:,.1f} GB. {advice}, or raise the limit (`max_{what}`, now "
            f"{limit:,.0f})."
        )


def _merged(
    table: ODTable,
    pairs: ODTable | _Flat,
    orig_row: np.ndarray,
    dest_col: np.ndarray,
    max_pairs: float | None,
    pair_size: int,
) -> ODTable:
    """The table of `_node_layers` with its pairs: from each origin node to every node that a pair
    of one of its places leads to. Raises once it has more than `max_pairs` (see
    `_check_size`)."""
    origins = np.argsort(orig_row, kind="stable")[np.count_nonzero(orig_row < 0) :]
    n_dests, last_row = np.zeros(len(table.orig_ids), np.int64), np.full(len(table.dest_ids), -1)
    parts = []
    for some in _chunks(origins, pairs._at_most[origins]):
        sizes, dest = pairs._listed(some)
        parts.append(_merge(orig_row[some], sizes, dest_col[dest], last_row, n_dests))
        _check_size(int(n_dests.sum()), max_pairs, pair_size, "at least ")
    offsets = np.append(0, np.cumsum(n_dests))
    return replace(table, offsets=offsets, dest_pos=np.concatenate(parts))


@njit(cache=True)
def _merge(row, sizes, dest, last_row, n_dests):
    """The destinations of each row, each of them once and in the order they first appear. The
    places come row by row, `sizes` pairs each; `dest` is the column of each pair (-1: none).
    Counts the destinations of a row in `n_dests`. `last_row`, the last row that each column was
    in (-1: none yet), goes from call to call, so a row can be spread over several of them."""
    kept = np.empty(len(dest), np.int32)
    n = first = 0
    for i in range(len(row)):
        for col in dest[first : first + sizes[i]]:
            if col >= 0 and last_row[col] != row[i]:
                last_row[col] = row[i]
                kept[n] = col
                n += 1
                n_dests[row[i]] += 1
        first += sizes[i]
    return kept[:n].copy()


def _hash(*parts: pd.Index | np.ndarray) -> str:
    """A fingerprint of ids and arrays."""
    digest = hashlib.blake2b(digest_size=16)
    for part in parts:
        if isinstance(part, pd.Index):
            part = pd.util.hash_pandas_object(part, categorize=False).to_numpy()  # ids are unique
        digest.update(f"{part.shape}".encode())
        digest.update(np.ravel(part))
    return digest.hexdigest()
