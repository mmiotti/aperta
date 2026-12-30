"""The routing network: an immutable directed graph with stable ids and named columns.

A `Network` is built once from node and edge arrays (`Network.from_arrays`) and never
changed. Edge weights, features and results are columns: `with_node_columns` and
`with_edge_columns` return a new `Network` that shares everything else with the old one.

**Ids and positions.** Callers name nodes by their ids and edges by `(u, v, key)`, or by
the string `u:v:key` (an `edge_id`). Inside, nodes and edges are numbered by position, in
an order the network chooses itself (see `Network`). A position is valid only with the
network it came from; `Network.fingerprint` identifies that network.
"""

import copy
import hashlib
from collections.abc import Mapping
from functools import cached_property
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

from aperta.errors import DataError

# Names the network gives itself; a caller's column cannot have them.
_RESERVED_COLUMNS = {
    "nodes": {"node_id", "eligible", "geometry"},
    "edges": {"edge_id", "u", "v", "key"},
}


class Network:
    """An immutable directed network for routing. Build one with `Network.from_arrays`.

    Every edge is directed, from `u` to `v`; a two-way street is two edges. Parallel edges
    (same `u` and `v`, different `key`) and self-loops are kept.

    **Order.** The network stores its nodes in reverse Cuthill-McKee order, which puts
    neighbors close to each other in memory and makes searches faster. Edges are sorted by
    their tail `u`, and the edges of one tail keep the order they were passed in. So the
    rows of `nodes` and `edges` are *not* in the order of the arrays passed to
    `from_arrays`: look values up by id.
    """

    def __init__(
        self,
        crs: pyproj.CRS | None,
        node_id: pd.Index,
        x: np.ndarray,
        y: np.ndarray,
        tail: np.ndarray,
        head: np.ndarray,
        key: np.ndarray,
        node_columns: dict[str, Any],
        edge_columns: dict[str, Any],
    ):
        """Internal: takes over arrays that are already in the network's order (`tail` and
        `head` are node positions, `tail` ascending)."""
        self._crs = crs
        self._node_id = node_id
        self._x, self._y = x, y
        self._tail, self._head, self._key = tail, head, key
        self._indptr = np.searchsorted(tail, np.arange(len(node_id) + 1))
        self._eligible = _largest_component(tail, head, len(node_id))
        self._node_columns = node_columns
        self._edge_columns = edge_columns

    @classmethod
    def from_arrays(
        cls,
        node_id,
        x,
        y,
        u,
        v,
        key=None,
        *,
        crs=None,
        node_columns: Mapping[str, Any] | pd.DataFrame | None = None,
        edge_columns: Mapping[str, Any] | pd.DataFrame | None = None,
    ) -> "Network":
        """Build a network from node arrays and edge arrays.

        Everything is read by position and copied: the i-th values of `u`, `v`, `key` and of
        every edge column describe one edge (an index on a Series is ignored). Nothing is
        dropped; `prune` drops the nodes that are not `eligible`.

        Args:
            node_id: Unique ids, all integers or all strings (without colons). They keep
                their type everywhere; `"01"` and `"1"` are two nodes.
            x, y: Node coordinates in the units of `crs`, one finite number per node.
            u, v: Node ids of each edge's start and end.
            key: Integers that tell parallel edges apart; `(u, v, key)` must be unique.
                None numbers the edges of each `(u, v)` 0, 1, ... in the order passed.
            crs: Coordinate reference system, in any form pyproj reads.
            node_columns: Further values per node, by name: numbers, booleans or strings
                (stored as categories); a column without any value is stored as numbers,
                all missing. Not named `node_id`, `eligible` or `geometry`.
            edge_columns: The same per edge, such as lengths, times and the caller's own edge
                ids. Not named `edge_id`, `u`, `v` or `key`.

        Returns:
            The network, with the node column `eligible` added: True for the nodes of the
            largest strongly connected component, which can all reach each other. It
            describes the structure alone; closing edges by weight does not change it
            (see `eligible_nodes`).

        Raises:
            DataError: on ids that are missing, repeated, of mixed types or unknown, on keys
                that are missing, on coordinates that are missing or infinite, on arrays of
                unequal length, and on reserved column names.
        """
        nodes = _node_index(node_id)
        tail, head = _positions(nodes, u, "node"), _positions(nodes, v, "node")
        n, m = len(nodes), len(tail)
        _check_length(head, m, "v", "edges")
        if key is None:
            key = pd.DataFrame({"u": tail, "v": head}).groupby(["u", "v"], sort=False).cumcount()
        elif len(key):
            if pd.api.types.infer_dtype(key, skipna=False) != "integer":
                raise DataError("`key` must hold integers, the numbers of parallel edges.")
            _check_none_missing(pd.Index(key), "key")
        key = np.asarray(key).astype(np.int64)
        _check_length(key, m, "key", "edges")
        repeated = pd.DataFrame({"u": tail, "v": head, "key": key}).duplicated().to_numpy()
        if repeated.any():
            i = repeated.argmax()
            raise DataError(
                f"{repeated.sum()} edges repeat the (u, v, key) of another one, e.g. "
                f"{nodes[tail[i]]}:{nodes[head[i]]}:{key[i]}. Give parallel edges different "
                "keys, or leave `key` out to have them numbered."
            )

        node_order = reverse_cuthill_mckee(_adjacency(tail, head, n))  # new -> passed position
        new_pos = np.empty(n, dtype=np.int64)
        new_pos[node_order] = np.arange(n)
        tail, head = new_pos[tail], new_pos[head]
        edge_order = np.argsort(tail, kind="stable")

        coordinates = _own_columns({"x": x, "y": y}, node_order, "nodes")
        x, y = (_as_numbers(coordinates[name], name) for name in ("x", "y"))
        nowhere = ~(np.isfinite(x) & np.isfinite(y))
        if nowhere.any():
            raise DataError(
                f"`x` or `y` is missing or infinite for {nowhere.sum()} nodes, e.g. "
                f"{list(nodes[node_order][nowhere][:3])}."
            )
        return cls(
            crs=None if crs is None else pyproj.CRS.from_user_input(crs),
            node_id=nodes[node_order],
            x=x,
            y=y,
            tail=tail[edge_order],
            head=head[edge_order],
            key=key[edge_order],
            node_columns=_own_columns(node_columns, node_order, "nodes"),
            edge_columns=_own_columns(edge_columns, edge_order, "edges"),
        )

    def __repr__(self) -> str:
        return (
            f"Network: {len(self._node_id):,} nodes ({self._eligible.sum():,} eligible), "
            f"{len(self._key):,} directed edges, {_crs_name(self._crs)}\n"
            f"  node columns: {', '.join(['eligible', *self._node_columns])}\n"
            f"  edge columns: {', '.join(self._edge_columns) or 'none'}"
        )

    @property
    def crs(self) -> pyproj.CRS | None:
        """Coordinate reference system of the node coordinates (None if none was given)."""
        return self._crs

    @property
    def extent(self) -> gpd.GeoDataFrame:
        """Bounding box of the nodes, as a GeoDataFrame with one polygon and the CRS."""
        box = shapely.box(self._x.min(), self._y.min(), self._x.max(), self._y.max())
        return gpd.GeoDataFrame(geometry=[box], crs=self._crs)

    @property
    def nodes(self) -> gpd.GeoDataFrame:
        """Node table: one point per node, indexed by `node_id`, with every node column.

        A new copy on each access, so changing it does not change the network.
        """
        columns = {"eligible": self._eligible, **self._node_columns}
        points = gpd.points_from_xy(self._x, self._y, crs=self._crs)
        index = self._node_id.copy(deep=True)
        return gpd.GeoDataFrame(columns, index=index, geometry=points, copy=True)

    @property
    def edges(self) -> pd.DataFrame:
        """Edge table: one row per directed edge with `u`, `v`, `key` and every edge column.
        The index is the edge's position; every per-edge result is a Series on it.

        A new copy on each access, so changing it does not change the network. On a large
        network with many columns, keep the table rather than asking for it in a loop.
        """
        ends = {"u": self._node_id[self._tail], "v": self._node_id[self._head]}
        columns = {**ends, "key": self._key, **self._edge_columns}
        return pd.DataFrame(columns, index=pd.RangeIndex(len(self._key)), copy=True)

    @cached_property
    def fingerprint(self) -> str:
        """Hash of the node ids and of every edge's `(u, v, key)`, in the network's order.

        Two networks with the same fingerprint share their positions, so a table or result
        built on one is valid on the other. Columns and coordinates do not count.
        """
        n, m = len(self._node_id), len(self._key)
        integers = self._node_id.dtype.kind in "iu"
        digest = hashlib.blake2b(f"{integers}:{n}:{m}:".encode(), digest_size=16)
        if integers:
            digest.update(self._node_id.to_numpy().astype("<i8").tobytes())
        else:
            digest.update(":".join(self._node_id).encode())  # no id has a colon in it
        for part in (self._tail, self._head, self._key):
            digest.update(part.astype("<i8").tobytes())
        return digest.hexdigest()

    def with_node_columns(self, table: pd.DataFrame | None = None, /, **columns) -> "Network":
        """A new network with node columns added or replaced, joined by `node_id`.

        Args:
            table: DataFrame with a `node_id` column or index; every other column is added.
            columns: one Series per column, indexed by node id.

        Each table or Series needs exactly one row per node of the network, in any order.
        """
        added: dict[str, Any] = {}
        if table is not None:
            table = _ids_as_columns(table, ["node_id"])
            if "node_id" not in table:
                raise DataError("The table needs a `node_id` column or index to join it by.")
            rows = self._rows_in_order(self.node_pos(table["node_id"]), "nodes")
            added |= _own_columns(table.drop(columns="node_id"), rows, "nodes")
        for name, series in columns.items():
            if not isinstance(series, pd.Series):
                raise DataError(f"`{name}` must be a Series indexed by `node_id`.")
            rows = self._rows_in_order(self.node_pos(series.index), "nodes")
            added |= _own_columns({name: series}, rows, "nodes")
        new = copy.copy(self)  # shares the arrays, and the id lookups built so far
        new._node_columns = {**self._node_columns, **added}
        return new

    def with_edge_columns(self, table: pd.DataFrame | None = None, /, **columns) -> "Network":
        """A new network with edge columns added or replaced.

        A table is joined by id, single columns go in by position:

            net.with_edge_columns(pd.read_csv("speeds.csv"))          # has `edge_id`
            net.with_edge_columns(t_walk=net.edges["length"] / 1.3)

        Args:
            table: DataFrame with an `edge_id` column or index (strings `u:v:key`), or with
                `u`, `v` and `key`; every other column is added. It needs exactly one row
                per edge of the network, in any order.
            columns: one Series on the index of `edges`, or one array in the order of
                `edges`, per column. That is not the order the edges were passed to
                `from_arrays`, which cannot be checked: values in another order belong in
                a table with ids.
        """
        added: dict[str, Any] = {}
        if table is not None:
            table = _ids_as_columns(table, ["edge_id", "u", "v", "key"])
            ids = ["edge_id"] if "edge_id" in table else ["u", "v", "key"]
            if not set(ids) <= set(table.columns):
                raise DataError("The table needs `edge_id`, or `u`, `v` and `key`, to join it by.")
            pos = self.edge_pos(table["edge_id"] if "edge_id" in table else table)
            rows = self._rows_in_order(pos, "edges")
            added |= _own_columns(table.drop(columns=ids), rows, "edges")
        for name, values in columns.items():
            self._check_order(values, name, "edges")
        added |= _own_columns(columns, np.arange(len(self._key)), "edges")
        new = copy.copy(self)  # shares the arrays, and the id lookups built so far
        new._edge_columns = {**self._edge_columns, **added}
        return new

    def prune(self) -> "Network":
        """A new network without the ineligible nodes (node column `eligible`) and their
        edges. What is left keeps its ids, columns and order; positions change."""
        nodes = self._eligible
        edges = nodes[self._tail] & nodes[self._head]
        new_pos = np.cumsum(nodes) - 1
        return Network(
            self._crs,
            self._node_id[nodes],
            self._x[nodes],
            self._y[nodes],
            new_pos[self._tail[edges]],
            new_pos[self._head[edges]],
            self._key[edges],
            {name: values[nodes] for name, values in self._node_columns.items()},
            {name: values[edges] for name, values in self._edge_columns.items()},
        )

    def node_pos(self, ids) -> np.ndarray:
        """Positions of nodes, as rows of `nodes`. Raises on an id the network lacks."""
        return _positions(self._node_id, ids, "node")

    def edge_pos(self, ids) -> np.ndarray:
        """Positions of edges, as rows of `edges`. Raises on an id the network lacks.

        Args:
            ids: `edge_id` strings (`u:v:key`), or a DataFrame with the columns `u`, `v` and
                `key`.
        """
        if not isinstance(ids, pd.DataFrame):
            return _positions(self._edge_id_index, ids, "edge")
        ends = [_positions(self._node_id, ids[end], "node") for end in ("u", "v")]
        pos = self._edge_index.get_indexer(pd.MultiIndex.from_arrays([*ends, ids["key"]]))
        if (pos < 0).any():
            u, v, key = ids[["u", "v", "key"]].iloc[np.argmin(pos)]
            raise DataError(f"{(pos < 0).sum()} edge ids not in the network, e.g. {u}:{v}:{key}.")
        return pos

    def _check_order(self, values, name: str, what: str) -> None:
        """Raises unless `values` can be read as one value per row of the "nodes" or the
        "edges", in the order of that table."""
        index = self._node_id if what == "nodes" else pd.RangeIndex(len(self._key))
        if isinstance(values, pd.Series) and not values.index.equals(index):
            raise DataError(
                f"`{name}` is a Series on another index than `{what}` of this network. To join "
                f"values by id, pass a table with ids to `with_{what[:-1]}_columns`."
            )
        _check_length(values, len(index), name, what)

    def _numbers(self, name: str, what: str) -> np.ndarray:
        """A column of the "nodes" or the "edges" as float64. Raises if there is none of that
        name, or if it holds text."""
        columns = self._node_columns if what == "nodes" else self._edge_columns
        if name not in columns:
            raise DataError(f"No {what[:-1]} column `{name}`; the network has {list(columns)}.")
        return _as_numbers(columns[name], name)

    def _edge_values(self, values, name: str) -> np.ndarray:
        """Numbers of the edges, from an edge column's name or from one value per edge: float64,
        in the order of `edges`. `name` is what the caller calls them."""
        if isinstance(values, str):
            return self._numbers(values, "edges")
        self._check_order(values, name, "edges")
        return _as_numbers(values, name)

    def _edge_weight(self, edge_weight, name: str = "edge_weight") -> np.ndarray:
        """The weights a search uses, in the forms of `_edge_values`; `inf` for a closed edge."""
        weight = self._edge_values(edge_weight, name)
        invalid = ~(weight >= 0)
        if invalid.any():
            raise DataError(
                f"`{name}` is negative or missing (NaN) on {invalid.sum()} edges, e.g. "
                f"{list(self._edge_id_index[invalid][:3])}. Use `inf` to close an edge."
            )
        return weight

    def _rows_in_order(self, pos: np.ndarray, what: str) -> np.ndarray:
        """The table row of each node or edge, given the position of each row; raises unless
        every node or edge has exactly one row."""
        n = len(self._node_id if what == "nodes" else self._key)
        count = np.bincount(pos, minlength=n)
        wrong = np.flatnonzero(count != 1)
        if len(wrong):
            names = self._node_id if what == "nodes" else self._edge_id_index
            raise DataError(
                f"The values need one row for each of the {n} {what} (missing: "
                f"{(count == 0).sum()}, repeated: {(count > 1).sum()}), e.g. "
                f"{list(names[wrong[:3]])}."
            )
        rows = np.empty(n, dtype=np.int64)
        rows[pos] = np.arange(n)
        return rows

    @cached_property
    def _edge_index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays([self._tail, self._head, self._key])

    @cached_property
    def _edge_id_index(self) -> pd.Index:
        ids = np.asarray(self._node_id.astype(str), dtype=object) + ":"
        code, keys = pd.factorize(self._key)  # few distinct keys: write each of them once
        return pd.Index(ids[self._tail] + ids[self._head] + keys.astype(str).astype(object)[code])


def eligible_nodes(net: Network, *, edge_weight) -> np.ndarray:
    """The nodes that can still reach each other when some edges are closed.

    For choosing snaps under weights with closures, where the network's own `eligible`
    column would allow nodes that are cut off. Routing does not need it: it reports what
    cannot be reached as infinitely far.

    Args:
        net: The network.
        edge_weight: Name of an edge column, or one value per edge in the order of
            `net.edges`; `inf` closes an edge. Only that matters here, not the values.

    Returns:
        One boolean per node, in the order of `net.nodes`: True in the largest strongly
        connected component of the open edges.
    """
    is_open = np.isfinite(net._edge_weight(edge_weight))
    return _largest_component(net._tail[is_open], net._head[is_open], len(net._node_id))


def _largest_component(tail: np.ndarray, head: np.ndarray, n: int) -> np.ndarray:
    """One boolean per node: whether it is in the largest strongly connected component."""
    _, label = connected_components(_adjacency(tail, head, n), directed=True, connection="strong")
    return label == np.bincount(label).argmax()


def _node_index(node_id) -> pd.Index:
    """The caller's node ids as an index of unique integers or unique strings."""
    kind = pd.api.types.infer_dtype(node_id, skipna=False)
    if kind not in ("integer", "string"):
        raise DataError(f"`node_id` must be all integers or all strings, not {kind}.")
    nodes = _unique_ids(pd.Index(node_id, name="node_id"), "node_id")
    if kind == "string":
        with_colon = nodes[nodes.str.contains(":", regex=False)]
        if len(with_colon):
            raise DataError(
                f"Node ids must not contain a colon, which separates the parts of an edge id "
                f"(`u:v:key`): {list(with_colon[:3])}."
            )
    return nodes


def _unique_ids(ids: pd.Index, name: str) -> pd.Index:
    """The ids in the form `_positions` searches; raises on ids missing or repeated."""
    _check_none_missing(ids, name)
    ids = ids.infer_objects()
    if ids.dtype.kind in "iu":  # a nullable type as the plain one, which `_positions` casts to
        ids = ids.astype(getattr(ids.dtype, "numpy_dtype", ids.dtype))
    if not ids.is_unique:
        raise DataError(f"`{name}` repeats ids, e.g. {list(ids[ids.duplicated()][:3])}.")
    return ids


def _check_none_missing(values: pd.Index, name: str) -> None:
    """Raises on missing values. `infer_dtype` does not see them in an array with a type of
    its own (`str`, `string`, `Int64`): there it answers from the type alone."""
    missing = np.asarray(values.isna())
    if missing.any():
        raise DataError(
            f"`{name}` has missing values: {missing.sum()} of them, the first at position "
            f"{missing.argmax()}."
        )


def _positions(index: pd.Index, ids, what: str, where: str = "the network") -> np.ndarray:
    """Position of each id in `index`; raises on ids that are not in it."""
    ids = pd.Index(ids)
    if isinstance(ids.dtype, pd.CategoricalDtype):  # as the values the categories stand for
        ids = pd.Index(np.asarray(ids))
    if index.dtype.kind in "iu" and ids.dtype != index.dtype:
        integers, exact = _as_integers(ids, index.dtype, what)
        pos = np.where(exact, index.get_indexer(integers), -1)
    else:
        pos = index.get_indexer(ids)
    missing = ids[pos < 0]
    if len(missing):
        raise DataError(
            f"{len(missing)} {what} ids not in {where}, e.g. {list(missing[:3])}; its ids "
            f"look like {list(index[:3])}."
        )
    return pos


def _as_integers(ids: pd.Index, dtype: np.dtype, what: str) -> tuple[np.ndarray, np.ndarray]:
    """`ids` as integers of `dtype`, and whether each of them is such an integer exactly.

    pandas compares integers with floats, and with integers of some other types, as
    floats, which cannot tell large integers apart: an id would find its neighbor.
    """
    ids = ids.infer_objects()  # numbers held as Python objects
    if ids.dtype.kind not in "iuf":
        return np.zeros(len(ids), dtype), np.zeros(len(ids), dtype=bool)
    exact = ~np.asarray(ids.isna())
    values = ids.to_numpy(dtype=getattr(ids.dtype, "numpy_dtype", ids.dtype), na_value=0)
    if values.dtype.kind == "f":
        bits = np.finfo(values.dtype).nmant + 1  # 53 for float64, 24 for float32
        whole = np.isfinite(values) & (values == np.floor(values))
        if (np.abs(values[whole]) >= 2.0**bits).any():
            raise DataError(
                f"The {what} ids are floats, which cannot tell integers above 2**{bits} apart. "
                "Pass them as integers (a missing value turns integers into floats)."
            )
        exact &= whole
        values = np.where(whole, values, 0).astype(np.int64)
    # Out of the range of `dtype` the cast wraps around: to another number or another sign
    integers = values.astype(dtype)
    exact &= (integers.astype(values.dtype) == values) & ((integers < 0) == (values < 0))
    return integers, exact


def _ids_as_columns(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """The table with those of `names` that are index levels turned into columns."""
    if not isinstance(table, pd.DataFrame):
        raise DataError(
            f"The table must be a DataFrame, not a {type(table).__name__}. A single column "
            "goes in as a keyword (`name=values`)."
        )
    levels = [name for name in table.index.names if name in names]
    return table.reset_index(level=levels) if levels else table


def _own_columns(columns, order: np.ndarray, what: str) -> dict:
    """Copies of the caller's columns of the "nodes" or "edges", in the network's order."""
    out = {}
    for name, values in ({} if columns is None else columns).items():
        if not isinstance(name, str):
            raise DataError(f"A column of the {what} needs a name that is a string, not {name!r}.")
        if name in _RESERVED_COLUMNS[what]:
            raise DataError(f"A column of the {what} cannot be named `{name}`: aperta uses it.")
        _check_length(values, len(order), name, what)
        out[name] = _as_column(values, name)[order]
    return out


def _as_column(values, name: str) -> np.ndarray | pd.Categorical:
    """A column as numbers or booleans, or as categorical codes for strings."""
    series = pd.Series(values).infer_objects()
    kind = pd.api.types.infer_dtype(series)
    if kind == "empty":  # no value on any row, or no rows: numbers that are all missing
        return np.full(len(series), np.nan)
    if kind in ("string", "categorical"):
        return pd.Categorical(series)
    array = series.to_numpy()
    if array.dtype.kind in "biuf":
        return array
    if kind == "boolean":
        raise DataError(
            f"Column `{name}` holds booleans with gaps, and a boolean cannot be missing. Fill "
            "the gaps, or pass the column as numbers (1, 0 and NaN)."
        )
    raise DataError(f"Column `{name}` must hold numbers, booleans or strings.")


def _as_numbers(values, name: str, dtype: type | None = np.float64) -> np.ndarray:
    """A copy of a column as `dtype` (None: as it is); raises on strings and categories."""
    column = _as_column(values, name)
    if isinstance(column, pd.Categorical):
        raise DataError(f"`{name}` holds text or categories, not numbers.")
    return np.array(column, dtype)


def _as_positions(values, size: int, name: str, dtype: type) -> np.ndarray:
    """`values` as a new array of `dtype`; raises unless they are positions below `size`."""
    values = np.asarray(values)
    if values.shape == (0,):  # an empty list has no type of its own
        return np.empty(0, dtype)
    flat_integers = values.ndim == 1 and values.dtype.kind in "iu"
    if not flat_integers or values.min() < 0 or values.max() >= size:
        raise DataError(
            f"`{name}` must be a flat array of positions: integers from 0 to {size - 1}."
        )
    return values.astype(dtype)


def _as_offsets(offsets, n_origins: int, n_pairs: int) -> np.ndarray:
    """`offsets` as a new array; raises unless they divide the pairs among the origins."""
    offsets = _as_positions(offsets, n_pairs + 1, "offsets", np.int64)
    fits = len(offsets) == n_origins + 1 and offsets[0] == 0 and offsets[-1] == n_pairs
    if not fits or (np.diff(offsets) < 0).any():
        raise DataError(
            "`offsets` must have one value per origin and one more, rising from 0 to the "
            "number of pairs."
        )
    return offsets


def _check_length(values, n: int, name: str, what: str) -> None:
    if not pd.api.types.is_list_like(values):
        raise DataError(f"`{name}` must hold one value for each of {n} {what}, not {values!r}.")
    if len(values) != n:
        raise DataError(f"`{name}` has {len(values)} values for {n} {what}.")


def _check_count(n: int, name: str, least: int = 1) -> None:
    if not (isinstance(n, (int, np.integer)) and n >= least):
        raise DataError(f"`{name}` must be a whole number from {least} up, not {n!r}.")


def _crs_name(crs: pyproj.CRS | None) -> str:
    return "no CRS" if crs is None else crs.to_string()


def _adjacency(tail: np.ndarray, head: np.ndarray, n: int) -> csr_matrix:
    """Node x node matrix of the edges. Built from (row, column) pairs, which merges parallel
    edges: SciPy's graph functions can hang on a matrix with duplicate entries."""
    return csr_matrix((np.ones(len(tail)), (tail, head)), shape=(n, n))
