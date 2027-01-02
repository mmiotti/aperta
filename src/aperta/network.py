"""The routing network: an immutable directed graph with stable ids and named columns.

A `Network` is built once, from node and edge arrays (`Network.from_arrays`) or from a
networkx graph (`Network.from_networkx`), and never changed. Edge weights, features and
results are columns: `with_node_columns` and `with_edge_columns` return a new `Network` that
shares everything else with the old one. `Network.save` writes a network to a directory, and
`Network.load` reads it back.

**Ids and positions.** Callers name nodes by their ids and edges by `(u, v, key)`, or by
the string `u:v:key` (an `edge_id`). Inside, nodes and edges are numbered by position, in
an order the network chooses itself (see `Network`). A position is valid only with the
network it came from; `Network.fingerprint` identifies that network.
"""

import copy
import hashlib
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyproj
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

from aperta import _io
from aperta._checks import (
    _as_column,
    _as_numbers,
    _check_length,
    _check_none_missing,
    _check_same_crs,
    _crs_name,
    _positions,
    _unique_ids,
)
from aperta.errors import DataError

# Names the network gives itself; a caller's column cannot have them.
_RESERVED_COLUMNS = {
    "nodes": {"node_id", "eligible", "geometry"},
    "edges": {"edge_id", "u", "v", "key", "reverse_of"},
}


class Network:
    """An immutable directed network for routing. Build one with `Network.from_arrays` or
    `Network.from_networkx`, or read a saved one with `Network.load`.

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
        reverse_of: np.ndarray,
        node_columns: dict[str, Any],
        edge_columns: dict[str, Any],
    ):
        """Internal: takes over arrays that are already in the network's order (`tail` and
        `head` are node positions, `tail` ascending; `reverse_of` is the position of the edge
        that is the other direction of the same street, -1 where none is known)."""
        self._crs = crs
        self._node_id = node_id
        self._x, self._y = x, y
        self._tail, self._head, self._key = tail, head, key
        self._reverse_of = reverse_of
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
                (stored as categories), or categories of any of these. Integers with missing
                values are stored as floats, and a column without any value as numbers, all
                missing. Not named `node_id`, `eligible` or `geometry`.
            edge_columns: The same per edge, such as lengths, times and the caller's own edge
                ids. Not named `edge_id`, `u`, `v`, `key` or `reverse_of`. The column `geometry`
                holds the edges' lines: shapely LineStrings from `u` to `v` in the coordinates
                of `crs`, or None for an edge without one.

        Returns:
            The network, with the node column `eligible` added: True for the nodes of the
            largest strongly connected component, which can all reach each other. It
            describes the structure alone; closing edges by weight does not change it
            (see `eligible_nodes`).

        Raises:
            DataError: on ids that are missing, repeated, of mixed types or unknown, on keys
                that are missing, on coordinates that are missing or infinite, on arrays of
                unequal length, on reserved column names, on columns of other values, on
                booleans with missing values, on integers above 2**53 with missing values, on
                lines that carry another CRS than `crs` (a GeoSeries, a geometry column), and on
                lines that lead from `v` to `u`: each end is nearer to the other node.
        """
        net = cls._from_arrays(node_id, x, y, u, v, key, crs, node_columns, edge_columns)
        net._check_lines()
        return net

    @classmethod
    def _from_arrays(cls, node_id, x, y, u, v, key, crs, node_columns, edge_columns) -> "Network":
        """`from_arrays` without the check of where the lines lead."""
        nodes = _node_index(node_id)
        tail, head = _positions(nodes, u, "node"), _positions(nodes, v, "node")
        n, m = len(nodes), len(tail)
        _check_length(head, m, "v", "edges")
        if key is None:
            key = pd.DataFrame({"u": tail, "v": head}).groupby(["u", "v"], sort=False).cumcount()
        elif len(key):
            if pd.api.types.infer_dtype(key, skipna=False) != "integer":
                raise DataError("`key` must hold integers, the numbers of parallel edges.")
            # `infer_dtype` does not see missing values in an array with a type of its own
            # (`Int64`): there it answers from the type alone
            _check_none_missing(pd.Index(key), "key")
        key = np.asarray(key, dtype=np.int64)  # at once: NumPy makes mixed integer types floats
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
        crs = None if crs is None else pyproj.CRS.from_user_input(crs)
        return cls(
            crs=crs,
            node_id=nodes[node_order],
            x=x,
            y=y,
            tail=tail[edge_order],
            head=head[edge_order],
            key=key[edge_order],
            reverse_of=np.full(m, -1),
            node_columns=_own_columns(node_columns, node_order, "nodes"),
            edge_columns=_own_columns(edge_columns, edge_order, "edges", crs),
        )

    @classmethod
    def from_networkx(cls, graph: nx.Graph) -> "Network":
        """Build a network from a networkx graph of any class, such as one from OSMnx.

        An edge of a directed graph stays one edge. An undirected edge `(u, v, key)` becomes two,
        `(u, v, key)` and `(v, u, key)`, both with its attributes, and the network keeps the
        link between them; a self-loop stays one edge. Values that differ by direction, such as
        a climb, need a directed graph.

        Args:
            graph: Its nodes need the attributes `x` and `y`, and its CRS is the graph attribute
                `crs`, as in OSMnx (none without it). Ids and keys are as in `from_arrays`; the
                edges of a graph without parallel edges get the key 0.

                Every other attribute becomes a column, with a missing value where a node or an
                edge lacks it. Integers with missing values become floats (2 becomes 2.0). Two
                kinds of values have to be on every node or edge: booleans, which cannot be
                missing, and integers above 2**53, such as H3 ids, which a float cannot hold.

                An attribute that is a list becomes the first element of the list. OSMnx makes
                lists where it merges ways (`highway`, `maxspeed`, `osmid`), in an order that can
                differ from one build of a graph to the next. If it matters which element is
                taken, replace the lists on the graph first.

                The edge attribute `geometry` is the line of an edge. In a directed graph it has
                to lead from `u` to `v`. In an undirected one it can lead either way: each of the
                two directions gets it turned so that its ends are nearest to that direction's
                `u` and `v`, by distances in the units of the CRS, also where those are degrees.

                Pass an undirected graph as it is, and make it undirected last.
                `graph.to_directed()` gives one direction of each street a line that leads
                backward, which raises. `osmnx.project_graph` turns an undirected graph into a
                directed one with each street in one direction only, which raises only where a
                line leads backward.

        Raises:
            DataError: as `from_arrays`.
        """
        nodes = _attribute_columns(list(graph.nodes.values()))
        nowhere = [None] * len(graph)
        x, y = nodes.pop("x", nowhere), nodes.pop("y", nowhere)
        both_ways = graph.to_directed(as_view=True)  # an undirected edge once in each direction
        if graph.is_multigraph():
            edges = both_ways.edges(keys=True, data=True)
        else:
            edges = ((u, v, 0, attributes) for u, v, attributes in both_ways.edges(data=True))
        if not graph.is_directed():
            # Both directions get the attributes from the same end, the one the graph lists the
            # edge from: an undirected view of a directed graph can hold others at each end.
            # (A graph without parallel edges ignores the key.)
            order = {node: i for i, node in enumerate(graph)}
            edges = (
                (u, v, key, attributes if order[u] <= order[v] else graph.get_edge_data(v, u, key))
                for u, v, key, attributes in edges
            )
        # No list of the edges: on a national network it would hold about 1 GB to the end
        u, v, key, attributes = tuple(zip(*edges)) or ((), (), (), ())
        net = cls._from_arrays(
            list(graph),
            x,
            y,
            u,
            v,
            key,
            crs=graph.graph.get("crs"),
            node_columns=nodes,
            edge_columns=_attribute_columns(attributes),
        )
        if graph.is_directed():
            net._check_lines()
        else:
            other_way = net._edge_index.get_indexer(net._edge_index.swaplevel(0, 1))
            net._reverse_of = np.where(net._tail == net._head, -1, other_way)
            if "geometry" in net._edge_columns:
                # Both directions of a street have the same line so far: turn it for one of them
                lines = net._edge_columns["geometry"]
                first = np.flatnonzero(net._tail < net._head)
                turn = np.where(net._leads_back(first), first, net._reverse_of[first])
                lines[turn] = shapely.reverse(lines[turn])
        return net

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
        """Edge table: one row per directed edge with `u`, `v`, `key` and every edge column but
        `geometry`, which `to_gdfs` returns. The index is the edge's position; every per-edge
        result is a Series on it.

        A new copy on each access, so changing it does not change the network. On a large
        network with many columns, keep the table rather than asking for it in a loop.
        """
        ends = {"u": self._node_id[self._tail], "v": self._node_id[self._head]}
        columns = {**ends, "key": self._key, **self._edge_columns}
        columns.pop("geometry", None)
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

    def to_networkx(self) -> nx.MultiDiGraph:
        """The network as a networkx graph, in the form that OSMnx uses and `from_networkx` reads.

        The nodes have their coordinates as `x` and `y`, the CRS is the graph attribute `crs`, and
        every other column is an attribute, which a node or an edge without a value does not have.
        Left out are `eligible` and the link between the two directions of a street, which are
        the network's own.

        `from_networkx` makes the same network of it by id, but in another order: positions and
        the fingerprint differ. To keep a network as it is, use `save`.
        """
        graph = nx.MultiDiGraph(crs=self._crs)
        # The coordinates come last, to win over a caller's column of the same name
        nodes = _attribute_rows({**self._node_columns, "x": self._x, "y": self._y}, len(self._x))
        graph.add_nodes_from(zip(self._node_id.tolist(), nodes))
        ends = (self._node_id[self._tail].tolist(), self._node_id[self._head].tolist())
        edges = _attribute_rows(self._edge_columns, len(self._key))
        graph.add_edges_from(zip(*ends, self._key.tolist(), edges))
        return graph

    def to_gdfs(self) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """The tables `nodes` and `edges` as GeoDataFrames, for maps and files.

        The nodes are points. The edges have the lines of the edge column `geometry`, and a
        straight line between its two nodes where an edge has none.
        """
        lines = self._edge_columns.get("geometry", np.full(len(self._key), None)).copy()
        gap = shapely.is_missing(lines)
        ends = np.column_stack([self._tail[gap], self._head[gap]])
        lines[gap] = shapely.linestrings(self._x[ends], self._y[ends])
        return self.nodes, gpd.GeoDataFrame(self.edges, geometry=lines, crs=self._crs)

    def save(self, path: str | PathLike) -> None:
        """Write the network to a directory, for `Network.load`.

        The directory holds one or two files per column: NumPy arrays, JSON for the categories of
        text, and well-known binary for the lines. Nothing is pickled.

        If it already holds this network, the columns are added to the ones that are there. A
        column of the same name is replaced, and columns that this network does not have stay.
        A save that is interrupted or fails does not change what `Network.load` reads, but it can
        leave files that nothing uses. A directory takes one save at a time: of two that overlap,
        the columns of one are lost.

        Args:
            path: The directory. It is created if it does not exist, parents included. Other files
                in it are left alone.

        Raises:
            DataError: if the directory holds another network, which is one with other nodes,
                edges, coordinates or CRS, or with other links between the two directions of a
                street.
        """
        integers = self._node_id.dtype.kind in "iu"
        structure = {
            "node_id": np.asarray(self._node_id, dtype=None if integers else str),
            "x": self._x,
            "y": self._y,
            "tail": self._tail,
            "head": self._head,
            "key": self._key,
            "reverse_of": self._reverse_of,
        }
        metadata = {"crs": self._crs, "fingerprint": self.fingerprint}
        columns = {"nodes": self._node_columns, "edges": self._edge_columns}
        _io.save(Path(path), "Network", metadata, structure, columns)

    @classmethod
    def load(cls, path: str | PathLike) -> "Network":
        """Read a network that `Network.save` wrote, with every column in the directory.

        It has the order and the fingerprint of the saved one, so tables and results built on
        that one are valid on it.

        Raises:
            DataError: if the directory holds no network, such as after a first save that was
                interrupted, or one in another version of the format, if the nodes and edges
                are not those that the manifest was written for, if a column does not have one
                value for each of them, and if the manifest names a file outside the directory.
        """
        metadata, structure, columns = _io.load(Path(path), "Network")
        crs = metadata["crs"]
        net = cls(
            crs=None if crs is None else pyproj.CRS.from_user_input(crs),
            node_id=pd.Index(structure.pop("node_id"), name="node_id"),
            **structure,
            node_columns=columns["nodes"],
            edge_columns=columns["edges"],
        )
        if net.fingerprint != metadata["fingerprint"]:
            raise DataError(
                f"The files in `{path}` do not belong together: the nodes and edges in "
                "`structure.npz` do not have the fingerprint in `manifest.json`."
            )
        for what, group in columns.items():
            for name, column in group.items():
                net._check_order(column, name, what)
        return net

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

        The column `geometry` holds lines, as in `from_arrays`.
        """
        added: dict[str, Any] = {}
        if table is not None:
            table = _ids_as_columns(table, ["edge_id", "u", "v", "key"])
            ids = ["edge_id"] if "edge_id" in table else ["u", "v", "key"]
            if not set(ids) <= set(table.columns):
                raise DataError("The table needs `edge_id`, or `u`, `v` and `key`, to join it by.")
            pos = self.edge_pos(table["edge_id"] if "edge_id" in table else table)
            rows = self._rows_in_order(pos, "edges")
            added |= _own_columns(table.drop(columns=ids), rows, "edges", self._crs)
        for name, values in columns.items():
            self._check_order(values, name, "edges")
        added |= _own_columns(columns, np.arange(len(self._key)), "edges", self._crs)
        new = copy.copy(self)  # shares the arrays, and the id lookups built so far
        new._edge_columns = {**self._edge_columns, **added}
        if "geometry" in added:
            new._check_lines()
        return new

    def prune(self) -> "Network":
        """A new network without the ineligible nodes (node column `eligible`) and their
        edges. What is left keeps its ids, columns and order; positions change."""
        nodes = self._eligible
        edges = nodes[self._tail] & nodes[self._head]
        new_pos = np.cumsum(nodes) - 1
        new_edge_pos = np.cumsum(edges) - 1
        reverse_of = self._reverse_of[edges]  # both directions of a street stay, or neither
        return Network(
            self._crs,
            self._node_id[nodes],
            self._x[nodes],
            self._y[nodes],
            new_pos[self._tail[edges]],
            new_pos[self._head[edges]],
            self._key[edges],
            np.where(reverse_of < 0, -1, new_edge_pos[reverse_of]),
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

    def _check_lines(self) -> None:
        """Raises if the line of an edge leads from `v` to `u`."""
        if "geometry" not in self._edge_columns:
            return
        # By each end: the two distances together would refuse a line beside one of its nodes
        # whose second end happens to be the nearer one
        backward = self._leads_back(np.arange(len(self._key)), each_end=True)
        if backward.any():
            raise DataError(
                f"The lines of {backward.sum()} edges lead from `v` to `u`, e.g. "
                f"{list(self._edge_id_index[backward][:3])}. Each direction of a street needs its "
                "own line, from `u` to `v`. If a graph was undirected before, pass it undirected."
            )

    def _leads_back(self, edges: np.ndarray, each_end: bool = False) -> np.ndarray:
        """Whether the line of each of these edges (positions) leads from `v` to `u`, by the
        distances of its ends from the two nodes. False where they do not tell (a closed line, or
        two nodes at one place) and for an edge without a line.

        The two distances are taken together, which gives an answer for nearly every line. With
        `each_end`, each end alone has to be nearer to the other node, so that a line with both
        ends near one node counts as not told."""
        # On coordinates: a point object for each end of each line takes several GB on a
        # national network
        lines = self._edge_columns["geometry"][edges]
        count = shapely.get_num_coordinates(lines)
        drawn = count > 0  # not for an edge without a line, or with an empty one
        last = np.cumsum(count)[drawn] - 1
        xy = shapely.get_coordinates(lines)  # of all lines, one after the other
        start, end = xy[last - count[drawn] + 1], xy[last]
        tail, head = self._tail[edges[drawn]], self._head[edges[drawn]]
        u, v = (np.column_stack([self._x[nodes], self._y[nodes]]) for nodes in (tail, head))
        start_u, end_v = np.hypot(*(start - u).T), np.hypot(*(end - v).T)
        start_v, end_u = np.hypot(*(start - v).T), np.hypot(*(end - u).T)
        leads_back = np.zeros(len(edges), dtype=bool)
        if each_end:
            leads_back[drawn] = (start_v < start_u) & (end_u < end_v)
        else:
            leads_back[drawn] = start_v + end_u < start_u + end_v
        return leads_back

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


def _ids_as_columns(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """The table with those of `names` that are index levels turned into columns."""
    if not isinstance(table, pd.DataFrame):
        raise DataError(
            f"The table must be a DataFrame, not a {type(table).__name__}. A single column "
            "goes in as a keyword (`name=values`)."
        )
    levels = [name for name in table.index.names if name in names]
    return table.reset_index(level=levels) if levels else table


def _attribute_columns(rows: Sequence[dict]) -> dict[str, list]:
    """The attributes of a graph's nodes or edges as columns, with None where one lacks an
    attribute, and the first element of a list for the list."""
    columns: dict[str, list] = defaultdict(lambda: [None] * len(rows))
    for i, attributes in enumerate(rows):
        for name, value in attributes.items():
            if isinstance(value, list):
                value = value[0] if value else None
            columns[name][i] = value
    return columns


def _attribute_rows(columns: dict[str, Any], n: int) -> Iterator[dict]:
    """The columns of the nodes or edges as a dict for each of the `n` of them, without the
    missing values."""
    lists = [_as_objects(values).tolist() for values in columns.values()]
    for _, *row in zip(range(n), *lists):  # `range(n)`: a dict for each also without columns
        yield {name: value for name, value in zip(columns, row) if value is not None}


def _own_columns(columns, order: np.ndarray, what: str, crs: pyproj.CRS | None = None) -> dict:
    """Copies of the caller's columns of the "nodes" or "edges", in the network's order. `crs` is
    the network's, which the lines of the edges have to be in."""
    out = {}
    for name, values in ({} if columns is None else columns).items():
        if not isinstance(name, str):
            raise DataError(f"A column of the {what} needs a name that is a string, not {name!r}.")
        if name in _RESERVED_COLUMNS[what]:
            raise DataError(f"A column of the {what} cannot be named `{name}`: aperta uses it.")
        _check_length(values, len(order), name, what)
        # On the nodes, `geometry` is a reserved name
        column = _as_lines(values, crs) if name == "geometry" else _as_column(values, name)
        out[name] = column[order]
    return out


def _as_lines(values, crs: pyproj.CRS | None) -> np.ndarray:
    """The edge column `geometry` as an array of lines, with None where an edge has none. Raises
    on lines that say they are in another coordinate system than `crs`, the network's."""
    # The CRS is on the array of a geometry column, also in a plain table; lines in a list or
    # an array of objects have none
    own = getattr(getattr(values, "array", values), "crs", None)
    if own is not None:
        _check_same_crs(own, "The edge column `geometry`", crs, "the network")
    lines = _as_objects(values)
    others = {type(line) for line in lines} - {shapely.LineString, type(None)}
    if others:
        raise DataError(
            "The edge column `geometry` must hold LineStrings, or None for an edge without one, "
            f"not a {others.pop().__name__}."
        )
    return lines


def _as_objects(values) -> np.ndarray:
    """A copy of the values as an array of Python objects, with None for a missing one."""
    if isinstance(values, pd.Categorical):
        values = values.astype(object)  # NumPy would make integers beside a gap floats
    objects = np.array(values, dtype=object)
    objects[pd.isna(objects)] = None
    return objects


def _adjacency(tail: np.ndarray, head: np.ndarray, n: int) -> csr_matrix:
    """Node x node matrix of the edges. Built from (row, column) pairs, which merges parallel
    edges: SciPy's graph functions can hang on a matrix with duplicate entries."""
    return csr_matrix((np.ones(len(tail)), (tail, head)), shape=(n, n))
