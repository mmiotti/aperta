"""What several test files share: the toy network of the hand-worked cases, random towns with their
places and trips, and short ways to write down tables of pairs and to read them and edge columns.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import aperta as ap

INF, NAN = np.inf, np.nan

# The edges of the toy network by their two ends, with their times
TIME = {"EA": 1.0, "AB": 2.0, "BC": 2.0, "AC": 5.0, "CD": 1.0, "DA": 3.0}


def toy_network(time=TIME, turned_around=False):
    """The network of the hand-worked cases (one-way edges, with their times):

        E --1--> A --2--> B --2--> C --1--> D
                 A -------5------> C              the direct way is slower than the one over B
                 A <----------3----------- D

    Nothing leads to E, so E is not eligible. Every other node reaches every other one.
    `turned_around` has every edge lead the other way."""
    u, v = zip(*TIME)
    if turned_around:
        u, v = v, u
    return ap.Network.from_arrays(
        list("ABCDE"),
        x=range(5),
        y=[0] * 5,
        u=u,
        v=v,
        node_columns={"signal": [1.0, 2.0, 4.0, 8.0, 16.0]},
        edge_columns={
            "time": [time[edge] for edge in TIME],
            "length": [10.0, 20.0, 30.0, 1.0, 40.0, 0.0],
            "stress": [9.0, 1.0, 4.0, 7.0, 2.0, 5.0],
            "surface": ["paved", "gravel", "paved", "paved", "paved", "gravel"],
        },
    )


def three_streets(open_edges):
    """A, B and C along two-way streets, A <--> B <--> C, and the time of each edge: `inf` for
    those that `open_edges` (`{"AB": 1, ...}`) leaves out."""
    net = ap.Network.from_arrays(list("ABC"), range(3), [0] * 3, u=list("ABBC"), v=list("BACB"))
    return net, edge_names(net).map(open_edges).fillna(INF)


def edge_names(net):
    """The edges of a network with letters as nodes by their two ends, such as "AB"."""
    return net.edges["u"] + net.edges["v"]


def by_street(net, values):
    """A Series on the index of `net.edges` as `{"AB": value, ...}`."""
    pd.testing.assert_index_equal(values.index, net.edges.index)
    return dict(zip(edge_names(net), values))


def edge_ids(net):
    """The `(u, v, key)` of each edge, in the order of `net.edges`."""
    return list(net.edges[["u", "v", "key"]].itertuples(index=False, name=None))


def by_edge(net, column):
    """`{(u, v, key): value}` of an edge column, with None for a missing value."""
    values = net.edges.set_index(["u", "v", "key"])[column].astype(object)
    return values.where(values.notna(), None).to_dict()


def random_town(rng):
    """A grid of streets 100 m apart, a fifth of them one-way or missing, a tenth of the edges
    with a parallel edge, and a twentieth closed. Every edge has a time of its own, so no two
    ways take equally long."""
    side = 18
    grid = np.arange(side**2).reshape(side, side)
    u = np.concatenate([grid[:, :-1].ravel(), grid[:-1].ravel()])
    v = np.concatenate([grid[:, 1:].ravel(), grid[1:].ravel()])
    u, v = np.append(u, v), np.append(v, u)
    drawn = np.append(np.flatnonzero(rng.random(len(u)) < 0.8), rng.integers(0, len(u), 100))
    x, y = np.divmod(np.arange(side**2), side)
    return ap.Network.from_arrays(
        np.arange(side**2),
        x * 100,
        y * 100,
        u[drawn],
        v[drawn],
        crs="EPSG:2056",
        node_columns={"signal": rng.integers(0, 3, side**2)},
        edge_columns={
            "time": np.where(rng.random(len(drawn)) < 0.05, INF, rng.uniform(5, 50, len(drawn))),
            "length": rng.uniform(80, 200, len(drawn)),
            "stress": rng.random(len(drawn)),
        },
    )


def town_homes(seed):
    """A random town and 400 homes in it, several of them at one node and every 20th without one,
    with the overheads to leave each home and to arrive there."""
    rng = np.random.default_rng(seed)
    net = random_town(rng)
    nodes = net.nodes
    at = nodes[nodes["eligible"]].sample(400, replace=True, random_state=seed)
    xy = np.column_stack([at.geometry.x, at.geometry.y]) + rng.uniform(-40, 40, (400, 2))
    homes = gpd.GeoDataFrame(
        {
            "node_id": np.where(np.arange(400) % 20 > 0, at.index, NAN),
            "to_leave": rng.uniform(-30, 300, 400),  # a fitted overhead can be negative
            "to_arrive": rng.uniform(-30, 300, 400),
        },
        geometry=gpd.points_from_xy(*xy.T),
        index=np.arange(5000, 5400),
        crs="EPSG:2056",
    )
    return net, homes


def town_trips(net, n_places, rng):
    """The nodes of some places, several at one node and every 50th without one, and 2,000 trips
    between the places."""
    eligible = net.nodes.index[net.nodes["eligible"]]
    nodes = pd.Series(rng.choice(eligible, n_places), 1000 + np.arange(n_places)).astype(float)
    nodes[::50] = NAN
    ends = {end: rng.choice(nodes.index, 2000) for end in ("orig", "dest")}
    return nodes, pd.DataFrame({**ends, "weight": rng.integers(1, 9, 2000) * 1.0})


# What the legs of `town_legs` are made with, by term
TRUTH = {
    "time": 1.3,
    "stress": 0.5,
    "signal": 4.0,
    "orig_snap_distance": 0.8,
    "dest_snap_distance": 0.3,
}


def town_legs(seed):
    """A random town, and 600 legs between points near the nodes that are not cut off by closed
    streets: the coordinates of their ends, the node of each and the meters to it, and how long
    they take under `TRUTH`, with noise of 30 s and without (`exact`)."""
    rng = np.random.default_rng(seed)
    net = random_town(rng)
    net = net.with_edge_columns(**ap.prep.nodes_to_edges(net, ["signal"], how="mean"))
    open_nodes = ap.network.eligible_nodes(net, edge_weight="time")
    legs = pd.DataFrame(index=np.arange(700, 1300))
    for end in ("orig", "dest"):
        at = net.nodes[open_nodes].sample(len(legs), replace=True, random_state=rng)
        legs[f"{end}_x"] = at.geometry.x.to_numpy() + rng.uniform(-30, 30, len(legs))
        legs[f"{end}_y"] = at.geometry.y.to_numpy() + rng.uniform(-30, 30, len(legs))
        points = gpd.GeoSeries.from_xy(legs[f"{end}_x"], legs[f"{end}_y"], crs=net.crs)
        snap = ap.snap.to_nodes(net, points, eligible=open_nodes)
        legs[f"{end}_node"], legs[f"{end}_snap_distance"] = snap["node_id"], snap["distance"]
    time = (TRUTH["time"] + TRUTH["stress"] * net.edges["stress"]) * net.edges["time"]
    legs["exact"] = leg_times(net, time + TRUTH["signal"] * net.edges["signal"], legs, TRUTH)
    legs["time_measured"] = (legs["exact"] + rng.normal(0, 30, len(legs))).clip(1)
    return net, legs


def leg_times(net, edge_time, legs, coefs):
    """The time of each leg on its fastest way, by SciPy, and what `coefs` adds at its two ends."""
    orig, dest = (net.node_pos(legs[f"{end}_node"]) for end in ("orig", "dest"))
    on_net = scipy_costs(net.with_edge_columns(time=edge_time), orig)[np.arange(len(legs)), dest]
    ends = [coefs[name] * legs[name] for name in ("orig_snap_distance", "dest_snap_distance")]
    return on_net + sum(ends)


def scipy_costs(net, origins):
    """Cost from each origin to every node by SciPy. It adds up the weights of parallel edges,
    so it gets the fastest of them only."""
    edges = net.edges
    edges = edges[np.isfinite(edges["time"])].groupby(["u", "v"], as_index=False)["time"].min()
    ends = net.node_pos(edges["u"]), net.node_pos(edges["v"])
    n = len(net.nodes)
    matrix = csr_matrix((edges["time"], ends), shape=(n, n))
    return dijkstra(matrix, indices=origins)


def layer(places, crs="EPSG:2056"):
    """A layer of points from `{id: (x, y)}`."""
    x, y = zip(*places.values()) if places else ((), ())
    return gpd.GeoDataFrame(index=list(places), geometry=gpd.points_from_xy(x, y), crs=crs)


def trips_of(*pairs, **columns):
    """A table of trips from pairs such as "AD", on an index that is not the row number."""
    orig, dest = zip(*pairs)
    return pd.DataFrame({"orig": orig, "dest": dest, **columns}, index=range(70, 70 + len(orig)))


def pairs_of(lists):
    """`{origin: [destination, ...]}` as a table of pairs. The destination layer is in the
    order in which the destinations first appear."""
    dest_ids = pd.Index([dest for dests in lists.values() for dest in dests]).unique()
    dest_pos = [dest_ids.get_loc(dest) for dests in lists.values() for dest in dests]
    offsets = np.cumsum([0] + [len(dests) for dests in lists.values()])
    return ap.ODTable.from_arrays(list(lists), dest_ids, offsets, dest_pos)


def by_pair(table, column="time_net"):
    """`{(origin, destination): value}`; a pair that is there twice fails the test."""
    origins = table.orig_ids.repeat(np.diff(table.offsets))
    keys = list(zip(origins, table.dest_ids[table.dest_pos]))
    if len(set(keys)) < len(keys):
        raise AssertionError(f"The table repeats a pair: {keys}")
    return dict(zip(keys, table[column].tolist()))


def assert_same_table(table, expected):
    """The same layers, pairs and columns, in the same order."""
    for name in ("orig_ids", "dest_ids", "offsets", "dest_pos"):
        np.testing.assert_array_equal(getattr(table, name), getattr(expected, name))
    np.testing.assert_equal(table._columns, expected._columns)
