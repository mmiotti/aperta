"""Tests for `aperta._kernel`: the routing kernel under every routing function.

The hand-worked cases use this toy network (one-way edges, with their times):

    E --1--> A --2--> B --2--> C --1--> D
             A -------5------> C              the direct way is slower than the one over B
             A <----------3----------- D

Nothing leads to E. Every other node reaches every node but E.

The random networks are checked against `scipy.sparse.csgraph.dijkstra`.
"""

import itertools
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import aperta as ap
from aperta import _kernel
from aperta.errors import DataError

TIME = {"EA": 1.0, "AB": 2.0, "BC": 2.0, "AC": 5.0, "CD": 1.0, "DA": 3.0}


def toy_network():
    u, v = zip(*TIME)
    return ap.Network.from_arrays(
        list("ABCDE"),
        x=range(5),
        y=[0] * 5,
        u=u,
        v=v,
        edge_columns={"time": list(TIME.values())},
    )


def as_lists(net, pairs):
    """`{origin: [target, ...]}` as the kernel's arguments: positions and offsets."""
    targets = [target for group in pairs.values() for target in group]
    offsets = np.cumsum([0] + [len(group) for group in pairs.values()])
    return net.node_pos(list(pairs)), net.node_pos(targets), offsets


def edge_names(net):
    """The edges of the toy network by their two ends, such as "AB"."""
    return net.edges["u"] + net.edges["v"]


def tails_and_heads(net):
    """Positions of the node each edge leaves and of the node it leads to."""
    return net.node_pos(net.edges["u"]), net.node_pos(net.edges["v"])


# The random networks: how many edges per node are drawn (None: a grid's), and whether each of
# them goes both ways
LAYOUTS = {
    "random, 2n one-way": (2, False),
    "random, 4n one-way": (4, False),
    "random, n two-way": (1, True),
    "random, 2n two-way": (2, True),
    "grid, one-way": (None, False),
    "grid, two-way": (None, True),
}
# What the times of their edges are drawn from (None: any number from 0 to 1)
TIMES = {
    "continuous": None,
    "1 2 3": [1.0, 2.0, 3.0],
    "0 1 2": [0.0, 1.0, 2.0],
    "1e-20 1 2": [1e-20, 1.0, 2.0],  # added to 1, the first one changes nothing
}
# Their sizes: about how many nodes, and from how many origins the tests search
SIZES = {50: 20, 500: 10, 5000: 4}


def random_network(layout, n, times, rng):
    """A network of about `n` nodes. Whatever the layout, a tenth of its edges have a parallel
    edge (half of these equally fast), and a twentieth of them are closed (`inf`)."""
    per_node, two_way = LAYOUTS[layout]
    if per_node is None:
        side = round(n**0.5)
        n = side**2
        grid = np.arange(n).reshape(side, side)
        u = np.concatenate([grid[:, :-1].ravel(), grid[:-1].ravel()])
        v = np.concatenate([grid[:, 1:].ravel(), grid[1:].ravel()])
        turned = rng.random(len(u)) < 0.5
        u, v = np.where(turned, v, u), np.where(turned, u, v)
    else:
        u, v = rng.integers(0, n, (2, n * per_node))
    values = TIMES[times]
    time = rng.random(len(u)) if values is None else rng.choice(values, len(u))
    if two_way:
        u, v, time = np.append(u, v), np.append(v, u), np.append(time, time)
    copied = rng.choice(len(u), len(u) // 10, replace=False)
    slower = np.where(rng.random(len(copied)) < 0.5, 0.0, 1.0)
    u, v = np.append(u, u[copied]), np.append(v, v[copied])
    time = np.append(time, time[copied] + slower)
    time[rng.random(len(time)) < 0.05] = np.inf
    order = rng.permutation(len(u))
    return ap.Network.from_arrays(
        np.arange(n), rng.random(n), rng.random(n), u[order], v[order],
        edge_columns={"time": time[order]},
    )  # fmt: skip


def random_case(layout, times, n):
    """A random network, origins on it (some of them twice), and the generator to go on with."""
    rng = np.random.default_rng([list(LAYOUTS).index(layout), list(TIMES).index(times), n])
    net = random_network(layout, n, times, rng)
    origins = rng.integers(0, len(net.nodes), SIZES[n])
    origins[-1] = origins[0]
    return net, origins, rng


def scipy_costs(net, origins):
    """Cost from each origin to every node by SciPy. It adds up the weights of parallel edges,
    so it gets the fastest of them only."""
    edges = net.edges
    edges = edges[np.isfinite(edges["time"])].groupby(["u", "v"], as_index=False)["time"].min()
    ends = net.node_pos(edges["u"]), net.node_pos(edges["v"])
    n = len(net.nodes)
    matrix = csr_matrix((edges["time"], ends), shape=(n, n))
    return dijkstra(matrix, indices=origins)


def routes_by_the_rule(net, origins, targets, offsets):
    """The routes the tie rule asks for, where every edge takes time: backwards from the target,
    always over the first edge of the network that fits SciPy's costs. One list of edge
    positions per target (None: no way), and how often there was a choice."""
    tail, head = tails_and_heads(net)
    time = net.edges["time"].to_numpy()
    into = pd.Series(head).groupby(head).indices
    routes, n_ties = [], 0
    for i, cost in enumerate(scipy_costs(net, origins)):
        for node in targets[offsets[i] : offsets[i + 1]]:
            route = [] if np.isfinite(cost[node]) else None
            while route is not None and node != origins[i]:
                fits = [e for e in into[node] if cost[tail[e]] + time[e] == cost[node]]
                n_ties += len(fits) > 1
                route.insert(0, fits[0])
                node = tail[fits[0]]
            routes.append(route)
    return routes, n_ties


def random_targets(n, n_origins, rng):
    """Up to 30 different targets for each origin, for some origins none."""
    groups = [rng.choice(n, min(n, rng.integers(0, 31)), replace=False) for _ in range(n_origins)]
    groups[1] = groups[1][:0]
    return np.concatenate(groups), np.cumsum([0] + [len(group) for group in groups])


def listed_for_each(targets, n_origins):
    """The same targets for every origin, as the kernel's targets and offsets."""
    return np.tile(targets, n_origins), np.arange(n_origins + 1) * len(targets)


class CostTests(unittest.TestCase):
    def costs(self, pairs, **kwargs):
        net = toy_network()
        return _kernel.search(net, "time", *as_lists(net, pairs), **kwargs).cost.tolist()

    def test_costs_are_those_of_the_cheapest_way(self):
        self.assertEqual(
            self.costs({"A": ["B", "C", "D"], "C": ["B", "A"], "E": ["D"]}),
            [2, 4, 5, 6, 4, 6],
        )

    def test_an_origin_reaches_itself_at_no_cost(self):
        self.assertEqual(self.costs({"C": ["C", "D"], "E": ["E"]}), [0, 1, 0])

    def test_a_target_without_a_way_is_infinitely_far(self):
        self.assertEqual(self.costs({"A": ["E", "B"]}), [np.inf, 2])

    def test_the_cutoff_includes_a_target_exactly_at_it(self):
        self.assertEqual(self.costs({"A": ["B", "C", "D"]}, cutoff=4), [2, 4, np.inf])
        self.assertEqual(self.costs({"A": ["A", "B"]}, cutoff=0), [0, np.inf])

    def test_an_origin_without_targets_has_no_rows(self):
        self.assertEqual(self.costs({"A": [], "C": ["D"], "B": []}), [1])
        self.assertEqual(self.costs({}), [])


class ScipyParityTests(unittest.TestCase):
    """Every kind of random network, at every cutoff, with every kind of target list."""

    def test_costs_equal_scipys(self):
        n_reached = n_unreached = 0
        for case in itertools.product(LAYOUTS, TIMES, SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                n = len(net.nodes)
                everywhere = scipy_costs(net, origins)
                reached = everywhere[np.isfinite(everywhere)]
                targets, offsets = random_targets(n, len(origins), rng)
                every_node = listed_for_each(np.arange(n), len(origins))
                for cutoff in [0, np.median(reached), reached.max(), np.inf]:
                    expected = np.where(everywhere <= cutoff, everywhere, np.inf).astype(np.float32)
                    found = _kernel.search(net, "time", origins, *every_node, cutoff=cutoff)
                    np.testing.assert_array_equal(found.cost, expected.ravel())
                    found = _kernel.search(net, "time", origins, targets, offsets, cutoff=cutoff)
                    rows = np.repeat(np.arange(len(origins)), np.diff(offsets))
                    np.testing.assert_array_equal(found.cost, expected[rows, targets])
                    for shared in [np.arange(n), rng.permutation(n)[: n // 3], np.empty(0, int)]:
                        of_all = _kernel.search(net, "time", origins, shared, cutoff=cutoff)
                        np.testing.assert_array_equal(of_all.cost, expected[:, shared])
                    n_reached += np.isfinite(found.cost).sum()
                    n_unreached += np.isinf(found.cost).sum()
        self.assertGreater(min(n_reached, n_unreached), 1000)


class FeatureTests(unittest.TestCase):
    """Features along the toy routes, worked out by hand. The route A -> B -> C -> D has the
    lengths 20, 30, 40 and the stress values 1, 4, 2, and it passes the signals 2 and 4."""

    LENGTH = {"EA": 10.0, "AB": 20.0, "BC": 30.0, "AC": 1.0, "CD": 40.0, "DA": 0.0}
    STRESS = {"EA": 9.0, "AB": 1.0, "BC": 4.0, "AC": 7.0, "CD": 2.0, "DA": 5.0}
    SIGNAL = {"A": 1.0, "B": 2.0, "C": 4.0, "D": 8.0, "E": 16.0}

    def feature(self, name, agg, pairs, **kwargs):
        net = toy_network()
        edges = edge_names(net)
        length, stress = edges.map(self.LENGTH).to_numpy(), edges.map(self.STRESS).to_numpy()
        signal = net.nodes.index.map(self.SIGNAL).to_numpy()
        feature = {
            "length": _kernel.Feature(length, agg),
            "stress": _kernel.Feature(stress, agg, weight=length),
            "signal": _kernel.Feature(signal, agg, on="node", weight=length),  # not used on nodes
        }[name]
        found = _kernel.search(net, "time", *as_lists(net, pairs), features=[feature], **kwargs)
        return found.features[0]

    def assert_values(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_an_edge_feature_covers_every_edge_of_the_route(self):
        pairs = {"A": ["D", "C"], "E": ["B"]}
        self.assert_values(self.feature("length", "sum", pairs), [90, 50, 30])
        self.assert_values(self.feature("stress", "min", pairs), [1, 1, 1])
        self.assert_values(self.feature("stress", "max", pairs), [4, 4, 9])

    def test_a_mean_along_edges_is_weighted(self):
        # A-D: (20 * 1 + 30 * 4 + 40 * 2) / 90; A-C: (20 * 1 + 30 * 4) / 50; E-B: 110 / 30
        pairs = {"A": ["D", "C"], "E": ["B"]}
        self.assert_values(self.feature("stress", "mean", pairs), [220 / 90, 140 / 50, 110 / 30])

    def test_a_node_feature_leaves_out_the_two_ends_of_the_route(self):
        pairs = {"A": ["D"], "E": ["D", "B"]}
        self.assert_values(self.feature("signal", "sum", pairs), [6, 7, 1])
        self.assert_values(self.feature("signal", "mean", pairs), [3, 7 / 3, 1])
        self.assert_values(self.feature("signal", "min", pairs), [2, 1, 1])
        self.assert_values(self.feature("signal", "max", pairs), [4, 4, 1])

    def test_where_there_is_nothing_to_reduce_a_sum_is_zero_and_the_rest_is_missing(self):
        # C-C has no edge, C-D one edge and no node in between, D-A one edge without a length
        for agg, expected in [("sum", 0), ("mean", np.nan), ("min", np.nan), ("max", np.nan)]:
            self.assert_values(self.feature("stress", agg, {"C": ["C"]}), [expected])
            self.assert_values(self.feature("signal", agg, {"C": ["C", "D"]}), [expected] * 2)
        self.assert_values(self.feature("stress", "mean", {"D": ["A"]}), [np.nan])

    def test_an_unreached_target_has_no_features(self):
        for name, agg in itertools.product(["stress", "signal"], ["sum", "mean", "min", "max"]):
            self.assert_values(self.feature(name, agg, {"A": ["E"]}), [np.nan])
            self.assert_values(self.feature(name, agg, {"A": ["D"]}, cutoff=4), [np.nan])

    def test_a_missing_value_on_the_route_makes_the_feature_missing(self):
        # Whether it comes first, in the middle or last on the route A -> B -> C -> D
        net = toy_network()
        for edge, agg in itertools.product(["AB", "BC", "CD"], ["sum", "mean", "min", "max"]):
            values = np.where(edge_names(net) == edge, np.nan, 3.0)
            feature = _kernel.Feature(values, agg)
            lists = as_lists(net, {"A": ["D"], "D": ["A"]})
            found = _kernel.search(net, "time", *lists, features=[feature])
            self.assert_values(found.features[0], [np.nan, 3])

    def test_an_infinite_value_is_a_value(self):
        net = toy_network()
        for agg, value in [("min", np.inf), ("max", -np.inf)]:
            feature = _kernel.Feature(np.full(6, value), agg)
            found = _kernel.search(net, "time", *as_lists(net, {"A": ["C"]}), features=[feature])
            self.assert_values(found.features[0], [value])

    def test_a_series_on_the_index_of_its_table_is_read_by_position(self):
        # A-D: 20 + 30 + 40 over the signals of B and C; E-B: 10 + 20 over the signal of A
        net = toy_network()
        length = edge_names(net).map(self.LENGTH)
        signal = pd.Series(self.SIGNAL)[net.nodes.index]
        features = [_kernel.Feature(length), _kernel.Feature(signal, on="node")]
        lists = as_lists(net, {"A": ["D"], "E": ["B"]})
        found = _kernel.search(net, "time", *lists, features=features)
        self.assert_values(found.features, [[90, 30], [6, 1]])


class LongRouteTests(unittest.TestCase):
    """One street of 20,000 edges, each of which takes one second."""

    N = 20_000

    @classmethod
    def setUpClass(cls):
        nodes = np.arange(cls.N + 1)
        cls.net = ap.Network.from_arrays(
            nodes, nodes, 0 * nodes, nodes[:-1], nodes[1:], edge_columns={"time": np.ones(cls.N)}
        )

    def test_a_sum_over_many_edges_is_not_rounded_on_the_way(self):
        # Added up in float32, 20,000 times 0.1 comes to 1999.66
        ends = self.net.node_pos([0]), self.net.node_pos([self.N])
        features = [_kernel.Feature(np.full(self.N, 0.1))]
        found = _kernel.search(self.net, "time", *ends, features=features)
        self.assertEqual(found.cost.tolist(), [[self.N]])
        self.assertEqual(found.features.tolist(), [[[2000]]])

    def test_a_search_ends_at_its_last_target(self):
        # Seen in the time only: to the next node, a search settles 2 nodes instead of 20,001
        def seconds(target):
            start = time.perf_counter()
            origins = np.repeat(self.net.node_pos([0]), 20)
            _kernel.search(self.net, "time", origins, self.net.node_pos([target]), threads=1)
            return time.perf_counter() - start

        near = min(seconds(1) for _ in range(5))
        far = min(seconds(self.N) for _ in range(2))
        self.assertLess(near, far / 4)


class RouteTests(unittest.TestCase):
    def test_a_route_is_its_edges_from_origin_to_target(self):
        net = toy_network()
        lists = as_lists(net, {"A": ["D", "A", "E", "B"], "D": [], "C": ["A"]})
        edges, offsets, found = _kernel.routes(net, "time", *lists)
        names = edge_names(net).to_numpy()[edges]
        self.assertEqual(
            [list(route) for route in np.split(names, offsets[1:-1])],
            [["AB", "BC", "CD"], [], [], ["AB"], ["CD", "DA"]],
        )
        self.assertEqual(found.tolist(), [True, True, False, True, True])

    def test_among_equally_fast_edges_into_a_node_the_first_in_the_network_wins(self):
        n_ties = 0
        for case in itertools.product(LAYOUTS, ["continuous", "1 2 3"], SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                targets, offsets = random_targets(len(net.nodes), len(origins), rng)
                edges, route_offsets, found = _kernel.routes(net, "time", origins, targets, offsets)
                expected, ties = routes_by_the_rule(net, origins, targets, offsets)
                self.assertEqual(
                    [route.tolist() for route in np.split(edges, route_offsets[1:-1])],
                    [route or [] for route in expected],
                )
                self.assertEqual(found.tolist(), [route is not None for route in expected])
                n_ties += ties
        self.assertGreater(n_ties, 1000)

    def test_a_route_depends_only_on_the_edges_of_the_fastest_ways(self):
        # Neither a cutoff nor closing every edge that is on no fastest way from the origin
        # changes a route, also where several ways are equally fast and edges take no time, or
        # too little to change a cost. Seen in the sum of random edge values, which differs from
        # route to route.
        for case in itertools.product(LAYOUTS, TIMES, SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                every_node, time = np.arange(len(net.nodes)), net.edges["time"].to_numpy()
                tail, head = tails_and_heads(net)
                features = [_kernel.Feature(rng.random(len(time)))]
                for origin, cost in zip(origins[:, None], scipy_costs(net, origins)):
                    route = _kernel.search(net, time, origin, every_node, features=features)
                    cutoff = np.median(cost[np.isfinite(cost)])
                    near = _kernel.search(
                        net, time, origin, every_node, features=features, cutoff=cutoff
                    )
                    expected = np.where(cost <= cutoff, route.features, np.nan)
                    np.testing.assert_array_equal(near.features, expected)
                    fastest = np.isfinite(cost[tail]) & (cost[tail] + time <= cost[head])
                    others_closed = np.where(fastest, time, np.inf)
                    alone = _kernel.search(
                        net, others_closed, origin, every_node, features=features
                    )
                    np.testing.assert_array_equal(alone.features, route.features)

    def test_routes_over_edges_that_take_no_time(self):
        # The rule above does not say which of several equally fast ways is taken, since a node
        # can be reached at the same cost from one that is settled later. But the ways have to
        # be ways: connected, without a circle, and as long as SciPy says.
        for layout, n in itertools.product(LAYOUTS, SIZES):
            with self.subTest(layout=layout, n=n):
                net, origins, _ = random_case(layout, "0 1 2", n)
                n = len(net.nodes)
                every_node = listed_for_each(np.arange(n), len(origins))
                edges, offsets, _ = _kernel.routes(net, "time", origins, *every_node)
                tail, head = tails_and_heads(net)
                time = net.edges["time"].to_numpy()
                cost = scipy_costs(net, origins)
                for i, route in enumerate(np.split(edges, offsets[1:-1])):
                    origin, target = origins[i // n], i % n
                    nodes = np.append(origin, head[route])
                    self.assertTrue((nodes[:-1] == tail[route]).all())
                    self.assertEqual(len(set(nodes)), len(nodes))
                    if np.isfinite(cost[i // n, target]):
                        self.assertEqual(nodes[-1], target)
                        self.assertEqual(time[route].sum(), cost[i // n, target])
                    else:
                        self.assertEqual(len(route), 0)


class VolumeTests(unittest.TestCase):
    def test_every_edge_of_a_route_carries_its_weight(self):
        # A-D 10 over AB, BC, CD; A-B 4 over AB; E-C 2.5 over EA, AB, BC; C-C 7 over no edge;
        # A-E 100 finds no way
        net = toy_network()
        lists = as_lists(net, {"A": ["D", "E", "B"], "E": ["C"], "C": ["C"]})
        found = _kernel.search(net, "time", *lists, target_weight=np.array([10, 100, 4, 2.5, 7]))
        volume = dict(zip(edge_names(net), found.volume))
        self.assertEqual(volume, {"EA": 2.5, "AB": 16.5, "BC": 12.5, "CD": 10, "AC": 0, "DA": 0})

    def test_without_weights_there_is_no_volume(self):
        net = toy_network()
        self.assertIsNone(_kernel.search(net, "time", *as_lists(net, {"A": ["D"]})).volume)

    def test_weights_of_shared_targets_come_in_the_shape_of_the_result_or_flat(self):
        # A-B 1 over AB; A-C 2 over AB, BC; E-B 4 over EA, AB; E-C 8 over EA, AB, BC
        net = toy_network()
        origins, targets = net.node_pos(["A", "E"]), net.node_pos(["B", "C"])
        trips = np.array([[1.0, 2.0], [4.0, 8.0]])
        for weight in [trips, trips.ravel()]:
            found = _kernel.search(net, "time", origins, targets, target_weight=weight)
            volume = dict(zip(edge_names(net), found.volume))
            self.assertEqual(volume, {"EA": 12, "AB": 15, "BC": 10, "CD": 0, "AC": 0, "DA": 0})

    def test_weights_without_rows_give_a_volume_of_zero_on_every_edge(self):
        net = toy_network()
        lists = as_lists(net, {"A": []})
        found = _kernel.search(net, "time", *lists, target_weight=np.empty(0))
        self.assertEqual(found.volume.tolist(), [0] * 6)


class AlongRouteTests(unittest.TestCase):
    """What `search` collects without writing out the routes, against numpy on the routes."""

    @staticmethod
    def reduced(by, values, **kwargs):
        return by(values, **kwargs) if len(values) else np.nan

    def test_features_and_volumes_equal_those_of_the_explicit_routes(self):
        for case in itertools.product(LAYOUTS, TIMES, SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                n, m = len(net.nodes), len(net.edges)
                targets, offsets = random_targets(n, len(origins), rng)
                length, slope, signal = rng.random(m), rng.normal(size=m), rng.normal(size=n)
                trips = rng.integers(0, 9, len(targets)).astype(float)
                edges, route_offsets, reached = _kernel.routes(
                    net, "time", origins, targets, offsets
                )
                _, head = tails_and_heads(net)
                volume = np.zeros(m)
                expected = []
                for i, route in enumerate(np.split(edges, route_offsets[1:-1])):
                    volume[route] += trips[i]
                    along, between = slope[route], signal[head[route[:-1]]]
                    expected.append(
                        [
                            length[route].sum(),
                            between.sum(),
                            self.reduced(np.average, along, weights=length[route]),
                            self.reduced(np.min, along),
                            self.reduced(np.max, along),
                            self.reduced(np.mean, between),
                            self.reduced(np.min, between),
                            self.reduced(np.max, between),
                        ]
                    )
                expected = np.array(expected)
                expected[~reached] = np.nan
                found = _kernel.search(
                    net, "time", origins, targets, offsets, target_weight=trips,
                    features=[
                        _kernel.Feature(length),
                        _kernel.Feature(signal, on="node"),
                        _kernel.Feature(slope, "mean", weight=length),
                        _kernel.Feature(slope, "min"),
                        _kernel.Feature(slope, "max"),
                        _kernel.Feature(signal, "mean", on="node"),
                        _kernel.Feature(signal, "min", on="node"),
                        _kernel.Feature(signal, "max", on="node"),
                    ],
                )  # fmt: skip
                np.testing.assert_allclose(found.features.T, expected, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(found.volume, volume)


class SharedTargetTests(unittest.TestCase):
    def test_one_list_for_all_origins_gives_a_row_per_origin(self):
        net = toy_network()
        origins, targets = net.node_pos(["A", "E", "C"]), net.node_pos(["D", "A", "E"])
        found = _kernel.search(net, "time", origins, targets, cutoff=5)
        self.assertEqual(found.cost.tolist(), [[5, 0, np.inf], [np.inf, 1, 0], [1, 4, np.inf]])

    def test_equal_to_the_same_targets_listed_for_each_origin(self):
        for case in itertools.product(LAYOUTS, TIMES, [50, 500]):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                n, m, k = len(net.nodes), len(net.edges), len(origins)
                targets = rng.permutation(n)[: n // 2]
                length, trips = rng.random(m), rng.integers(0, 9, k * len(targets)).astype(float)
                more = dict(cutoff=2, features=[_kernel.Feature(length)], target_weight=trips)
                shared = _kernel.search(net, "time", origins, targets, **more)
                listed = _kernel.search(net, "time", origins, *listed_for_each(targets, k), **more)
                self.assertEqual(shared.cost.shape, (k, len(targets)))
                np.testing.assert_array_equal(shared.cost.ravel(), listed.cost)
                np.testing.assert_array_equal(shared.features.ravel(), listed.features.ravel())
                np.testing.assert_array_equal(shared.volume, listed.volume)

    def test_no_targets_and_no_origins(self):
        net = toy_network()
        none = np.empty(0, int)
        self.assertEqual(_kernel.search(net, "time", net.node_pos(["A"]), none).cost.shape, (1, 0))
        self.assertEqual(_kernel.search(net, "time", none, net.node_pos(["A"])).cost.shape, (0, 1))


class ReachedTests(unittest.TestCase):
    """`reached`: of the targets that all origins share, only those each of them reaches."""

    def test_each_origin_has_a_row_for_every_target_within_the_cutoff(self):
        # Within 5, A reaches D (5) and itself, E reaches A (1) and itself, B reaches D (3)
        # only, and C reaches D (1) and A (4). The length of every edge is 10
        net = toy_network()
        origins, targets = net.node_pos(["A", "E", "B", "C"]), net.node_pos(["D", "A", "E"])
        length = [_kernel.Feature(np.full(6, 10.0))]
        [found] = _kernel.reached(net, "time", cutoff=5, features=length)(origins, targets)
        self.assertEqual(found.n_reached.tolist(), [2, 2, 1, 2])
        orig = np.repeat(["A", "E", "B", "C"], found.n_reached)
        dest = net._node_id[targets[found.target]]
        self.assertEqual(
            dict(zip(zip(orig, dest), zip(found.cost, *found.features))),
            {
                **{("A", "D"): (5, 30), ("A", "A"): (0, 0), ("E", "A"): (1, 10)},
                **{("E", "E"): (0, 0), ("B", "D"): (3, 20)},
                **{("C", "D"): (1, 10), ("C", "A"): (4, 20)},
            },
        )

    def test_equal_to_what_a_search_of_all_targets_reaches(self):
        n_reached = n_unreached = 0
        for case in itertools.product(LAYOUTS, TIMES, SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                n, m = len(net.nodes), len(net.edges)
                targets = rng.permutation(n)[: n // 2]
                length = rng.random(m)
                features = [
                    _kernel.Feature(length),
                    _kernel.Feature(rng.normal(size=n), "min", on="node"),
                    _kernel.Feature(rng.random(m), "mean", weight=length),
                ]
                pairs, more = (origins, targets), dict(features=features)
                everywhere = _kernel.search(net, "time", *pairs).cost
                # From a few targets of each origin to all it can reach
                some = np.quantile(everywhere[np.isfinite(everywhere)], [0.005, 0.5])
                for cutoff in [0, *some, None]:
                    of_all = _kernel.search(net, "time", *pairs, **more, cutoff=cutoff)
                    [found] = _kernel.reached(net, "time", **more, cutoff=cutoff)(*pairs)
                    # The rows of an origin are in the order of the targets
                    orig, column = np.nonzero(np.isfinite(of_all.cost))
                    rows = np.repeat(np.arange(len(origins)), found.n_reached)
                    np.testing.assert_array_equal(rows, orig)
                    np.testing.assert_array_equal(found.target, column)
                    for values, expected in zip(
                        [found.cost, *found.features], [of_all.cost, *of_all.features]
                    ):
                        np.testing.assert_array_equal(values, expected[orig, column])
                    n_reached += len(orig)
                    n_unreached += of_all.cost.size - len(orig)
        self.assertGreater(min(n_reached, n_unreached), 1000)

    def test_one_thread_and_one_origin_at_a_time_change_nothing(self):
        for case in itertools.product(LAYOUTS, TIMES, [50, 500]):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                pairs = origins, np.arange(len(net.nodes))
                more = dict(cutoff=2, features=[_kernel.Feature(rng.random(len(net.edges)))])
                search = _kernel.reached(net, "time", **more)
                [whole] = search(*pairs)
                [serial] = _kernel.reached(net, "time", **more, threads=1)(*pairs)
                np.testing.assert_equal(tuple(serial), tuple(whole))
                with mock.patch("aperta._kernel._BLOCK", 1):
                    parts = list(search(*pairs))
                self.assertEqual(len(parts), len(origins))
                n_reached, target, cost, features = zip(*parts)
                np.testing.assert_array_equal(np.concatenate(n_reached), whole.n_reached)
                np.testing.assert_array_equal(np.concatenate(target), whole.target)
                np.testing.assert_array_equal(np.concatenate(cost), whole.cost)
                np.testing.assert_array_equal(np.concatenate(features, axis=1), whole.features)

    def test_no_targets_and_no_origins(self):
        net, none = toy_network(), np.empty(0, int)
        for origins, targets, n_reached in [([0, 1], none, [0, 0]), (none, [0, 1], [])]:
            features = [_kernel.Feature(np.ones(6))]
            [found] = _kernel.reached(net, "time", features=features)(origins, targets)
            self.assertEqual(found.n_reached.tolist(), n_reached)
            self.assertEqual([len(found.target), len(found.cost), len(found.features[0])], [0] * 3)


class RejectedInputTests(unittest.TestCase):
    def test_missing_and_negative_edge_weights(self):
        net = toy_network()
        for value in [np.nan, -1]:
            with self.assertRaisesRegex(DataError, "negative or missing"):
                _kernel.search(net, np.array([1, 2, value, 1, 1, 1]), *as_lists(net, {"A": ["D"]}))

    def test_a_target_listed_twice_for_all_origins(self):
        # Listed twice for one origin: see ThreadTests
        net = toy_network()
        pairs = net.node_pos(["A"]), net.node_pos(["C", "C"])
        with self.assertRaisesRegex(DataError, "twice"):
            _kernel.search(net, "time", *pairs)
        with self.assertRaisesRegex(DataError, "twice"):
            list(_kernel.reached(net, "time")(*pairs))

    def test_weights_that_add_up_beyond_the_range_of_a_cost(self):
        # A cost is returned as float32, which holds up to 3.4e38: beyond it, a target that was
        # reached would come back as infinitely far
        net = toy_network()
        lists = as_lists(net, {"E": ["B"]})
        for call in [_kernel.search, _kernel.routes]:
            with self.subTest(call=call), self.assertRaisesRegex(DataError, "float32"):
                call(net, np.array([1e39, 1, 1, 1, 1, 1]), *lists)
        # E -> A -> B over two of six edges, which add up to 3e38
        found = _kernel.search(net, np.full(6, 5e37), *lists)
        self.assertEqual(found.cost.tolist(), [float(np.float32(1e38))])

    def test_origins_and_targets_that_are_not_positions_of_nodes(self):
        # Before the first node, after the last of the five, a float, not flat, a boolean
        net = toy_network()
        not_positions = [[-1], [5], [1.0], [[1]], [True]]
        for bad, call in itertools.product(not_positions, [_kernel.search, _kernel.routes]):
            for origins, targets in [(bad, [0]), ([0], bad)]:
                case = dict(origins=origins, targets=targets, call=call)
                with self.subTest(**case), self.assertRaisesRegex(DataError, "0 to 4"):
                    call(net, "time", origins, targets, [0, 1])

    def test_offsets_that_do_not_fit_the_origins_and_targets(self):
        # Three origins and two targets: not from 0, not to 2, one too few, one too many,
        # falling, beyond the targets, not flat, floats
        net = toy_network()
        for offsets in [
            [1, 1, 2, 2],
            [0, 1, 1, 1],
            [0, 1, 2],
            [0, 1, 2, 2, 2],
            [0, 2, 1, 2],
            [0, 1, 3, 2],
            [[0, 1, 1, 2]],
            [0.0, 1.0, 1.0, 2.0],
        ]:
            with self.subTest(offsets=offsets), self.assertRaisesRegex(DataError, "offsets"):
                _kernel.search(net, "time", [0, 1, 2], [3, 4], offsets)

    def test_target_weights_that_do_not_fit_the_rows(self):
        # Two origins with three shared targets: six rows, as 2 x 3 or flat. Too few, too
        # many, none, targets x origins, one row, one column, a third axis.
        net = toy_network()
        origins, targets = net.node_pos(["A", "E"]), net.node_pos(["B", "C", "D"])
        shapes = [(1,), (7,), (0,), (3, 2), (1, 6), (6, 1), (2, 3, 1)]
        for shape in shapes:
            with self.subTest(shape=shape), self.assertRaisesRegex(DataError, "target_weight"):
                _kernel.search(net, "time", origins, targets, target_weight=np.ones(shape))
        # Listed for each origin, the rows are flat: so are their weights
        lists = as_lists(net, {"A": ["B", "C", "D"], "E": ["B", "C", "D"]})
        for shape in [(5,), (2, 3), (3, 2)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(DataError, "target_weight"):
                _kernel.search(net, "time", *lists, target_weight=np.ones(shape))

    def test_a_cutoff_that_is_not_a_number_from_zero_up(self):
        # Missing, negative, a number as text, more than one, a boolean
        net = toy_network()
        lists = as_lists(net, {"A": ["A", "B"]})
        for cutoff in [np.nan, -1, -np.inf, "4", [4], True]:
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(DataError, "cutoff"):
                _kernel.search(net, "time", *lists, cutoff=cutoff)

    def test_feature_values_that_do_not_fit_the_network(self):
        # Five nodes and six edges. A Series counts only on the index of `edges` or `nodes`.
        net = toy_network()
        per_edge, per_node = np.ones(6), np.ones(5)
        edge_series, node_series = pd.Series(per_edge), pd.Series(per_node, net.nodes.index)
        for feature in [
            _kernel.Feature(np.ones(1)),
            _kernel.Feature(per_node),
            _kernel.Feature(per_edge, on="node"),
            _kernel.Feature(edge_series[::-1]),
            _kernel.Feature(node_series[::-1], on="node"),
            _kernel.Feature(node_series.reset_index(drop=True), on="node"),
            _kernel.Feature(per_edge, "mean", weight=per_node),
            _kernel.Feature(per_edge, "mean", weight=edge_series[::-1]),
        ]:
            with self.subTest(feature=feature), self.assertRaises(DataError):
                _kernel.search(net, "time", *as_lists(net, {"A": ["D"]}), features=[feature])


class ClosedEdgeTests(unittest.TestCase):
    def test_an_origin_without_an_open_edge_reaches_only_itself(self):
        net = toy_network()
        time = net.edges["time"].where(net.edges["u"] != "A", np.inf)
        for cutoff in [None, np.inf, 100]:
            lists = as_lists(net, {"A": ["B", "A", "D"], "E": ["B", "A"], "D": ["A"]})
            found = _kernel.search(net, time, *lists, cutoff=cutoff)
            self.assertEqual(found.cost.tolist(), [np.inf, 0, np.inf, np.inf, 1, 3])

    def test_a_network_without_edges(self):
        net = ap.Network.from_arrays([1, 2], [0, 1], [0, 1], [], [], edge_columns={"time": []})
        found = _kernel.search(
            net, "time", np.array([0, 1]), np.array([0, 1]), target_weight=np.ones(4),
            features=[_kernel.Feature(np.empty(0)), _kernel.Feature(np.ones(2), "max", "node")],
        )  # fmt: skip
        self.assertEqual(found.cost.tolist(), [[0, np.inf], [np.inf, 0]])
        np.testing.assert_array_equal(found.features[0], [[0, np.nan], [np.nan, 0]])
        self.assertEqual(found.volume.shape, (0,))


def everything(net, edge_weight, origins, targets, offsets, trips, threads):
    """Every output of the kernel for one set of pairs, as a list of arrays."""
    features = [
        _kernel.Feature(np.arange(len(net.edges))),
        _kernel.Feature(np.sin(np.arange(len(net.edges))), "mean"),
        _kernel.Feature(np.cos(np.arange(len(net.nodes))), "min", on="node"),
    ]
    found = _kernel.search(
        net, edge_weight, origins, targets, offsets,
        cutoff=5, features=features, target_weight=trips, threads=threads,
    )  # fmt: skip
    return [*found, *_kernel.routes(net, edge_weight, origins, targets, offsets, threads=threads)]


class ThreadTests(unittest.TestCase):
    def test_results_do_not_depend_on_the_number_of_threads(self):
        for case in itertools.product(LAYOUTS, TIMES, SIZES):
            with self.subTest(case=case):
                net, origins, rng = random_case(*case)
                targets, offsets = random_targets(len(net.nodes), len(origins), rng)
                trips = rng.integers(0, 9, len(targets)).astype(float)
                args = net, "time", origins, targets, offsets, trips
                serial = everything(*args, threads=1)
                for threads in [1, 3, None]:  # with 1 once more: a call leaves nothing behind
                    np.testing.assert_equal(everything(*args, threads=threads), serial)

    def test_volumes_of_fractional_trips_agree_within_rounding(self):
        net, origins, rng = random_case("grid, two-way", "continuous", 500)
        targets, offsets = random_targets(len(net.nodes), len(origins), rng)
        weight = rng.random(len(targets))
        one, more = (
            _kernel.search(
                net, "time", origins, targets, offsets, target_weight=weight, threads=threads
            ).volume
            for threads in [1, 4]
        )
        self.assertGreater(one.sum(), 0)
        np.testing.assert_allclose(more, one, rtol=1e-12)

    def test_a_repeated_target_is_found_whichever_thread_meets_it(self):
        net = toy_network()
        lists = as_lists(net, {"A": ["D"], "B": ["C"], "C": ["D", "D"], "D": ["A"]})
        for threads in [1, 2, 3, 4]:
            with self.assertRaisesRegex(DataError, "node C lists a target node twice"):
                _kernel.search(net, "time", *lists, threads=threads)

    def test_one_thread_does_not_wait_for_a_parallel_call(self):
        net = toy_network()
        lists = as_lists(net, {"A": ["D"], "C": ["B"]})
        with ThreadPoolExecutor(1) as pool, _kernel._ONE_PARALLEL_CALL:
            call = pool.submit(_kernel.search, net, "time", *lists, threads=1)
            self.assertEqual(call.result(timeout=30).cost.tolist(), [5, 6])

    def test_other_python_threads_go_on_during_a_call(self):
        # The main thread notes the time over and over. If the call held Python's lock (the GIL),
        # there would be no note from the middle half of it. A sleep of 0 gives up the lock
        # without waiting; a longer one can outlast the call.
        net, origins, _ = random_case("grid, two-way", "continuous", 5000)
        every_node = np.arange(len(net.nodes))

        def call():
            start = time.perf_counter()
            _kernel.search(net, "time", np.resize(origins, 50), every_node, threads=1)
            return start, time.perf_counter()

        call()  # compiles, which does hold the GIL
        notes = []
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(call)
            while not running.done():
                notes.append(time.perf_counter())
                time.sleep(0)
        start, end = running.result()
        quarter = (end - start) / 4
        self.assertTrue(any(start + quarter < note < end - quarter for note in notes))

    def test_concurrent_calls_give_the_results_of_single_calls(self):
        # The calls differ in origins, weights and closed edges. Without the lock, two parallel
        # calls at once end the whole process on numba's built-in threading layer.
        net, _, rng = random_case("grid, two-way", "continuous", 500)
        jobs = []
        for i in range(24):
            origins = rng.integers(0, len(net.nodes), 12)
            targets, offsets = random_targets(len(net.nodes), len(origins), rng)
            weight = net.edges["time"].to_numpy() * rng.uniform(0.5, 1.5, len(net.edges))
            weight[rng.random(len(weight)) < 0.02] = np.inf
            trips = rng.integers(0, 9, len(targets)).astype(float)
            jobs.append((net, weight, origins, targets, offsets, trips, [None, 1, 3][i % 3]))
        single = [everything(*job) for job in jobs]
        with ThreadPoolExecutor(8) as pool:
            concurrent = list(pool.map(lambda job: everything(*job), jobs * 3))
        for i, results in enumerate(concurrent):
            np.testing.assert_equal(results, single[i % len(jobs)])

    def test_one_thread_does_not_start_numbas_threads(self):
        # What makes `threads=1` safe under a web server with threads of its own. In a process
        # of its own, since the other tests have started them here.
        code = """
import numba, numpy as np, aperta as ap
from aperta import _kernel
net = ap.Network.from_arrays([1, 2], [0, 1], [0, 1], [1, 2], [2, 1], edge_columns={"t": [1, 1]})
print(_kernel.search(net, "t", np.arange(2), np.arange(2), threads=1).cost.tolist())
try:
    print(numba.threading_layer())
except ValueError:
    print("not started")
"""
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        expected = ["[[0.0, 1.0], [1.0, 0.0]]", "not started"]
        self.assertEqual(run.stdout.splitlines(), expected, run.stderr)


if __name__ == "__main__":
    unittest.main()
