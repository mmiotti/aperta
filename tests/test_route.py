"""Tests for `aperta.routing.route`: the net table of costs and route features between nodes.

The hand-worked cases use this toy network (one-way edges, with their times):

    E --1--> A --2--> B --2--> C --1--> D
             A -------5------> C              the direct way is slower than the one over B
             A <----------3----------- D

Nothing leads to E, so E is not eligible. Every other node reaches every other one.
"""

import logging
import re
import tracemalloc
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

import aperta as ap
from aperta import RouteFeature, _kernel
from aperta.errors import DataError
from aperta.od_pairs import get_pairs
from aperta.routing import (
    NodeAggregation,
    PathAggregation,
    route,
    shortest_path_metrics_one_to_one,
    tiered_path_aggregate,
    tiered_path_costs,
)
from tests.test_kernel import scipy_costs
from tests.test_od import layer

INF, NAN = np.inf, np.nan
TIME = {"EA": 1.0, "AB": 2.0, "BC": 2.0, "AC": 5.0, "CD": 1.0, "DA": 3.0}


def toy_network(time=TIME, turned_around=False):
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
    edges = net.edges
    return net, (edges["u"] + edges["v"]).map(open_edges).fillna(INF)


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


class CostTests(unittest.TestCase):
    def test_costs_are_those_of_the_cheapest_way(self):
        table = route(
            toy_network(), pairs_of({"A": ["D", "C", "B"], "C": ["B", "C"]}), edge_weight="time"
        )
        self.assertEqual(
            by_pair(table),
            {("A", "D"): 5, ("A", "C"): 4, ("A", "B"): 2, ("C", "B"): 6, ("C", "C"): 0},
        )
        self.assertEqual((table.orig_layer, table.dest_layer), ("nodes", "nodes"))
        self.assertIn("nodes x nodes", repr(table))

    def test_where_the_places_are_the_nodes_the_rows_are_those_of_the_pairs(self):
        # In their order, an origin without pairs included
        pairs = pairs_of({"C": ["B", "D", "A"], "D": [], "A": ["D", "C"]})
        table = route(toy_network(), pairs, edge_weight="time")
        self.assertEqual(table.orig_ids.tolist(), ["C", "D", "A"])
        self.assertEqual(table.dest_ids.tolist(), pairs.dest_ids.tolist())
        self.assertEqual(table.offsets.tolist(), [0, 3, 3, 5])
        self.assertEqual(table.dest_pos.tolist(), pairs.dest_pos.tolist())

    def test_a_pair_listed_twice_is_in_the_table_once(self):
        table = route(toy_network(), pairs_of({"A": ["C", "B", "C"]}), edge_weight="time")
        self.assertEqual(by_pair(table), {("A", "C"): 4, ("A", "B"): 2})

    def test_a_destination_beyond_the_cutoff_stays_infinitely_far(self):
        pairs = pairs_of({"A": ["B", "C", "D"]})
        table = route(toy_network(), pairs, edge_weight="time", cutoff=4)
        self.assertEqual(table["time_net"].tolist(), [2, 4, INF])

    def test_weights_can_be_an_array_or_a_series_in_the_order_of_the_edges(self):
        net = toy_network()
        doubled = net.edges["time"] * 2
        for weight in (doubled, doubled.to_numpy()):
            table = route(net, pairs_of({"A": ["D"]}), edge_weight=weight)
            self.assertEqual(table["time_net"].tolist(), [10])

    def test_out_names_the_cost_column(self):
        table = route(toy_network(), pairs_of({"A": ["D"]}), edge_weight="time", out="minutes")
        self.assertEqual(table["minutes"].tolist(), [5])

    def test_missing_and_negative_weights_raise(self):
        net = toy_network()
        for value in (NAN, -1):
            with self.assertRaisesRegex(DataError, "negative or missing"):
                route(net, pairs_of({"A": ["D"]}), edge_weight=[1, 2, value, 1, 1, 1])


class SnapTests(unittest.TestCase):
    """Homes and shops, each at a node: h1 and h3 share A as origins, s2 and s3 share D as
    destinations."""

    HOMES = pd.Series({"h1": "A", "h2": "C", "h3": "A"})
    SHOPS = pd.Series({"s1": "B", "s2": "D", "s3": "D"})
    PAIRS = pairs_of({"h1": ["s1"], "h2": ["s2", "s3"], "h3": ["s2", "s1"]})

    def test_places_that_share_a_node_share_it_in_the_table(self):
        # A, once, has the nodes of h1's and h3's shops; D is one destination
        snap = {"orig": self.HOMES, "dest": self.SHOPS}
        table = route(toy_network(), self.PAIRS, edge_weight="time", snap=snap)
        self.assertEqual(by_pair(table), {("A", "B"): 2, ("A", "D"): 5, ("C", "D"): 1})
        self.assertEqual(table.orig_ids.tolist(), ["A", "C"])
        self.assertEqual(sorted(table.dest_ids), ["B", "D"])

    def test_one_snap_serves_both_ends(self):
        # In any order, with places that no pair uses, as a Series or in a table
        both = pd.concat([self.SHOPS, pd.Series({"elsewhere": "E"}), self.HOMES])
        table = both.to_frame("node_id").assign(distance=3.0)
        for snap in (both, table, {"orig": both, "dest": table}):
            table = route(toy_network(), self.PAIRS, edge_weight="time", snap=snap)
            self.assertEqual(by_pair(table), {("A", "B"): 2, ("A", "D"): 5, ("C", "D"): 1})

    def test_a_place_without_a_node_is_not_in_the_table(self):
        for homes, shops, left in [
            (self.HOMES.replace("C", None), self.SHOPS, {("A", "B"): 2, ("A", "D"): 5}),
            (self.HOMES, self.SHOPS.replace("D", None), {("A", "B"): 2}),
            (pd.Series(NAN, self.HOMES.index), self.SHOPS, {}),
        ]:
            snap = {"orig": homes, "dest": shops}
            table = route(toy_network(), self.PAIRS, edge_weight="time", snap=snap)
            self.assertEqual(by_pair(table), left)

    def test_node_numbers_that_a_gap_turned_into_floats(self):
        net = ap.Network.from_arrays([7, 8], [0, 1], [0, 0], [7, 8], [8, 7])
        snap = pd.Series({"h": 7, "s": 8, "gap": NAN})
        table = route(net, pairs_of({"h": ["s", "gap"]}), edge_weight=[4.0, 4.0], snap=snap)
        self.assertEqual(by_pair(table), {(7, 8): 4})

    def test_places_numbered_in_a_nullable_type(self):
        snap = pd.Series(["A", "B"], index=pd.Index([1, 2], dtype="Int64"))
        table = route(toy_network(), pairs_of({1: [2]}), edge_weight="time", snap=snap)
        self.assertEqual(by_pair(table), {("A", "B"): 2})

    def test_a_snap_that_does_not_give_each_place_its_node_raises(self):
        homes, shops = self.HOMES, self.SHOPS
        for name, snap, message in [
            ("a home missing", {"orig": homes.drop("h2"), "dest": shops}, "'h2'"),
            ("a node the network lacks", {"orig": homes, "dest": shops.replace("D", "X")}, "'X'"),
            ("a home there twice", {"orig": homes.loc[["h1", "h1"]], "dest": shops}, "'h1'"),
            ("keys of another builder", {"cells": homes, "zones": shops}, "'orig'"),
            ("one end only", {"orig": homes}, "'dest'"),
            ("no snap for one end", {"orig": homes, "dest": None}, "NoneType"),
            ("a table without nodes", homes.to_frame("node"), "node_id"),
            ("an array", homes.to_numpy(), "Series"),
            ("no snap for places", None, "without a snap"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                route(toy_network(), self.PAIRS, edge_weight="time", snap=snap)


class NetworkTests(unittest.TestCase):
    """What the network and its weights decide: the nodes that can be routed, closed streets, and
    the direction of travel."""

    def test_an_origin_that_is_not_eligible_raises(self):
        # With or without pairs, as a node and as the node of a place
        for lists in ({"A": ["B"], "E": ["B"]}, {"A": ["B"], "E": []}):
            with self.assertRaisesRegex(DataError, "'E'.*prune"):
                route(toy_network(), pairs_of(lists), edge_weight="time")
        snap = pd.Series({"home": "E", "shop": "B"})
        with self.assertRaisesRegex(DataError, "'E'"):
            route(toy_network(), pairs_of({"home": ["shop"]}), edge_weight="time", snap=snap)

    def test_a_destination_that_is_not_eligible_has_no_cost(self):
        # Missing, not infinite: also where a way leads to it, with the network turned around
        # (there, A to B is A-D-C-B: 3 + 1 + 2)
        for turned_around, to_b in ((False, 2), (True, 6)):
            table = route(
                toy_network(turned_around=turned_around),
                pairs_of({"A": ["E", "B"], "C": ["E"]}),
                edge_weight="time",
            )
            np.testing.assert_array_equal(table["time_net"], [NAN, to_b, NAN])

    def test_a_closed_street_leaves_what_cannot_be_reached_infinitely_far(self):
        pairs = pairs_of({"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B", "C"]})
        for name, open_edges, costs in [
            ("all open", {"AB": 1, "BA": 1, "BC": 2, "CB": 2}, [1, 3, 1, 2, 3, 2, 0]),
            ("C to B closed", {"AB": 1, "BA": 1, "BC": 2}, [1, 3, 1, 2, INF, INF, 0]),
            ("C cut off", {"AB": 1, "BA": 1}, [1, INF, 1, INF, INF, INF, 0]),
        ]:
            with self.subTest(name):
                net, time = three_streets(open_edges)
                table = route(net, pairs, edge_weight=time)
                self.assertEqual(table["time_net"].tolist(), costs)

    def test_the_way_back_is_routed_on_the_network_turned_around(self):
        # From D, C and B to A: D-A 3, C-D-A 4, B-C-D-A 6; the ways there take 5, 4 and 2
        pairs = pairs_of({"A": ["D", "C", "B"]})
        there = route(toy_network(), pairs, edge_weight="time")
        back = route(toy_network(turned_around=True), pairs, edge_weight="time")
        self.assertEqual(there["time_net"].tolist(), [5, 4, 2])
        self.assertEqual(back["time_net"].tolist(), [3, 4, 6])

    def test_a_table_can_be_the_pairs_of_a_route_on_the_same_network_only(self):
        net = toy_network()
        table = route(net, pairs_of({"A": ["D", "B"], "C": ["B"]}), edge_weight="time")
        near = table.filter(table["time_net"] < 6)
        slower = net.with_edge_columns(time=net.edges["time"] * 2)
        self.assertEqual(
            by_pair(route(slower, near, edge_weight="time")), {("A", "D"): 10, ("A", "B"): 4}
        )
        with self.assertRaisesRegex(DataError, "another network"):
            route(net.prune(), near, edge_weight="time")

    def test_a_table_between_nodes_takes_no_snap(self):
        # Places named like the nodes: A is at D and B at C, so A to B is D-A-B-C on the
        # network (3 + 2 + 2). The table's ids are nodes, which the snap would move once more
        snap = pd.Series({"A": "D", "B": "C", "C": "B", "D": "A"})
        table = route(toy_network(), pairs_of({"A": ["B"]}), edge_weight="time", snap=snap)
        self.assertEqual(by_pair(table), {("D", "C"): 7})
        with self.assertRaisesRegex(DataError, "snap"):
            route(toy_network(), table, edge_weight="time", snap=snap)

    def test_pairs_of_another_kind_raise(self):
        for pairs in (None, pd.DataFrame({"orig": ["A"], "dest": ["B"]})):
            with self.assertRaisesRegex(DataError, "pairs"):
                route(toy_network(), pairs, edge_weight="time")


def layer_of(nodes):
    """Nodes of the toy network, such as "ACD", as a layer that needs no snap."""
    return pd.Series(index=list(nodes), dtype=object)


class AllReachedTests(unittest.TestCase):
    """Pairs that the cutoff defines. On the toy network, the times to every node are

    from A: B 2, C 4, D 5       from B: C 2, D 3, A 6
    from C: D 1, A 4, B 6       from D: A 3, B 5, C 7
    """

    def test_every_node_within_the_cutoff_makes_a_pair(self):
        # The cutoff is inclusive, and a node reaches itself
        pairs = ap.od.all_reached(layer_of("ABCD"))
        table = route(toy_network(), pairs, edge_weight="time", cutoff=4)
        self.assertEqual(
            by_pair(table),
            {
                **{("A", "A"): 0, ("A", "B"): 2, ("A", "C"): 4},
                **{("B", "B"): 0, ("B", "C"): 2, ("B", "D"): 3},
                **{("C", "C"): 0, ("C", "D"): 1, ("C", "A"): 4},
                **{("D", "D"): 0, ("D", "A"): 3},
            },
        )
        self.assertEqual((table.orig_layer, table.dest_layer), ("nodes", "nodes"))

    def test_an_infinite_cutoff_gives_every_pair_that_has_a_way(self):
        pairs = ap.od.all_reached(layer_of("ABC"))
        for open_edges, n_pairs in [
            ({"AB": 1, "BA": 1, "BC": 2, "CB": 2}, 9),
            ({"AB": 1, "BA": 1, "BC": 2}, 7),  # C reaches itself only
            ({"AB": 1, "BA": 1}, 5),  # and nothing reaches it
        ]:
            with self.subTest(open_edges):
                net, time = three_streets(open_edges)
                table = route(net, pairs, edge_weight=time, cutoff=INF)
                self.assertEqual(len(by_pair(table)), n_pairs)
                self.assertTrue(np.isfinite(table["time_net"]).all())

    def test_an_edge_that_takes_no_time(self):
        net, pairs = toy_network(TIME | {"CD": 0.0}), ap.od.all_reached(layer_of("ACD"))
        table = route(net, pairs, edge_weight="time", cutoff=3)
        self.assertEqual(
            by_pair(table),
            {("A", "A"): 0, ("C", "C"): 0, ("C", "D"): 0, ("C", "A"): 3}
            | {("D", "D"): 0, ("D", "A"): 3},
        )

    def test_places_that_share_a_node_are_one_origin_and_one_destination(self):
        homes = pd.Series({"h1": "A", "h2": "C", "h3": "A", "nowhere": None})
        shops = pd.Series({"s1": "D", "s2": "B", "s3": "D", "nowhere": None})
        table = route(
            toy_network(),
            ap.od.all_reached(homes, shops),
            edge_weight="time",
            snap={"orig": homes, "dest": shops},
            cutoff=5,
        )
        self.assertEqual(by_pair(table), {("A", "D"): 5, ("A", "B"): 2, ("C", "D"): 1})
        self.assertEqual(table.orig_ids.tolist(), ["A", "C"])
        self.assertEqual(table.dest_ids.tolist(), ["D", "B"])

    def test_an_origin_that_reaches_nothing_stays_without_pairs(self):
        pairs = ap.od.all_reached(layer_of("BC"), layer_of("D"))
        table = route(toy_network(), pairs, edge_weight="time", cutoff=1)
        self.assertEqual(table.orig_ids.tolist(), ["B", "C"])
        self.assertEqual(table.offsets.tolist(), [0, 0, 1])

    def test_nodes_that_are_not_eligible(self):
        # E raises as an origin. As a destination it makes no pair, also where a way leads to it
        to_e, from_e = (ap.od.all_reached(layer_of(nodes), layer_of("EAB")) for nodes in "AE")
        for turned_around in (False, True):
            net = toy_network(turned_around=turned_around)
            table = route(net, to_e, edge_weight="time", cutoff=INF)
            self.assertEqual(set(by_pair(table)), {("A", "A"), ("A", "B")})
            with self.assertRaisesRegex(DataError, "'E'.*prune"):
                route(net, from_e, edge_weight="time", cutoff=INF)

    def test_features_along_the_routes(self):
        # Lengths: A-B 20, B-C 30, C-D 40, D-A 0
        table = route(
            toy_network(),
            ap.od.all_reached(layer_of("AD")),
            edge_weight="time",
            cutoff=5,
            features=[RouteFeature("length"), RouteFeature("stress", agg="max")],
        )
        self.assertEqual(by_pair(table, "length")["A", "D"], 90)
        self.assertEqual(by_pair(table, "stress_max")["A", "D"], 4)
        self.assertEqual(by_pair(table, "length")["D", "A"], 0)
        self.assertTrue(np.isnan(by_pair(table, "stress_max")["A", "A"]))

    def test_layers_without_places(self):
        some, none = layer_of("A"), layer_of("")
        for homes, shops, offsets in [(some, none, [0, 0]), (none, some, [0]), (none, none, [0])]:
            table = route(
                toy_network(),
                ap.od.all_reached(homes, shops),
                edge_weight="time",
                cutoff=5,
                features=[RouteFeature("length")],
            )
            self.assertEqual(table.offsets.tolist(), offsets)
            self.assertEqual((len(table["time_net"]), len(table["length"])), (0, 0))

    def test_a_cutoff_is_required(self):
        pairs = ap.od.all_reached(layer_of("A"))
        with self.assertRaisesRegex(DataError, r"cutoff.*np\.inf"):
            route(toy_network(), pairs, edge_weight="time")
        with self.assertRaisesRegex(DataError, "cutoff"):
            route(toy_network(), pairs, edge_weight="time", cutoff=-1)


class FeatureTests(unittest.TestCase):
    """Features along the routes of the toy network, by hand. From A to D:

        A --time 2--> B --time 2--> C --time 1--> D
        length 20     length 30     length 40
        stress 1      stress 4      stress 2          signals between the ends: B 2, C 4

    D to A is one edge, of length 0 and stress 5.
    """

    def test_edges_and_nodes_are_reduced_along_each_route(self):
        for feature, name, a_to_d, d_to_a, a_to_a in [
            (RouteFeature("length"), "length", 90, 0, 0),
            (RouteFeature("stress", agg="max"), "stress_max", 4, 5, NAN),
            (RouteFeature("stress", agg="min"), "stress_min", 1, 5, NAN),
            # By length (1 * 20 + 4 * 30 + 2 * 40) / 90; from D to A the weights add up to 0
            (RouteFeature("stress", agg="mean"), "stress_mean", 220 / 90, NAN, NAN),
            # By time (1 * 2 + 4 * 2 + 2 * 1) / 5
            (RouteFeature("stress", agg="mean", weight="time"), "stress_mean", 2.4, 5, NAN),
            (RouteFeature("signal", on="node"), "signal", 6, 0, 0),
            (RouteFeature("signal", agg="mean", on="node"), "signal_mean", 3, NAN, NAN),
            (RouteFeature("signal", agg="max", on="node", name="worst"), "worst", 4, NAN, NAN),
        ]:
            with self.subTest(feature):
                table = route(
                    toy_network(),
                    pairs_of({"A": ["D", "A"], "D": ["A"]}),
                    edge_weight="time",
                    features=[feature],
                )
                np.testing.assert_allclose(table[name], [a_to_d, a_to_a, d_to_a], rtol=1e-6)
                self.assertEqual(table["time_net"].tolist(), [5, 0, 3])

    def test_a_destination_that_is_not_reached_has_no_features(self):
        # C is within the cutoff, D beyond it, and E is not eligible
        table = route(
            toy_network(),
            pairs_of({"A": ["E", "D", "C"]}),
            edge_weight="time",
            features=[RouteFeature("length"), RouteFeature("signal", on="node")],
            cutoff=4,
        )
        np.testing.assert_array_equal(table["time_net"], [NAN, INF, 4])
        np.testing.assert_array_equal(table["length"], [NAN, NAN, 50])
        np.testing.assert_array_equal(table["signal"], [NAN, NAN, 2])

    def test_a_mean_weighted_by_the_times_of_a_network_with_closed_edges(self):
        # D to A is closed, and has a length of 0: 0 * inf must not warn
        net = toy_network(time=TIME | {"DA": INF})
        by_time = RouteFeature("length", agg="mean", weight="time")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = route(net, pairs_of({"A": ["D"]}), edge_weight="time", features=[by_time])
        # (20 * 2 + 30 * 2 + 40 * 1) / 5
        self.assertEqual(table["length_mean"].tolist(), [28])

    def test_features_can_come_from_a_generator(self):
        features = (RouteFeature(column) for column in ("length", "stress"))
        table = route(toy_network(), pairs_of({"A": ["D"]}), edge_weight="time", features=features)
        self.assertEqual((table["length"].tolist(), table["stress"].tolist()), ([90], [7]))

    def test_features_that_cannot_be_collected_raise(self):
        pairs = pairs_of({"A": ["D"]})
        for name, features, message in [
            ("text", [RouteFeature("surface")], "surface"),
            ("no such edge column", [RouteFeature("signal")], "signal"),
            ("no such node column", [RouteFeature("length", on="node")], "length"),
            ("no such weight", [RouteFeature("stress", "mean", weight="width")], "width"),
            ("two of one name", [RouteFeature("length"), RouteFeature("length")], "length"),
            ("named as the cost", [RouteFeature("length", name="time_net")], "time_net"),
            ("a column's name", ["length"], "RouteFeature"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                route(toy_network(), pairs, edge_weight="time", features=features)
        for wrong in ({"agg": "median"}, {"on": "edges"}):
            with self.subTest(wrong), self.assertRaisesRegex(DataError, "|".join(wrong.values())):
                RouteFeature("length", **wrong)


def random_town(rng, side=18):
    """A grid of streets 100 m apart, a fifth of them one-way or missing, a tenth of the edges
    with a parallel edge, and a twentieth closed. Every edge has a time of its own, so no two
    ways take equally long."""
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
            "one": np.ones(len(drawn)),
        },
    )


class ParityTests(unittest.TestCase):
    """`od.flat` and `route` against the routing functions of 0.4, which work on networkx graphs:
    200 cells, each at a node of its own, and the cells within 500 m of each."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.net = random_town(rng)
        nodes = cls.net.nodes
        some = nodes[nodes["eligible"]].sample(200, random_state=3)
        points = some.geometry.translate(*rng.uniform(-40, 40, 2)).set_axis(range(1000, 1200))
        cls.cells = gpd.GeoDataFrame({"node_id": some.index}, geometry=points, index=points.index)
        cls.graph = nx.from_pandas_edgelist(
            cls.net.edges, "u", "v", edge_attr=True, edge_key="key", create_using=nx.MultiDiGraph
        )
        nx.set_node_attributes(cls.graph, nodes["signal"].to_dict(), "signal")
        cls.old_pairs = get_pairs(cls.cells, r_cells=500)
        cls.pairs = ap.od.flat(cls.cells, cls.cells, 500)

    def assert_same(self, table, column, old):
        """Compares a column with a table of 0.4 that belongs to `old_pairs`."""
        dests = self.old_pairs.cells_to_cells
        index = [(orig, dest) for orig in dests for dest in dests[orig]]
        expected = dict(zip(index, np.concatenate(list(old.cells_to_cells.values()))))
        found = by_pair(table, column)
        self.assertGreater(len(expected), 5000)
        self.assertEqual(set(found), set(expected))
        np.testing.assert_allclose(
            [found[pair] for pair in expected], list(expected.values()), rtol=1e-6
        )

    def test_costs(self):
        for cutoff in (None, 100):
            table = route(self.net, self.pairs, edge_weight="time", snap=self.cells, cutoff=cutoff)
            old = tiered_path_costs(self.graph, self.old_pairs, "time", cutoff=cutoff)
            self.assert_same(table, "time_net", old)
            is_reached = np.isfinite(table["time_net"])
            self.assertTrue(is_reached.any() and not is_reached.all())

    def test_features(self):
        aggs = ("sum", "mean", "min", "max")
        table = route(
            self.net,
            self.pairs,
            edge_weight="time",
            snap=self.cells,
            features=[
                # 0.4 does not weight the mean along edges
                *(RouteFeature("stress", agg, weight="one", name=f"edge_{agg}") for agg in aggs),
                *(RouteFeature("signal", agg, on="node", name=f"node_{agg}") for agg in aggs),
            ],
        )
        _, old = tiered_path_aggregate(
            self.graph,
            self.old_pairs,
            "time",
            edge_aggregations=[PathAggregation(f"edge_{agg}", "stress", agg) for agg in aggs],
            node_aggregations=[
                NodeAggregation(f"node_{agg}", "signal", agg, include_endpoints=False)
                for agg in aggs
            ],
        )
        for name in old:
            with self.subTest(name):
                self.assert_same(table, name, old[name])

    def test_means_weighted_by_length_and_by_time(self):
        table = route(
            self.net,
            self.pairs,
            edge_weight="time",
            snap=self.cells,
            features=[
                RouteFeature("length"),
                RouteFeature("stress", "mean"),
                RouteFeature("stress", "mean", weight="time", name="by_time"),
            ],
        )
        costs = by_pair(table)
        # Of a node to itself, 0.4 gives a mean of 0
        pairs = [p for p, cost in costs.items() if p[0] != p[1] and np.isfinite(cost)][::40]
        self.assertGreater(len(pairs), 100)
        for column, agg in [("stress_mean", "length_weighted"), ("by_time", "duration_weighted")]:
            old = shortest_path_metrics_one_to_one(
                self.graph, range(len(pairs)), *zip(*pairs), "time", edge_features={"stress": agg}
            )
            for name, expected in [("length", old["distance"]), (column, old["stress"])]:
                found = by_pair(table, name)
                np.testing.assert_allclose([found[p] for p in pairs], expected, rtol=1e-6)


def star(n, from_center=1.0, to_center=1.0):
    """Node 0 in the middle of `n` - 1 others, with an edge to each of them and one back."""
    center, others = np.zeros(n - 1, int), np.arange(1, n)
    time = np.repeat([from_center, to_center], n - 1)
    return ap.Network.from_arrays(
        np.arange(n),
        np.arange(n),
        np.zeros(n),
        np.append(center, others),
        np.append(others, center),
        edge_columns={"time": time},
    )


class LimitTests(unittest.TestCase):
    """The limit on the size of the result, `max_pairs`."""

    def test_of_listed_pairs_the_pairs_of_nodes_are_counted(self):
        # Five pairs of places are three pairs of nodes; a cutoff takes none of them away
        homes, shops, pairs = SnapTests.HOMES, SnapTests.SHOPS, SnapTests.PAIRS
        args = {"edge_weight": "time", "snap": {"orig": homes, "dest": shops}, "cutoff": 0}
        for limit in (3, None):
            table = route(toy_network(), pairs, max_pairs=limit, **args)
            self.assertEqual(table["time_net"].tolist(), [INF] * 3)
        with self.assertRaisesRegex(DataError, "3 pairs.*max_pairs"):
            route(toy_network(), pairs, max_pairs=2, **args)

    def test_a_node_with_many_places_takes_no_memory_for_all_their_pairs(self):
        # 200 homes at one node and 200 shops at another: 40,000 pairs of places. Listed all at
        # once, they take 16 bytes each
        homes = layer(dict.fromkeys(range(200), (0, 0)))
        shops = layer(dict.fromkeys(range(200, 400), (0, 0)))
        snap = {"orig": pd.Series("A", homes.index), "dest": pd.Series("D", shops.index)}
        net, pairs = toy_network(), ap.od.flat(homes, shops, 1)
        with mock.patch("aperta.od._CHUNK", 2000):
            route(net, pairs, edge_weight="time", snap=snap)  # compiling takes memory too
            tracemalloc.start()
            self.addCleanup(tracemalloc.stop)
            table = route(net, pairs, edge_weight="time", snap=snap)
            self.assertLess(tracemalloc.get_traced_memory()[1], 40_000 * 8)
        self.assertEqual(by_pair(table), {("A", "D"): 5})

    def test_of_reached_pairs_those_within_the_cutoff_are_counted(self):
        # 200 x 200 = 40,000 pairs, of which a cutoff of 1 reaches the 200 of a node to itself,
        # the 199 from the center and the 199 to it
        net = star(200)
        pairs = ap.od.all_reached(net.nodes)
        for cutoff, n_pairs in [(1, 598), (2, 40_000)]:
            for limit in (n_pairs * 2, None):
                table = route(net, pairs, edge_weight="time", cutoff=cutoff, max_pairs=limit)
                self.assertEqual(len(table.dest_pos), n_pairs)
        with self.assertRaisesRegex(DataError, "about 40,000 pairs.*cutoff.*max_pairs"):
            route(net, pairs, edge_weight="time", cutoff=2, max_pairs=20_000)

    def test_the_estimate_is_near_the_number_of_pairs_and_states_size_and_time(self):
        net = random_town(np.random.default_rng(4)).prune()
        pairs = ap.od.all_reached(net.nodes)
        n_pairs = len(route(net, pairs, edge_weight="time", cutoff=100).dest_pos)
        with self.assertRaisesRegex(DataError, r"GB.*minutes.*100 origins") as raised:
            route(net, pairs, edge_weight="time", cutoff=100, max_pairs=1000)
        estimate = int(
            re.search(r"about ([\d,]+) pairs", str(raised.exception))[1].replace(",", "")
        )
        self.assertNotEqual(estimate, n_pairs)
        self.assertLess(abs(estimate / n_pairs - 1), 0.2)

    def test_the_full_matrix_of_a_large_network_raises_without_a_limit_of_ones_own(self):
        # 32,000 x 32,000 pairs, all reached: just above the default of a billion
        net = star(32_000)
        with self.assertRaisesRegex(DataError, r"1,024,000,000 pairs.*8\.2 GB"):
            route(net, ap.od.all_reached(net.nodes), edge_weight="time", cutoff=INF)

    def stated_minutes(self, seconds_of, preparing=0, **kwargs):
        """The time that the error states for the routes from each of 600 nodes to all of them. On
        its clock, the origins that are routed at a time take `seconds_of` their number and that of
        the columns, and it takes `preparing` seconds to prepare the edge weights."""
        now, run, prepare = [0.0], _kernel._run, _kernel._graph

        def slow_run(net, graph, query, threads, reductions, **more):
            now[0] += seconds_of(len(query.origins), 1 + len(reductions.agg))
            return run(net, graph, query, threads, reductions, **more)

        def slow_graph(*args):
            now[0] += preparing
            return prepare(*args)

        net = star(600)
        args = {"edge_weight": "time", "cutoff": 2, "max_pairs": 1000, **kwargs}
        with (
            mock.patch("aperta.routing.time", mock.Mock(perf_counter=lambda: now[0])),
            mock.patch.multiple(_kernel, _run=slow_run, _graph=slow_graph),
            self.assertRaisesRegex(DataError, "minutes") as raised,
        ):
            route(net, ap.od.all_reached(net.nodes), **args)
        return float(re.search(r"about ([\d.]+) minutes", str(raised.exception))[1])

    def test_the_time_that_is_stated_includes_the_features(self):
        # 1 s for each origin and column: 600 origins with a cost and two features take 1,800 s
        features = [RouteFeature("time", name="a"), RouteFeature("time", name="b")]
        minutes = self.stated_minutes(lambda origins, columns: origins * columns, features=features)
        self.assertEqual(minutes, 30)

    def test_the_time_that_is_stated_leaves_out_what_only_the_first_search_takes(self):
        # 1 s for each origin: 600 of them take 10 minutes. The first search from more than one
        # origin takes 1,000 s more: it is the first on numba's threads, which compiles the kernel
        # for them
        compiling = [1000]

        def seconds_of(origins, columns):
            return origins + (compiling.pop() if origins > 1 and compiling else 0)

        self.assertEqual(self.stated_minutes(seconds_of), 10)

    def test_the_time_that_is_stated_leaves_out_what_is_prepared_once_for_all_searches(self):
        # As above, and 100 s for the edge weights, which have passed when the time is stated
        self.assertEqual(self.stated_minutes(lambda origins, columns: origins, preparing=100), 10)

    def test_the_time_that_is_stated_holds_for_searches_that_run_side_by_side(self):
        # A search takes a minute, and as many run at once as there are threads. On 10 of them, 600
        # origins take 60 minutes. On 128 they take 5, but the 100 origins of the estimate leave 28
        # threads idle and take as long as 128 would: a minute, so 6 for 600
        for threads, expected in [(10, 60), (128, 6)]:
            with self.subTest(threads=threads):
                minutes = self.stated_minutes(lambda n, columns: 60 * np.ceil(n / threads))
                self.assertEqual(minutes, expected)

    def test_the_time_that_is_stated_includes_what_each_block_of_origins_takes(self):
        # 1 s for each origin, and 100 s for each block of 100, in which every origin has 8 bytes
        # for each of 600 destinations: 600 origins take 1,200 s
        with mock.patch("aperta._kernel._BLOCK", 100 * 8 * 600):
            self.assertEqual(self.stated_minutes(lambda origins, columns: 100 + origins), 20)

    def test_the_size_counts_every_column(self):
        # Every node reaches all: a million pairs, with 4 bytes for the destination of each and 4
        # for each of 100 columns
        net = star(1000)
        with self.assertRaisesRegex(DataError, r"1,000,000 pairs and take about 0\.4 GB"):
            route(
                net,
                ap.od.all_reached(net.nodes),
                edge_weight="time",
                cutoff=2,
                max_pairs=500_000,
                features=[RouteFeature("time", name=f"time_{i}") for i in range(99)],
            )

    def test_an_estimate_that_lets_a_run_through_is_logged(self):
        # In a program that has not set up its logging yet, which stays that way: a handler on the
        # root logger would make its `logging.basicConfig` do nothing
        net, root = star(200), logging.getLogger()
        args = {"edge_weight": "time", "cutoff": 1, "max_pairs": 20_000}
        with (
            mock.patch.object(root, "handlers", []),
            self.assertLogs("aperta.routing", level="INFO") as logged,
        ):
            route(net, ap.od.all_reached(net.nodes), **args)
            self.assertEqual(root.handlers, [])
        self.assertRegex(logged.output[0], r"about [\d,]+ pairs.*minutes")

    def test_a_run_that_the_estimate_let_through_stops_at_the_limit(self):
        # Within 5 the center reaches 1,000 nodes, and every other node only itself: 1,999 pairs.
        # The 100 origins of the estimate miss the center, so it says 1,000
        net = star(1000, to_center=100.0)
        pairs = ap.od.all_reached(net.nodes.sort_index())  # the center first
        args = {"edge_weight": "time", "cutoff": 5}
        self.assertEqual(len(route(net, pairs, max_pairs=1999, **args).dest_pos), 1999)
        with self.assertRaisesRegex(DataError, "at least 1,999 pairs.*cutoff.*max_pairs"):
            route(net, pairs, max_pairs=1500, **args)
        # Counted whenever some origins are routed: with one at a time, 1,000 and then 1 more each
        with mock.patch("aperta._kernel._BLOCK", 1):
            with self.assertRaisesRegex(DataError, "at least 1,501 pairs"):
                route(net, pairs, max_pairs=1500, **args)

    def test_a_run_from_few_origins_is_counted_without_an_estimate(self):
        # 11 pairs (see AllReachedTests)
        pairs = ap.od.all_reached(layer_of("ABCD"))
        args = {"edge_weight": "time", "cutoff": 4}
        self.assertEqual(len(route(toy_network(), pairs, max_pairs=11, **args).dest_pos), 11)
        with self.assertRaisesRegex(DataError, "at least 11 pairs"):
            route(toy_network(), pairs, max_pairs=10, **args)


class CallTests(unittest.TestCase):
    """What holds for any call, on a random town with 400 homes, several of them at one node."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        cls.net = random_town(rng)
        nodes = cls.net.nodes
        at = nodes[nodes["eligible"]].sample(400, replace=True, random_state=8)
        points = gpd.points_from_xy(at.geometry.x, at.geometry.y + rng.uniform(-40, 40, 400))
        cls.homes = gpd.GeoDataFrame({"node_id": at.index}, geometry=points, crs="EPSG:2056")
        cls.pairs = ap.od.flat(cls.homes, cls.homes, 400)

    def test_every_node_pair_that_two_places_need_and_no_other(self):
        table = route(self.net, self.pairs, edge_weight="time", snap=self.homes)
        xy = np.column_stack([self.homes.geometry.x, self.homes.geometry.y])
        near = ((xy[:, None] - xy) ** 2).sum(axis=2) < 400**2
        node = self.homes["node_id"].to_numpy()
        orig, dest = np.nonzero(near)
        self.assertEqual(set(by_pair(table)), set(zip(node[orig], node[dest])))
        self.assertLess(len(table.dest_pos), near.sum() / 2)

    def test_the_table_does_not_depend_on_how_many_pairs_are_listed_at_a_time(self):
        args = {"edge_weight": "time", "snap": self.homes}
        whole = route(self.net, self.pairs, **args)
        for chunk in (1, 1000):
            with mock.patch("aperta.od._CHUNK", chunk):
                assert_same_table(route(self.net, self.pairs, **args), whole)

    def all_reached(self, time, cutoff, **kwargs):
        """150 of the homes to all of them. They lie 100 km from their nodes, which changes
        nothing: no distance is measured."""
        homes = self.homes.set_geometry(self.homes.translate(100_000))
        return route(
            self.net,
            ap.od.all_reached(homes.iloc[:150], homes),
            edge_weight=time,
            snap=self.homes,
            cutoff=cutoff,
            **kwargs,
        )

    def test_all_reached_equals_the_list_of_every_pair_within_the_cutoff(self):
        # The list is SciPy's. A tenth of the edges take no time
        time = self.net.edges["time"].copy()
        time[::10] = 0
        net, nodes = self.net.with_edge_columns(time=time), self.homes["node_id"]
        origins = nodes.iloc[:150].unique()
        costs = pd.DataFrame(scipy_costs(net, net.node_pos(origins)), origins, net.nodes.index)
        costs = costs[nodes.unique()].stack()
        costs = costs[costs < INF]
        for cutoff in (0, 60, 150, INF):
            with self.subTest(cutoff=cutoff):
                expected = costs[costs <= cutoff]
                found = by_pair(self.all_reached(time, cutoff))
                self.assertGreater(len(expected), 90)
                self.assertEqual(set(found), set(expected.index))
                np.testing.assert_allclose(
                    [found[pair] for pair in expected.index], expected, rtol=1e-6
                )

    def test_all_reached_does_not_depend_on_how_many_origins_are_routed_at_a_time(self):
        features = [RouteFeature("length"), RouteFeature("signal", "max", on="node")]
        whole = self.all_reached("time", 100, features=features)
        # 1 byte: one origin at a time. With three columns, 324 destinations take 5,184 bytes
        for size in (1, 20_000):
            with mock.patch("aperta._kernel._BLOCK", size):
                assert_same_table(self.all_reached("time", 100, features=features), whole)

    def test_all_reached_holds_what_a_route_of_listed_pairs_finds_within_the_cutoff(self):
        features = [RouteFeature("length"), RouteFeature("stress", "mean")]
        args = {"edge_weight": "time", "snap": self.homes, "cutoff": 60, "features": features}
        listed = route(self.net, self.pairs, **args)
        listed = listed.filter(np.isfinite(listed["time_net"]))
        table = route(self.net, ap.od.all_reached(self.homes), **args)
        self.assertGreater(len(table.dest_pos), len(listed.dest_pos))
        for name in ("time_net", "length", "stress_mean"):
            found, expected = by_pair(table, name), by_pair(listed, name)
            self.assertGreater(len(expected), 1000)
            np.testing.assert_array_equal([found[p] for p in expected], list(expected.values()))

    def test_the_rows_of_all_reached_can_be_routed_with_other_weights(self):
        # Twice the time: by themselves these weights reach fewer pairs within the cutoff
        table = self.all_reached("time", 60)
        slower = route(self.net, table, edge_weight=self.net.edges["time"] * 2, cutoff=60)
        self.assertEqual(slower.dest_pos.tolist(), table.dest_pos.tolist())
        time = table["time_net"]
        np.testing.assert_array_equal(slower["time_net"], np.where(time <= 30, 2 * time, INF))
        self.assertEqual(slower._routed_for, table._routed_for)

    def test_concurrent_calls_give_the_results_of_single_calls(self):
        # The calls differ in origins, weights and closed edges, and serial and parallel ones run
        # at the same time
        rng = np.random.default_rng(1)
        jobs = []
        for i in range(16):
            origins = self.homes.sample(100, random_state=i)
            time = self.net.edges["time"] * rng.uniform(0.5, 1.5, len(self.net.edges))
            time[rng.random(len(time)) < 0.05] = INF
            jobs.append((ap.od.flat(origins, self.homes, 400), time, [1, None][i % 2]))

        def call(job):
            pairs, time, threads = job
            table = route(
                self.net,
                pairs,
                edge_weight=time,
                snap=self.homes,
                features=[RouteFeature("length"), RouteFeature("signal", on="node")],
                threads=threads,
            )
            ids = [table.orig_ids.to_numpy(), table.dest_ids.to_numpy()]
            columns = [table[name] for name in ("time_net", "length", "signal")]
            return [*ids, table.offsets, table.dest_pos, *columns]

        single = [call(job) for job in jobs]
        with ThreadPoolExecutor(8) as pool:
            concurrent = list(pool.map(call, jobs * 3))
        for i, results in enumerate(concurrent):
            np.testing.assert_equal(results, single[i % len(jobs)])

    def test_a_table_records_the_pairs_and_the_snap_it_was_routed_for(self):
        def routed_for(pairs=self.pairs, snap=self.homes, **kwargs):
            return route(self.net, pairs, edge_weight="time", snap=snap, **kwargs)._routed_for

        same = routed_for()
        homes, node = self.homes, self.homes["node_id"]
        self.assertEqual(routed_for(ap.od.flat(homes, homes, 400), node, cutoff=9), same)
        self.assertEqual(routed_for(snap={"orig": node, "dest": node[::-1]}), same)
        table = route(self.net, self.pairs, edge_weight="time", snap=homes)
        self.assertEqual(table.filter(table["time_net"] < 50)._routed_for, same)
        for other_pairs in [
            ap.od.flat(homes, homes, 401),
            ap.od.flat(homes, homes, 400, include_self=False),
            ap.od.flat(homes.iloc[::-1], homes, 400),
        ]:
            self.assertNotEqual(routed_for(other_pairs), same)

    def test_any_other_snap_is_recorded_as_another_one(self):
        # Where every home has a node of its own, too: two homes that swap their nodes leave the
        # pairs and the node pairs as they are
        pairs = pairs_of({"h1": ["s"], "h2": ["s"]})
        recorded = [
            route(toy_network(), pairs, edge_weight="time", snap=pd.Series(snap))._routed_for
            for snap in [
                {"h1": "A", "h2": "B", "s": "C"},
                {"h1": "B", "h2": "A", "s": "C"},
                {"h1": "A", "h2": "B", "s": "D"},
                {"h1": "C", "h2": "D", "s": "A"},
                {"h1": "A", "h2": None, "s": "C"},
                {"h1": None, "h2": "A", "s": "C"},
            ]
        ]
        self.assertEqual(len(set(recorded)), 6)

    def test_one_thread_starts_no_other(self):
        # Nor does listing the pairs: a server answers each request on a thread of its own
        for pairs in (ap.od.flat(self.homes, self.homes, 400), ap.od.all_reached(self.homes)):
            with (
                mock.patch("threading.Thread.start", side_effect=AssertionError("a new thread")),
                mock.patch.object(_kernel, "_parallel", side_effect=AssertionError("many threads")),
            ):
                route(
                    self.net,
                    pairs,
                    edge_weight="time",
                    snap=self.homes,
                    cutoff=100,
                    max_pairs=40_000,  # above it, `all_reached` estimates the size first
                    threads=1,
                )


if __name__ == "__main__":
    unittest.main()
