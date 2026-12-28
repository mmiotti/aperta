"""Tests for `aperta.costs.door_to_door`: costs between places, from a table between nodes.

The hand-worked cases are on the toy network of `test_route`, whose quickest times between nodes
are

    A to B 2    A to C 4    A to D 5    C to B 6    C to D 1    and 0 from a node to itself

Homes h1, h3 and h4 are at node A and h2 is at C; shop s1 is at node B, and s2 and s3 are at D.
"""

import tracemalloc
import unittest
from unittest import mock

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

import aperta as ap
from aperta import RouteFeature
from aperta.costs import door_to_door
from aperta.errors import DataError
from aperta.od_pairs import TieredODNodePairs, reindex_by_geo_unit
from aperta.overhead import add_geo_overheads
from aperta.routing import route, tiered_path_costs
from tests.test_od import layer
from tests.test_route import (
    assert_same_table,
    by_pair,
    pairs_of,
    random_town,
    three_streets,
    toy_network,
)

INF, NAN = np.inf, np.nan

NODE = pd.Series({"h1": "A", "h2": "C", "h3": "A", "h4": "A", "s1": "B", "s2": "D", "s3": "D"})
TO_LEAVE = pd.Series({"h1": 1.0, "h2": 2.0, "h3": 3.0, "h4": 4.0})
TO_ARRIVE = pd.Series({"s1": 10.0, "s2": 20.0, "s3": 30.0})
PAIRS = pairs_of({"h1": ["s1", "s2"], "h2": ["s2", "s3"], "h3": ["s3"]})


def routed(pairs=PAIRS, snap=NODE, **kwargs):
    """The table between nodes that `route` makes for the pairs, by time."""
    return route(toy_network(), pairs, edge_weight="time", snap=snap, **kwargs)


class DoorToDoorTests(unittest.TestCase):
    def test_each_pair_has_the_cost_between_its_nodes_and_its_own_overheads(self):
        # h1 and h3 share a node, and so do s2 and s3: the same time between the nodes, and
        # overheads of their own
        table = door_to_door(
            routed(),
            PAIRS,
            "time_net",
            access=NODE,
            orig_overhead=TO_LEAVE,
            dest_overhead=TO_ARRIVE,
        )
        self.assertEqual(
            by_pair(table, "time_gross"),
            {
                ("h1", "s1"): 1 + 2 + 10,
                ("h1", "s2"): 1 + 5 + 20,
                ("h2", "s2"): 2 + 1 + 20,
                ("h2", "s3"): 2 + 1 + 30,
                ("h3", "s3"): 3 + 5 + 30,
            },
        )

    def test_the_rows_are_those_of_the_pairs(self):
        # In their order, with an origin without pairs, and a pair that is listed twice
        pairs = pairs_of({"h2": ["s3", "s1", "s3"], "h4": [], "h1": ["s1"]})
        table = door_to_door(routed(pairs), pairs, "time_net", access=NODE)
        self.assertEqual(table.orig_ids.tolist(), ["h2", "h4", "h1"])
        self.assertEqual(table.dest_ids.tolist(), ["s3", "s1"])
        self.assertEqual(table.offsets.tolist(), [0, 3, 3, 4])
        self.assertEqual(table.dest_pos.tolist(), [0, 1, 0, 1])
        self.assertEqual(table["time_gross"].tolist(), [1, 6, 1, 2])
        self.assertEqual((table.orig_layer, table.dest_layer), ("orig", "dest"))

    def test_where_the_places_are_the_nodes_the_rows_are_those_of_the_table(self):
        pairs = pairs_of({"C": ["B", "D"], "A": ["D"]})
        nodes = routed(pairs, snap=None)
        minutes = pd.Series({"A": 1.0, "B": 2.0, "C": 4.0, "D": 8.0})
        table = door_to_door(nodes, pairs, "time_net", orig_overhead=minutes, dest_overhead=minutes)
        self.assertEqual(table.offsets.tolist(), nodes.offsets.tolist())
        self.assertEqual(
            by_pair(table, "time_gross"),
            {("C", "B"): 4 + 6 + 2, ("C", "D"): 4 + 1 + 8, ("A", "D"): 1 + 5 + 8},
        )

    def test_alpha_multiplies_the_cost_on_the_network_only(self):
        table = door_to_door(
            routed(),
            PAIRS,
            "time_net",
            access=NODE,
            orig_overhead=TO_LEAVE,
            dest_overhead=TO_ARRIVE,
            alpha=1.5,
            out="minutes",
        )
        # h1-s1, h1-s2, h2-s2, h2-s3, h3-s3
        self.assertEqual(table["minutes"].tolist(), [14, 28.5, 23.5, 33.5, 40.5])

    def test_an_alpha_that_is_not_a_positive_number_raises(self):
        # 0 times the infinite cost of a pair beyond the cutoff would be a missing one
        for alpha in [0, -1, NAN, INF]:
            with self.subTest(alpha=alpha), self.assertRaisesRegex(DataError, "`alpha`"):
                door_to_door(routed(cutoff=4), PAIRS, "time_net", access=NODE, alpha=alpha)

    def test_the_other_columns_of_the_table_come_along(self):
        # The lengths of A-B 20, B-C 30 and C-D 40
        table = door_to_door(
            routed(features=[RouteFeature("length")]), PAIRS, "time_net", access=NODE
        )
        self.assertEqual(table["length"].tolist(), [20, 90, 40, 40, 90])
        self.assertNotIn("time_net", repr(table))

    def test_a_pair_that_was_dropped_from_the_table_is_infinitely_far(self):
        # Without A to D: h1-s2 and h3-s3
        nodes = routed(features=[RouteFeature("length")])
        near = nodes.filter(nodes["time_net"] < 5)
        table = door_to_door(near, PAIRS, "time_net", access=NODE, orig_overhead=TO_LEAVE)
        self.assertEqual(table["time_gross"].tolist(), [3, INF, 3, 3, INF])
        np.testing.assert_array_equal(table["length"], [20, NAN, 40, 40, NAN])
        nothing = nodes.filter(nodes["time_net"] < 0)
        table = door_to_door(nothing, PAIRS, "time_net", access=NODE)
        self.assertEqual(table["time_gross"].tolist(), [INF] * 5)

    def test_a_place_without_a_node_has_no_cost(self):
        # Missing, not infinite: also from there to a place without one
        for without, costs in [
            (["h1", "s2"], [NAN, NAN, NAN, 1, 5]),
            (list(NODE.index), [NAN] * 5),
        ]:
            with self.subTest(without):
                snap = NODE.mask(NODE.index.isin(without))
                table = door_to_door(routed(snap=snap), PAIRS, "time_net", access=snap)
                np.testing.assert_array_equal(table["time_gross"], costs)

    def test_a_cost_that_is_missing_or_infinite_in_the_table_stays_so(self):
        # s1 at E, which is not eligible as a destination; s2 and s3 beyond the cutoff from A
        snap = NODE.replace("B", "E")
        table = door_to_door(
            routed(snap=snap, cutoff=4), PAIRS, "time_net", access=snap, orig_overhead=TO_LEAVE
        )
        np.testing.assert_array_equal(table["time_gross"], [NAN, INF, 3, 3, INF])

    def test_a_missing_overhead_leaves_the_costs_missing(self):
        table = door_to_door(
            routed(), PAIRS, "time_net", access=NODE, dest_overhead=TO_ARRIVE.replace(20, NAN)
        )
        np.testing.assert_array_equal(table["time_gross"], [12, NAN, NAN, 31, 35])

    def test_a_closed_street_leaves_what_cannot_be_reached_infinitely_far(self):
        homes = pd.Series({"a": "A", "b": "B", "c": "C"})
        pairs = pairs_of({"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b", "c"]})
        overhead = pd.Series({"a": 10.0, "b": 20.0, "c": 30.0})
        for name, open_edges, costs in [
            ("C to B closed", {"AB": 1, "BA": 1, "BC": 2}, [31, 43, 31, 52, INF, INF, 60]),
            ("C cut off", {"AB": 1, "BA": 1}, [31, INF, 31, INF, INF, INF, 60]),
        ]:
            with self.subTest(name):
                net, time = three_streets(open_edges)
                nodes = route(net, pairs, edge_weight=time, snap=homes)
                table = door_to_door(
                    nodes,
                    pairs,
                    "time_net",
                    access=homes,
                    orig_overhead=overhead,
                    dest_overhead=overhead,
                )
                self.assertEqual(table["time_gross"].tolist(), costs)


class WhichTableTests(unittest.TestCase):
    """Which tables fit which pairs and which snap."""

    def test_access_takes_every_form_of_a_snap(self):
        homes, shops = NODE[:4], NODE[4:]
        for access in (
            NODE[::-1],
            NODE.to_frame("node_id").assign(distance=9.0),
            {"orig": homes, "dest": shops.to_frame("node_id")},
        ):
            table = door_to_door(routed(), PAIRS, "time_net", access=access)
            self.assertEqual(table["time_gross"].tolist(), [2, 5, 1, 1, 5])

    def test_a_table_routed_for_other_pairs_raises(self):
        # Also where its nodes serve them, as those of h1's pairs serve h3's
        nodes = routed()
        for other in (
            pairs_of({"h1": ["s1", "s2"], "h2": ["s2", "s3"], "h3": ["s2"]}),
            pairs_of({"h3": ["s1"]}),
            nodes,
        ):
            with self.assertRaisesRegex(DataError, "other pairs"):
                door_to_door(nodes, other, "time_net", access=NODE)

    def test_a_table_routed_with_another_snap_raises(self):
        # Where all its nodes are in the table, too: h1 and h2 swap theirs, or h3 has none
        nodes = routed()
        for name, access in [
            ("two homes swapped", NODE.replace({"A": "C", "C": "A"})),
            ("one home without a node", NODE.mask(NODE.index == "h3")),
            ("a node that is not in the table", NODE.replace("C", "B")),
            ("no snap", None),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, "another snap"):
                door_to_door(nodes, PAIRS, "time_net", access=access)

    def test_a_place_that_the_snap_lacks_raises(self):
        with self.assertRaisesRegex(DataError, "'h2'"):
            door_to_door(routed(), PAIRS, "time_net", access=NODE.drop("h2"))

    def test_a_table_routed_on_the_rows_of_another_is_for_the_pairs_of_that_one(self):
        # The pairs reached within 4 by the first weights (all but A to D), by twice the time
        net = toy_network()
        near = routed()
        near = near.filter(near["time_net"] < 5)
        slower = route(net, near, edge_weight=net.edges["time"] * 2)
        table = door_to_door(slower, PAIRS, "time_net", access=NODE, orig_overhead=TO_LEAVE)
        self.assertEqual(
            by_pair(table, "time_gross"),
            {
                ("h1", "s1"): 1 + 4,
                ("h1", "s2"): INF,
                ("h2", "s2"): 2 + 2,
                ("h2", "s3"): 2 + 2,
                ("h3", "s3"): INF,
            },
        )
        # And so on: the third table is for them, too
        third = route(net, slower, edge_weight="time")
        table = door_to_door(third, PAIRS, "time_net", access=NODE)
        self.assertEqual(table["time_gross"].tolist(), [2, INF, 1, 1, INF])
        # Not for the first table, whose rows are nodes, nor for another snap
        with self.assertRaisesRegex(DataError, "other pairs.*first route"):
            door_to_door(slower, near, "time_net")
        with self.assertRaisesRegex(DataError, "another snap"):
            door_to_door(slower, PAIRS, "time_net", access=NODE.replace({"A": "C", "C": "A"}))

    def test_a_table_of_the_caller_between_access_points(self):
        # Rides between three stops: 1 to 2 takes 600 s, 2 to 1 660 s, 2 to 2 none; no other
        rides = ap.ODTable.from_arrays(
            [1, 2, 3], [1, 2, 3], [0, 1, 3, 3], [1, 0, 1], {"ride": [600, 660, 0], "n": [4, 5, 6]}
        )
        stop = pd.Series({"a": 1, "b": 2, "c": 3, "d": 2})
        walk = pd.Series({"a": 60.0, "b": 120.0, "c": 180.0, "d": 240.0})
        pairs = pairs_of({"a": ["b", "d", "a"], "b": ["a", "d"], "c": ["a"]})
        table = door_to_door(
            rides, pairs, "ride", access=stop, orig_overhead=walk, dest_overhead=walk
        )
        # No ride from stop 1 to itself or from stop 3
        self.assertEqual(table["time_gross"].tolist(), [780, 900, INF, 840, 360, INF])
        np.testing.assert_array_equal(table["n"], [4, 4, NAN, 5, 6, NAN])
        with self.assertRaisesRegex(DataError, r"not in the table, e\.g\. \[9\]"):
            door_to_door(rides, pairs, "ride", access=stop.replace(3, 9))
        with self.assertRaisesRegex(DataError, "without a snap"):
            door_to_door(rides, pairs, "ride")

    def test_a_table_that_lists_a_pair_of_nodes_twice_raises(self):
        # Two rides from stop 1 to stop 2: which of them counts is for the caller to say
        rides = ap.ODTable.from_arrays([1], [1, 2], [0, 3], [1, 0, 1], {"ride": [600, 0, 700]})
        stop = pd.Series({"a": 1, "b": 2})
        with self.assertRaisesRegex(DataError, "more than once"):
            door_to_door(rides, pairs_of({"a": ["b"]}), "ride", access=stop)

    def test_two_columns_of_one_name_raise(self):
        with self.assertRaisesRegex(DataError, "length"):
            door_to_door(
                routed(features=[RouteFeature("length")]),
                PAIRS,
                "time_net",
                access=NODE,
                out="length",
            )

    def test_overheads_that_are_not_one_number_per_place_raise(self):
        for name, overhead, message in [
            ("a home missing", TO_LEAVE.drop("h2"), "orig_overhead.*'h2'"),
            ("a home there twice", TO_LEAVE.loc[["h1", "h1", "h2", "h3"]], "orig_overhead.*'h1'"),
            ("text", TO_LEAVE.astype(str), "orig_overhead"),
            ("an array", TO_LEAVE.to_numpy(), "orig_overhead.*Series"),
            ("one number", 60.0, "orig_overhead.*Series"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                door_to_door(routed(), PAIRS, "time_net", access=NODE, orig_overhead=overhead)

    def test_pairs_of_another_kind_raise(self):
        for pairs in (None, pd.DataFrame({"orig": ["h1"], "dest": ["s1"]})):
            with self.assertRaisesRegex(DataError, "pairs"):
                door_to_door(routed(), pairs, "time_net", access=NODE)

    def test_layers_without_places(self):
        for pairs in (pairs_of({}), pairs_of({"h1": []})):
            table = door_to_door(routed(pairs), pairs, "time_net", access=NODE)
            self.assertEqual(table["time_gross"].tolist(), [])
            self.assertEqual(len(table.orig_ids), len(pairs.orig_ids))


class AllReachedTests(unittest.TestCase):
    """Pairs that the cutoff of the route defines. Within 4, the homes at A reach s1 at B in 2,
    and h2 at C reaches s2 and s3 at D in 1."""

    HOMES, SHOPS = NODE[:4], NODE[4:]
    PAIRS = ap.od.all_reached(HOMES, SHOPS)

    def test_the_rows_are_the_places_whose_nodes_the_table_joins(self):
        table = door_to_door(
            routed(self.PAIRS, cutoff=4),
            self.PAIRS,
            "time_net",
            access=NODE,
            orig_overhead=TO_LEAVE,
            dest_overhead=TO_ARRIVE,
        )
        self.assertEqual(
            by_pair(table, "time_gross"),
            {
                ("h1", "s1"): 1 + 2 + 10,
                ("h2", "s2"): 2 + 1 + 20,
                ("h2", "s3"): 2 + 1 + 30,
                ("h3", "s1"): 3 + 2 + 10,
                ("h4", "s1"): 4 + 2 + 10,
            },
        )
        self.assertEqual(table.orig_ids.tolist(), ["h1", "h2", "h3", "h4"])
        self.assertEqual(table.dest_ids.tolist(), ["s1", "s2", "s3"])
        self.assertEqual((table.orig_layer, table.dest_layer), ("orig", "dest"))

    def test_the_destinations_of_an_origin_are_in_the_order_of_their_layer(self):
        # Not node by node, which would be s2, s3, s1
        shops = self.SHOPS[["s2", "s1", "s3"]]
        pairs = ap.od.all_reached(self.HOMES, shops)
        table = door_to_door(routed(pairs, cutoff=5), pairs, "time_net", access=NODE)
        self.assertEqual(table.dest_ids[table.dest_pos[:3]].tolist(), ["s2", "s1", "s3"])
        self.assertEqual(table["time_gross"][:3].tolist(), [5, 2, 5])

    def test_a_place_without_a_node_has_no_rows(self):
        snap = NODE.mask(NODE.index.isin(["h1", "s2"]))
        table = door_to_door(
            routed(self.PAIRS, snap=snap, cutoff=4), self.PAIRS, "time_net", access=snap
        )
        self.assertEqual(
            by_pair(table, "time_gross"), {("h2", "s3"): 1, ("h3", "s1"): 2, ("h4", "s1"): 2}
        )
        self.assertEqual(table.offsets.tolist(), [0, 0, 1, 2, 3])

    def test_a_pair_of_nodes_that_was_dropped_from_the_table_has_no_rows(self):
        nodes = routed(self.PAIRS, cutoff=4)
        near = nodes.filter(nodes["time_net"] < 2)
        table = door_to_door(near, self.PAIRS, "time_net", access=NODE)
        self.assertEqual(by_pair(table, "time_gross"), {("h2", "s2"): 1, ("h2", "s3"): 1})

    def test_a_place_with_a_missing_overhead_keeps_its_rows(self):
        overhead = TO_ARRIVE.replace(20, NAN)  # s2
        nodes = routed(self.PAIRS, cutoff=4)
        table = door_to_door(nodes, self.PAIRS, "time_net", access=NODE, dest_overhead=overhead)
        np.testing.assert_array_equal(table["time_gross"], [12, NAN, 31, 12, 12])

    def test_the_same_rows_with_other_weights(self):
        # Routed on the rows of the first table, with C to D closed
        net = toy_network()
        nodes = routed(self.PAIRS, cutoff=4)
        time = net.edges["time"].mask(net.edges["u"] == "C", INF)
        closed = route(net, nodes, edge_weight=time)
        table = door_to_door(closed, self.PAIRS, "time_net", access=NODE)
        self.assertEqual(table["time_gross"].tolist(), [2, INF, INF, 2, 2])

    def test_a_table_routed_for_other_pairs_or_with_another_snap_raises(self):
        listed = ap.od.flat(layer({"a": (0, 0)}), layer({"b": (0, 0)}), 9)
        same_place = pd.Series({"a": "A", "b": "A"})
        reached = ap.od.all_reached(same_place[["a"]], same_place[["b"]])
        for routed_for, pairs in [(listed, reached), (reached, listed)]:
            nodes = routed(routed_for, snap=same_place, cutoff=9)
            with self.assertRaisesRegex(DataError, "other pairs"):
                door_to_door(nodes, pairs, "time_net", access=same_place)
        with self.assertRaisesRegex(DataError, "another snap"):
            other = NODE.replace({"A": "C", "C": "A"})
            door_to_door(routed(self.PAIRS, cutoff=4), self.PAIRS, "time_net", access=other)

    def test_a_table_of_the_caller_between_access_points(self):
        # Rides between stops: 1 to 2 takes 600 s and 2 to 1 660 s. No other pair is connected
        rides = ap.ODTable.from_arrays([1, 2], [1, 2], [0, 1, 2], [1, 0], {"ride": [600, 660]})
        stop = pd.Series({"a": 1, "b": 2, "c": 2})
        table = door_to_door(rides, ap.od.all_reached(stop), "ride", access=stop)
        self.assertEqual(
            by_pair(table, "time_gross"),
            {("a", "b"): 600, ("a", "c"): 600, ("b", "a"): 660, ("c", "a"): 660},
        )

    def test_layers_without_places(self):
        for homes, shops in [(self.HOMES[:0], self.SHOPS), (self.HOMES, self.SHOPS[:0])]:
            pairs = ap.od.all_reached(homes, shops)
            table = door_to_door(routed(pairs, cutoff=4), pairs, "time_net", access=NODE)
            self.assertEqual(table.offsets.tolist(), [0] * (len(homes) + 1))


class SizeTests(unittest.TestCase):
    def test_more_pairs_than_the_limit_raise_before_anything_is_built(self):
        # 32,000 homes at one node and 32,000 shops at another: over a billion pairs, which the
        # table between nodes holds as one
        n = 32_000
        homes = gpd.GeoSeries(gpd.points_from_xy([0] * n, [0] * n), range(n), crs="EPSG:2056")
        shops = homes.translate(10).set_axis(range(n, 2 * n))
        columns = {"minutes": [5], "meters": [300.0]}
        nodes = ap.ODTable.from_arrays(["A"], ["D"], [0, 1], [0], columns)
        access = {"orig": pd.Series("A", homes.index), "dest": pd.Series("D", shops.index)}
        self.addCleanup(tracemalloc.stop)
        for pairs in (ap.od.flat(homes, shops, 100), ap.od.all_reached(homes, shops)):
            # 16 bytes per pair: 4 for the destination, 4 for the cost and 8 for the meters
            tracemalloc.start()
            with self.assertRaisesRegex(DataError, r"1,024,000,000 pairs.*16\.4 GB.*max_pairs"):
                door_to_door(nodes, pairs, "minutes", access=access)
            self.assertLess(tracemalloc.get_traced_memory()[1], 100e6)  # at the peak
            tracemalloc.stop()

    def test_the_limit_can_be_set_and_switched_off(self):
        # PAIRS are five
        for limit in (5, None):
            table = door_to_door(routed(), PAIRS, "time_net", access=NODE, max_pairs=limit)
            self.assertEqual(len(table["time_gross"]), 5)
        with self.assertRaisesRegex(DataError, "5 pairs"):
            door_to_door(routed(), PAIRS, "time_net", access=NODE, max_pairs=4)


class TownTests(unittest.TestCase):
    """A random town with 400 homes, several of them at one node and every 20th without one, and
    the homes within 400 m of each."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.net = random_town(rng)
        nodes = cls.net.nodes
        at = nodes[nodes["eligible"]].sample(400, replace=True, random_state=5)
        cls.xy = np.column_stack([at.geometry.x, at.geometry.y]) + rng.uniform(-40, 40, (400, 2))
        cls.homes = gpd.GeoDataFrame(
            {
                "node_id": np.where(np.arange(400) % 20 > 0, at.index, NAN),
                "to_leave": rng.uniform(-30, 300, 400),  # a fitted overhead can be negative
                "to_arrive": rng.uniform(-30, 300, 400),
            },
            geometry=gpd.points_from_xy(*cls.xy.T),
            index=np.arange(5000, 5400),
            crs="EPSG:2056",
        )
        cls.pairs = ap.od.flat(cls.homes, cls.homes, 400)
        cls.nodes = route(cls.net, cls.pairs, edge_weight="time", snap=cls.homes)

    def door_to_door(self, nodes=None, pairs=None):
        return door_to_door(
            nodes or self.nodes,
            pairs or self.pairs,
            "time_net",
            access=self.homes,
            orig_overhead=self.homes["to_leave"],
            dest_overhead=self.homes["to_arrive"],
        )

    def test_the_rows_are_the_homes_nearer_than_the_radius(self):
        near = ((self.xy[:, None] - self.xy) ** 2).sum(axis=2) < 400**2
        table = self.door_to_door()
        self.assertEqual(np.diff(table.offsets).tolist(), near.sum(axis=1).tolist())
        self.assertEqual(table.dest_pos.tolist(), np.nonzero(near)[1].tolist())

    def test_equal_to_the_functions_of_0_4(self):
        graph = nx.from_pandas_edgelist(
            self.net.edges, "u", "v", edge_attr=True, edge_key="key", create_using=nx.MultiDiGraph
        )
        dests = np.split(self.nodes.dest_ids[self.nodes.dest_pos], self.nodes.offsets[1:-1])
        node_pairs = TieredODNodePairs(cells_to_cells=dict(zip(self.nodes.orig_ids, dests)))
        old_pairs, old_costs = reindex_by_geo_unit(
            node_pairs,
            tiered_path_costs(graph, node_pairs, "time"),
            self.homes,
            cell_node_column="node_id",
        )
        old = add_geo_overheads(
            old_costs,
            old_pairs,
            origin_cell=self.homes["to_leave"],
            dest_cell=self.homes["to_arrive"],
        ).cells_to_cells
        expected = {
            (orig, dest): cost
            for orig, dests in old_pairs.cells_to_cells.items()
            for dest, cost in zip(dests, old[orig])
        }
        found = by_pair(self.door_to_door(), "time_gross")
        # 0.4 leaves out the homes without a node. It also lists each home at a node that a pair
        # needs, which `door_to_door` does not
        without = set(self.homes.index[self.homes["node_id"].isna()])
        missing = {pair for pair, cost in found.items() if np.isnan(cost)}
        self.assertEqual(missing, {pair for pair in found if without & set(pair)})
        both = [pair for pair in found if pair not in missing]
        self.assertGreater(len(both), 5000)
        self.assertGreater(len(expected), len(both))
        costs = np.array([found[pair] for pair in both])
        self.assertTrue(np.isinf(costs).any() and np.isfinite(costs).any())
        # Costs up to about 1,000, of which some are near 0: 0.4 adds them up as float32
        np.testing.assert_allclose(costs, [expected[pair] for pair in both], rtol=0, atol=1e-3)

    def test_all_reached_gives_the_rows_of_all_pairs_that_are_reached(self):
        # The same homes with every pair listed, less those beyond the cutoff
        args = {"edge_weight": "time", "snap": self.homes, "cutoff": 100}
        everything = ap.od.flat(self.homes, self.homes, INF)
        listed = self.door_to_door(route(self.net, everything, **args), everything)
        listed = listed.filter(np.isfinite(listed["time_gross"]))
        pairs = ap.od.all_reached(self.homes)
        table = self.door_to_door(route(self.net, pairs, **args), pairs)
        self.assertGreater(len(table["time_gross"]), 10_000)
        self.assertLess(len(table["time_gross"]), 140_000)  # of 160,000
        assert_same_table(table, listed)

    def test_the_result_does_not_depend_on_how_many_pairs_are_listed_at_a_time(self):
        everything = ap.od.all_reached(self.homes)
        nodes = route(self.net, everything, edge_weight="time", snap=self.homes, cutoff=60)
        for args in ((self.nodes, self.pairs), (nodes, everything)):
            whole = self.door_to_door(*args)
            for chunk in (1, 1000):
                with mock.patch("aperta.od._CHUNK", chunk):
                    assert_same_table(self.door_to_door(*args), whole)


if __name__ == "__main__":
    unittest.main()
