"""Tests for `aperta.snap`. The comparison with 0.4 is in `test_old_against_new`.

Most use the toy network of `towns`. Its nodes lie on a line, 1 apart, and E is not eligible:

    A(0, 0)   B(1, 0)   C(2, 0)   D(3, 0)   [E(4, 0)]
"""

import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import aperta as ap
from aperta.errors import DataError
from aperta.snap import to_nodes
from tests.towns import by_pair, layer, three_streets, toy_network

# The nearest node of `far` is E, and the nearest eligible one D: 3 to the side and 4 up
POINTS = layer({"above B": (1, 2), "beside D": (2.75, 0), "far": (6, 4)}, crs=None)


def snap_of(points, nodes, distances):
    """What `to_nodes` should return for some points."""
    return pd.DataFrame({"node_id": nodes, "distance": distances}, index=points.index)


class ToNodesTests(unittest.TestCase):
    def test_gives_the_nearest_eligible_node_and_its_distance(self):
        snap = to_nodes(toy_network(), POINTS)
        pd.testing.assert_frame_equal(snap, snap_of(POINTS, ["B", "D", "D"], [2, 0.25, 5.0]))

    def test_a_point_beyond_the_cap_has_no_node(self):
        for cap, nodes, distances in [
            (5, ["B", "D", "D"], [2, 0.25, 5.0]),  # as far as the cap is not beyond it
            (4.99, ["B", "D", None], [2, 0.25, None]),
            (0.25, [None, "D", None], [None, 0.25, None]),
        ]:
            with self.subTest(cap):
                snap = to_nodes(toy_network(), POINTS, max_distance=cap)
                pd.testing.assert_frame_equal(snap, snap_of(POINTS, nodes, distances))

    def test_integer_ids_stay_what_they_are_beside_a_point_without_a_node(self):
        # As floats, which pandas makes of integers with gaps, the two ids are one number
        cell = 631243922056054783
        u, v = [cell, cell + 1], [cell + 1, cell]
        net = ap.Network.from_arrays(u, [0, 9], [0, 0], u, v, edge_columns={"time": [7, 7]})
        points = layer({1: (0, 1), 2: (9, 1), 3: (50, 0)}, crs=None)
        snap = to_nodes(net, points, max_distance=10)
        self.assertEqual(snap["node_id"].dropna().to_dict(), {1: cell, 2: cell + 1})
        self.assertEqual(snap["node_id"].isna().tolist(), [False, False, True])
        pairs = ap.od.flat(points, points, 100, include_self=False)
        table = ap.routing.route(net, pairs, edge_weight="time", snap=snap)
        self.assertEqual(by_pair(table), {(cell, cell + 1): 7, (cell + 1, cell): 7})

    def test_eligible_takes_the_place_of_the_column_of_the_network(self):
        # With B -> C closed, C can no longer be reached
        net, time = three_streets({"AB": 1, "BA": 1, "CB": 1})
        points = layer({"above C": (2, 1)}, crs=None)
        open_nodes = ap.network.eligible_nodes(net, edge_weight=time)
        for eligible, node, distance in [(None, "C", 1), (open_nodes, "B", 2**0.5)]:
            snap = to_nodes(net, points, eligible=eligible)
            pd.testing.assert_frame_equal(snap, snap_of(points, [node], [float(distance)]))
        # A column of the nodes; it can allow nodes that the network's own does not
        net = toy_network()
        snap = to_nodes(net, POINTS, eligible=net.nodes["signal"] != 8)  # all but D
        pd.testing.assert_frame_equal(snap, snap_of(POINTS, ["B", "C", "E"], [2, 0.75, 20**0.5]))

    def test_an_area_counts_from_its_centroid(self):
        # B, C, D and E lie in it, and D is the nearest to its middle at (2.75, 0)
        area = gpd.GeoSeries([shapely.box(0.5, -1, 5, 1)], index=["area"])
        snap = to_nodes(toy_network(), area)
        pd.testing.assert_frame_equal(snap, snap_of(area, ["D"], [0.25]))

    def test_input_that_does_not_fit_raises(self):
        net = toy_network()
        nodes = net.nodes
        shuffled = nodes["eligible"].iloc[::-1]
        for name, arguments, message in [
            ("ids of nodes", {"eligible": list("ABCDE")}, "one True or False"),
            ("numbers", {"eligible": nodes["signal"]}, "one True or False"),
            ("gaps", {"eligible": [True, None, True, True, True]}, "one True or False"),
            ("two columns", {"eligible": np.ones((5, 2), bool)}, "one True or False"),
            ("too few", {"eligible": [True] * 4}, "4 values for 5 nodes"),
            ("another order", {"eligible": shuffled}, "another index"),
            ("no node", {"eligible": [False] * 5}, "no node"),
            ("below 0", {"max_distance": -1}, "`max_distance`"),
            ("no number", {"max_distance": np.nan}, "`max_distance`"),
            ("text", {"max_distance": "5"}, "`max_distance`"),
            ("a boolean", {"max_distance": True}, "`max_distance`"),
            # Further layers that do not fit: `test_od`, with the same check
            ("a table", {"points": nodes[["signal"]]}, "GeoDataFrame or a GeoSeries"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                to_nodes(net, **{"points": POINTS, **arguments})

    def test_points_in_another_coordinate_system_than_the_network_raise(self):
        in_bern = ap.Network.from_arrays([1], [2.6e6], [1.2e6], [], [], crs="EPSG:2056")
        for points, message in [
            (layer({"p": (6e5, 2e5)}, crs="EPSG:21781"), "EPSG:21781 and the network in EPSG:2056"),
            (layer({"p": (2.6e6, 1.2e6)}, crs=None), "no CRS and the network in EPSG:2056"),
            (layer({"p": (7.4, 46.9)}, crs="EPSG:4326"), "in degrees"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                to_nodes(in_bern, points)
        with self.assertRaisesRegex(DataError, "EPSG:2056 and the network in no CRS"):
            to_nodes(toy_network(), layer({"p": (0, 0)}))

    def test_a_network_in_degrees_is_named_as_the_cause(self):
        # Also where the points are in degrees: projecting them would not help
        net = ap.Network.from_arrays([1], [7.4], [46.9], [], [], crs="EPSG:4326")
        for crs in ("EPSG:2056", "EPSG:4326"):
            with self.subTest(crs), self.assertRaisesRegex(DataError, "^The network .* in degrees"):
                to_nodes(net, layer({"p": (7.4, 46.9)}, crs=crs))


class RoutingWithASnapTests(unittest.TestCase):
    """A table of `to_nodes` goes as it is where a snap is wanted. In the toy network, A to D takes
    5 by B and C, and A to C takes 4 by B. At a speed of 1, a distance is the time to the node."""

    def test_from_door_to_door(self):
        net = toy_network()
        homes = layer({"home": (0, 3), "hut": (0, 90)}, crs=None)  # 3 from A; too far from it
        shops = layer({"shop": (6, 4), "kiosk": (2, 1)}, crs=None)  # 5 from D, 1 from C
        snap = {
            "orig": to_nodes(net, homes, max_distance=10),
            "dest": to_nodes(net, shops, max_distance=10),
        }
        pairs = ap.od.flat(homes, shops, 1000)
        table = ap.routing.route(net, pairs, edge_weight="time", snap=snap)
        self.assertEqual(by_pair(table), {("A", "D"): 5, ("A", "C"): 4})
        overheads = {f"{end}_overhead": nodes["distance"] for end, nodes in snap.items()}
        costs = ap.costs.door_to_door(table, pairs, "time_net", access=snap, **overheads)
        np.testing.assert_equal(
            by_pair(costs, "time_gross"),
            {
                ("home", "shop"): 3 + 5 + 5,
                ("home", "kiosk"): 3 + 4 + 1,
                ("hut", "shop"): np.nan,
                ("hut", "kiosk"): np.nan,
            },
        )


if __name__ == "__main__":
    unittest.main()
