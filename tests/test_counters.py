"""Tests for `aperta.calibration.snap_counters_to_edges`.

Bearings are in degrees from north (up, 0) clockwise: 90 leads to the right. Most tests use one
straight road, 1 (0, 0) to 2 (100, 0), with an edge for each direction. A counter at (30, 4) is 4
away from both, 30 along the way from 1 and 70 along the way from 2.
"""

import unittest

import networkx as nx
import numpy as np
import pandas as pd
from shapely import LineString

import aperta as ap
from aperta.calibration import snap_counters_to_edges
from aperta.errors import DataError
from tests.towns import layer

CRS = "EPSG:2056"


def network(nodes, edges, crs=CRS, **columns):
    """A network from `{id: (x, y)}` and the edges `(u, v)`."""
    x, y = zip(*nodes.values())
    u, v = zip(*edges) if edges else ((), ())
    return ap.Network.from_arrays(list(nodes), x, y, u, v, crs=crs, edge_columns=columns)


def road(crs=CRS):
    return network({1: (0, 0), 2: (100, 0)}, [(1, 2), (2, 1)], crs)


def counters(places, crs=CRS):
    """Counters from `{id: (x, y, bearing)}`."""
    points = layer({name: place[:2] for name, place in places.items()}, crs)
    return points.assign(bearing_deg=[place[2] for place in places.values()])


class SnapCountersTests(unittest.TestCase):
    def assert_found(self, found, expected):
        """`expected` is `{counter: (edge id, distance, distance along)}`, or None without one."""
        self.assertEqual(list(found.columns), ["u", "v", "key", "distance", "distance_along"])
        self.assertEqual(list(found.index), list(expected))
        edges = [None if pd.isna(u) else f"{u}:{v}:{k}" for u, v, k in found.iloc[:, :3].to_numpy()]
        self.assertEqual(edges, [None if row is None else row[0] for row in expected.values()])
        for i, name in enumerate(["distance", "distance_along"], start=1):
            distances = [np.nan if row is None else row[i] for row in expected.values()]
            np.testing.assert_allclose(found[name].to_numpy(float), distances, rtol=0, atol=1e-9)

    def test_a_counter_gets_the_edge_that_leads_its_way(self):
        places = {"east": (30, 4, 90), "west": (30, 4, 270), "north": (30, 4, 0)}
        found = snap_counters_to_edges(road(), counters(places))
        self.assert_found(
            found, {"east": ("1:2:0", 4, 30), "west": ("2:1:0", 4, 70), "north": None}
        )

    def test_the_tolerance_is_inclusive_and_goes_around_north(self):
        # A one-way street to the north, so that 350 and 10 are both 10 away from its bearing of 0
        net = network({1: (0, 0), 2: (0, 100)}, [(1, 2)])
        bearings = [349, 350, 0, 10, 11, 360, -10, 169, 170, 180, 190, 191]
        stand_at = counters({bearing: (1, 50, bearing) for bearing in bearings})
        for bidirectional, fitting in [
            (False, [350, 0, 10, 360, -10]),
            (True, [350, 0, 10, 360, -10, 170, 180, 190]),
        ]:
            found = snap_counters_to_edges(
                net, stand_at, bearing_tol_deg=10, bidirectional=bidirectional
            )
            with self.subTest(bidirectional=bidirectional):
                self.assertEqual(set(found.dropna().index), set(fitting))

    def test_the_bearing_of_a_street_with_a_bend_is_the_one_beside_the_counter(self):
        # 60 to the right, then 80 up: at 37 degrees from end to end, which neither piece leads at.
        # An undirected graph has one line for both directions, and the network turns it for one.
        graph = nx.MultiGraph(crs=CRS)
        graph.add_nodes_from([(1, {"x": 0, "y": 0}), (2, {"x": 60, "y": 80})])
        graph.add_edge(1, 2, geometry=LineString([(0, 0), (60, 0), (60, 80)]))
        places = {
            "right": (30, -3, 90),
            "left": (30, -3, 270),
            "up": (62, 40, 0),
            "down": (62, 40, 180),
            "end to end": (62, 40, 37),
        }
        found = snap_counters_to_edges(ap.Network.from_networkx(graph), counters(places))
        self.assert_found(
            found,
            {
                "right": ("1:2:0", 3, 30),
                "left": ("2:1:0", 3, 80 + 30),
                "up": ("1:2:0", 2, 60 + 40),
                "down": ("2:1:0", 2, 40),
                "end to end": None,
            },
        )

    def test_nearer_edges_that_lead_elsewhere_or_are_not_eligible_are_passed_over(self):
        # A street that crosses the other two is 2 away from the counter, a lane 5, the main road 10
        ends = {1: (0, 0), 2: (100, 0), 3: (50, -90), 4: (50, 90), 5: (0, 15), 6: (100, 15)}
        net = network(ends, [(1, 2), (3, 4), (5, 6)], highway=["primary", "residential", "service"])
        place = (48, 10, 90)
        self.assert_found(snap_counters_to_edges(net, counters({0: place})), {0: ("5:6:0", 5, 48)})

        # The rule gets the row of the counter and the edges around it with their columns
        stand_at = counters({"a": place, "b": place, "c": place})
        stand_at["class"] = ["primary", "service", "residential"]
        found = snap_counters_to_edges(
            net,
            stand_at,
            eligible_edges=lambda counter, edges: edges[edges["highway"] == counter["class"]],
        )
        self.assert_found(found, {"a": ("1:2:0", 10, 48), "b": ("5:6:0", 5, 48), "c": None})

    def test_max_distance(self):
        places = {"near": (30, 4, 90), "far": (30, 50, 90), "farther": (30, 5000, 90)}
        near, far = ("1:2:0", 4, 30), ("1:2:0", 50, 30)
        for name, arguments, expected in [
            ("50 by default, inclusive", {}, [near, far, None]),
            ("below the nearest", {"max_distance": 3.9}, [None, None, None]),
            ("no limit", {"max_distance": None}, [near, far, ("1:2:0", 5000, 30)]),
            (
                "one per counter, by its id",
                {"max_distance": pd.Series({"farther": 4999, "far": 50, "near": 3.9})},
                [None, far, None],
            ),
        ]:
            with self.subTest(name):
                found = snap_counters_to_edges(road(), counters(places), **arguments)
                self.assert_found(found, dict(zip(places, expected)))

    def test_a_distance_per_counter_finds_large_ids_of_another_integer_type(self):
        # As floats, which pandas makes of two such types to compare them, the two are one number
        cell = 631243922056054783
        stand_at = counters({cell: (30, 4, 90), cell + 1: (30, 4, 90)})
        stand_at.index = stand_at.index.astype("UInt64")
        limits = pd.Series({cell: 4, cell + 1: 3})
        found = snap_counters_to_edges(road(), stand_at, max_distance=limits)
        self.assert_found(found, {cell: ("1:2:0", 4, 30), cell + 1: None})
        with self.assertRaisesRegex(DataError, f"`max_distance`.*{cell + 1}"):
            snap_counters_to_edges(road(), stand_at, max_distance=limits.iloc[:1])

    def test_the_key_tells_parallel_edges_apart(self):
        # The second edge from 1 to 2 goes around: 30 up, 100 to the right and 30 down
        around = LineString([(0, 0), (0, 30), (100, 30), (100, 0)])
        net = network({1: (0, 0), 2: (100, 0)}, [(1, 2), (1, 2)], geometry=[None, around])
        found = snap_counters_to_edges(net, counters({"a": (40, 27, 90), "b": (40, 3, 90)}))
        self.assert_found(found, {"a": ("1:2:1", 3, 30 + 40), "b": ("1:2:0", 3, 40)})

    def test_ids_lead_back_to_the_edges_also_beside_a_counter_without_one(self):
        # As floats, which pandas makes of integers with gaps, the two integer ids are one number
        cell = 631243922056054783
        places = {7: (30, 4, 270), 3: (30, 4, 0), 5: (30, 4, 90)}
        for u, v in [(cell, cell + 1), ("a", "b")]:
            net = network({u: (0, 0), v: (100, 0)}, [(u, v), (v, u)], volume=[10.0, 20.0])
            found = snap_counters_to_edges(net, counters(places))
            with self.subTest(u):
                self.assert_found(
                    found, {7: (f"{v}:{u}:0", 4, 70), 3: None, 5: (f"{u}:{v}:0", 4, 30)}
                )
                volumes = net.edges["volume"].iloc[net.edge_pos(found.dropna())]
                self.assertEqual(volumes.tolist(), [20.0, 10.0])

    def test_a_counter_without_a_bearing_has_no_edge(self):
        places = {"east": (30, 4, 90), "unknown": (30, 4, None)}
        found = snap_counters_to_edges(road(), counters(places))
        self.assert_found(found, {"east": ("1:2:0", 4, 30), "unknown": None})

    def test_a_line_that_repeats_its_last_point_still_has_a_bearing_there(self):
        line = LineString([(0, 0), (100, 0), (100, 0)])
        net = network({1: (0, 0), 2: (100, 0)}, [(1, 2)], geometry=[line])
        found = snap_counters_to_edges(net, counters({"past the end": (103, 4, 90)}))
        self.assert_found(found, {"past the end": ("1:2:0", 5, 100)})

    def test_no_counters_and_no_edges(self):
        self.assert_found(snap_counters_to_edges(road(), counters({})), {})
        net = network({1: (0, 0)}, [])
        self.assert_found(snap_counters_to_edges(net, counters({"a": (0, 0, 90)})), {"a": None})

    def test_input_that_does_not_fit_raises(self):
        places = {"a": (30, 4, 90), "b": (30, 4, 270)}
        good = counters(places)
        for name, arguments, message in [
            ("no bearings", {"counters": good[["geometry"]]}, "`bearing_deg`"),
            ("another column", {"bearing_column": "azimuth"}, "`azimuth`"),
            ("text", {"counters": good.assign(bearing_deg=["E", "W"])}, "`bearing_deg` holds text"),
            ("no geometry", {"counters": pd.DataFrame(good)[["bearing_deg"]]}, "GeoDataFrame"),
            ("repeated ids", {"counters": good.set_axis([1, 1])}, "`counters` repeats ids"),
            # Further layers and limits that do not fit: `test_snap`, with the same checks
            ("another CRS", {"counters": counters(places, "EPSG:21781")}, "`counters` is in EPSG"),
            ("below 0", {"max_distance": -1}, "`max_distance`"),
            ("one below 0", {"max_distance": pd.Series({"a": 5, "b": -1})}, r"`max_dist.*\['b'\]"),
            ("one is missing", {"max_distance": pd.Series({"a": 5.0})}, r"`max_dist.*\['b'\]"),
            ("two for one", {"max_distance": pd.Series([5, 5, 5], list("abb"))}, "repeats ids"),
            ("network in degrees", {"net": road(crs="EPSG:4326")}, "^The network .* in degrees"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                snap_counters_to_edges(**{"net": road(), "counters": good, **arguments})


if __name__ == "__main__":
    unittest.main()
