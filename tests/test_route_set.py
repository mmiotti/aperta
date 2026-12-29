"""Tests for the routing functions that answer row by row: `aperta.routing.route_set` with the
`RouteSet` it returns, and `aperta.routing.one_to_one`.

The hand-worked cases use the toy network of `test_route` (one-way edges, with their times):

    E --1--> A --2--> B --2--> C --1--> D
             A -------5------> C              the direct way is slower than the one over B
             A <----------3----------- D

Nothing leads to E, so E is not eligible. Every other node reaches every other one.
"""

import tracemalloc
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import aperta as ap
from aperta import RouteFeature, _kernel
from aperta.errors import DataError
from aperta.routing import one_to_one, route, route_set
from tests.test_kernel import edge_names, scipy_costs
from tests.test_route import INF, NAN, TIME, by_pair, pairs_of, random_town, toy_network


def trips_of(*pairs, **columns):
    """A table of trips from pairs such as "AD", on an index that is not the row number."""
    orig, dest = zip(*pairs)
    return pd.DataFrame({"orig": orig, "dest": dest, **columns}, index=range(70, 70 + len(orig)))


def each_route(routes):
    """The edges that each route is on; None: no route."""
    split = np.split(routes.edges, routes.offsets[1:-1])
    return [on if found else None for on, found in zip(split, routes.found)]


def streets(net, routes):
    """The edges of each route by their two ends, such as "AB BC"; None: no route."""
    names = edge_names(net)
    return [None if on is None else " ".join(names.iloc[on]) for on in each_route(routes)]


def by_street(net, values):
    """A Series on the index of `net.edges` as `{"AB": value, ...}`."""
    pd.testing.assert_index_equal(values.index, net.edges.index)
    return dict(zip(edge_names(net), values))


def town_trips(net, n_places, rng):
    """The nodes of some places, several at one node and every 50th without one, and 2,000 trips
    between the places."""
    eligible = net.nodes.index[net.nodes["eligible"]]
    nodes = pd.Series(rng.choice(eligible, n_places), 1000 + np.arange(n_places)).astype(float)
    nodes[::50] = NAN
    ends = {end: rng.choice(nodes.index, 2000) for end in ("orig", "dest")}
    return nodes, pd.DataFrame({**ends, "weight": rng.integers(1, 9, 2000) * 1.0})


class RouteTests(unittest.TestCase):
    """The routes of a table of trips and of an OD table."""

    def test_every_trip_has_its_route_in_the_order_of_travel(self):
        # C to A twice, with other origins in between; A to itself takes no edge
        net = toy_network()
        routes = route_set(net, trips_of("CA", "AD", "AB", "CA", "AA"), edge_weight="time")
        self.assertEqual(streets(net, routes), ["CD DA", "AB BC CD", "AB", "CD DA", ""])
        self.assertEqual(routes.offsets.tolist(), [0, 2, 5, 6, 8, 8])
        self.assertIn("5 pairs, 5 of them with a route, over 8 edges", repr(routes))

    def test_every_row_of_an_od_table_has_its_route(self):
        net = toy_network()
        pairs = pairs_of({"C": ["B", "D"], "D": [], "A": ["D", "C", "D"]})
        routes = route_set(net, pairs, edge_weight="time")
        self.assertEqual(streets(net, routes), ["CD DA AB", "CD", "AB BC CD", "AB BC", "AB BC CD"])

    def test_places_have_the_routes_of_their_nodes(self):
        # h1 and h3 share A, s2 and s3 share D; h4 has no node
        net = toy_network()
        homes = pd.Series({"h1": "A", "h2": "C", "h3": "A", "h4": None})
        shops = pd.Series({"s1": "B", "s2": "D", "s3": "D"})
        rows = [("h3", "s3"), ("h2", "s1"), ("h1", "s2"), ("h4", "s1"), ("h3", "s1")]
        expected = ["AB BC CD", "CD DA AB", "AB BC CD", None, "AB"]
        for snap in ({"orig": homes, "dest": shops}, pd.concat([shops, homes])):
            routes = route_set(net, trips_of(*rows), edge_weight="time", snap=snap)
            self.assertEqual(streets(net, routes), expected)
        pairs = pairs_of({"h3": ["s3", "s1"], "h4": ["s1"], "h1": ["s2"]})
        routes = route_set(net, pairs, edge_weight="time", snap=snap)
        self.assertEqual(streets(net, routes), ["AB BC CD", "AB", None, "AB BC CD"])

    def test_a_routed_table_gives_the_route_of_each_of_its_rows(self):
        net, snap = toy_network(), pd.Series({"h1": "A", "h2": "C", "h3": "A", "s": "D"})
        pairs = pairs_of({"h1": ["s"], "h2": ["s"], "h3": ["s"]})
        table = route(net, pairs, edge_weight="time", snap=snap)
        routes = route_set(net, table, edge_weight="time")
        self.assertEqual(streets(net, routes), ["AB BC CD", "CD"])
        with self.assertRaisesRegex(DataError, "takes no `snap`"):
            route_set(net, table, edge_weight="time", snap=snap)
        with self.assertRaisesRegex(DataError, "another network"):
            route_set(net.prune(), table, edge_weight="time")

    def test_a_trip_without_a_way_has_no_route(self):
        # A to C closed on both ways: C is cut off from A, not from D
        net = toy_network(time=TIME | {"BC": INF, "AC": INF})
        routes = route_set(net, trips_of("AC", "CA", "AB", "AA"), edge_weight="time")
        self.assertEqual(streets(net, routes), [None, "CD DA", "AB", ""])
        self.assertEqual(routes.found.tolist(), [False, True, True, True])

    def test_a_trip_without_a_node_or_to_one_that_is_not_eligible_has_no_route(self):
        # Turned around, a way leads from A to E, and A to B is A-D-C-B
        net = toy_network(turned_around=True)
        trips = trips_of("AE", "AB", ("A", None), (None, "B"))
        routes = route_set(net, trips, edge_weight="time")
        self.assertEqual(streets(net, routes), [None, "AD DC CB", None, None])

    def test_ids_and_origins_that_cannot_be_routed_raise(self):
        homes = pd.Series({"h1": "A", "h2": "E"})
        for name, trips, snap, message in [
            ("an origin the network lacks", trips_of("AB", "XB"), None, "'X'"),
            ("a destination the network lacks", trips_of("AB", "AX"), None, "'X'"),
            ("an origin not eligible", trips_of("AB", "EB"), None, "eligible.*'E'"),
            ("a home the snap lacks", trips_of(("h1", "h3")), homes, "'h3'"),
            ("a home at such an origin", trips_of(("h2", "h1")), homes, "eligible.*'E'"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                route_set(toy_network(), trips, edge_weight="time", snap=snap)

    def test_missing_and_negative_weights_raise(self):
        for value in (NAN, -1):
            with self.assertRaisesRegex(DataError, "negative or missing"):
                route_set(toy_network(), trips_of("AB"), edge_weight=[1, 2, value, 1, 1, 1])

    def test_pairs_without_rows_of_their_own_raise(self):
        net = toy_network()
        for pairs in (
            ap.od.all_reached(net.nodes),
            ap.od.flat(net.nodes, net.nodes, 5),
            trips_of("AB").rename(columns={"dest": "destination"}),
            [("A", "B")],
        ):
            with self.assertRaisesRegex(DataError, "`orig` and `dest`.*ODTable"):
                route_set(net, pairs, edge_weight="time")

    def test_a_route_set_does_not_change(self):
        routes = route_set(toy_network(), trips_of("AB"), edge_weight="time")
        for array in (routes.edges, routes.offsets, routes.found):
            with self.assertRaisesRegex(ValueError, "read-only"):
                array[0] = 0

    def test_the_limit_counts_the_edges_of_every_row(self):
        # CD DA, AB BC CD, no route to E, AB, and CD DA again: 8 edges, where the kernel, which
        # searches a repeated trip once, finds 6
        net, trips = toy_network(), trips_of("CA", "AD", "AE", "AB", "CA")
        for limit in (8, None):
            routes = route_set(net, trips, edge_weight="time", max_edges=limit)
            self.assertEqual(len(routes.edges), 8)
        with self.assertRaisesRegex(DataError, r"8 edges.*`max_edges`, now 7\)"):
            route_set(net, trips, edge_weight="time", max_edges=7)

    def test_routes_that_would_fill_the_memory_raise_before_they_are_written(self):
        # Around a ring of 10,000 one-way streets, the routes from a node to all nodes pass
        # 0 + 1 + ... + 9,999 = 49,995,000 edges. From 21 nodes they pass 21 times as many, which
        # is just above the default of a billion, at 4 bytes each
        n = 10_000
        nodes = np.arange(n)
        ring = ap.Network.from_arrays(nodes, nodes, np.zeros(n), nodes, np.roll(nodes, -1))
        trips = pd.DataFrame({"orig": np.repeat(nodes[:21], n), "dest": np.tile(nodes, 21)})
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        with self.assertRaisesRegex(DataError, r"1,049,895,000 edges.*4\.2 GB.*max_edges"):
            route_set(ring, trips, edge_weight=np.ones(n))
        self.assertLess(tracemalloc.get_traced_memory()[1], 1e9)  # at the peak


class AlongRouteTests(unittest.TestCase):
    """`RouteSet.edge_counts` and `RouteSet.sum_over`, by hand:

    A to D over AB, BC, CD; A to B over AB; C to itself over no edge; and no route from A to E.
    """

    def setUp(self):
        self.net = toy_network()
        self.trips = trips_of("AD", "AE", "AB", "CC", weight=[10.0, 100.0, 4.5, 7.0])
        self.routes = route_set(self.net, self.trips, edge_weight="time")

    def test_routes_are_counted_on_every_edge(self):
        counts = {"EA": 0, "AB": 2, "BC": 1, "CD": 1, "AC": 0, "DA": 0}
        self.assertEqual(by_street(self.net, self.routes.edge_counts()), counts)
        volumes = {"EA": 0, "AB": 14.5, "BC": 10, "CD": 10, "AC": 0, "DA": 0}
        for weight in (self.trips["weight"], self.trips["weight"].to_list()):
            self.assertEqual(by_street(self.net, self.routes.edge_counts(weight)), volumes)

    def test_a_value_of_the_edges_is_added_up_along_each_route(self):
        # The stress is 1 on AB, 4 on BC and 2 on CD; without a route, it is missing
        stress = self.net.edges["stress"]
        for values in ("stress", stress, stress.to_numpy()):
            np.testing.assert_array_equal(self.routes.sum_over(values), [7, NAN, 1, 0])
        negative = self.routes.sum_over(-stress)
        np.testing.assert_array_equal(negative, [-7, NAN, -1, 0])

    def test_a_column_is_read_from_the_network_of_the_routes(self):
        # A column replaced after routing is in another network: its values go in themselves
        later = self.net.with_edge_columns(stress=self.net.edges["stress"] * 2)
        np.testing.assert_array_equal(self.routes.sum_over("stress"), [7, NAN, 1, 0])
        np.testing.assert_array_equal(self.routes.sum_over(later.edges["stress"]), [14, NAN, 2, 0])

    def test_values_that_do_not_fit_raise(self):
        stress = self.net.edges["stress"]
        for name, call, message in [
            ("too few weights", lambda: self.routes.edge_counts([1.0, 2.0]), "2 values for 4"),
            ("one weight for all", lambda: self.routes.edge_counts(2.0), "4 pairs, not 2.0"),
            ("weights in words", lambda: self.routes.edge_counts(list("abcd")), "`weight`.*text"),
            ("too few values", lambda: self.routes.sum_over(stress[:-1].to_numpy()), "5 values"),
            ("another order", lambda: self.routes.sum_over(stress.sort_values()), "another index"),
            ("no such column", lambda: self.routes.sum_over("width"), "width"),
            ("a column of words", lambda: self.routes.sum_over("surface"), "`surface`.*text"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                call()


class OneToOneTests(unittest.TestCase):
    def test_every_pair_has_its_row_in_the_order_of_the_inputs(self):
        # C to A twice, with other origins in between; A to E is not eligible
        table = one_to_one(
            toy_network(),
            list("CAACA"),
            list("ADEAA"),
            edge_weight="time",
            features=[RouteFeature("length"), RouteFeature("stress", "max")],
        )
        expected = pd.DataFrame(
            {
                "time_net": [4, 5, NAN, 4, 0],
                "length": [40, 90, NAN, 40, 0],
                "stress_max": [5, 4, NAN, 5, NAN],
            },
            dtype=np.float32,
        )
        pd.testing.assert_frame_equal(table, expected)

    def test_the_inputs_are_paired_by_position_on_the_index_of_the_first(self):
        trips = trips_of("AB", "CD", "AC")
        backwards = trips["dest"].set_axis([72, 71, 70])
        for dest in (backwards, trips["dest"].to_numpy(), pd.Index(trips["dest"])):
            table = one_to_one(toy_network(), trips["orig"], dest, edge_weight="time", out="t")
            pd.testing.assert_series_equal(
                table["t"], pd.Series([2, 1, 4], [70, 71, 72], np.float32, name="t")
            )

    def test_a_missing_node_leaves_the_row_empty_and_a_closed_way_an_infinite_cost(self):
        net = toy_network(time=TIME | {"BC": INF, "AC": INF})
        table = one_to_one(
            net,
            ["A", None, "A", "C"],
            ["C", "B", None, "A"],
            edge_weight="time",
            features=[RouteFeature("length")],
        )
        np.testing.assert_array_equal(table["time_net"], [INF, NAN, NAN, 4])
        np.testing.assert_array_equal(table["length"], [NAN, NAN, NAN, 40])

    def test_node_numbers_that_a_gap_turned_into_floats(self):
        net = ap.Network.from_arrays([7, 8], [0, 1], [0, 0], [7, 8], [8, 7])
        for orig in ([7, NAN, 8], pd.array([7, None, 8], "Int64")):
            table = one_to_one(net, orig, np.array([8, 7, 8]), edge_weight=[4.0, 4.0])
            np.testing.assert_array_equal(table["time_net"], [4, NAN, 0])

    def test_what_cannot_be_routed_raises(self):
        for name, orig, dest, kwargs, message in [
            ("unequal lengths", "AB", "C", {}, "1 values for 2"),
            ("an unknown origin", "AX", "BB", {}, "'X'"),
            ("an unknown destination", "AA", "BX", {}, "'X'"),
            ("an origin not eligible", "AE", "BB", {}, "eligible.*'E'"),
            ("a missing weight", "A", "B", {"edge_weight": [1, 2, NAN, 1, 1, 1]}, "missing"),
            ("a negative weight", "A", "B", {"edge_weight": [1, 2, -1, 1, 1, 1]}, "negative"),
            ("two columns of one name", "A", "B", {"out": "length"}, "same name"),
        ]:
            kwargs = {"edge_weight": "time", "features": [RouteFeature("length")]} | kwargs
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                one_to_one(toy_network(), list(orig), list(dest), **kwargs)

    def test_there_is_one_search_per_distinct_origin(self):
        with mock.patch.object(_kernel, "search", wraps=_kernel.search) as search:
            one_to_one(toy_network(), list("CACAA"), list("ADBBD"), edge_weight="time")
        origins, targets, _ = search.call_args.args[-3:]
        self.assertEqual((search.call_count, len(origins), len(targets)), (1, 2, 4))


def reduced(values, agg, weight=None):
    """What a `RouteFeature` makes of the values along one route, with pandas: there, too, the sum
    of nothing is 0 and the rest is missing."""
    if weight is None:
        return values.agg(agg)
    return (values * weight).sum() / weight.sum() if weight.sum() else NAN


class TownTests(unittest.TestCase):
    """2,000 trips between 300 places of a random town, several of them at one node and some
    without one. Some streets are closed. The others take 0, 1 or 2, so that many ways are equally
    fast and the tie rule decides between them."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(6)
        net = random_town(rng)
        is_open = np.isfinite(net.edges["time"])
        time = np.where(is_open, rng.integers(0, 3, len(is_open)), INF)
        cls.net = net = net.with_edge_columns(time=time)
        cls.nodes, cls.trips = town_trips(net, 300, rng)
        cls.ends = [cls.trips[end].map(cls.nodes) for end in ("orig", "dest")]
        cls.routes = route_set(net, cls.trips, edge_weight="time", snap=cls.nodes)

    def test_each_route_leads_from_origin_to_destination_as_fast_as_scipy_says(self):
        nodes = self.net.nodes.index
        costs = pd.DataFrame(scipy_costs(self.net, None), nodes, nodes)  # from every node
        edges = self.net.edges
        n_missing = 0
        for orig, dest, on in zip(*self.ends, each_route(self.routes)):
            if np.isnan([orig, dest]).any():
                self.assertIsNone(on)
                n_missing += 1
                continue
            cost = costs.loc[orig, dest]
            if on is None:
                self.assertEqual(cost, INF)
                continue
            way = edges.iloc[on]
            self.assertEqual([*way["u"], dest], [orig, *way["v"]])
            self.assertEqual(way["time"].sum(), cost)
        self.assertGreater(n_missing, 20)
        self.assertGreater((~self.routes.found).sum(), n_missing + 5)

    def test_features_equal_the_reductions_over_the_explicit_routes(self):
        # `route_set` and `one_to_one` agree on which trip has no route
        edges, signal = self.net.edges, self.net.nodes["signal"]
        features = [
            *(RouteFeature("stress", agg) for agg in ("sum", "mean", "min", "max")),
            RouteFeature("stress", "mean", weight="time", name="by_time"),
            *(RouteFeature("signal", agg, on="node") for agg in ("sum", "mean", "min", "max")),
        ]
        found = one_to_one(self.net, *self.ends, edge_weight="time", features=features)
        self.assertEqual(np.isfinite(found["time_net"]).tolist(), self.routes.found.tolist())
        expected = {name: [] for name in found}
        for on in each_route(self.routes):
            way = edges.iloc[[] if on is None else on]
            between = signal[way["v"].iloc[:-1]]
            row = [way["time"].sum()]
            for feature in features:
                values = between if feature.on == "node" else way["stress"]
                by_edge = feature.agg == "mean" and feature.on == "edge"
                weight = way[feature.weight] if by_edge else None
                row.append(NAN if on is None else reduced(values, feature.agg, weight))
            for name, value in zip(expected, row):
                expected[name].append(value)
        for name in list(expected)[1:]:
            np.testing.assert_allclose(found[name], expected[name], rtol=1e-6, err_msg=name)
        self.assertGreater(found["by_time"].isna().sum(), found["stress"].isna().sum())

    def test_a_route_is_the_same_in_every_routing_call(self):
        # Also with a cutoff. No two streets are equally long, so another way has another length
        everywhere = ap.od.all_reached(self.net.nodes[self.net.nodes["eligible"]])
        features = [RouteFeature("length"), RouteFeature("stress")]
        args = {"edge_weight": "time", "features": features}
        table = route(self.net, everywhere, cutoff=5, **args)
        self.assertGreater(len(table.dest_pos), 5000)
        routes = route_set(self.net, table, edge_weight="time")
        one_by_one = one_to_one(self.net, *zip(*by_pair(table)), **args)
        np.testing.assert_array_equal(one_by_one["time_net"], table["time_net"])
        for name in ("length", "stress"):
            np.testing.assert_array_equal(one_by_one[name], table[name])
            np.testing.assert_array_equal(routes.sum_over(name).astype(np.float32), table[name])

    def test_edge_counts_add_up_the_trips_of_every_route(self):
        expected = np.zeros(len(self.net.edges))
        for on, weight in zip(each_route(self.routes), self.trips["weight"]):
            expected[[] if on is None else on] += weight
        counts = self.routes.edge_counts(self.trips["weight"])
        np.testing.assert_array_equal(counts, expected)

    def test_results_do_not_depend_on_the_number_of_threads(self):
        def everything(threads):
            args = {"edge_weight": "time", "threads": threads}
            routes = route_set(self.net, self.trips, snap=self.nodes, **args)
            table = one_to_one(self.net, *self.ends, features=[RouteFeature("length")], **args)
            return [routes.edges, routes.offsets, routes.found, table.to_numpy()]

        with mock.patch.object(_kernel, "_parallel", side_effect=AssertionError("many threads")):
            single = everything(1)
        for threads in (None, 3):
            np.testing.assert_equal(everything(threads), single)

    def test_no_trips(self):
        none = self.trips.iloc[:0]
        routes = route_set(self.net, none, edge_weight="time", snap=self.nodes)
        self.assertEqual((len(routes.edges), routes.offsets.tolist()), (0, [0]))
        self.assertEqual(routes.edge_counts(none["weight"]).sum(), 0)
        self.assertEqual(routes.sum_over("length").tolist(), [])
        table = one_to_one(self.net, [], [], edge_weight="time", features=[RouteFeature("one")])
        self.assertEqual((list(table), len(table)), (["time_net", "one"], 0))


if __name__ == "__main__":
    unittest.main()
