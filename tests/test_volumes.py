"""Tests for what `aperta.flows` makes of a sample of trips on a network: the volume of each edge,
the congestion index, and the assignment with feedback.

The hand-worked cases use the toy network of `test_route` (one-way edges, with their times):

    E --1--> A --2--> B --2--> C --1--> D
             A -------5------> C              the direct way is slower than the one over B
             A <----------3----------- D

Nothing leads to E, so E is not eligible.
"""

import unittest
from unittest import mock

import networkx as nx
import numpy as np
import pandas as pd

import aperta as ap
from aperta import _kernel
from aperta.errors import DataError
from aperta.flows import assign, congestion_index, edge_volumes
from aperta.network_processing import get_nested_edge_betweenness
from aperta.routing import route_set
from tests.test_kernel import edge_names
from tests.test_route import INF, NAN, TIME, random_town, three_streets, toy_network
from tests.test_route_set import by_street, town_trips, trips_of


class TownTestCase(unittest.TestCase):
    """2,000 trips between 120 places of a random town, several of them at one node and some
    without one. Some streets are closed, so some trips have no way."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        cls.net = random_town(rng)
        cls.nodes, cls.trips = town_trips(cls.net, 120, rng)


class EdgeVolumeTests(TownTestCase):
    def test_every_edge_of_a_route_carries_the_trips_on_it(self):
        # A to D over AB, BC, CD; A to B over AB; C to A over CD, DA; A to itself over no edge
        net = toy_network()
        trips = trips_of("AD", "CA", "AB", "AA", weight=[10, 4, 2.5, 100])
        volumes = edge_volumes(net, trips, edge_weight="time")
        expected = {"EA": 0, "AB": 12.5, "BC": 10, "CD": 14, "AC": 0, "DA": 4}
        self.assertEqual(by_street(net, volumes), expected)

    def test_a_pair_there_twice_counts_as_one_row_with_both_weights(self):
        net = toy_network()
        twice = trips_of("AD", "CB", "AD", weight=[0.5, 1, 2.25])
        once = trips_of("CB", "AD", weight=[1, 2.75])
        found, expected = (edge_volumes(net, some, edge_weight="time") for some in (twice, once))
        pd.testing.assert_series_equal(found, expected, check_exact=True)
        self.assertEqual(by_street(net, found)["BC"], 2.75)

    def test_places_load_the_routes_of_their_nodes(self):
        # h1 and h3 share A, s2 and s3 share D; h4 has no node
        net = toy_network()
        homes = pd.Series({"h1": "A", "h2": "C", "h3": "A", "h4": None})
        shops = pd.Series({"s2": "D", "s3": "D"})
        rows = [("h1", "s2"), ("h2", "s3"), ("h3", "s3"), ("h4", "s2")]
        trips = trips_of(*rows, weight=[1, 2, 4, 8])
        for snap in ({"orig": homes, "dest": shops}, pd.concat([shops, homes])):
            volumes = edge_volumes(net, trips, edge_weight="time", snap=snap)
            expected = {"EA": 0, "AB": 5, "BC": 5, "CD": 7, "AC": 0, "DA": 0}
            self.assertEqual(by_street(net, volumes), expected)

    def test_a_trip_without_a_way_loads_no_edge(self):
        # A <--> B <--> C. First C to B is closed, then A is cut off
        trips = trips_of("AC", "CA", "BA", "BC", weight=[1, 2, 4, 8])
        for open_edges, expected in [
            (["AB", "BA", "BC", "CB"], {"AB": 1, "BA": 6, "BC": 9, "CB": 2}),
            (["AB", "BA", "BC"], {"AB": 1, "BA": 4, "BC": 9, "CB": 0}),
            (["BC", "CB"], {"AB": 0, "BA": 0, "BC": 8, "CB": 0}),
        ]:
            with self.subTest(open_edges):
                net, time = three_streets(dict.fromkeys(open_edges, 1))
                volumes = edge_volumes(net, trips, edge_weight=time)
                self.assertEqual(by_street(net, volumes), expected)

    def test_trips_that_are_not_searched_load_no_edge(self):
        # Turned around, a way leads from A to E, which is not eligible
        net = toy_network(turned_around=True)
        trips = trips_of("AE", ("A", None), (None, "B"), "AD", weight=[1, 2, 4, 8])
        volumes = edge_volumes(net, trips, edge_weight="time")
        self.assertEqual(by_street(net, volumes), dict.fromkeys(edge_names(net), 0) | {"AD": 8})
        self.assertEqual(edge_volumes(net, trips.iloc[:0], edge_weight="time").tolist(), [0] * 6)

    def test_volumes_go_back_in_as_an_edge_column(self):
        net = toy_network()
        volumes = edge_volumes(net, trips_of("AB", weight=[3]), edge_weight="time")
        column = net.with_edge_columns(volume=volumes).edges["volume"]
        self.assertEqual(by_street(net, column), dict.fromkeys(edge_names(net), 0) | {"AB": 3})

    def test_volumes_equal_the_counts_of_the_explicit_routes(self):
        # Also where the open streets take 0, 1 or 2, so that many ways are equally fast
        rng, is_open = np.random.default_rng(1), np.isfinite(self.net.edges["time"])
        tied = np.where(is_open, rng.integers(0, 3, len(is_open)), INF)
        for time in ("time", tied):
            args = {"edge_weight": time, "snap": self.nodes}
            routes = route_set(self.net, self.trips, **args)
            self.assertGreater((~routes.found).sum(), 50)
            pd.testing.assert_series_equal(
                edge_volumes(self.net, self.trips, **args),
                routes.edge_counts(self.trips["weight"]),
                check_exact=True,
            )

    def test_volumes_equal_the_edge_counts_of_0_4(self):
        # Of trips between nodes, which 0.4 takes one by one; a closed street is no edge there
        ends = self.trips[["orig", "dest"]].map(self.nodes.get).dropna().astype(int)
        edges = self.net.edges
        graph = nx.from_pandas_edgelist(
            edges[np.isfinite(edges["time"])],
            "u",
            "v",
            edge_attr=True,
            edge_key="key",
            create_using=nx.MultiDiGraph,
        )
        sample = ends.groupby("orig")["dest"].apply(list).to_dict()
        old = get_nested_edge_betweenness(graph, sample, "time")
        volumes = edge_volumes(self.net, ends.assign(weight=1), edge_weight="time")
        found = dict(zip(edges[["u", "v", "key"]].itertuples(index=False, name=None), volumes))
        self.assertGreater(len(old), 500)
        self.assertEqual({edge: n for edge, n in found.items() if n > 0}, old.to_dict())

    def test_volumes_do_not_depend_on_the_number_of_threads(self):
        def volumes(trips, threads):
            args = {"edge_weight": "time", "snap": self.nodes, "threads": threads}
            return edge_volumes(self.net, trips, **args)

        parts = self.trips.assign(weight=self.trips["weight"] / 7)
        for threads in (None, 3):
            # Whole trips to the last bit, parts of trips within rounding
            whole = volumes(self.trips, threads)
            pd.testing.assert_series_equal(whole, volumes(self.trips, 1), check_exact=True)
            np.testing.assert_allclose(volumes(parts, threads), volumes(parts, 1), rtol=1e-12)

    def test_trips_that_cannot_be_loaded_raise(self):
        net, trips = toy_network(), trips_of("AB", "CD", weight=[1, 2])
        for name, some, message in [
            ("no weights", trips[["orig", "dest"]], "`trips`.*`weight`"),
            ("an ODTable", ap.ODTable.from_arrays(["A"], ["B"], [0, 1], [0]), "`trips`.*`weight`"),
            ("a missing weight", trips.assign(weight=[1, NAN]), "`trips.*weight.*'C'"),
            ("a negative weight", trips.assign(weight=[-1, 1]), "`trips.*weight.*'A'"),
            ("an unknown node", trips.replace("D", "X"), "'X'"),
            ("an origin not eligible", trips.replace("C", "E"), "eligible.*'E'"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                edge_volumes(net, some, edge_weight="time")
        with self.assertRaisesRegex(DataError, "`edge_weight` is negative or missing"):
            edge_volumes(toy_network(TIME | {"AB": NAN}), trips, edge_weight="time")


class CongestionIndexTests(unittest.TestCase):
    VOLUMES = pd.Series([0, 500, 1000, 3000, 9000])
    CAPACITY = pd.Series([1000, 1000, 1000, 1000, INF])

    def test_the_volume_over_the_capacity_is_raised_to_a_power(self):
        # Volume over capacity is 0, 0.5, 1, 3 and, without a limit to the capacity, 0
        for beta, expected in [(1, [0, 0.5, 1, 3, 0]), (2, [0, 0.25, 1, 9, 0])]:
            index = congestion_index(self.VOLUMES, self.CAPACITY, beta=beta)
            np.testing.assert_allclose(index, expected, rtol=1e-12)

    def test_the_cap_comes_before_the_power(self):
        for max_vc, expected in [(2, [0, 0.25, 1, 4, 0]), (0.5, [0, 0.25, 0.25, 0.25, 0])]:
            index = congestion_index(self.VOLUMES, self.CAPACITY, beta=2, max_vc=max_vc)
            np.testing.assert_allclose(index, expected, rtol=1e-12)

    def test_the_result_is_on_the_index_of_the_edges(self):
        # From two columns of the network, from an array and one of them, and of some edges only
        net = toy_network().with_edge_columns(capacity=[1.0, 2, 4, 5, 8, 10])
        capacity = net.edges["capacity"]
        for volumes in (pd.Series(np.full(6, 2.0)), np.full(6, 2.0)):
            index = congestion_index(volumes, capacity, beta=1)
            pd.testing.assert_series_equal(index, 2 / capacity, check_names=False, check_exact=True)
            self.assertIn("vc", net.with_edge_columns(vc=index).edges)
        some = capacity.iloc[[4, 1]]
        index = congestion_index(pd.Series(2.0, some.index), some, beta=1)
        pd.testing.assert_series_equal(index, 2 / some, check_names=False, check_exact=True)

    def test_what_has_no_index_raises(self):
        volumes, capacity = self.VOLUMES, self.CAPACITY
        for name, args, kwargs, message in [
            ("another number of edges", (volumes[:4], capacity), {}, "4 values.*5 values"),
            ("another order", (volumes[::-1], capacity), {}, "same index"),
            ("a negative volume", (volumes - 1, capacity), {}, "`volumes`.*1 value"),
            ("a missing volume", (volumes.replace(0, NAN), capacity), {}, "`volumes`.*1 value"),
            ("no capacity", (volumes, capacity.replace(INF, 0)), {}, r"`capacity`.*1 .*\[4\]"),
            ("a missing capacity", (volumes, capacity.replace(INF, NAN)), {}, "`capacity`.*1 "),
            ("a negative capacity", (volumes, -capacity), {}, "`capacity`.*5 "),
            ("a power of 0", (volumes, capacity), {"beta": 0}, "`beta`"),
            ("a missing power", (volumes, capacity), {"beta": NAN}, "`beta`"),
            ("a cap of 0", (volumes, capacity), {"max_vc": 0}, "`max_vc`"),
            ("a missing cap", (volumes, capacity), {"max_vc": NAN}, "`max_vc`"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                congestion_index(*args, **{"beta": 2} | kwargs)


class TwoRoutesTests(unittest.TestCase):
    """Ten trips from A to B, where two streets lead, and one street back. The first takes 1, and
    1 more for each trip on it; the second always takes 2. By hand:

        pass  times     volumes of the pass  their mean
        0     1, 2      10, 0                10, 0
        1     11, 2     0, 10                5, 5
        2     6, 2      0, 10                10/3, 20/3
    """

    def setUp(self):
        self.net = ap.Network.from_arrays(
            *(list("AB"), [0, 1], [0, 0], list("AAB"), list("BBA")),
            edge_columns={"time": [1.0, 2.0, 1.0], "per_trip": [1.0, 0.0, 0.0]},
        )
        self.edges = self.net.edges
        self.trips = trips_of("AB", "AB", weight=[4, 6])
        self.seen = []

    def in_order(self, values):
        """The values of the first street, the second and the way back."""
        pd.testing.assert_index_equal(values.index, self.edges.index)
        return values[self.edges.sort_values(["u", "v", "key"]).index].tolist()

    def under_load(self, volumes):
        self.seen.append(self.in_order(volumes))
        return self.edges["time"] + self.edges["per_trip"] * volumes

    def assign(self, iterations, time="time", update=None):
        update = update or self.under_load
        return assign(self.net, self.trips, edge_weight=time, update=update, iterations=iterations)

    def test_each_pass_goes_by_the_mean_volumes_of_those_before_it(self):
        volumes, time = self.assign(2)
        np.testing.assert_allclose(self.in_order(volumes), [10 / 3, 20 / 3, 0], rtol=1e-12)
        np.testing.assert_allclose(self.seen[:2], [[10, 0, 0], [5, 5, 0]], rtol=1e-12)
        # The times that belong to these volumes, not those that the last pass went by
        np.testing.assert_allclose(self.in_order(time), [1 + 10 / 3, 2, 1], rtol=1e-12)
        self.assertEqual(len(self.seen), 3)

    def test_without_iterations_there_is_one_pass_on_the_starting_weights(self):
        volumes, time = self.assign(0)
        self.assertEqual(self.in_order(volumes), [10, 0, 0])
        self.assertEqual(self.in_order(time), [11, 2, 1])

    def test_a_closed_street_stays_closed_whatever_the_update_returns(self):
        is_second = self.edges["time"] == 2
        closed = self.edges["time"].mask(is_second, INF)  # all trips stay on the first street
        for on_closed in (0.1, INF, NAN, -1):
            for iterations in (0, 3):
                with self.subTest(on_closed=on_closed, iterations=iterations):
                    self.seen = []
                    volumes, time = self.assign(
                        iterations, closed, lambda v: self.under_load(v).mask(is_second, on_closed)
                    )
                    self.assertEqual(self.seen, [[10, 0, 0]] * (iterations + 1))
                    self.assertEqual(self.in_order(volumes), [10, 0, 0])
                    self.assertEqual(self.in_order(time), [11, INF, 1])

    def test_with_many_passes_both_streets_take_equally_long(self):
        # The equilibrium: one trip on the first street, which then takes 2 as well. The last of
        # 200 passes moves the mean by a twentieth of a trip at most
        volumes, time = self.assign(199)
        np.testing.assert_allclose(self.in_order(volumes), [1, 9, 0], rtol=0, atol=0.051)
        np.testing.assert_allclose(self.in_order(time), [2, 2, 1], rtol=0, atol=0.051)

    def test_what_the_update_does_to_its_volumes_changes_nothing(self):
        def update(volumes):
            time = self.under_load(volumes)
            volumes *= 0
            return time

        expected = self.assign(2)
        for found, one in zip(self.assign(2, update=update), expected):
            pd.testing.assert_series_equal(found, one, check_exact=True)

    def test_the_weights_that_the_update_returns_are_not_written_to(self):
        fixed = np.ones(3)
        self.assign(1, self.edges["time"].replace(2, INF), lambda volumes: fixed)
        self.assertEqual(fixed.tolist(), [1, 1, 1])

    def test_what_cannot_be_assigned_raises(self):
        for name, iterations, update, message in [
            ("less than no iterations", -1, None, "`iterations`"),
            ("half an iteration", 0.5, None, "`iterations`"),
            ("a missing weight", 1, lambda v: [NAN, 1, 1], r"`update\(.*missing.*1 edges"),
            ("a negative weight", 0, lambda v: v - 1, r"`update\(.*negative.*2 edges"),
            ("too few weights", 1, lambda v: [1, 1], r"`update\(.*2 values for 3 edges"),
            ("nothing returned", 1, lambda v: None, r"`update\(.*3 edges, not None"),
            ("one number", 1, lambda v: 1.5, r"`update\(.*3 edges, not 1.5"),
            ("the name of a column", 1, lambda v: "time", r"`update\(.*3 edges, not 'time'"),
            ("another order", 1, lambda v: v[::-1], r"`update\(.*another index"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                self.assign(iterations, update=update)


class AssignTests(TownTestCase):
    """The town, where every street gets slower with the trips on it."""

    def under_load(self, volumes):
        # Finite on every edge, those that are closed at the start included
        vc = congestion_index(volumes, np.full(len(volumes), 200), beta=2, max_vc=2)
        return self.net.edges["time"].replace(INF, 5) * (1 + vc)

    def assign(self, iterations, update=None, **kwargs):
        args = {"edge_weight": "time", "snap": self.nodes, "update": update or self.under_load}
        return assign(self.net, self.trips, iterations=iterations, **args | kwargs)

    def test_volumes_are_the_mean_over_the_explicit_routes_of_each_pass(self):
        is_closed = np.isinf(self.net.edges["time"])
        time, passes = self.net.edges["time"], []
        for iterations in range(4):
            routes = route_set(self.net, self.trips, edge_weight=time, snap=self.nodes)
            passes.append(routes.edge_counts(self.trips["weight"]))
            mean = pd.Series(np.mean(passes, axis=0))
            time = self.under_load(mean).mask(is_closed, INF)
            volumes, weights = self.assign(iterations)
            np.testing.assert_allclose(volumes, mean, rtol=1e-9)
            np.testing.assert_allclose(weights, time, rtol=1e-9)
            self.assertEqual(volumes[is_closed].max(), 0)
            if iterations:  # the trips do take other routes
                self.assertGreater((passes[-1] != passes[-2]).mean(), 0.3)

    def test_an_update_that_changes_nothing_gives_the_volumes_of_one_pass(self):
        once = edge_volumes(self.net, self.trips, edge_weight="time", snap=self.nodes)
        for iterations in (0, 3):
            volumes, time = self.assign(iterations, lambda v: self.net.edges["time"])
            pd.testing.assert_series_equal(volumes, once, check_exact=True)
            self.assertEqual(time.tolist(), self.net.edges["time"].tolist())

    def test_an_edge_that_the_update_closes_is_closed_for_that_pass(self):
        # On the way out all streets are open, in the pass after it none: half of the volumes
        volumes, time = self.assign(1, lambda v: np.full(len(v), INF))
        once = edge_volumes(self.net, self.trips, edge_weight="time", snap=self.nodes)
        np.testing.assert_allclose(volumes, once / 2, rtol=1e-12)
        self.assertTrue(np.isinf(time).all())

    def test_whole_trips_give_the_same_result_on_any_number_of_threads(self):
        with mock.patch.object(_kernel, "_parallel", side_effect=AssertionError("many threads")):
            single = self.assign(2, threads=1)
        for threads in (None, 3):
            for found, expected in zip(self.assign(2, threads=threads), single):
                pd.testing.assert_series_equal(found, expected, check_exact=True)


if __name__ == "__main__":
    unittest.main()
