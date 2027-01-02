"""The functions of 0.5 against those of 0.4 that they replace, side by side on random towns.

The only tests of the 0.5 code that import 0.4 functions, so that both can be deleted together.
"""

import unittest

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import chisquare

import aperta as ap
from aperta import RouteFeature
from aperta.calibration import apply_edge_durations, calibrate_edge_weights, edge_weights
from aperta.costs import door_to_door
from aperta.flows import edge_volumes, move_destinations, sample_destinations
from aperta.network_processing import aggregate_nodes_to_edges, get_nested_edge_betweenness
from aperta.network_snap import snap_to_network_nodes
from aperta.od_pairs import TieredODNodePairs, get_pairs, reindex_by_geo_unit
from aperta.overhead import add_geo_overheads
from aperta.routing import (
    NodeAggregation,
    PathAggregation,
    route,
    shortest_path_metrics_one_to_one,
    tiered_path_aggregate,
    tiered_path_costs,
)
from aperta.traffic_flows import _bin_adjusted_scores
from tests.towns import (
    NAN,
    TRUTH,
    by_pair,
    edge_ids,
    layer,
    random_town,
    town_homes,
    town_legs,
    town_trips,
)


def old_by_pair(pairs, values):
    """What `by_pair` gives, of a table of 0.4 and the pairs it belongs to."""
    return {
        (orig, dest): value
        for orig, dests in pairs.cells_to_cells.items()
        for dest, value in zip(dests, values.cells_to_cells[orig])
    }


class RouteTests(unittest.TestCase):
    """`od.flat` and `route` against the pairs and the routing functions of 0.4: 200 cells, each at
    a node of its own, and the cells within 500 m of each."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        net = random_town(rng)
        cls.net = net.with_edge_columns(one=np.ones(len(net.edges)))
        nodes = net.nodes
        some = nodes[nodes["eligible"]].sample(200, random_state=3)
        points = some.geometry.translate(*rng.uniform(-40, 40, 2)).set_axis(range(1000, 1200))
        cls.cells = gpd.GeoDataFrame({"node_id": some.index}, geometry=points, index=points.index)
        cls.graph = cls.net.to_networkx()
        cls.old_pairs = get_pairs(cls.cells, r_cells=500)
        cls.pairs = ap.od.flat(cls.cells, cls.cells, 500)

    def assert_same(self, table, column, old):
        """Compares a column with a table of 0.4 that belongs to `old_pairs`."""
        found, expected = by_pair(table, column), old_by_pair(self.old_pairs, old)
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


class NetworkxTests(unittest.TestCase):
    """`route` on `Network.from_networkx(graph)` against the routing of 0.4 on the graph itself."""

    def test_costs_on_a_directed_and_on_an_undirected_graph(self):
        town = random_town(np.random.default_rng(6))
        directed = town.to_networkx()
        # Each of its edges leads both ways, so there are up to four between two crossings
        undirected = nx.MultiGraph()
        undirected.add_nodes_from(directed.nodes(data=True))
        undirected.add_edges_from(directed.edges(data=True))
        reached = []
        for graph in (directed, undirected):
            net = ap.Network.from_networkx(graph)
            nodes = net.nodes
            some = nodes[nodes["eligible"]].sample(150, random_state=6)
            old_pairs = get_pairs(some.assign(node_id=some.index), r_cells=600)
            old = old_by_pair(old_pairs, tiered_path_costs(graph, old_pairs, "time"))
            found = by_pair(route(net, ap.od.flat(some, some, 600), edge_weight="time"))
            self.assertGreater(len(old), 4000)
            self.assertEqual(set(found), set(old))
            np.testing.assert_allclose([found[pair] for pair in old], list(old.values()), rtol=1e-6)
            reached.append(np.isfinite(list(old.values())).mean())
        self.assertGreater(len(net.edges), 1.9 * len(town.edges))
        self.assertGreater(min(reached), 0.5)


class SnapTests(unittest.TestCase):
    """`snap.to_nodes` against the snap of 0.4: 1,000 points in and around a town, of which some
    have a node nearest to them that is not eligible."""

    def test_nodes_and_distances_equal_those_of_0_4(self):
        rng = np.random.default_rng(7)
        net = random_town(rng)
        points = layer(dict(enumerate(rng.uniform(-300, 2000, (1000, 2)), 5000)))
        nodes = net.nodes
        eligible = set(nodes.index[nodes["eligible"]])
        graph = net.to_networkx()
        for cap in (None, 60):
            with self.subTest(cap):
                found = ap.snap.to_nodes(net, points, max_distance=cap)
                ids, distances = snap_to_network_nodes(
                    points, graph, max_distance=cap, eligible_node_ids=eligible
                )
                pd.testing.assert_index_equal(found.index, ids.index)
                np.testing.assert_array_equal(found["node_id"].astype(float), ids.astype(float))
                np.testing.assert_allclose(found["distance"], distances, rtol=1e-9)
        self.assertTrue(200 < ids.notna().sum() < 800)
        anywhere, _ = snap_to_network_nodes(points, graph)
        self.assertGreater((~anywhere.isin(eligible)).sum(), 5)


class NodesToEdgesTests(unittest.TestCase):
    """`prep.nodes_to_edges` against the function of 0.4, on values of which a fifth is missing."""

    def test_values_equal_those_of_0_4(self):
        rng = np.random.default_rng(8)
        net = random_town(rng)
        nodes = pd.DataFrame(rng.normal(size=(len(net.nodes), 2)), net.nodes.index, ["a", "b"])
        nodes = nodes.where(rng.random(nodes.shape) > 0.2)
        net = net.with_node_columns(nodes)
        for how in ("mean", "sum", "min", "max"):
            with self.subTest(how):
                old = aggregate_nodes_to_edges(
                    nodes, ["a", "b"], net.to_networkx(), aggregator=how
                ).loc[edge_ids(net)]
                found = ap.prep.nodes_to_edges(net, ["a", "b"], how=how)
                self.assertEqual(list(found), list(old))
                np.testing.assert_allclose(found, old, rtol=1e-12)


class EdgeTimeTests(unittest.TestCase):
    """`FitResult.apply` against `apply_edge_durations`, on a town with streets at every speed."""

    def test_times_equal_those_of_0_4(self):
        rng = np.random.default_rng(10)
        net = random_town(rng)
        net = net.with_edge_columns(lights=rng.integers(0, 3, len(net.edges)))
        multipliers, additives = {"stress": 0.4}, {"lights": 5.0, "length": -0.03}
        rows = [
            ("time", "baseline", 1.1),
            *((term, "multiplier", coef) for term, coef in multipliers.items()),
            *((term, "additive", coef) for term, coef in additives.items()),
            ("min_speed_kph", "setting", 12.0),
            ("max_speed_kph", "setting", 50.0),
        ]
        table = pd.DataFrame(rows, columns=["term", "kind", "coef"])
        fit = ap.FitResult.from_coefficients(table.assign(model="edge_weights", profile="", p=NAN))
        graph = net.to_networkx()
        apply_edge_durations(
            graph,
            multiplier_features=multipliers,
            additive_route_features=additives,
            alpha=1.1,
            baseline_duration_attr="time",
            min_speed_kph=12.0,
            max_speed_kph=50.0,
        )
        old = np.array([graph.edges[edge]["duration"] for edge in edge_ids(net)])
        found = fit.apply(net).to_numpy()
        # A closed street stays closed; 0.4 opens it, at the lowest speed
        closed = np.isinf(net.edges["time"])
        np.testing.assert_array_equal(np.isinf(found), closed)
        np.testing.assert_allclose(found[~closed], old[~closed], rtol=1e-12)
        speed = (net.edges["length"] / old * 3.6)[~closed]
        for limit in (12, 50):
            limited = np.isclose(speed, limit, rtol=1e-12, atol=0)
            self.assertTrue(20 < limited.sum() < len(speed) / 2)


class EdgeWeightFitTests(unittest.TestCase):
    """`calibration.edge_weights` against `calibrate_edge_weights`, on 600 legs in a town."""

    def test_the_set_that_0_4_returns_is_among_the_fits(self):
        net, legs = town_legs(13)
        net = net.with_edge_columns(speed_kph=net.edges["length"] / net.edges["time"] * 3.6)
        graph = net.to_networkx()
        closed = [e for e in graph.edges(keys=True, data="time") if np.isinf(e[3])]
        graph.remove_edges_from(closed)
        open_nodes = ap.network.eligible_nodes(net, edge_weight="time")
        speeds = {"min_speed_kph": 2, "max_speed_kph": 150}  # wider than those of the baseline
        new = edge_weights(
            net,
            legs,
            baseline="time",
            multiplier_features=["stress"],
            additive_features=["signal"],
            start={"stress": 0.1, "signal": 30.0},
            iterations=4,
            r2_tolerance=None,
            **speeds,
        )
        fits = new.diagnostics[[*TRUTH]].filter(like="fit", axis=0)
        returned = []
        for n in (1, 2, 3):
            old = calibrate_edge_weights(
                graph,
                legs,
                multiplier_features={"stress": 0.1},
                additive_route_features={"signal": 30.0},
                additive_endpoint_features={"snap_dist": 0.0},
                n_iterations=n,
                r2_tolerance=-np.inf,
                max_dist_to_line_ratio=0,
                eligible_node_ids=net.nodes.index[open_nodes],
                **speeds,
            )
            # Rounded by 0.4, and with the terms in the same order
            same = np.isclose(fits, old.coefficients["coef"], rtol=0, atol=6e-4).all(axis=1)
            returned.append(list(fits.index[same]))
        # It makes one fit more than it is asked for, and returns that one
        self.assertEqual(returned, [["fit 2"], ["fit 3"], ["fit 4"]])


class DoorToDoorTests(unittest.TestCase):
    """`door_to_door` against the reindexing and the overheads of 0.4: 400 homes, several of them
    at one node and some without one, and the homes within 400 m of each."""

    def test_equal_to_the_functions_of_0_4(self):
        net, homes = town_homes(5)
        pairs = ap.od.flat(homes, homes, 400)
        nodes = route(net, pairs, edge_weight="time", snap=homes)
        dests = np.split(nodes.dest_ids[nodes.dest_pos], nodes.offsets[1:-1])
        node_pairs = TieredODNodePairs(cells_to_cells=dict(zip(nodes.orig_ids, dests)))
        old_pairs, old_costs = reindex_by_geo_unit(
            node_pairs,
            tiered_path_costs(net.to_networkx(), node_pairs, "time"),
            homes,
            cell_node_column="node_id",
        )
        old = add_geo_overheads(
            old_costs, old_pairs, origin_cell=homes["to_leave"], dest_cell=homes["to_arrive"]
        )
        table = door_to_door(
            nodes,
            pairs,
            "time_net",
            access=homes,
            orig_overhead=homes["to_leave"],
            dest_overhead=homes["to_arrive"],
        )
        found, expected = by_pair(table, "time_gross"), old_by_pair(old_pairs, old)
        # 0.4 leaves out the homes without a node. It also lists each home at a node that a pair
        # needs, which `door_to_door` does not
        without = set(homes.index[homes["node_id"].isna()])
        missing = {pair for pair, cost in found.items() if np.isnan(cost)}
        self.assertEqual(missing, {pair for pair in found if without & set(pair)})
        both = [pair for pair in found if pair not in missing]
        self.assertGreater(len(both), 5000)
        self.assertGreater(len(expected), len(both))
        costs = np.array([found[pair] for pair in both])
        self.assertTrue(np.isinf(costs).any() and np.isfinite(costs).any())
        # Costs up to about 1,000, of which some are near 0: 0.4 adds them up as float32
        np.testing.assert_allclose(costs, [expected[pair] for pair in both], rtol=0, atol=1e-3)


class FlowTests(unittest.TestCase):
    """The destinations of 50,000 trips from A to 60 places, against the probabilities that 0.4
    gives them. What is drawn may differ from these by chance: see `test_flows`."""

    N = 50_000

    @staticmethod
    def from_a(costs):
        """The costs from A to the 60 places as a table."""
        return ap.ODTable.from_arrays(["A"], range(60), [0, 60], range(60), {"time": costs})

    def sample(self, table, weight, **demand):
        """The trips from A, which weigh `weight` together."""
        origins = pd.DataFrame({"orig": ["A"], "weight": weight})
        return sample_destinations(table, "time", origins=origins, n_dest=self.N, **demand)

    def test_where_every_bin_counts_the_probabilities_are_those_of_0_4(self):
        rng = np.random.default_rng(3)
        cost, weight, bins = rng.uniform(0, 80, 60), rng.uniform(0, 5, 60), np.arange(0, 71, 10)
        score = _bin_adjusted_scores(cost, weight, bins)
        self.assertEqual(len(np.unique(np.digitize(cost, bins))), 8)  # every bin, and beyond
        demand = {"dest_weight": pd.Series(weight), "bins": bins, "seed": 1}
        trips = self.sample(self.from_a(cost), 100.0, **demand)
        drawn = np.bincount(trips["dest"], minlength=60)
        possible = score > 0
        self.assertEqual(drawn[~possible].sum(), 0)
        expected = score[possible] / score.sum() * self.N
        self.assertGreater(chisquare(drawn[possible], expected).pvalue, 1e-4)
        np.testing.assert_allclose(trips["weight"].sum(), 100, rtol=1e-9)

    def test_moved_trips_follow_the_probabilities_of_0_4_with_the_fewest_moves(self):
        rng = np.random.default_rng(4)
        times, weight, bins = rng.uniform(0, 80, (2, 60)), rng.uniform(0, 5, 60), range(0, 71, 10)
        p, q = (_bin_adjusted_scores(one, weight, np.array(bins)) / 7 for one in times)
        np.testing.assert_allclose([p.sum(), q.sum()], 1, rtol=1e-9)  # each of the 7 bins counts
        before, after = (self.from_a(one) for one in times)
        demand = {"dest_weight": pd.Series(weight), "bins": bins, "seed": 1}
        trips = self.sample(before, float(self.N), **demand)
        moved = move_destinations(trips, before, after, "time", **demand)
        drawn = np.bincount(moved["dest"], minlength=60)
        self.assertEqual(drawn[q == 0].sum(), 0)
        self.assertGreater(chisquare(drawn[q > 0], q[q > 0] * self.N).pvalue, 1e-4)
        share = np.maximum(p - q, 0).sum()  # no rule that ends at q moves fewer
        error = np.sqrt(share * (1 - share) / self.N)
        self.assertAlmostEqual((moved["dest"] != trips["dest"]).mean(), share, delta=4 * error)


class EdgeVolumeTests(unittest.TestCase):
    """`edge_volumes` against the edge counts of 0.4: 2,000 trips between 120 places, several of
    them at one node and some without one."""

    def test_volumes_equal_the_edge_counts_of_0_4(self):
        # Of trips between nodes, which 0.4 takes one by one; a closed street is no edge there
        rng = np.random.default_rng(9)
        net = random_town(rng)
        nodes, trips = town_trips(net, 120, rng)
        ends = trips[["orig", "dest"]].map(nodes.get).dropna().astype(int)
        sample = ends.groupby("orig")["dest"].apply(list).to_dict()
        graph = net.to_networkx()
        closed = [e for e in graph.edges(keys=True, data="time") if np.isinf(e[3])]
        graph.remove_edges_from(closed)
        old = get_nested_edge_betweenness(graph, sample, "time")
        volumes = edge_volumes(net, ends.assign(weight=1), edge_weight="time")
        found = dict(zip(edge_ids(net), volumes))
        self.assertGreater(len(old), 500)
        self.assertEqual({edge: n for edge, n in found.items() if n > 0}, old.to_dict())


if __name__ == "__main__":
    unittest.main()
