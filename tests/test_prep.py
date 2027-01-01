"""Tests for `aperta.prep`. The comparison with 0.4 is in `test_old_against_new`.

They use the toy network of `towns`, with the signals A 1, B 2, C 4, D 8 and E 16:

    E ----> A ----> B ----> C ----> D
            A ------------> C
            A <-------------------- D
"""

import unittest

import numpy as np
import pandas as pd

import aperta as ap
from aperta import RouteFeature
from aperta.errors import DataError
from aperta.prep import nodes_to_edges
from tests.towns import by_street, toy_network


class NodesToEdgesTests(unittest.TestCase):
    def test_each_edge_gets_the_values_of_its_two_ends(self):
        net = toy_network()
        for how, expected in {
            "mean": {"EA": 8.5, "AB": 1.5, "BC": 3, "AC": 2.5, "CD": 6, "DA": 4.5},
            "sum": {"EA": 17, "AB": 3, "BC": 6, "AC": 5, "CD": 12, "DA": 9},
            "min": {"EA": 1, "AB": 1, "BC": 2, "AC": 1, "CD": 4, "DA": 1},
            "max": {"EA": 16, "AB": 2, "BC": 4, "AC": 4, "CD": 8, "DA": 8},
        }.items():
            with self.subTest(how):
                table = nodes_to_edges(net, ["signal"], how=how)
                self.assertEqual(list(table), ["signal"])
                self.assertEqual(by_street(net, table["signal"]), expected)

    def test_the_sum_along_a_route_counts_each_node_on_the_way_once(self):
        # From A to D by B and C: half of A, B, C, half of D
        net = toy_network()
        net = net.with_edge_columns(**nodes_to_edges(net, ["signal"], how="mean"))
        found = ap.routing.one_to_one(
            net, ["A"], ["D"], edge_weight="time", features=[RouteFeature("signal")]
        )
        self.assertEqual(found["signal"].tolist(), [0.5 + 2 + 4 + 4])

    def test_a_node_without_a_value_leaves_the_edge_to_the_other_one(self):
        # A and B have none, so the edge between them has none either
        net = toy_network()
        net = net.with_node_columns(signal=net.nodes["signal"].where(net.nodes["signal"] > 2))
        for how, expected in {
            "mean": {"EA": 16, "AB": np.nan, "BC": 4, "AC": 4, "CD": 6, "DA": 8},
            "sum": {"EA": 16, "AB": 0, "BC": 4, "AC": 4, "CD": 12, "DA": 8},
        }.items():
            with self.subTest(how):
                table = nodes_to_edges(net, ["signal"], how=how)
                np.testing.assert_equal(by_street(net, table["signal"]), expected)

    def test_a_loop_has_its_node_at_both_ends(self):
        net = ap.Network.from_arrays(
            ["A", "B"], [0, 1], [0, 0], ["A", "A"], ["A", "B"], node_columns={"n": [3, 4]}
        )
        for how, expected in [("sum", {"AA": 6, "AB": 7}), ("mean", {"AA": 3, "AB": 3.5})]:
            self.assertEqual(by_street(net, nodes_to_edges(net, ["n"], how=how)["n"]), expected)

    def test_several_columns_and_none(self):
        net = toy_network()
        net = net.with_node_columns(is_corner=net.nodes["signal"] == 2)
        table = nodes_to_edges(net, ["is_corner", "signal"], how="max")
        self.assertEqual(list(table), ["is_corner", "signal"])
        self.assertEqual(
            by_street(net, table["is_corner"]),
            {"EA": 0, "AB": 1, "BC": 1, "AC": 0, "CD": 0, "DA": 0},
        )
        pd.testing.assert_index_equal(nodes_to_edges(net, [], how="max").index, net.edges.index)

    def test_input_that_does_not_fit_raises(self):
        net = toy_network().with_node_columns(name=pd.Series(list("abcde"), list("ABCDE")))
        for columns, how, message in [
            (["signal"], "median", "`how` must be"),
            (["signal"], np.mean, "`how` must be"),
            (["slope"], "mean", "No node column `slope`"),
            (["name"], "mean", "`name` holds text"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                nodes_to_edges(net, columns, how=how)


if __name__ == "__main__":
    unittest.main()
