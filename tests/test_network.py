"""Tests for `aperta.network`: the immutable routing network.

The toy town used by most tests (ids are the node numbers, lengths differ for every
directed edge so that a value on the wrong edge shows):

    40 ----- 30        two-way streets around the block
    |         |
    10 ===== 20        10 -> 20 has two parallel edges: key 0 (100 m), key 1 (120 m)
    ^
    50                 one-way: 50 -> 10 only, so nothing leads to 50

Every node but 50 can reach every other one and be reached from it.
"""

import unittest

import networkx as nx
import numpy as np
import pandas as pd
from geopandas.testing import assert_geodataframe_equal

import aperta as ap
from aperta.errors import DataError
from tests.towns import by_edge

NODE_ID = [10, 20, 30, 40, 50]
X = [0.0, 100.0, 100.0, 0.0, 0.0]
Y = [0.0, 0.0, 80.0, 80.0, -60.0]

# (u, v, key): length. The order is the one passed to `from_arrays`, sorted by nothing.
LENGTH = {
    (30, 40, 0): 103.0,
    (10, 20, 1): 120.0,
    (50, 10, 0): 60.0,
    (20, 30, 0): 80.0,
    (10, 40, 0): 83.0,
    (40, 10, 0): 81.0,
    (20, 10, 0): 101.0,
    (30, 20, 0): 82.0,
    (10, 20, 0): 100.0,
    (40, 30, 0): 104.0,
}


def toy_arrays(edge_ids=None):
    """Keyword arguments of `Network.from_arrays` for the toy town, its edges in the
    order of `edge_ids` (default: the order of `LENGTH`)."""
    edge_ids = list(LENGTH) if edge_ids is None else edge_ids
    u, v, key = (list(part) for part in zip(*edge_ids))
    return dict(
        node_id=NODE_ID,
        x=X,
        y=Y,
        u=u,
        v=v,
        key=key,
        crs="EPSG:2056",
        node_columns={"elevation": [500.0, 510.0, 520.0, 530.0, 540.0]},
        edge_columns={"length": [LENGTH[e] for e in edge_ids]},
    )


def toy_network():
    return ap.Network.from_arrays(**toy_arrays())


class FromArraysTests(unittest.TestCase):
    def test_edges_keep_their_ids_and_columns(self):
        net = toy_network()
        self.assertEqual(list(net.edges.columns), ["u", "v", "key", "length"])
        self.assertEqual(by_edge(net, "length"), LENGTH)
        self.assertEqual(net.edges.index.tolist(), list(range(10)))

    def test_nodes_keep_their_ids_coordinates_and_columns(self):
        nodes = toy_network().nodes
        self.assertEqual(nodes.index.name, "node_id")
        self.assertEqual(sorted(nodes.index), NODE_ID)
        self.assertEqual(
            nodes["elevation"].to_dict(), {10: 500.0, 20: 510.0, 30: 520.0, 40: 530.0, 50: 540.0}
        )
        self.assertEqual((nodes.geometry[30].x, nodes.geometry[30].y), (100.0, 80.0))
        self.assertEqual((nodes.geometry[50].x, nodes.geometry[50].y), (0.0, -60.0))
        self.assertEqual(nodes.crs, "EPSG:2056")

    def test_input_tables_are_read_by_position_whatever_their_index(self):
        arrays = toy_arrays()
        edges = pd.DataFrame(
            {name: arrays.pop(name) for name in ("u", "v", "key")} | arrays.pop("edge_columns"),
            index=range(100, 110),
        )
        net = ap.Network.from_arrays(
            **arrays, u=edges["u"], v=edges["v"], key=edges["key"], edge_columns=edges[["length"]]
        )
        self.assertEqual(by_edge(net, "length"), LENGTH)

    def test_nodes_are_stored_so_that_neighbors_are_close(self):
        # A path 0-1-...-19 passed with its nodes shuffled. Reverse Cuthill-McKee puts
        # neighbors next to each other: every edge then spans one position.
        node_id = np.random.default_rng(0).permutation(20)
        u, v = np.arange(19), np.arange(1, 20)
        net = ap.Network.from_arrays(node_id, node_id, node_id * 0, u, v)
        self.assertEqual(set(np.abs(net.node_pos(u) - net.node_pos(v))), {1})

    def test_edges_are_sorted_by_tail_and_keep_their_order_within_one(self):
        net = toy_network()
        tails = net.node_pos(net.edges["u"])
        self.assertTrue((np.diff(tails) >= 0).all())
        out_of_10 = net.edges[net.edges["u"] == 10]
        self.assertEqual(list(zip(out_of_10["v"], out_of_10["key"])), [(20, 1), (40, 0), (20, 0)])

    def test_extent_is_the_bounding_box_with_the_crs(self):
        extent = toy_network().extent
        self.assertEqual(extent.total_bounds.tolist(), [0.0, -60.0, 100.0, 80.0])
        self.assertEqual(len(extent), 1)
        self.assertEqual(extent.crs, "EPSG:2056")

    def test_network_without_edges_or_crs(self):
        for key in (None, []):
            net = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [], [], key)
            self.assertEqual((len(net.nodes), len(net.edges)), (2, 0))
            self.assertIsNone(net.crs)

    def test_integers_in_object_arrays_are_integers(self):
        plain = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1], [2])
        net = ap.Network.from_arrays(
            np.array([1, 2], dtype=object),
            [0, 1],
            [0, 0],
            [1],
            [2],
            edge_columns={"lanes": np.array([3], dtype=object)},
        )
        self.assertEqual(net.fingerprint, plain.fingerprint)
        self.assertEqual(net.edges["lanes"].dtype.kind, "i")

    def test_coordinates_that_are_not_numbers_raise(self):
        for x in (["a", "b"], ["0", "1"]):
            with self.subTest(x=x), self.assertRaisesRegex(DataError, "`x`"):
                ap.Network.from_arrays([1, 2], x, [0, 0], [1], [2])

    def test_coordinates_that_are_missing_or_infinite_raise_and_name_the_node(self):
        for name in ("x", "y"):
            for bad in (None, np.nan, np.inf):
                values = [0.0, bad, 100.0, 0.0, 0.0]  # the second node is 20
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(DataError, r"\[20\]"):
                    ap.Network.from_arrays(**{**toy_arrays(), name: values})


class EdgeIdentityTests(unittest.TestCase):
    def test_duplicate_edge_raises(self):
        with self.assertRaisesRegex(DataError, "10:20:0"):
            ap.Network.from_arrays(**toy_arrays([*LENGTH, (10, 20, 0)]))

    def test_without_keys_parallel_edges_are_numbered_in_input_order(self):
        # 1 -> 2 twice, 2 -> 1 twice and 1 -> 3 once, interleaved
        net = ap.Network.from_arrays(
            [1, 2, 3],
            [0, 1, 2],
            [0, 0, 0],
            u=[1, 2, 1, 1, 2],
            v=[2, 1, 3, 2, 1],
            edge_columns={"length": [1.0, 2.0, 3.0, 4.0, 5.0]},
        )
        expected = {(1, 2, 0): 1.0, (2, 1, 0): 2.0, (1, 3, 0): 3.0, (1, 2, 1): 4.0, (2, 1, 1): 5.0}
        self.assertEqual(by_edge(net, "length"), expected)

    def test_integer_ids_stay_integers(self):
        big = 631_243_922_056_054_783  # an H3 cell; not exact as a float
        net = ap.Network.from_arrays([big, 7], [0, 1], [0, 0], [big], [7])
        self.assertEqual(set(net.nodes.index), {big, 7})
        self.assertEqual(net.edges.loc[0, ["u", "v", "key"]].tolist(), [big, 7, 0])
        self.assertEqual(net.edges["u"].dtype.kind, "i")

    def test_large_keys_of_mixed_integer_types_stay_exact(self):
        # NumPy turns a uint64 beside another integer into a float, and `big` into `big + 1`
        big = 631_243_922_056_054_783
        keys = [np.uint64(big), big + 1]
        net = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1, 1], [2, 2], keys)
        self.assertEqual(net.edges["key"].tolist(), [big, big + 1])

    def test_string_ids_stay_apart_even_when_they_look_like_the_same_number(self):
        net = ap.Network.from_arrays(
            ["01", "1"],
            [0, 1],
            [0, 0],
            u=["01", "1"],
            v=["1", "01"],
            edge_columns={"length": [5.0, 6.0]},
        )
        self.assertEqual(set(net.nodes.index), {"01", "1"})
        self.assertEqual(by_edge(net, "length"), {("01", "1", 0): 5.0, ("1", "01", 0): 6.0})

    def test_node_ids_that_are_not_all_integers_or_all_strings_raise(self):
        for node_id in ([1, "2"], [1.5, 2.0], [1, None], []):
            with self.subTest(node_id=node_id), self.assertRaisesRegex(DataError, "node_id"):
                n = len(node_id)
                ap.Network.from_arrays(node_id, [0] * n, [0] * n, [], [])

    def test_missing_node_ids_raise_in_arrays_of_every_type(self):
        # An array with a type of its own is "string" or "integer" with its gaps
        cases = {
            "str": pd.Series(["a", "b", None]),
            "string": pd.array(["a", "b", None], dtype="string"),
            "Int64": pd.array([1, 2, None], dtype="Int64"),
            "Int64 Series": pd.Series([1, 2, None], dtype="Int64"),
        }
        for name, node_id in cases.items():
            with self.subTest(name), self.assertRaisesRegex(DataError, "node_id"):
                ap.Network.from_arrays(node_id, [0, 1, 2], [0, 0, 0], u=node_id, v=node_id)

    def test_missing_keys_raise(self):
        for key in (pd.array([0, None, 1], dtype="Int64"), [0, None, 1], [0, np.nan, 1]):
            with self.subTest(key=key), self.assertRaisesRegex(DataError, "key"):
                ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1, 2, 1], [2, 1, 2], key)
        with self.assertRaisesRegex(DataError, "`key` has missing values: 1 .* position 1"):
            key = pd.Series([0, None, 1], dtype="Int64")
            ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1, 2, 1], [2, 1, 2], key)

    def test_edges_with_a_missing_end_raise(self):
        cases = {
            "str": (["a", "b"], pd.Series(["a", None])),
            "Int64": ([1, 2], pd.array([1, None], dtype="Int64")),
            "float": ([1, 2], [1.0, np.nan]),
        }
        for name, (node_id, ends) in cases.items():
            for u, v in ((ends, node_id), (node_id, ends)):
                with self.subTest(name), self.assertRaisesRegex(DataError, "not in the network"):
                    ap.Network.from_arrays(node_id, [0, 1], [0, 0], u, v)

    def test_colon_in_a_string_id_raises(self):
        with self.assertRaisesRegex(DataError, "a:b"):
            ap.Network.from_arrays(["a:b", "c"], [0, 1], [0, 0], [], [])

    def test_repeated_node_id_raises(self):
        with self.assertRaisesRegex(DataError, "7"):
            ap.Network.from_arrays([7, 8, 7], [0, 1, 2], [0, 0, 0], [], [])

    def test_keys_that_are_not_integers_raise(self):
        with self.assertRaisesRegex(DataError, "key"):
            ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1], [2], ["0"])

    def test_edge_to_an_unknown_node_raises(self):
        # An integer network does not take the string "2" for its node 2
        for v in (3, "2"):
            with self.subTest(v=v), self.assertRaisesRegex(DataError, str(v)):
                ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [1], [v])

    def test_reserved_column_names_raise(self):
        for name in ("edge_id", "u", "v", "key", "reverse_of"):
            arrays = toy_arrays()
            arrays["edge_columns"][name] = range(10)
            with self.subTest(name=name), self.assertRaisesRegex(DataError, name):
                ap.Network.from_arrays(**arrays)
        for name in ("node_id", "eligible", "geometry"):
            arrays = toy_arrays()
            arrays["node_columns"][name] = range(5)
            with self.subTest(name=name), self.assertRaisesRegex(DataError, name):
                ap.Network.from_arrays(**arrays)

    def test_column_names_that_are_not_strings_raise(self):
        arrays = toy_arrays()
        arrays["edge_columns"] = pd.DataFrame({0: arrays["edge_columns"]["length"]})
        with self.assertRaisesRegex(DataError, "string"):
            ap.Network.from_arrays(**arrays)

    def test_arrays_of_unequal_length_raise(self):
        changes = {
            "x": X[:-1],
            "v": [20] * 9,
            "key": [0] * 9,
            "node_columns": {"elevation": [1.0]},
            "edge_columns": {"length": [1.0] * 11},
        }
        for name, value in changes.items():
            with self.subTest(name=name), self.assertRaisesRegex(DataError, "values for"):
                ap.Network.from_arrays(**{**toy_arrays(), name: value})

    def test_own_edge_ids_travel_as_a_column_under_another_name(self):
        arrays = toy_arrays()
        arrays["edge_columns"]["way_id"] = [f"way {i}" for i in range(10)]
        net = ap.Network.from_arrays(**arrays)
        self.assertEqual(by_edge(net, "way_id"), {e: f"way {i}" for i, e in enumerate(LENGTH)})


class EdgeOrderTests(unittest.TestCase):
    """The network does not depend on the order in which edges are passed."""

    def test_shuffled_edges_give_the_same_nodes_edges_and_values(self):
        net = toy_network()
        rng = np.random.default_rng(1)
        for _ in range(5):
            edge_ids = [list(LENGTH)[i] for i in rng.permutation(10)]
            other = ap.Network.from_arrays(**toy_arrays(edge_ids))
            self.assertEqual(other.nodes.index.tolist(), net.nodes.index.tolist())
            self.assertEqual(by_edge(other, "length"), LENGTH)

    def test_order_within_a_tail_is_all_that_counts(self):
        # The tails in rising and in falling order, the edges of each tail always as in
        # LENGTH: positions and fingerprint are those of the toy network.
        net = toy_network()
        for sign in (1, -1):
            other = ap.Network.from_arrays(
                **toy_arrays(sorted(LENGTH, key=lambda e: sign * e[0]))  # a stable sort
            )
            pd.testing.assert_frame_equal(other.edges, net.edges)
            self.assertEqual(other.fingerprint, net.fingerprint)
        # Another order within the tails: other positions, so another fingerprint
        other = ap.Network.from_arrays(**toy_arrays(list(LENGTH)[::-1]))
        self.assertNotEqual(other.fingerprint, net.fingerprint)


class EdgeColumnTests(unittest.TestCase):
    # A value per edge that has nothing to do with `length`, in an order of its own
    LANES = {e: float(i) for i, e in enumerate(sorted(LENGTH, key=lambda e: (e[1], -e[0], e[2])))}

    def lanes_table(self):
        return pd.Series(self.LANES, name="lanes").rename_axis(["u", "v", "key"]).reset_index()

    def test_table_is_joined_by_edge_id(self):
        edge_id = [f"{u}:{v}:{key}" for u, v, key in self.LANES]
        table = pd.DataFrame({"edge_id": edge_id, "lanes": list(self.LANES.values())})
        for form in (table, table.set_index("edge_id")):
            net = toy_network().with_edge_columns(form)
            self.assertEqual(by_edge(net, "lanes"), self.LANES)
            self.assertEqual(by_edge(net, "length"), LENGTH)

    def test_table_is_joined_by_u_v_key(self):
        for form in (self.lanes_table(), self.lanes_table().set_index(["u", "v", "key"])):
            net = toy_network().with_edge_columns(form)
            self.assertEqual(by_edge(net, "lanes"), self.LANES)

    def test_edge_id_strings_are_matched_as_they_are(self):
        net = ap.Network.from_arrays(["01", "1"], [0, 1], [0, 0], ["01", "1"], ["1", "01"])
        net = net.with_edge_columns(pd.DataFrame({"edge_id": ["1:01:0", "01:1:0"], "a": [1, 2]}))
        self.assertEqual(by_edge(net, "a"), {("1", "01", 0): 1, ("01", "1", 0): 2})

    def test_per_edge_result_goes_back_by_position(self):
        net = toy_network()
        doubled = net.edges["length"] * 2
        for values in (doubled, doubled.to_numpy(), list(doubled)):
            result = net.with_edge_columns(doubled=values)
            self.assertEqual(by_edge(result, "doubled"), {e: 2 * x for e, x in LENGTH.items()})

    def test_series_on_another_index_raises(self):
        net = toy_network()
        for values in (net.edges["length"].sort_values(), net.edges.set_index("u")["length"]):
            with self.assertRaisesRegex(DataError, "index"):
                net.with_edge_columns(a=values)

    def test_wrong_length_raises(self):
        with self.assertRaisesRegex(DataError, "values for"):
            toy_network().with_edge_columns(a=np.zeros(9))

    def test_one_value_for_all_edges_raises(self):
        for value in (1.5, None):
            message = f"`a` must hold one value for each of 10 edges, not {value}"
            with self.subTest(value=value):
                with self.assertRaisesRegex(DataError, message):
                    toy_network().with_edge_columns(a=value)
                with self.assertRaisesRegex(DataError, message):
                    ap.Network.from_arrays(**{**toy_arrays(), "edge_columns": {"a": value}})

    def test_table_has_to_hold_every_edge_once(self):
        table = self.lanes_table()
        unknown = pd.DataFrame({"u": [10], "v": [30], "key": [0], "lanes": [1.0]})
        cases = {
            "missing: 1, repeated: 0": table.iloc[1:],
            "missing: 0, repeated: 1": pd.concat([table, table.iloc[:1]]),
            "10:30:0": pd.concat([table, unknown]),
        }
        for message, bad in cases.items():
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                toy_network().with_edge_columns(bad)

    def test_table_without_edge_ids_raises(self):
        with self.assertRaisesRegex(DataError, "edge_id"):
            toy_network().with_edge_columns(self.lanes_table()[["lanes"]])

    def test_series_in_the_place_of_the_table_raises(self):
        net = toy_network()
        with self.assertRaisesRegex(DataError, "keyword"):
            net.with_edge_columns(net.edges["length"] * 2)

    def test_reserved_names_raise(self):
        net = toy_network()
        for name in ("edge_id", "u", "v", "key", "reverse_of"):
            with self.subTest(name), self.assertRaisesRegex(DataError, name):
                net.with_edge_columns(**{name: np.zeros(10)})
        u, v, key = (net.edges[name].astype(str) for name in ("u", "v", "key"))
        with self.assertRaisesRegex(DataError, "`u`"):  # joined by `edge_id`, `u` is left over
            net.with_edge_columns(net.edges.assign(edge_id=u + ":" + v + ":" + key))

    def test_result_is_a_new_network_with_the_same_fingerprint(self):
        net = toy_network()
        other = net.with_edge_columns(a=np.zeros(10), length=np.ones(10))
        self.assertEqual(other.fingerprint, net.fingerprint)
        self.assertEqual(list(other.edges.columns), ["u", "v", "key", "length", "a"])
        self.assertEqual(other.edges["length"].tolist(), [1.0] * 10)
        self.assertEqual(list(net.edges.columns), ["u", "v", "key", "length"])
        self.assertEqual(by_edge(net, "length"), LENGTH)

    def test_strings_become_categories_and_keep_their_gaps(self):
        highway = ["residential", None, "primary", *["residential"] * 7]
        arrays = toy_arrays()
        arrays["edge_columns"]["highway"] = highway
        net = ap.Network.from_arrays(**arrays)
        self.assertIsInstance(net.edges["highway"].dtype, pd.CategoricalDtype)
        values = by_edge(net, "highway")
        self.assertTrue(pd.isna(values.pop((10, 20, 1))))  # the second edge of LENGTH
        self.assertEqual(values, {e: h for e, h in zip(LENGTH, highway) if h})

    def test_column_without_any_value_is_stored_as_missing_numbers(self):
        # Such as an OSM tag that no edge of a small extract has
        for values in ([None] * 10, [pd.NA] * 10):
            column = toy_network().with_edge_columns(a=values).edges["a"]
            self.assertEqual(column.dtype, np.float64)
            self.assertTrue(column.isna().all())
        table = pd.DataFrame({"node_id": NODE_ID, "a": [None] * 5})
        self.assertTrue(toy_network().with_node_columns(table).nodes["a"].isna().all())

    def test_untyped_empty_column_of_a_network_without_edges_is_stored(self):
        columns = {"length": []}
        net = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [], [], edge_columns=columns)
        self.assertEqual(net.edges["length"].dtype, np.float64)
        self.assertEqual(ap.network.eligible_nodes(net, edge_weight=[]).sum(), 1)

    def test_column_of_lists_raises(self):
        with self.assertRaisesRegex(DataError, "`a`"):
            toy_network().with_edge_columns(a=[["primary", "secondary"]] * 10)

    def test_categories_that_are_not_text_numbers_or_booleans_raise(self):
        for name, values in {
            "intervals": pd.cut([30, 50] * 5, [0, 40, 120]),
            "pairs": pd.Categorical([(1, 2), (1, 3)] * 5),
            "days": pd.Categorical(pd.date_range("2026-01-01", periods=10)),
            "text and numbers": pd.Categorical(["a", 1] * 5),
        }.items():
            with self.subTest(name), self.assertRaisesRegex(DataError, "`a`.*into strings"):
                toy_network().with_edge_columns(a=values)
        for values in (["x", None], [30, 50], [0.5, 1.5], [True, False], [None, None]):
            given = pd.Series(values * 5, dtype="category", name="a")
            with self.subTest(values):
                column = toy_network().with_edge_columns(a=given).edges["a"]
                pd.testing.assert_series_equal(column, given)

    def test_booleans_with_gaps_raise_and_say_so(self):
        for values in ([True] * 9 + [None], pd.array([True] * 9 + [None], dtype="boolean")):
            with self.assertRaisesRegex(DataError, "`a`.*gaps"):
                toy_network().with_edge_columns(a=values)

    def test_numbers_with_gaps_are_floats_however_the_gap_is_written(self):
        for gap in (None, np.nan, pd.NA):
            for number in (2, 2.5):
                values = [number] * 9 + [gap]
                for form in (values, np.array(values, dtype=object)):
                    with self.subTest(gap=gap, number=number, form=type(form)):
                        column = toy_network().with_edge_columns(a=form).edges["a"]
                        self.assertEqual(column.dtype, np.float64)
                        self.assertEqual(column[:9].tolist(), [number] * 9)
                        self.assertTrue(np.isnan(column[9]))

    def test_large_integers_that_would_become_floats_raise(self):
        # An H3 id: as a float it is 631243922056054784, which is another cell
        cell = 631_243_922_056_054_783
        whole = toy_network().with_edge_columns(a=[cell] * 10)
        self.assertEqual(whole.edges["a"].tolist(), [cell] * 10)
        for values in (
            [cell] * 9 + [None],
            [-cell] * 9 + [np.nan],
            [cell] * 9 + [pd.NA],
            [cell] * 9 + [0.5],
            pd.array([cell] * 9 + [None], dtype="Int64"),
        ):
            with self.subTest(values[-1]), self.assertRaisesRegex(DataError, r"`a`.*2\*\*53"):
                toy_network().with_edge_columns(a=values)
        # Floats of that size are what the caller has, also beside an integer
        floats = [1e20, np.inf, None, 3, *[0.5] * 6]
        column = toy_network().with_edge_columns(a=floats).edges["a"]
        self.assertEqual(column[:2].tolist(), [1e20, np.inf])

    def test_integers_that_would_become_float32_raise_from_its_bound_on(self):
        # Beside a float32 of NumPy an int32 becomes float32, which is exact below 2**24
        gap32 = np.float32("nan")
        with self.assertRaisesRegex(DataError, r"`a`.*2\*\*24"):
            toy_network().with_edge_columns(a=[np.int32(2**24 + 1)] * 9 + [gap32])
        # Below the bound, and where the gap makes them float64, they are exact
        for number, gap in ((np.int32(2**24 - 1), gap32), (np.int32(2**24 + 1), None)):
            with self.subTest(number):
                column = toy_network().with_edge_columns(a=[number] * 9 + [gap]).edges["a"]
                self.assertEqual(column[:9].tolist(), [int(number)] * 9)


class NodeColumnTests(unittest.TestCase):
    DENSITY = {40: 4.0, 10: 1.0, 50: 5.0, 20: 2.0, 30: 3.0}

    def test_series_is_joined_by_node_id(self):
        net = toy_network().with_node_columns(density=pd.Series(self.DENSITY))
        self.assertEqual(net.nodes["density"].to_dict(), self.DENSITY)

    def test_table_is_joined_by_node_id(self):
        table = pd.Series(self.DENSITY, name="density").rename_axis("node_id").to_frame()
        for form in (table, table.reset_index()):
            net = toy_network().with_node_columns(form)
            self.assertEqual(net.nodes["density"].to_dict(), self.DENSITY)
            self.assertEqual(net.nodes["elevation"].to_dict()[30], 520.0)

    def test_result_is_a_new_network_with_the_same_fingerprint(self):
        net = toy_network()
        other = net.with_node_columns(density=pd.Series(self.DENSITY))
        self.assertEqual(other.fingerprint, net.fingerprint)
        self.assertNotIn("density", net.nodes)
        self.assertEqual(other.nodes["density"].to_dict(), self.DENSITY)
        self.assertEqual(other.nodes.crs, "EPSG:2056")

    def test_values_without_node_ids_raise(self):
        net = toy_network()
        with self.assertRaisesRegex(DataError, "node_id"):
            net.with_node_columns(density=np.zeros(5))
        with self.assertRaisesRegex(DataError, "node_id"):
            net.with_node_columns(pd.DataFrame({"density": np.zeros(5)}))

    def test_series_in_the_place_of_the_table_raises(self):
        density = pd.Series(self.DENSITY).rename_axis("node_id")  # without a name
        with self.assertRaisesRegex(DataError, "keyword"):
            toy_network().with_node_columns(density)

    def test_values_have_to_cover_every_node_once(self):
        density = pd.Series(self.DENSITY)
        cases = {
            "missing: 1, repeated: 0": density.iloc[1:],
            "missing: 0, repeated: 1": pd.concat([density, density.iloc[:1]]),
            "77": pd.concat([density, pd.Series({77: 1.0})]),
        }
        for message, bad in cases.items():
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                toy_network().with_node_columns(density=bad)

    def test_reserved_names_raise(self):
        with self.assertRaisesRegex(DataError, "eligible"):
            toy_network().with_node_columns(eligible=pd.Series(self.DENSITY))


def nodes_where(net, mask):
    return set(net.nodes.index[mask])


def random_graph(seed, n=60, m=110):
    """A sparse random directed multigraph as (node_id, edge ids), with a largest strongly
    connected component well below n nodes, plus the same graph in networkx."""
    rng = np.random.default_rng(seed)
    node_id = rng.permutation(1000)[:n]
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(node_id.tolist())
    for u, v in rng.choice(node_id, (m, 2)).tolist():  # with some self-loops and repeats
        graph.add_edge(u, v)
    return node_id, list(graph.edges(keys=True)), graph


def largest_scc(graph):
    components = sorted(nx.strongly_connected_components(graph), key=len)
    assert len(components[-1]) > len(components[-2]), "ambiguous test graph"
    return components[-1]


class EligibleTests(unittest.TestCase):
    def test_eligible_nodes_reach_each_other(self):
        nodes = toy_network().nodes
        self.assertEqual(nodes["eligible"].dtype, bool)
        self.assertEqual(
            nodes["eligible"].to_dict(), {10: True, 20: True, 30: True, 40: True, 50: False}
        )

    def test_eligible_is_the_largest_strong_component_of_random_graphs(self):
        for seed in range(5):
            node_id, edge_ids, graph = random_graph(seed)
            u, v, key = zip(*edge_ids)
            net = ap.Network.from_arrays(node_id, node_id, node_id, u, v, key)
            self.assertEqual(nodes_where(net, net.nodes["eligible"]), largest_scc(graph))

    def test_closed_edges_leave_a_smaller_component(self):
        # With 40 -> 10 and 20 -> 10 closed, only 50 leads to 10: 20, 30 and 40 are left.
        net = toy_network()
        closed = {(40, 10, 0), (20, 10, 0)}
        table = net.edges[["u", "v", "key"]].assign(
            t=[np.inf if e in closed else 1.0 for e in by_edge(net, "length")]
        )
        net = net.with_edge_columns(table)
        self.assertEqual(
            nodes_where(net, ap.network.eligible_nodes(net, edge_weight="t")), {20, 30, 40}
        )
        self.assertEqual(
            nodes_where(net, ap.network.eligible_nodes(net, edge_weight=table["t"])), {20, 30, 40}
        )
        self.assertEqual(nodes_where(net, net.nodes["eligible"]), {10, 20, 30, 40})

    def test_open_parallel_edge_keeps_the_street_open(self):
        net = toy_network()
        weight = net.edges["length"].where(net.edges["length"] != 100.0, np.inf)  # 10 -> 20, key 0
        self.assertEqual(
            nodes_where(net, ap.network.eligible_nodes(net, edge_weight=weight)), {10, 20, 30, 40}
        )

    def test_weights_that_are_missing_or_negative_raise(self):
        net = toy_network()
        for bad in (np.nan, -1.0):
            weight = net.edges["length"].to_numpy().copy()
            weight[3] = bad
            with self.subTest(bad), self.assertRaisesRegex(DataError, "edge_weight"):
                ap.network.eligible_nodes(net, edge_weight=weight)

    def test_text_as_weight_raises(self):
        net = toy_network().with_edge_columns(highway=["primary"] * 10)
        for weight in ("highway", net.edges["highway"], ["1"] * 10):
            with self.assertRaisesRegex(DataError, "highway|edge_weight"):
                ap.network.eligible_nodes(net, edge_weight=weight)

    def test_unknown_weight_column_raises_and_names_the_columns(self):
        with self.assertRaisesRegex(DataError, "t_walk.*length"):
            ap.network.eligible_nodes(toy_network(), edge_weight="t_walk")


class PruneTests(unittest.TestCase):
    def test_prune_drops_ineligible_nodes_and_their_edges(self):
        net = toy_network()
        pruned = net.prune()
        self.assertEqual(sorted(pruned.nodes.index), [10, 20, 30, 40])
        self.assertTrue(pruned.nodes["eligible"].all())
        kept = {e: x for e, x in LENGTH.items() if e != (50, 10, 0)}
        self.assertEqual(by_edge(pruned, "length"), kept)
        self.assertEqual(
            pruned.nodes["elevation"].to_dict(), {10: 500.0, 20: 510.0, 30: 520.0, 40: 530.0}
        )
        self.assertEqual((pruned.nodes.geometry[30].x, pruned.nodes.geometry[30].y), (100.0, 80.0))
        self.assertEqual(pruned.crs, net.crs)
        self.assertNotEqual(pruned.fingerprint, net.fingerprint)
        self.assertEqual(len(net.nodes), 5)

    def test_pruned_network_is_the_subgraph_of_the_largest_component(self):
        for seed in range(5):
            node_id, edge_ids, graph = random_graph(seed)
            u, v, key = zip(*edge_ids)
            way_id = np.arange(len(edge_ids))
            net = ap.Network.from_arrays(
                node_id, node_id, -node_id, u, v, key, edge_columns={"way_id": way_id}
            ).prune()
            scc = largest_scc(graph)
            expected = {e: i for i, e in enumerate(edge_ids) if e[0] in scc and e[1] in scc}
            self.assertEqual(set(net.nodes.index), scc)
            self.assertEqual(by_edge(net, "way_id"), expected)
            self.assertEqual(net.nodes.geometry.x.tolist(), net.nodes.index.tolist())
            strings = [":".join(map(str, e)) for e in expected]
            self.assertEqual(
                net.edges["way_id"].iloc[net.edge_pos(strings)].tolist(), list(expected.values())
            )

    def test_nothing_to_prune_keeps_the_positions(self):
        pruned = toy_network().prune()
        self.assertEqual(pruned.prune().fingerprint, pruned.fingerprint)


class FingerprintTests(unittest.TestCase):
    def test_other_ids_or_edges_give_another_fingerprint(self):
        base = dict(node_id=[1, 2, 3], x=[0, 1, 2], y=[0, 0, 0], u=[1, 2], v=[2, 3])
        changes = {
            "node id": {"node_id": [1, 2, 4], "v": [2, 4]},
            "ids as strings": {"node_id": ["1", "2", "3"], "u": ["1", "2"], "v": ["2", "3"]},
            "other strings": {"node_id": ["1", "2", "03"], "u": ["1", "2"], "v": ["2", "03"]},
            "edge end": {"v": [2, 1]},
            "edge key": {"key": [0, 1]},
            "one edge less": {"u": [1], "v": [2]},
        }
        prints = [ap.Network.from_arrays(**base).fingerprint]
        prints += [ap.Network.from_arrays(**{**base, **c}).fingerprint for c in changes.values()]
        self.assertEqual(len(set(prints)), 7)


class ImmutabilityTests(unittest.TestCase):
    def test_changing_the_input_arrays_does_not_change_the_network(self):
        arrays = {k: np.array(a) if isinstance(a, list) else a for k, a in toy_arrays().items()}
        length = np.array(arrays["edge_columns"]["length"])
        arrays["edge_columns"] = {"length": length}
        net = ap.Network.from_arrays(**arrays)
        for name in ("node_id", "x", "y", "u", "v", "key"):
            arrays[name][:] = 0
        length[:] = 0
        added = np.arange(10.0)
        net = net.with_edge_columns(added=added)
        added[:] = 0
        self.assertEqual(by_edge(net, "length"), LENGTH)
        self.assertEqual(net.edges["added"].tolist(), list(range(10)))
        self.assertEqual(net.nodes.geometry.x.to_dict(), dict(zip(NODE_ID, X)))
        self.assertEqual(net.fingerprint, toy_network().fingerprint)

    def test_changing_a_table_the_network_handed_out_does_not_change_it(self):
        arrays = toy_arrays()
        arrays["edge_columns"]["highway"] = ["primary", "path"] * 5
        net = ap.Network.from_arrays(**arrays)
        edges_before, nodes_before = net.edges.copy(), net.nodes.copy()

        edges, nodes = net.edges, net.nodes
        edges.loc[0, ["u", "length"]] = [99, -1.0]
        nodes.loc[10, ["elevation", "eligible"]] = [-1.0, False]
        # `.array` writes to the memory behind a table, past pandas' copy-on-write
        for name, value in {"u": 99, "length": -1.0, "highway": "path"}.items():
            net.edges[name].array[:] = value
        for name, value in {"elevation": -1.0, "eligible": False, "geometry": None}.items():
            net.nodes[name].array[:] = value
        try:
            net.nodes.index.array[:] = 99
        except ValueError:  # pandas 3 refuses it, pandas 2 does not
            pass

        pd.testing.assert_frame_equal(net.edges, edges_before)
        assert_geodataframe_equal(net.nodes, nodes_before)
        self.assertEqual(net.fingerprint, ap.Network.from_arrays(**arrays).fingerprint)


class ReprTests(unittest.TestCase):
    def test_repr_states_size_eligibility_crs_and_columns(self):
        text = repr(toy_network())
        self.assertIn("5 nodes (4 eligible), 10 directed edges, EPSG:2056", text)
        self.assertIn("node columns: eligible, elevation", text)
        self.assertIn("edge columns: length", text)


class PositionTests(unittest.TestCase):
    def test_node_pos_is_the_row_in_nodes(self):
        net = toy_network()
        self.assertEqual(net.nodes.index[net.node_pos([30, 10, 30])].tolist(), [30, 10, 30])

    def test_edge_pos_is_the_row_in_edges_for_both_forms_of_an_id(self):
        net = toy_network()
        by_string = net.edge_pos(["10:20:1", "50:10:0"])
        self.assertEqual(net.edges["length"].iloc[by_string].tolist(), [120.0, 60.0])
        table = net.edges[["u", "v", "key"]].iloc[::-1]
        self.assertEqual(net.edge_pos(table).tolist(), list(range(10))[::-1])

    def test_float_ids_are_taken_only_where_they_are_exact(self):
        # A snap with gaps holds integer ids as floats. Above 2**53 a float cannot tell
        # neighboring integers apart: both ids below are 631243922056054784.0.
        self.assertEqual(toy_network().node_pos([30.0]), toy_network().node_pos([30]))
        big = 631_243_922_056_054_783
        with self.assertRaisesRegex(DataError, "float"):
            ap.Network.from_arrays([big, big + 1], [0, 1], [0, 0], [float(big)], [big + 1])
        net = ap.Network.from_arrays([big, big + 1], [0, 1], [0, 0], [big], [big + 1])
        for ask in (
            lambda: net.node_pos([float(big)]),
            lambda: net.edge_pos(pd.DataFrame({"u": [float(big)], "v": [big + 1], "key": [0]})),
            lambda: net.node_pos(np.array([float(big)], dtype=object)),
        ):
            with self.assertRaisesRegex(DataError, "float"):
                ask()
        with self.assertRaisesRegex(DataError, "float"):  # floats in an object array
            ap.Network.from_arrays(
                [big, big + 1], [0, 1], [0, 0], np.array([float(big)], dtype=object), [big + 1]
            )
        # float32 is exact up to 2**24 only: 16777217 arrives as 16777216.0
        small = ap.Network.from_arrays([2**24, 2**24 + 1], [0, 1], [0, 0], [], [])
        with self.assertRaisesRegex(DataError, r"float.*2\*\*24"):
            small.node_pos(np.array([2**24 + 1], dtype=np.float32))

    def test_integer_ids_of_another_type_find_their_own_node(self):
        # As floats, the four ids are one number; pandas compares int64 with nullable
        # UInt64 that way.
        big = 631_243_922_056_054_783
        node_id = [big, big + 1, big + 2, big + 3]
        types = ("int64", "uint64", "Int64", "UInt64", object)
        for stored in types[:3]:
            net = ap.Network.from_arrays(pd.array(node_id, dtype=stored), range(4), [0] * 4, [], [])
            rows = net.nodes.index.tolist()  # Python integers, which compare exactly
            expected = [rows.index(i) for i in node_id]
            for asked in types:
                with self.subTest(stored=stored, asked=asked):
                    pos = net.node_pos(pd.array(node_id, dtype=asked))
                    self.assertEqual(pos.tolist(), expected)

    def test_categorical_ids_are_looked_up_by_their_values(self):
        # An id column read as `category`; big ids, which are not exact as floats
        big = 631_243_922_056_054_783
        networks = {
            "integers": ap.Network.from_arrays([big, big + 1, 7], range(3), [0] * 3, [], []),
            "strings": ap.Network.from_arrays(["a", "b", "c"], range(3), [0] * 3, [], []),
        }
        for name, net in networks.items():
            ids = net.nodes.index[[2, 0, 2]]
            with self.subTest(name):
                self.assertEqual(net.node_pos(pd.Categorical(ids)).tolist(), [2, 0, 2])
                self.assertEqual(net.node_pos(pd.Series(ids, dtype="category")).tolist(), [2, 0, 2])
        net = toy_network()
        with self.assertRaisesRegex(DataError, r"1 node ids .* \[77\]"):
            net.node_pos(pd.Categorical([10, 77]))
        with self.assertRaisesRegex(DataError, r"1 node ids .* \[nan\]"):
            net.node_pos(pd.Categorical([10, None]))
        arrays = toy_arrays()
        arrays["u"] = pd.Categorical(arrays["u"])
        self.assertEqual(ap.Network.from_arrays(**arrays).fingerprint, net.fingerprint)

    def test_integer_ids_outside_the_range_of_the_network_s_type_are_unknown(self):
        # Cast to the type of the network's ids, -1 would be 2**64 - 1, and 300 would be 44
        node_id = np.array([2**64 - 1, 5], dtype=np.uint64)
        unsigned = ap.Network.from_arrays(node_id, [0, 1], [0, 0], [], [])
        with self.assertRaisesRegex(DataError, r"\[-1\]"):
            unsigned.node_pos([5, -1])
        narrow = ap.Network.from_arrays(np.array([44, 5], dtype=np.int8), [0, 1], [0, 0], [], [])
        with self.assertRaisesRegex(DataError, r"\[300\]"):
            narrow.node_pos([5, 300])
        self.assertEqual(narrow.nodes.index[narrow.node_pos([44, 5])].tolist(), [44, 5])

    def test_unknown_ids_raise_and_are_named(self):
        net = toy_network()
        with self.assertRaisesRegex(ap.errors.DataError, "77"):
            net.node_pos([10, 77])
        with self.assertRaisesRegex(ap.errors.DataError, "10:30:0"):
            net.edge_pos(["10:20:0", "10:30:0"])

    def test_ids_that_are_no_integers_are_unknown_to_an_integer_network(self):
        net = toy_network()
        cases = {
            "30.5": [30.5],
            "nan": [30.0, np.nan],
            "NA": pd.array([30, None], dtype="Int64"),
            "inf": [np.inf],
            "'30'": ["30"],
        }
        for message, ids in cases.items():
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                net.node_pos(ids)
        one = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [], [])
        with self.assertRaisesRegex(DataError, "True"):  # True == 1 in Python
            one.node_pos([True])


if __name__ == "__main__":
    unittest.main()
