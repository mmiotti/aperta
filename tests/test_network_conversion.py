"""Tests for `aperta.network`: networks from and to networkx graphs, the lines of the edges, and the
link between the two directions of a street.

The toy town used by most tests (coordinates in meters):

    4 --------- 3 )      1 and 2 are joined by two streets: key 0 straight on, key 1 over (50, 30)
    |           |        2 - 3 bends at (120, 40), and 3 - 3 is a loop road
    1 ========= 2        8 - 9 is a street that nothing joins to the rest

As an undirected graph every street leads both ways, as a directed one only as listed in `STREETS`.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from geopandas.testing import assert_geodataframe_equal
from shapely import LineString, MultiLineString, Point

import aperta as ap
from tests.towns import by_edge, edge_ids

NODES = {9: (500, 0), 8: (400, 0), 2: (100, 0), 1: (0, 0), 3: (100, 80), 4: (0, 80)}

# (u, v, key): length and name (None: the attribute is not there)
STREETS = {
    (8, 9, 0): (100.0, "Far Lane"),
    (1, 2, 0): (100.0, "Main Street"),
    (1, 2, 1): (117.0, None),
    (2, 3, 0): (90.0, "Bend"),
    (3, 3, 0): (60.0, "Loop"),
    (3, 4, 0): (101.0, None),
    (4, 1, 0): (81.0, "West Street"),
}
LENGTHS = {edge: length for edge, (length, _) in STREETS.items()}

# The streets that are not straight, drawn from u to v
LINES = {
    (1, 2, 1): [(0, 0), (50, 30), (100, 0)],
    (2, 3, 0): [(100, 0), (120, 40), (100, 80)],
    (3, 3, 0): [(100, 80), (120, 80), (120, 100), (100, 80)],
}


def town_graph(kind):
    """The toy town as a networkx graph of the class `kind`."""
    graph = kind(crs="EPSG:2056")
    for node, (x, y) in NODES.items():
        graph.add_node(node, x=x, y=y, elevation=500.0 + node)
    for (u, v, key), (length, name) in STREETS.items():
        attributes = {"length": length} | ({"name": name} if name else {})
        if (u, v, key) in LINES:
            attributes["geometry"] = LineString(LINES[u, v, key])
        graph.add_edge(u, v, **({"key": key} if graph.is_multigraph() else {}), **attributes)
    return graph


class FromNetworkxTests(unittest.TestCase):
    def test_directed_graph_keeps_its_edges_nodes_and_attributes(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph))
        self.assertEqual(by_edge(net, "length"), LENGTHS)
        self.assertEqual(by_edge(net, "name"), {e: name for e, (_, name) in STREETS.items()})
        self.assertEqual(list(net.edges.columns), ["u", "v", "key", "length", "name"])
        nodes = net.nodes
        self.assertEqual({i: (p.x, p.y) for i, p in nodes.geometry.items()}, NODES)
        self.assertEqual(nodes["elevation"].to_dict(), {node: 500.0 + node for node in NODES})
        self.assertEqual(list(nodes.columns), ["eligible", "elevation", "geometry"])
        self.assertEqual(net.crs, "EPSG:2056")

    def test_undirected_edge_leads_both_ways_and_a_self_loop_stays_one_edge(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiGraph))
        # Six streets both ways and the loop, each with the values of its street
        both_ways = {
            (8, 9, 0): "Far Lane",
            (9, 8, 0): "Far Lane",
            (1, 2, 0): "Main Street",
            (2, 1, 0): "Main Street",
            (1, 2, 1): None,
            (2, 1, 1): None,
            (2, 3, 0): "Bend",
            (3, 2, 0): "Bend",
            (3, 3, 0): "Loop",
            (3, 4, 0): None,
            (4, 3, 0): None,
            (4, 1, 0): "West Street",
            (1, 4, 0): "West Street",
        }
        self.assertEqual(by_edge(net, "name"), both_ways)
        lengths = by_edge(net, "length")
        self.assertEqual((lengths[1, 2, 1], lengths[2, 1, 1], lengths[2, 1, 0]), (117, 117, 100))

    def test_graphs_without_parallel_edges_have_the_key_0(self):
        # networkx keeps the last one of the two streets between 1 and 2
        directed = ap.Network.from_networkx(town_graph(nx.DiGraph))
        self.assertEqual(set(edge_ids(directed)), set(STREETS) - {(1, 2, 1)})
        self.assertEqual(by_edge(directed, "length")[1, 2, 0], 117)
        both_ways = ap.Network.from_networkx(town_graph(nx.Graph))
        self.assertEqual(len(both_ways.edges), 11)
        self.assertEqual(by_edge(both_ways, "length")[2, 1, 0], 117)

    def test_graph_without_edges_attributes_or_crs(self):
        graph = nx.MultiGraph()
        graph.add_node("a", x=0, y=0)
        graph.add_node("b", x=1, y=0)
        net = ap.Network.from_networkx(graph)
        self.assertEqual((len(net.nodes), len(net.edges), net.crs), (2, 0, None))

    def test_node_without_coordinates_raises_and_is_named(self):
        graph = town_graph(nx.MultiDiGraph)
        del graph.nodes[3]["x"]
        with self.assertRaisesRegex(ap.errors.DataError, r"`x` or `y` is missing .* \[3\]"):
            ap.Network.from_networkx(graph)

    def test_graph_is_not_changed(self):
        graph = town_graph(nx.MultiGraph)
        ap.Network.from_networkx(graph)
        self.assertTrue(nx.utils.graphs_equal(graph, town_graph(nx.MultiGraph)))

    def test_list_becomes_its_first_element(self):
        graph = nx.MultiDiGraph()
        graph.add_node(1, x=0, y=0, ref=["a", "b"])
        graph.add_node(2, x=1, y=0, ref="c")
        graph.add_edge(1, 2, lanes=[2, 3], highway="primary", bridge=[])
        graph.add_edge(2, 1, lanes=1, highway=["path", "steps"], bridge="yes")
        net = ap.Network.from_networkx(graph)
        self.assertEqual(net.nodes["ref"].to_dict(), {1: "a", 2: "c"})
        self.assertEqual(by_edge(net, "lanes"), {(1, 2, 0): 2, (2, 1, 0): 1})
        self.assertEqual(by_edge(net, "highway"), {(1, 2, 0): "primary", (2, 1, 0): "path"})
        self.assertEqual(by_edge(net, "bridge"), {(1, 2, 0): None, (2, 1, 0): "yes"})

    def test_boolean_attribute_that_an_edge_or_a_node_lacks_raises(self):
        graph = town_graph(nx.MultiDiGraph)
        graph.edges[1, 2, 0]["oneway"] = True
        with self.assertRaisesRegex(ap.errors.DataError, "`oneway`.*gaps"):
            ap.Network.from_networkx(graph)
        nx.set_edge_attributes(graph, False, "oneway")
        ap.Network.from_networkx(graph)  # on every edge, it loads
        graph.nodes[1]["signal"] = True
        with self.assertRaisesRegex(ap.errors.DataError, "`signal`.*gaps"):
            ap.Network.from_networkx(graph)
        nx.set_node_attributes(graph, False, "signal")
        ap.Network.from_networkx(graph)  # and on every node

    def test_integer_attribute_that_an_edge_or_a_node_lacks(self):
        # networkx takes a gap in a table over as pandas writes it, `pd.NA`
        table = pd.DataFrame({"u": [1, 2], "v": [2, 1], "lanes": pd.array([2, None], "Int64")})
        graph = nx.from_pandas_edgelist(table, "u", "v", True, nx.MultiDiGraph)
        self.assertIs(graph.edges[2, 1, 0]["lanes"], pd.NA)
        nx.set_node_attributes(graph, {1: {"x": 0, "y": 0, "level": 3}, 2: {"x": 1, "y": 0}})
        net = ap.Network.from_networkx(graph)
        self.assertEqual(by_edge(net, "lanes"), {(1, 2, 0): 2, (2, 1, 0): None})
        self.assertEqual(net.nodes["level"].dropna().to_dict(), {1: 3})
        self.assertEqual(net.to_networkx().edges[2, 1, 0], {})
        # An H3 id, which would be another cell as a float
        graph.nodes[1]["cell"] = 631_243_922_056_054_783
        with self.assertRaisesRegex(ap.errors.DataError, r"`cell`.*2\*\*53"):
            ap.Network.from_networkx(graph)


def twins(net):
    """`{(u, v, key): the id of the same street's other direction}`, None where there is none."""
    ids = edge_ids(net)
    return {edge: ids[pos] if pos >= 0 else None for edge, pos in zip(ids, net._reverse_of)}


class ReverseOfTests(unittest.TestCase):
    TWINS = {
        (8, 9, 0): (9, 8, 0),
        (9, 8, 0): (8, 9, 0),
        (1, 2, 0): (2, 1, 0),
        (2, 1, 0): (1, 2, 0),
        (1, 2, 1): (2, 1, 1),
        (2, 1, 1): (1, 2, 1),
        (2, 3, 0): (3, 2, 0),
        (3, 2, 0): (2, 3, 0),
        (3, 3, 0): None,
        (3, 4, 0): (4, 3, 0),
        (4, 3, 0): (3, 4, 0),
        (4, 1, 0): (1, 4, 0),
        (1, 4, 0): (4, 1, 0),
    }

    def test_the_two_directions_of_an_undirected_edge_are_linked(self):
        self.assertEqual(twins(ap.Network.from_networkx(town_graph(nx.MultiGraph))), self.TWINS)

    def test_edges_of_a_directed_graph_have_no_link(self):
        graph = town_graph(nx.MultiDiGraph)
        graph.add_edge(2, 1, key=0, length=100.0)  # also where there is an edge back
        net = ap.Network.from_networkx(graph)
        self.assertEqual(set(twins(net).values()), {None})

    def test_links_stay_with_added_columns(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiGraph))
        net = net.with_edge_columns(a=np.zeros(13)).with_node_columns(b=net.nodes["elevation"])
        self.assertEqual(twins(net), self.TWINS)

    def test_links_of_random_graphs_before_and_after_prune(self):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            graph = nx.MultiGraph()
            graph.add_nodes_from((i, {"x": i, "y": 0}) for i in rng.permutation(63).tolist())
            graph.add_edges_from(rng.integers(0, 60, (45, 2)).tolist())
            # The network stores a triangle before the streets with dead ends
            graph.add_edges_from([(60, 61), (61, 62), (62, 60)])
            net = ap.Network.from_networkx(graph)
            pruned = net.prune()
            before = net.edge_pos(pruned.edges)
            self.assertTrue((before != np.arange(len(before))).any())  # so links are renumbered
            for each in (net, pruned):
                expected = {(u, v, k): (v, u, k) if u != v else None for u, v, k in edge_ids(each)}
                self.assertEqual(twins(each), expected)


def lines(net):
    """`{(u, v, key): the points of the edge's line}` from `to_gdfs`."""
    edges = net.to_gdfs()[1]
    return {edge: list(line.coords) for edge, line in zip(edge_ids(net), edges.geometry)}


class LineTests(unittest.TestCase):
    # A straight street has the line between its nodes
    ONE_WAY = LINES | {
        (8, 9, 0): [(400, 0), (500, 0)],
        (1, 2, 0): [(0, 0), (100, 0)],
        (3, 4, 0): [(100, 80), (0, 80)],
        (4, 1, 0): [(0, 80), (0, 0)],
    }
    BOTH_WAYS = ONE_WAY | {
        (2, 1, 1): [(100, 0), (50, 30), (0, 0)],
        (3, 2, 0): [(100, 80), (120, 40), (100, 0)],
        (9, 8, 0): [(500, 0), (400, 0)],
        (2, 1, 0): [(100, 0), (0, 0)],
        (4, 3, 0): [(0, 80), (100, 80)],
        (1, 4, 0): [(0, 0), (0, 80)],
    }

    def test_tables_of_nodes_and_edges_with_their_shapes(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph))
        nodes, edges = net.to_gdfs()
        assert_geodataframe_equal(nodes, net.nodes)
        self.assertEqual(edges.crs, "EPSG:2056")
        self.assertEqual(edges.active_geometry_name, "geometry")
        # Without the lines, the table is `edges`, so results per edge fit both
        pd.testing.assert_frame_equal(pd.DataFrame(edges.drop(columns="geometry")), net.edges)
        self.assertEqual(lines(net), self.ONE_WAY)

    def test_lines_of_an_undirected_graph_lead_from_u_to_v_in_both_directions(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiGraph))
        self.assertEqual(lines(net), self.BOTH_WAYS)

    def test_line_that_says_nothing_about_its_direction_stays_as_it_is_on_the_first_edge(self):
        # Of the two directions, the one that comes first in the network keeps the line
        for name, x, points in (
            ("closed line", 100, [(0, 0), (5, 0), (5, 5), (0, 0)]),
            ("two nodes at one place", 0, [(0, 0), (5, 0), (5, 5)]),
        ):
            graph = nx.MultiGraph()
            graph.add_nodes_from([(1, {"x": 0, "y": 0}), (2, {"x": x, "y": 0})])
            graph.add_edge(1, 2, geometry=LineString(points))
            net = ap.Network.from_networkx(graph)
            first, second = edge_ids(net)
            with self.subTest(name):
                self.assertEqual(lines(net), {first: points, second: points[::-1]})

    def test_undirected_view_of_a_directed_graph_gives_both_directions_one_set_of_values(self):
        # The view keeps the attributes of 1 -> 2 and of 2 -> 1 apart, but lists one edge
        there = [(0, 0), (50, 30), (100, 0)]
        for kind in (nx.MultiDiGraph, nx.DiGraph):
            graph = kind()
            graph.add_nodes_from([(1, {"x": 0, "y": 0}), (2, {"x": 100, "y": 0})])
            graph.add_edge(1, 2, time=10.0, geometry=LineString(there))
            graph.add_edge(2, 1, time=12.0, geometry=LineString([(100, 0), (50, -30), (0, 0)]))
            view = graph.to_undirected(as_view=True)
            with self.subTest(kind):
                self.assertEqual(list(view.edges(data="time")), [(1, 2, 10.0)])
                net = ap.Network.from_networkx(view)
                self.assertEqual(by_edge(net, "time"), {(1, 2, 0): 10.0, (2, 1, 0): 10.0})
                self.assertEqual(lines(net), {(1, 2, 0): there, (2, 1, 0): there[::-1]})

    def test_lines_that_end_beside_their_nodes_are_turned_by_the_nearer_end(self):
        # As after moving nodes: the line from about 2 to about 1 belongs to (2, 1)
        graph = nx.MultiGraph()
        graph.add_nodes_from([(1, {"x": 0, "y": 0}), (2, {"x": 100, "y": 0})])
        graph.add_edge(1, 2, geometry=LineString([(97, 2), (50, 9), (4, -1)]))
        found = lines(ap.Network.from_networkx(graph))
        self.assertEqual(found[2, 1, 0], [(97, 2), (50, 9), (4, -1)])
        self.assertEqual(found[1, 2, 0], [(4, -1), (50, 9), (97, 2)])

    def test_line_from_v_to_u_of_a_directed_edge_raises(self):
        # `to_directed` gives both directions of a street the one line it has, so of the six
        # streets the two that are drawn lead backward once each
        graph = town_graph(nx.MultiGraph).to_directed()
        with self.assertRaisesRegex(ap.errors.DataError, "2 edges lead from `v` to `u`") as raised:
            ap.Network.from_networkx(graph)
        for edge in ("2:1:1", "3:2:0"):
            self.assertIn(edge, str(raised.exception))

        # The same for lines in an array, for a network that is new and for one that is there
        nodes, edges = ([1, 2], [0, 100], [0, 0]), {"u": [1, 2], "v": [2, 1], "key": [0, 0]}
        plain = ap.Network.from_arrays(*nodes, **edges)
        there, back = LineString([(0, 0), (50, 30), (100, 0)]), LineString([(100, 0), (0, 0)])
        for passed, edge in (([there, there], "2:1:0"), ([back, None], "1:2:0")):
            with self.subTest(edge):
                with self.assertRaisesRegex(ap.errors.DataError, f"1 edges lead .*{edge}"):
                    plain.with_edge_columns(pd.DataFrame({**edges, "geometry": passed}))
                with self.assertRaisesRegex(ap.errors.DataError, f"1 edges lead .*{edge}"):
                    ap.Network.from_arrays(*nodes, **edges, edge_columns={"geometry": passed})

    def test_line_of_a_directed_edge_that_ends_beside_its_nodes_is_kept(self):
        # As after moving nodes: it still leads from about 1 to about 2
        points = [(4, -1), (50, 9), (97, 2)]
        # Both ends are nearer to node 1, and the second more so: they do not say where it leads
        at_one_node = [(4, 30), (4.5, 0)]
        graph = nx.MultiDiGraph()
        graph.add_nodes_from([(1, {"x": 0, "y": 0}), (2, {"x": 100, "y": 0})])
        for kept in (points, at_one_node):
            with self.subTest(kept):
                graph.add_edge(1, 2, key=0, geometry=LineString(kept))
                self.assertEqual(lines(ap.Network.from_networkx(graph)), {(1, 2, 0): kept})

        # Turned around, the first one is refused: each end is nearer to the other node
        graph.add_edge(1, 2, key=0, geometry=LineString(points[::-1]))
        with self.assertRaisesRegex(ap.errors.DataError, "1 edges lead from `v` to `u`"):
            ap.Network.from_networkx(graph)

    def test_lines_are_passed_like_any_other_column(self):
        u, v, key = zip(*STREETS)
        x, y = zip(*NODES.values())
        in_order = [LineString(LINES[e]) if e in LINES else None for e in STREETS]
        plain = ap.Network.from_arrays(list(NODES), x, y, u, v, key)
        table = pd.DataFrame({"u": u, "v": v, "key": key, "geometry": in_order})
        by_position = plain.with_edge_columns(table).to_gdfs()[1].geometry
        straight = plain.to_gdfs()[1].geometry
        for name, net in {
            "from_arrays": ap.Network.from_arrays(
                list(NODES), x, y, u, v, key, edge_columns={"geometry": in_order}
            ),
            "table": plain.with_edge_columns(table),
            "GeoDataFrame": plain.with_edge_columns(gpd.GeoDataFrame(table)),
            "keyword": plain.with_edge_columns(geometry=by_position),
            "NaN for a gap": plain.with_edge_columns(
                table.assign(geometry=[np.nan if line is None else line for line in in_order])
            ),
            "replaced": plain.with_edge_columns(geometry=straight).with_edge_columns(table),
        }.items():
            with self.subTest(name):
                self.assertEqual(lines(net), self.ONE_WAY)

    def test_lines_in_another_crs_than_the_network_s_raise(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph))  # in EPSG:2056
        own = net.to_gdfs()[1]
        degrees = own.set_crs("EPSG:4326", allow_override=True)  # the label is what is compared
        without = own.set_crs(None, allow_override=True)
        columns = ["u", "v", "key", "geometry"]

        def from_arrays(lines, crs="EPSG:2056"):
            x, y = net.nodes.geometry.x, net.nodes.geometry.y
            ends = (own["u"], own["v"], own["key"])
            return ap.Network.from_arrays(
                net.nodes.index, x, y, *ends, crs=crs, edge_columns=lines[["geometry"]]
            )

        ways = {
            "keyword": lambda lines: net.with_edge_columns(geometry=lines.geometry),
            "array of a GeoSeries": lambda lines: net.with_edge_columns(
                geometry=lines.geometry.values
            ),
            "GeoDataFrame": lambda lines: net.with_edge_columns(lines[columns]),
            # Such as a table of speeds that the lines were merged into
            "plain table": lambda lines: net.with_edge_columns(pd.DataFrame(lines[columns])),
            "from_arrays": from_arrays,
        }
        for name, add in ways.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ap.errors.DataError, "EPSG:4326 .* EPSG:2056.*to_crs"):
                    add(degrees)
                self.assertEqual(lines(add(own)), self.ONE_WAY)  # the network's own CRS
                self.assertEqual(lines(add(without)), self.ONE_WAY)  # lines without one
        # The network's CRS in another form, and a network without one
        self.assertEqual(lines(from_arrays(own, crs=2056)), self.ONE_WAY)
        with self.assertRaisesRegex(ap.errors.DataError, "EPSG:2056 .* no CRS"):
            from_arrays(own, crs=None)

    def test_network_without_lines_or_edges(self):
        graph = town_graph(nx.MultiDiGraph)
        for edge in LINES:
            del graph.edges[edge]["geometry"]
        straight = {(u, v, key): [NODES[u], NODES[v]] for u, v, key in STREETS}
        self.assertEqual(lines(ap.Network.from_networkx(graph)), straight)
        nodes, edges = ap.Network.from_arrays([1, 2], [0, 1], [0, 0], [], []).to_gdfs()
        self.assertEqual((len(nodes), len(edges), edges.crs), (2, 0, None))
        self.assertEqual(list(edges.columns), ["u", "v", "key", "geometry"])

    def test_geometry_that_is_no_line_raises(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph))
        line = LineString([(0, 0), (1, 1)])
        for other in (Point(0, 0), MultiLineString([line]), "LINESTRING (0 0, 1 1)", 5):
            with self.subTest(other), self.assertRaisesRegex(ap.errors.DataError, "LineString"):
                net.with_edge_columns(geometry=[line] * 6 + [other])


class ToNetworkxTests(unittest.TestCase):
    def test_directed_graph_comes_back_as_it_was(self):
        # An attribute that a node or an edge lacks is not there, rather than missing
        graph = town_graph(nx.MultiDiGraph)
        back = ap.Network.from_networkx(graph).to_networkx()
        self.assertIs(type(back), nx.MultiDiGraph)
        self.assertEqual(back.graph["crs"], "EPSG:2056")
        self.assertEqual(dict(back.nodes), dict(graph.nodes))
        self.assertEqual(dict(back.edges), dict(graph.edges))

    def test_undirected_graph_comes_back_with_an_edge_for_each_direction(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiGraph))
        back = net.to_networkx()
        self.assertEqual(set(back.edges(keys=True)), set(ReverseOfTests.TWINS))
        self.assertEqual(list(back.edges[2, 1, 1]["geometry"].coords), LineTests.BOTH_WAYS[2, 1, 1])
        self.assertEqual(back.edges[2, 1, 0], {"length": 100.0, "name": "Main Street"})
        self.assertEqual(by_edge(ap.Network.from_networkx(back), "name"), by_edge(net, "name"))

    def test_coordinates_are_those_of_the_network_whatever_its_columns_are_called(self):
        # Such as the degrees that a table from OSMnx keeps in `x` and `y` after `to_crs`
        degrees = pd.DataFrame({"x": 7.44, "y": 46.95}, index=list(NODES))
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph)).with_node_columns(**degrees)
        graph = net.to_networkx()
        self.assertEqual({i: (node["x"], node["y"]) for i, node in graph.nodes.items()}, NODES)

    def test_values_are_plain_python_objects(self):
        # Not NumPy's numbers, which are of another type than those of the graph that came in
        net = ap.Network.from_arrays(
            [1, 2],
            [0, 1],
            [0, 0],
            [1],
            [2],
            node_columns={"signal": [True, False]},
            edge_columns={"lanes": [2], "name": ["Main Street"], "length": [1.5]},
        )
        graph = net.to_networkx()
        values = [*graph.nodes, *graph.nodes[1].values()]
        for edge in graph.edges(keys=True, data=True):
            values += [*edge[:3], *edge[3].values()]
        self.assertEqual({type(value) for value in values}, {int, float, bool, str})
        self.assertIsNone(graph.graph["crs"])

    def test_integer_categories_with_a_gap_come_out_exactly(self):
        # Two H3 ids that are the same number as floats, which a gap makes of integers in an array
        cells = [631_243_922_056_054_783, 631_243_922_056_054_784, None]
        columns = {"cell": pd.Categorical(cells)}
        u, v = [1, 2, 3], [2, 3, 1]
        net = ap.Network.from_arrays(u, [0, 1, 2], [0, 0, 0], u, v, edge_columns=columns)
        found = {tail: cell for tail, _, cell in net.to_networkx().edges(data="cell")}
        self.assertEqual(found, dict(zip(u, cells)))
        self.assertIs(type(found[1]), int)

    def test_changing_the_graph_does_not_change_the_network(self):
        net = ap.Network.from_networkx(town_graph(nx.MultiDiGraph))
        graph = net.to_networkx()
        graph.edges[1, 2, 0]["length"] = -1.0
        graph.remove_node(3)
        self.assertEqual(by_edge(net, "length"), LENGTHS)


# One street from node 1 to node 4 of three ways that differ in class and speed limit, a one-way
# street from 4 to 5, and a side street from 4 to 6
OSM_FILE = """<?xml version="1.0"?>
<osm version="0.6">
  <node id="1" lon="7.440" lat="46.950"/>
  <node id="2" lon="7.442" lat="46.950"/>
  <node id="3" lon="7.442" lat="46.952"/>
  <node id="4" lon="7.444" lat="46.952"/>
  <node id="5" lon="7.446" lat="46.952"/>
  <node id="6" lon="7.444" lat="46.955"><tag k="highway" v="turning_circle"/></node>
  <way id="11"><nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="residential"/><tag k="maxspeed" v="30"/><tag k="name" v="A"/></way>
  <way id="12"><nd ref="2"/><nd ref="3"/>
    <tag k="highway" v="tertiary"/><tag k="maxspeed" v="50"/><tag k="name" v="A"/></way>
  <way id="13"><nd ref="3"/><nd ref="4"/>
    <tag k="highway" v="tertiary"/><tag k="name" v="A"/></way>
  <way id="14"><nd ref="4"/><nd ref="5"/>
    <tag k="highway" v="primary"/><tag k="oneway" v="yes"/><tag k="lanes" v="2"/></way>
  <way id="15"><nd ref="4"/><nd ref="6"/><tag k="highway" v="residential"/></way>
</osm>
"""


@unittest.skipUnless(importlib.util.find_spec("osmnx"), "needs osmnx (`osm` extra)")
class OsmnxTests(unittest.TestCase):
    """Graphs as OSMnx returns them, read from a small OSM file."""

    @classmethod
    def setUpClass(cls):
        import osmnx

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "town.osm"
            path.write_text(OSM_FILE)
            cls.graph = osmnx.graph_from_xml(path, retain_all=True)
        cls.projected = osmnx.project_graph(cls.graph, to_crs="EPSG:2056")
        cls.undirected = osmnx.convert.to_undirected(cls.projected)
        cls.consolidated = osmnx.consolidate_intersections(cls.projected, tolerance=5)
        cls.graph_to_gdfs = staticmethod(osmnx.graph_to_gdfs)
        cls.project_graph = staticmethod(osmnx.project_graph)

    def test_graph_loads_in_one_call(self):
        merged = self.graph.edges[1, 4, 0]
        self.assertEqual(set(merged["highway"]), {"residential", "tertiary"})
        self.assertIsInstance(merged["osmid"], list)
        for name in ("graph", "projected", "undirected", "consolidated"):
            graph = getattr(self, name)
            net = ap.Network.from_networkx(graph)
            with self.subTest(name):
                self.assertEqual(net.crs, graph.graph["crs"])
                self.assertEqual(len(net.nodes), 4)
                self.assertEqual(len(net.edges), 6 if name == "undirected" else 5)
                self.assertEqual(net.edges["length"].dtype, float)

    def test_values_of_merged_ways_and_of_single_ones(self):
        net = ap.Network.from_networkx(self.graph)
        classes = by_edge(net, "highway")
        # The order of OSMnx's lists is not the order of the ways, so which class it is may differ
        for merged in [(1, 4, 0), (4, 1, 0)]:
            self.assertEqual(classes[merged], self.graph.edges[merged]["highway"][0])
        self.assertEqual(classes[4, 5, 0], "primary")
        lanes = {(1, 4, 0): None, (4, 1, 0): None, (4, 5, 0): "2", (4, 6, 0): None, (6, 4, 0): None}
        self.assertEqual(by_edge(net, "lanes"), lanes)
        self.assertEqual(by_edge(net, "osmid")[4, 5, 0], 14)

    def test_lines_are_those_of_osmnx(self):
        for name in ("projected", "consolidated"):
            graph = getattr(self, name)
            with self.subTest(name):
                expected = self.graph_to_gdfs(graph, nodes=False).geometry
                self.assertEqual(
                    lines(ap.Network.from_networkx(graph)),
                    {edge: list(line.coords) for edge, line in expected.items()},
                )

    def test_both_directions_of_the_undirected_graph_have_the_lines_of_the_directed_one(self):
        directed = lines(ap.Network.from_networkx(self.projected))
        both_ways = lines(ap.Network.from_networkx(self.undirected))
        self.assertEqual(both_ways.pop((5, 4, 0)), directed[4, 5, 0][::-1])  # the one-way street
        self.assertEqual(both_ways, directed)

    def test_undirected_graph_that_projecting_it_made_directed_raises(self):
        graph = self.project_graph(self.undirected, to_crs="EPSG:2056")
        self.assertTrue(graph.is_directed())
        with self.assertRaisesRegex(ap.errors.DataError, "from `v` to `u`"):
            ap.Network.from_networkx(graph)

    def test_osmnx_reads_the_exported_graph(self):
        net = ap.Network.from_networkx(self.projected)
        edges = self.graph_to_gdfs(net.to_networkx(), nodes=False)
        found = {edge: list(line.coords) for edge, line in edges.geometry.items()}
        self.assertEqual(found, lines(net))


if __name__ == "__main__":
    unittest.main()
