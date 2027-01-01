"""Tests for `Network.save` and `Network.load`.

What is expected of a loaded network is the network that was saved, so most tests compare the two:
their tables, order, coordinate system, lines and links between directions.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import networkx as nx
import numpy as np
import pandas as pd
import pyproj
from shapely import LineString

import aperta as ap
from aperta.errors import DataError
from tests.towns import INF, NAN, random_town


class FilesTests(unittest.TestCase):
    """A test with a folder of its own, `self.folder`."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def saved_and_loaded(self, net, name="town"):
        net.save(self.folder / name)
        return ap.Network.load(self.folder / name)

    def assert_same_network(self, net, expected):
        """The same nodes, edges, columns and lines in the same order, of the same types. Numbers
        are equal in every digit, and lines in every point and its place in the line."""
        for table, expected_table in zip(net.to_gdfs(), expected.to_gdfs()):
            # As bytes: two lines with the same points in another order would count as equal
            pd.testing.assert_frame_equal(table.to_wkb(), expected_table.to_wkb(), check_exact=True)
        self.assertEqual(net.crs, expected.crs)
        self.assertEqual(net.fingerprint, expected.fingerprint)
        self.assertEqual(repr(net), repr(expected))
        np.testing.assert_array_equal(net._reverse_of, expected._reverse_of)


def two_way_town():
    """A town of two-way streets from an undirected graph, with a loop road, parallel streets and
    parts that nothing joins to the rest. In turn, a street has no line, a bend, a line with
    heights, or an empty one."""
    rng = np.random.default_rng(0)
    graph = nx.MultiGraph(crs="EPSG:2056")
    xy = rng.uniform(0, 1000, (40, 2))
    graph.add_nodes_from((i, {"x": x, "y": y}) for i, (x, y) in enumerate(xy))
    for i, (u, v) in enumerate(rng.integers(0, 40, (45, 2)).tolist() + [(5, 5), (6, 7), (6, 7)]):
        bend = [xy[u], rng.uniform(0, 1000, 2), xy[v]]
        heights = [(*point, 400.0 + i) for point in bend]
        line = [None, LineString(bend), LineString(heights), LineString()][i % 4]
        graph.add_edge(u, v, name=f"Street {i}", geometry=line)
    return ap.Network.from_networkx(graph)


class RoundTripTests(FilesTests):
    def test_a_loaded_network_is_the_one_that_was_saved(self):
        net = random_town(np.random.default_rng(1))
        self.assert_same_network(self.saved_and_loaded(net), net)

    def test_lines_and_links_between_directions_come_back(self):
        net = two_way_town()
        loaded = self.saved_and_loaded(net)
        self.assert_same_network(loaded, net)
        # `to_gdfs` draws a straight line where there is none; the gaps are gaps still
        lines, expected = (each.to_networkx().edges(data="geometry") for each in (loaded, net))
        self.assertEqual(list(lines), list(expected))
        kinds = {None if line is None else (line.has_z, line.is_empty) for *_, line in lines}
        self.assertEqual(kinds, {None, (False, False), (True, False), (False, True)})

    def test_the_order_is_the_saved_one(self):
        # Not the one that `from_arrays` would give: here `prune` left gaps in it
        pruned = two_way_town().prune()
        self.assert_same_network(self.saved_and_loaded(pruned), pruned)
        nodes, edges = pruned.nodes, pruned.edges
        again = ap.Network.from_arrays(
            nodes.index, nodes.geometry.x, nodes.geometry.y, edges["u"], edges["v"], edges["key"]
        )
        self.assertNotEqual(again.fingerprint, pruned.fingerprint)

    def test_node_ids_keep_their_type(self):
        for ids in (
            ["01", "1", "Zürich HB"],
            np.array([3, 1, 2], np.int32),
            np.array([2**64 - 1, 1, 2], np.uint64),
        ):
            with self.subTest(ids):
                net = ap.Network.from_arrays(ids, [0, 1, 2], [0, 0, 0], ids, np.roll(ids, 1))
                loaded = self.saved_and_loaded(net, name=str(ids[0]))
                self.assert_same_network(loaded, net)
                self.assertEqual(loaded.node_pos(ids).tolist(), net.node_pos(ids).tolist())

    def test_columns_of_every_type_keep_their_values_and_gaps(self):
        sizes = pd.CategoricalDtype(["small", "large", "huge"], ordered=True)
        columns = {
            "float": [0.1, NAN, INF],
            "float32": np.array([0.1, NAN, -INF], np.float32),
            "integer": np.array([2**62 + 1, 0, -1]),
            "int8": np.array([1, 2, 3], np.int8),
            "boolean": [True, False, True],
            "text": ["""Rue de l'Hôpital; "A"\n""", None, ""],
            "one text": ["same", "same", "same"],
            "category": pd.Categorical(["large", None, "small"], dtype=sizes),
            "category of numbers": pd.Categorical([30, None, 50]),
            "category of booleans": pd.Categorical([True, None, False]),
            "no value": [None, None, None],
        }
        ids = [7, 8, 9]
        net = ap.Network.from_arrays(
            ids, [0, 1, 2], [0, 0, 0], [7, 8, 9], [8, 9, 7], edge_columns=columns
        ).with_node_columns(pd.DataFrame(columns, index=pd.Index(ids, name="node_id")))
        self.assert_same_network(self.saved_and_loaded(net), net)

    def test_columns_have_any_name(self):
        # None of them would do as the name of a file, or two of them would share one
        names = ["cycleway:right", "a/b", "a_b", "speed", "Speed", "../up", "", " ", "ö", "n" * 300]
        net = random_town(np.random.default_rng(1))
        columns = {name: np.arange(len(net.edges)) + i for i, name in enumerate(names)}
        edges = self.saved_and_loaded(net.with_edge_columns(**columns)).edges
        self.assertEqual([edges[name][0] for name in names], list(range(10)))
        self.assertEqual([path.name for path in self.folder.iterdir()], ["town"])


def block(ids=(1, 2, 3, 4), x=(0, 100, 100, 0), key=(0, 0, 0, 0), crs="EPSG:2056", **edge_columns):
    """The one-way streets around a block, 1 -> 2 -> 3 -> 4 -> 1."""
    y = (0, 0, 80, 80)
    ends = ids, np.roll(ids, -1)
    return ap.Network.from_arrays(ids, x, y, *ends, key, crs=crs, edge_columns=edge_columns)


class ExistingDirectoryTests(FilesTests):
    def test_saving_again_adds_and_replaces_columns_and_keeps_the_others(self):
        length, surface, speed = [100, 80, 101, 81], ["ice", None, "snow", "ice"], [30, 50, 30, 30]
        twice, once = self.folder / "twice", self.folder / "once"
        block(length=length, surface=["paved", "dirt", "paved", None]).save(twice)
        block(surface=surface, speed=speed).save(twice)
        expected = block(length=length, surface=surface, speed=speed)
        self.assert_same_network(ap.Network.load(twice), expected)
        # The files of the replaced column are gone: there are as many as in one save of all three
        expected.save(once)
        self.assertEqual(len(list(twice.iterdir())), len(list(once.iterdir())))

    def test_another_structure_raises_and_leaves_the_directory_as_it_was(self):
        net = block(length=[100, 80, 101, 81])
        net.save(self.folder)
        files = sorted(path.name for path in self.folder.iterdir())
        both_ways = ap.Network.from_networkx(nx.MultiGraph(net.to_networkx()))
        speed = [30, 50, 30, 30]  # a column of each, which must not get written
        for differs, other in {
            "fingerprint.*node_id": block(ids=(1, 2, 3, 5), speed=speed),
            "fingerprint.*key": block(key=(0, 0, 1, 0), speed=speed),
            "in x": block(x=(0, 100, 100, 7), speed=speed),
            "in crs": block(crs="EPSG:21781", speed=speed),
            "crs": block(crs=None, speed=speed),
            "node_id": block(ids=("1", "2", "3", "4"), speed=speed),
            "head": both_ways,
        }.items():
            with self.subTest(differs), self.assertRaisesRegex(DataError, differs):
                other.save(self.folder)
        self.assert_same_network(ap.Network.load(self.folder), net)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), files)

    def test_other_links_between_the_same_edges_raise(self):
        # The fingerprint does not tell a two-way street from two one-way streets
        street = nx.Graph([(1, 2)])
        nx.set_node_attributes(street, {1: {"x": 0, "y": 0}, 2: {"x": 1, "y": 0}})
        two_way = ap.Network.from_networkx(street)
        one_ways = ap.Network.from_networkx(street.to_directed())
        self.assertEqual(two_way.fingerprint, one_ways.fingerprint)
        two_way.save(self.folder)
        with self.assertRaisesRegex(DataError, "in reverse_of"):
            one_ways.save(self.folder)

    def test_the_same_crs_in_another_notation_is_the_same(self):
        # The second one has no EPSG code to know it by
        for name, crs in {"swiss": "EPSG:2056", "own": "+proj=tmerc +lon_0=8 +k=0.99996"}.items():
            with self.subTest(name):
                block(crs=crs).save(self.folder / name)
                other = pyproj.CRS(crs).to_wkt("WKT1_GDAL" if name == "swiss" else "WKT2_2019")
                block(crs=other, speed=[1, 2, 3, 4]).save(self.folder / name)
                self.assertIn("speed", ap.Network.load(self.folder / name).edges)
                with self.assertRaisesRegex(DataError, "in crs"):
                    block(crs="+proj=tmerc +lon_0=9 +k=0.99996").save(self.folder / name)


def full_disk():
    """A disk that has space for the values of one column and none for the next."""
    effects = [mock.DEFAULT, OSError("No space left on device")]
    return mock.patch("numpy.save", wraps=np.save, side_effect=effects)


class IncompleteDirectoryTests(FilesTests):
    # Of these two, `surface` is written before `speed`
    COLUMNS = {"surface": ["ice"] * 4, "speed": [30, 50, 30, 100]}

    def test_a_save_that_fails_leaves_the_directory_as_it_was(self):
        length = [100, 80, 101, 81]
        net = block(surface=["paved", "gravel", "paved", None], length=length)
        net.save(self.folder)
        with full_disk(), self.assertRaisesRegex(OSError, "No space"):
            block(**self.COLUMNS).save(self.folder)
        self.assert_same_network(ap.Network.load(self.folder), net)
        block(surface=["snow"] * 4).save(self.folder)
        expected = block(surface=["snow"] * 4, length=length)
        self.assert_same_network(ap.Network.load(self.folder), expected)

    def test_a_first_save_that_fails_leaves_no_network(self):
        with full_disk(), self.assertRaisesRegex(OSError, "No space"):
            block(**self.COLUMNS).save(self.folder)
        with self.assertRaisesRegex(DataError, "no saved Network.*manifest.json"):
            ap.Network.load(self.folder)
        net = block(ids=(5, 6, 7, 8))
        self.assert_same_network(self.saved_and_loaded(net, name="."), net)

    def test_directory_that_is_not_there_raises(self):
        with self.assertRaisesRegex(DataError, "no saved Network.*elsewhere"):
            ap.Network.load(self.folder / "elsewhere")

    def test_directory_of_another_object_or_format_raises(self):
        block().save(self.folder)
        file = self.folder / "manifest.json"
        manifest = json.loads(file.read_text())
        for other in ({"object": "ODTable"}, {"version": 2}, {"object": None, "version": None}):
            with self.subTest(other):
                file.write_text(json.dumps(manifest | other))
                with self.assertRaisesRegex(DataError, "version 1 of a Network"):
                    ap.Network.load(self.folder)
                with self.assertRaisesRegex(DataError, "version 1 of a Network"):
                    block().save(self.folder)

    def test_manifest_that_names_a_file_outside_the_directory_raises(self):
        town, outside = self.folder / "town", self.folder / "outside.npy"
        block(speed=[30, 50, 30, 30]).save(town)
        np.save(outside, np.arange(4))
        manifest = json.loads((town / "manifest.json").read_text())
        for file in ("../outside.npy", str(outside), "sub/outside.npy", ".."):
            manifest["columns"]["edges"]["speed"]["files"] = [file]
            (town / "manifest.json").write_text(json.dumps(manifest))
            with self.subTest(file):
                with self.assertRaisesRegex(DataError, "`speed`.*did not write"):
                    ap.Network.load(town)
                # A save of that column would delete the file that the manifest names for it
                with self.assertRaisesRegex(DataError, "`speed`.*did not write"):
                    block(speed=[1, 2, 3, 4]).save(town)
        self.assertTrue(outside.exists())

    def test_column_file_with_too_few_rows_raises_and_names_the_column(self):
        # Such as one that was copied in from the directory of another network
        net = block(speed=[30, 50, 30, 30])
        net = net.with_node_columns(level=pd.Series([1, 2, 3, 4], index=[1, 2, 3, 4]))
        for what, name in (("nodes", "level"), ("edges", "speed")):
            folder = self.folder / name
            net.save(folder)
            file = next(folder.glob(f"*{name}*.npy"))
            np.save(file, np.load(file)[:3])
            with self.subTest(name):
                with self.assertRaisesRegex(DataError, f"`{name}` has 3 values for 4 {what}"):
                    ap.Network.load(folder)

    def test_files_of_two_networks_raise(self):
        block().save(self.folder)
        block(ids=(1, 2, 3, 5)).save(self.folder / "other")
        (self.folder / "other" / "structure.npz").replace(self.folder / "structure.npz")
        with self.assertRaisesRegex(DataError, "fingerprint"):
            ap.Network.load(self.folder)


if __name__ == "__main__":
    unittest.main()
