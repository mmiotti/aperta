"""Tests for `aperta.od`: tables of origin-destination pairs, and the builders of pairs."""

import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import aperta as ap
from aperta.errors import DataError


def toy_table():
    """Three homes and four shops, with the minutes between them:

    home 1: to a 5, to c 7      home 2: to none      home 3: to d 1, to a 2, to b 3
    """
    return ap.ODTable.from_arrays(
        [1, 2, 3],
        ["a", "b", "c", "d"],
        offsets=[0, 2, 2, 5],
        dest_pos=[0, 2, 3, 0, 1],
        columns={"minutes": [5.0, 7.0, 1.0, 2.0, 3.0], "is_open": [True, True, False, True, True]},
    )


def rows(table, column):
    """`(origin, destination, value)` of every pair, in the order of the table."""
    origins = table.orig_ids.repeat(np.diff(table.offsets))
    return list(zip(origins, table.dest_ids[table.dest_pos], table[column].tolist()))


class ODTableTests(unittest.TestCase):
    def test_a_table_holds_the_pairs_of_each_origin_with_their_values(self):
        table = toy_table()
        self.assertEqual(
            rows(table, "minutes"),
            [(1, "a", 5), (1, "c", 7), (3, "d", 1), (3, "a", 2), (3, "b", 3)],
        )
        self.assertEqual(table.offsets.tolist(), [0, 2, 2, 5])  # home 2 is there, without pairs
        self.assertEqual((table.orig_layer, table.dest_layer), ("orig", "dest"))

    def test_values_keep_their_type(self):
        columns = {"cost": np.ones(5, np.float32), "n": np.arange(5), "flag": np.ones(5, bool)}
        table = ap.ODTable.from_arrays([1], range(5), [0, 5], range(5), columns)
        self.assertEqual([table[name].dtype.kind for name in columns], ["f", "i", "b"])
        self.assertEqual(table["cost"].dtype, np.float32)

    def test_a_table_does_not_change_with_the_arrays_it_was_made_from_or_hands_out(self):
        offsets, dest_pos, minutes = np.array([0, 2]), np.array([1, 0]), np.array([3.0, 4.0])
        ids = np.array([10, 20])
        table = ap.ODTable.from_arrays([1], ids, offsets, dest_pos, {"minutes": minutes})
        for array in (offsets, dest_pos, minutes, ids):
            array[:] = 0
        self.assertEqual(rows(table, "minutes"), [(1, 20, 3), (1, 10, 4)])
        for handed_out in (table.offsets, table.dest_pos, table["minutes"]):
            with self.assertRaises(ValueError):
                handed_out[0] = 1

    def test_offsets_that_do_not_fit_the_rows_raise(self):
        # Two origins and three pairs: not from 0, not to 3, one too few, one too many, falling
        for offsets in ([1, 2, 3], [0, 1, 2], [0, 3], [0, 1, 2, 3], [0, 4, 3], [0.0, 1.0, 3.0]):
            with self.subTest(offsets=offsets), self.assertRaisesRegex(DataError, "offsets"):
                ap.ODTable.from_arrays([1, 2], ["a", "b"], offsets, [0, 1, 0])

    def test_destination_positions_outside_the_layer_raise(self):
        for dest_pos in ([0, 2], [-1, 0], [0.0, 1.0]):
            with self.subTest(dest_pos=dest_pos), self.assertRaisesRegex(DataError, "dest_pos"):
                ap.ODTable.from_arrays([1], ["a", "b"], [0, 2], dest_pos)

    def test_ids_that_are_repeated_or_missing_raise(self):
        for orig_ids, dest_ids in ([[1, 1], [5, 6]], [[1, 2], ["a", "a"]], [[1, 2], ["a", None]]):
            with self.subTest([orig_ids, dest_ids]), self.assertRaisesRegex(DataError, "_ids"):
                ap.ODTable.from_arrays(orig_ids, dest_ids, [0, 1, 2], [0, 1])

    def test_columns_that_are_not_one_number_per_pair_raise(self):
        for values in ([1.0], ["x", "y"], 1.0, None):
            with self.subTest(values=values), self.assertRaisesRegex(DataError, "minutes"):
                ap.ODTable.from_arrays([1], ["a", "b"], [0, 2], [0, 1], {"minutes": values})

    def test_a_column_the_table_does_not_have_raises_and_names_those_it_has(self):
        with self.assertRaisesRegex(DataError, "time_net.*minutes"):
            toy_table()["time_net"]

    def test_a_table_without_pairs_or_origins(self):
        table = ap.ODTable.from_arrays([1, 2], ["a"], [0, 0, 0], [])
        self.assertEqual((table.dest_pos.tolist(), table.offsets.tolist()), ([], [0, 0, 0]))
        self.assertEqual(ap.ODTable.from_arrays([], ["a"], [0], []).offsets.tolist(), [0])

    def test_filter_drops_pairs_and_keeps_the_layers(self):
        table = toy_table()
        near = table.filter(table["minutes"] < 3)
        self.assertEqual(rows(near, "minutes"), [(3, "d", 1), (3, "a", 2)])
        self.assertEqual(near["is_open"].tolist(), [False, True])
        self.assertEqual(near.offsets.tolist(), [0, 0, 0, 2])
        self.assertEqual(near.orig_ids.tolist(), [1, 2, 3])
        self.assertEqual(near.dest_ids.tolist(), ["a", "b", "c", "d"])
        self.assertEqual(len(table.dest_pos), 5)

    def test_a_mask_that_is_not_one_boolean_per_pair_raises(self):
        # Too short, positions in place of booleans, one per origin
        for mask in ([True], [0, 1, 2, 3, 4], [True] * 3):
            with self.subTest(mask=mask), self.assertRaisesRegex(DataError, "mask"):
                toy_table().filter(mask)

    def test_it_prints_its_layers_pairs_and_columns(self):
        text = repr(toy_table())
        for part in ("3 origins", "4 destinations", "5 pairs", "minutes", "is_open"):
            self.assertIn(part, text)


def layer(places, crs="EPSG:2056"):
    """A layer of points from `{id: (x, y)}`."""
    x, y = zip(*places.values()) if places else ((), ())
    return gpd.GeoDataFrame(index=list(places), geometry=gpd.points_from_xy(x, y), crs=crs)


def listed(pairs):
    """The pairs a builder lists, origin by origin: `{origin id: [destination id, ...]}`. Seen
    through `route`, on a ring road that joins the places of both layers."""
    ids = pairs.orig_ids.union(pairs.dest_ids)
    n = len(ids)
    ring = ap.Network.from_arrays(ids, range(n), [0] * n, ids, np.roll(ids, 1))
    table = ap.routing.route(ring, pairs, edge_weight=np.ones(n))
    groups = np.split(table.dest_ids[table.dest_pos], table.offsets[1:-1])
    return dict(zip(table.orig_ids, (list(group) for group in groups)))


class FlatTests(unittest.TestCase):
    """Homes and shops on one street; the numbers are their meters along it."""

    HOMES = layer({"h0": (0, 0), "h300": (300, 0), "h2000": (2000, 0)})
    SHOPS = layer({"s500": (500, 0), "s0": (0, 0), "s400": (400, 0)})

    def test_pairs_are_the_destinations_nearer_than_the_radius(self):
        # h0-s500 lies exactly at the radius: not in. h2000 has no shop near and stays, without
        # pairs. The destinations are in the order of their layer.
        self.assertEqual(
            listed(ap.od.flat(self.HOMES, self.SHOPS, 500)),
            {"h0": ["s0", "s400"], "h300": ["s500", "s0", "s400"], "h2000": []},
        )

    def test_a_place_is_paired_with_itself_unless_asked_not_to(self):
        homes = self.HOMES
        everything = {"h0": ["h0", "h300"], "h300": ["h0", "h300"], "h2000": ["h2000"]}
        others = {"h0": ["h300"], "h300": ["h0"], "h2000": []}
        self.assertEqual(listed(ap.od.flat(homes, homes, 500)), everything)
        self.assertEqual(listed(ap.od.flat(homes, homes, 500, include_self=False)), others)
        # Itself is the place of the same id, also where the two layers are not the same table
        some = homes.loc[["h2000", "h300"]]
        self.assertEqual(
            listed(ap.od.flat(some, homes, 500, include_self=False)),
            {"h2000": [], "h300": ["h0"]},
        )

    def test_without_a_limit_everything_is_near(self):
        everyone = {home: ["s500", "s0", "s400"] for home in self.HOMES.index}
        self.assertEqual(listed(ap.od.flat(self.HOMES, self.SHOPS, np.inf)), everyone)

    def test_equal_to_every_distance_measured_one_by_one(self):
        # Hectare cells: many pairs lie exactly at a radius of whole hectares
        grid = np.stack(np.meshgrid(np.arange(20), np.arange(15)), axis=-1).reshape(-1, 2)
        cells = layer(dict(enumerate(grid * 100 + [2_600_000, 1_200_000])))
        some = cells.sample(40, random_state=0)
        for r in [100, 500, 650.5]:
            near = listed(ap.od.flat(some, cells, r))
            for i in some.index:
                squared = ((grid - grid[i]) ** 2).sum(axis=1) * 100**2
                self.assertEqual(near[i], np.flatnonzero(squared < r**2).tolist())

    def test_a_distance_one_float_below_the_radius_is_nearer(self):
        # Hectare cells off the whole meters: five cells along a row are 500 m apart or, where
        # the coordinates round that way, the float before 500
        grid = np.stack(np.meshgrid(np.arange(14), np.arange(14)), axis=-1).reshape(-1, 2)
        rng = np.random.default_rng(0)
        n_one_below = 0
        for _ in range(10):
            xy = grid * 100 + rng.uniform(-40, 40, 2)
            cells = layer(dict(enumerate(xy)))
            apart = xy[:, None] - xy
            distance = np.sqrt(apart[..., 0] ** 2 + apart[..., 1] ** 2)
            pairs = ap.od.flat(cells, cells, 500)
            expected = {i: np.flatnonzero(row < 500).tolist() for i, row in enumerate(distance)}
            self.assertEqual(listed(pairs), expected)
            self.assertIn(f"{(distance < 500).sum():,} pairs", repr(pairs))
            others = ap.od.flat(cells, cells, 500, include_self=False)
            self.assertIn(f"{(distance < 500).sum() - len(cells):,} pairs", repr(others))
            n_one_below += (distance == np.nextafter(500, 0)).sum()
        self.assertGreater(n_one_below, 100)

    def test_a_polygon_counts_from_its_centroid(self):
        squares = gpd.GeoSeries([shapely.box(-50, -50, 50, 50)], index=["h0"], crs="EPSG:2056")
        self.assertEqual(listed(ap.od.flat(squares, self.SHOPS, 450)), {"h0": ["s0", "s400"]})

    def test_layers_without_places(self):
        none = layer({})
        no_pairs = {"h0": [], "h300": [], "h2000": []}
        self.assertEqual(listed(ap.od.flat(self.HOMES, none, 500)), no_pairs)
        self.assertEqual(listed(ap.od.flat(none, self.SHOPS, 500)), {})

    def test_layers_a_distance_cannot_be_measured_between_raise(self):
        in_degrees = layer({"a": (8.5, 47.4)}, crs="EPSG:4326")
        in_other_meters = self.SHOPS.set_crs("EPSG:32632", allow_override=True)
        nowhere = gpd.GeoSeries([shapely.Point(0, 0), None], index=["a", "b"], crs="EPSG:2056")
        for orig, dest, message in [
            (in_degrees, in_degrees, "EPSG:4326"),
            (self.HOMES, in_other_meters, "EPSG:32632"),
            (self.HOMES, nowhere, "'b'"),
            (self.HOMES, self.SHOPS.drop(columns="geometry"), "GeoDataFrame"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                ap.od.flat(orig, dest, 500)

    def test_places_listed_twice_raise(self):
        twice = self.HOMES.loc[["h0", "h0"]]
        with self.assertRaisesRegex(DataError, "h0"):
            ap.od.flat(twice, self.SHOPS, 500)

    def test_a_radius_that_is_not_a_positive_number_raises(self):
        for r in [0, -1, np.nan]:
            with self.subTest(r=r), self.assertRaisesRegex(DataError, "`r`"):
                ap.od.flat(self.HOMES, self.SHOPS, r)

    def test_it_prints_its_builder_layers_and_number_of_pairs(self):
        text = repr(ap.od.flat(self.HOMES, self.SHOPS, 500))
        for part in ("od.flat", "3 origins", "3 destinations", "500", "5 pairs"):
            self.assertIn(part, text)
        alone = repr(ap.od.flat(self.HOMES, self.HOMES, 500, include_self=False))
        self.assertIn("2 pairs", alone)


class AllReachedTests(unittest.TestCase):
    """The builder alone. Which pairs it stands for shows in `route` (`test_route`) and in
    `door_to_door` (`test_costs`)."""

    def test_it_names_two_layers_of_places_of_any_kind(self):
        # Only the ids are read: places need no coordinates, and none that fit together
        homes = layer({"h1": (8.5, 47.4), "h2": (8.6, 47.4)}, crs="EPSG:4326")
        shops = pd.DataFrame({"node_id": [7, 8, 9]}, index=["s1", "s2", "s3"])
        pairs = ap.od.all_reached(homes, shops)
        self.assertEqual(pairs.orig_ids.tolist(), ["h1", "h2"])
        self.assertEqual(pairs.dest_ids.tolist(), ["s1", "s2", "s3"])
        for part in ("od.all_reached", "2 origins", "3 destinations"):
            self.assertIn(part, repr(pairs))

    def test_one_layer_serves_both_ends(self):
        pairs = ap.od.all_reached(pd.Series([7, 8], index=["a", "b"]))
        self.assertEqual(pairs.orig_ids.tolist(), ["a", "b"])
        self.assertEqual(pairs.dest_ids.tolist(), ["a", "b"])

    def test_layers_without_unique_ids_raise(self):
        places = pd.Series([7, 8, 9], index=["a", "b", "b"])
        for orig, dest, message in [
            (places, None, "`orig`.*'b'"),
            (places[:2], places, "`dest`.*'b'"),
            (places[:2].rename({"a": None}), None, "`orig`"),
            (["a", "b"], None, "`orig`.*list"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                ap.od.all_reached(orig, dest)


if __name__ == "__main__":
    unittest.main()
