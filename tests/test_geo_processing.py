"""Tests for `aperta.geo_processing`.

Run with:
    python -m unittest tests.test_geo_processing
"""

import importlib.util
import math
import os
import tempfile
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point, box

from aperta.geo_processing import (
    cross_sum_within_radius,
    group_into_opportunities,
    sample_raster_at_points,
)


def _points(
    coords: list[tuple[float, float]], index: list, extra: dict | None = None
) -> gpd.GeoDataFrame:
    data = {"geometry": [Point(x, y) for x, y in coords]}
    if extra:
        data.update(extra)
    return gpd.GeoDataFrame(data, index=pd.Index(index, name="id"), crs="EPSG:3857")


class AggregateWithinRadiusTestCase(unittest.TestCase):
    """`cross_sum_within_radius` — cross-set buffer aggregation."""

    def test_count_within_radius(self):
        """Default behaviour: count sources within radius of each target."""
        targets = _points([(0, 0), (10, 0)], index=["T0", "T1"])
        sources = _points(
            [(1, 0), (2, 0), (3, 0), (9, 0), (11, 0)],
            index=["S0", "S1", "S2", "S3", "S4"],
        )
        # T0 at (0,0) with radius 5 → covers S0, S1, S2 (count=3).
        # T1 at (10,0) with radius 5 → covers S3, S4 (count=2).
        result = cross_sum_within_radius(targets, sources, radius=5.0)
        self.assertEqual(list(result.index), ["T0", "T1"])
        self.assertEqual(result.loc["T0"], 3.0)
        self.assertEqual(result.loc["T1"], 2.0)

    def test_no_sources_in_range_returns_zero(self):
        targets = _points([(100, 100)], index=["T"])
        sources = _points([(0, 0), (1, 1)], index=["S0", "S1"])
        result = cross_sum_within_radius(targets, sources, radius=1.0)
        self.assertEqual(result.loc["T"], 0.0)

    def test_weighted_sum(self):
        """`weight_column` switches from count to sum-of-column."""
        targets = _points([(0, 0)], index=["T"])
        sources = _points(
            [(1, 0), (2, 0), (10, 0)],
            index=["S0", "S1", "S2"],
            extra={"pop": [100.0, 50.0, 999.0]},
        )
        # T at (0,0) with radius 5 → S0 (100) + S1 (50) = 150. S2 excluded.
        result = cross_sum_within_radius(targets, sources, radius=5.0, weight_column="pop")
        self.assertEqual(result.loc["T"], 150.0)

    def test_weighted_sum_no_sources_in_range(self):
        targets = _points([(0, 0)], index=["T"])
        sources = _points(
            [(100, 0)],
            index=["S0"],
            extra={"pop": [50.0]},
        )
        result = cross_sum_within_radius(targets, sources, radius=5.0, weight_column="pop")
        self.assertEqual(result.loc["T"], 0.0)

    def test_return_density_divides_by_pi_r_squared(self):
        targets = _points([(0, 0)], index=["T"])
        sources = _points(
            [(1, 0), (2, 0), (3, 0), (4, 0)],
            index=["S0", "S1", "S2", "S3"],
        )
        # 4 sources in range; area = π·5² = 25π.
        result = cross_sum_within_radius(targets, sources, radius=5.0, return_density=True)
        self.assertAlmostEqual(result.loc["T"], 4.0 / (math.pi * 25.0))

    def test_weighted_density(self):
        targets = _points([(0, 0)], index=["T"])
        sources = _points(
            [(1, 0), (2, 0)],
            index=["S0", "S1"],
            extra={"pop": [10.0, 20.0]},
        )
        result = cross_sum_within_radius(
            targets, sources, radius=5.0, weight_column="pop", return_density=True
        )
        # (10 + 20) / (π · 25).
        self.assertAlmostEqual(result.loc["T"], 30.0 / (math.pi * 25.0))

    def test_polygon_inputs_use_centroid(self):
        """Non-point geometries are queried at their centroid."""
        from shapely.geometry import box

        # Two square cells; centroids at (0.5, 0.5) and (10.5, 0.5).
        target_polys = gpd.GeoDataFrame(
            {"geometry": [box(0, 0, 1, 1), box(10, 0, 11, 1)]},
            index=pd.Index(["A", "B"], name="cell_id"),
            crs="EPSG:3857",
        )
        sources = _points(
            [(0.6, 0.5), (0.7, 0.5), (10.5, 0.5)],
            index=["S0", "S1", "S2"],
        )
        # A's centroid (0.5, 0.5) with radius 1 → S0 + S1 = 2.
        # B's centroid (10.5, 0.5) with radius 1 → S2 = 1.
        result = cross_sum_within_radius(target_polys, sources, radius=1.0)
        self.assertEqual(result.loc["A"], 2.0)
        self.assertEqual(result.loc["B"], 1.0)

    def test_geoseries_input_works(self):
        """Pass GeoSeries (not GeoDataFrame) for targets and sources."""
        targets = gpd.GeoSeries([Point(0, 0)], index=pd.Index(["T"], name="id"), crs="EPSG:3857")
        sources = gpd.GeoSeries(
            [Point(1, 0), Point(2, 0)], index=pd.Index(["S0", "S1"], name="id"), crs="EPSG:3857"
        )
        result = cross_sum_within_radius(targets, sources, radius=5.0)
        self.assertEqual(result.loc["T"], 2.0)

    def test_weight_column_requires_geodataframe(self):
        targets = _points([(0, 0)], index=["T"])
        sources_gs = gpd.GeoSeries([Point(1, 0)], index=["S0"], crs="EPSG:3857")
        with self.assertRaisesRegex(ValueError, "GeoDataFrame"):
            cross_sum_within_radius(targets, sources_gs, radius=5.0, weight_column="pop")

    def test_weight_column_missing_raises(self):
        targets = _points([(0, 0)], index=["T"])
        sources = _points([(1, 0)], index=["S0"])  # no 'pop' column
        with self.assertRaisesRegex(ValueError, "pop"):
            cross_sum_within_radius(targets, sources, radius=5.0, weight_column="pop")

    def test_name_propagates(self):
        targets = _points([(0, 0)], index=["T"])
        sources = _points([(1, 0)], index=["S0"])
        result = cross_sum_within_radius(targets, sources, radius=5.0, name="my_density")
        self.assertEqual(result.name, "my_density")

    def test_targets_index_preserved(self):
        targets = _points([(0, 0), (1, 1), (2, 2)], index=["x", "y", "z"])
        sources = _points([(0, 0)], index=["S0"])
        result = cross_sum_within_radius(targets, sources, radius=10.0)
        self.assertEqual(list(result.index), ["x", "y", "z"])


def _features(rows: list[tuple]) -> gpd.GeoDataFrame:
    """Features from `(id, geometry, group, kind, role, priority)` rows, in meters. A box's
    representative point is its center."""
    ids, geoms, groups, kinds, roles, priorities = zip(*rows)
    return gpd.GeoDataFrame(
        {"group": groups, "kind": kinds, "role": roles, "priority": priorities},
        geometry=list(geoms),
        index=pd.Index(ids, name="feature_id"),
        crs="EPSG:2056",
    )


class GroupIntoOpportunitiesTestCase(unittest.TestCase):
    """`group_into_opportunities` on toy worlds with hand-worked opportunities."""

    def _group(self, features: gpd.GeoDataFrame, **kwargs) -> set[tuple]:
        """Group, check the invariants, and describe each opportunity as
        `(type, group, member ids, (x, y), site)`, independent of the opportunity ids."""
        opps, membership = group_into_opportunities(features, **kwargs)
        self.assertTrue(membership.index.equals(features.index))
        has_group = features["group"].notna() & (features["group"] != "")
        # Each feature with a group belongs to exactly one opportunity, of its own group;
        # a site without a group to none.
        self.assertTrue(membership[has_group].notna().all())
        self.assertTrue(membership[~has_group].isna().all())
        self.assertEqual(set(membership.dropna()), set(opps.index))
        member_groups = opps.loc[membership[has_group].to_numpy(), "group"].to_numpy()
        self.assertEqual(list(member_groups), list(features.loc[has_group, "group"]))
        return {
            (
                o.type,
                o.group,
                frozenset(membership.index[membership == oid]),
                (round(o.geometry.x, 6), round(o.geometry.y, 6)),
                None if pd.isna(o.site) else o.site,
            )
            for oid, o in opps.iterrows()
        }

    def test_site_absorbs_subdivisions_of_its_group(self):
        """A sports center with three pitches inside is one opportunity, at its own point.

        +--------------------- center (sports site) ---+
        |  [p1]     [p2]     [p3]                       |
        +-----------------------------------------------+
        """
        feats = _features(
            [
                ("center", box(0, 0, 100, 100), "sports", "sports_center", "site", 0),
                ("p1", box(10, 10, 30, 30), "sports", "pitch", "subdivision", None),
                ("p2", box(40, 10, 60, 30), "sports", "pitch", "subdivision", None),
                ("p3", box(70, 10, 90, 30), "sports", "pitch", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {("site", "sports", frozenset({"center", "p1", "p2", "p3"}), (50, 50), "center")},
        )

    def test_free_subdivisions_cluster_by_distance(self):
        """Subdivisions outside any site form single-linkage clusters of one group, over all
        kinds, by the distance between geometries; each cluster sits at its members' mean.

        x:  0      40 45  65 70     110   132         200    240
            [ p1  ]  [pl]  [ p2   ][track]            [ p3  ]
        p1-p2 30 m apart (centers 70 m), the track touches p2 (centers 55 m) and reaches up to
        y = 130, track-p3 68 m; the playground, 5 m from p1 and p2, is another group.
        """
        feats = _features(
            [
                ("p1", box(0, 0, 40, 40), "sports", "pitch", "subdivision", None),
                ("p2", box(70, 0, 110, 40), "sports", "pitch", "subdivision", None),
                ("track", box(110, 0, 132, 130), "sports", "track", "subdivision", None),
                ("p3", box(200, 0, 240, 40), "sports", "pitch", "subdivision", None),
                ("play", box(45, 0, 65, 20), "leisure", "playground", "subdivision", None),
            ]
        )
        # Mean of (20, 20), (90, 20) and (121, 65).
        self.assertEqual(
            self._group(feats),
            {
                ("cluster", "sports", frozenset({"p1", "p2", "track"}), (77, 35), None),
                ("cluster", "sports", frozenset({"p3"}), (220, 20), None),
                ("cluster", "leisure", frozenset({"play"}), (55, 10), None),
            },
        )
        # At 25 m, p1 (30 m from p2) is a cluster of its own.
        self.assertEqual(
            {(members, xy) for _, _, members, xy, _ in self._group(feats, distance=25)},
            {
                (frozenset({"p1"}), (20, 20)),
                (frozenset({"p2", "track"}), (105.5, 42.5)),
                (frozenset({"p3"}), (220, 20)),
                (frozenset({"play"}), (55, 10)),
            },
        )

    def test_site_of_another_group_hosts_one_opportunity_per_group(self):
        """A park (a site without a group) with a table-tennis pitch and a playground hosts
        one sports and one leisure opportunity; the park itself is none.

        +------------------------- park --------------+
        |  [tt]               [play]                   |
        +----------------------------------------------+
        """
        feats = _features(
            [
                ("park", box(0, 0, 200, 100), None, "park", "site", 11),
                ("tt", box(20, 20, 30, 30), "sports", "pitch", "subdivision", None),
                ("play", box(100, 40, 140, 80), "leisure", "playground", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("hosted", "sports", frozenset({"tt"}), (25, 25), "park"),
                ("hosted", "leisure", frozenset({"play"}), (120, 60), "park"),
            },
        )

    def test_same_kind_nesting_merges_into_the_polygon(self):
        """A school polygon with a nested school polygon and two pitches is one education
        opportunity, at the outer school's point, plus one hosted sports opportunity at the mean
        of the two pitch points. A duplicate node of pitch b merges into b.

        +------------------------------ school (0..200 x 0..120) -----+
        |  +--- inner (10..90) ---+                                    |
        |  |  [a]                 |                 [b  .b_node]       |
        |  +----------------------+                                    |
        +--------------------------------------------------------------+
        Pitch a lies in both schools; inner is listed first, so input order cannot hand pitch a
        to the outer school. It is hosted with b by the merged school all the same.
        """
        feats = _features(
            [
                ("inner", box(10, 10, 90, 90), "education", "school", "site", 4),
                ("school", box(0, 0, 200, 120), "education", "school", "site", 4),
                ("a", box(20, 20, 40, 40), "sports", "pitch", "subdivision", None),
                ("b", box(150, 50, 190, 90), "sports", "pitch", "subdivision", None),
                ("b_node", Point(175, 75), "sports", "pitch", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("site", "education", frozenset({"school", "inner"}), (100, 60), "school"),
                ("hosted", "sports", frozenset({"a", "b", "b_node"}), (100, 50), "school"),
            },
        )

    def test_same_kind_nesting_stays_within_its_group(self):
        """A kind may count for several groups: a pitch polygon counting for sports and a
        pitch node inside it counting for leisure don't merge; each is its group's cluster."""
        feats = _features(
            [
                ("p", box(0, 0, 40, 20), "sports", "pitch", "subdivision", None),
                ("q", Point(10, 10), "leisure", "pitch", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("cluster", "sports", frozenset({"p"}), (20, 10), None),
                ("cluster", "leisure", frozenset({"q"}), (10, 10), None),
            },
        )

    def test_location_lies_inside_its_polygon(self):
        """An L-shaped school is located at a point inside it, although its centroid
        (32.2, 32.2) lies outside the L; a school nested in one arm merges into it."""
        ell = box(0, 0, 100, 20).union(box(0, 0, 20, 100))
        feats = _features(
            [
                ("ell", ell, "education", "school", "site", 4),
                ("arm", box(2, 60, 18, 80), "education", "school", "site", 4),
            ]
        )
        opps, membership = group_into_opportunities(feats)
        self.assertEqual(len(opps), 1)
        self.assertEqual(set(membership), {opps.index[0]})
        self.assertTrue(ell.contains(opps.geometry.iloc[0]))

    def test_point_on_an_outline_counts_as_inside(self):
        """A node on a polygon's outline (in OSM often one of its vertices) is inside it: a
        shop node on its shop polygon's outline merges into it, and a pitch node on a sports
        center's edge joins the center.

            +--- shop ---+        +----- center -----+
            .shop_node   |        |                  .pitch (100, 50)
            +------------+        +------------------+
            0           40        60                100
        """
        feats = _features(
            [
                ("shop", box(0, 0, 40, 30), "groceries", "supermarket", "standalone", None),
                ("shop_node", Point(0, 10), "groceries", "supermarket", "standalone", None),
                ("center", box(60, 0, 100, 100), "sports", "sports_center", "site", 0),
                ("pitch", Point(100, 50), "sports", "pitch", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("standalone", "groceries", frozenset({"shop", "shop_node"}), (20, 15), None),
                ("site", "sports", frozenset({"center", "pitch"}), (80, 50), "center"),
            },
        )

    def test_line_counts_at_its_halfway_point(self):
        """A line is inside a polygon, and located, at the point halfway along it, not at one
        of its vertices: a track starting 5 m outside a sports center joins the center; a free
        track with a vertex near one end is a cluster at its middle; a multi-line's halfway
        point is measured along all its parts.

            +--- center ---+
          --+--- track ----+-            [free (200)--(210)-------------(300)]
            +--------------+
           -5  0          95 100
        """
        track = ("sports", "track", "subdivision", None)
        path = ("leisure", "path", "subdivision", None)
        feats = _features(
            [
                ("center", box(0, 0, 100, 100), "sports", "sports_center", "site", 0),
                ("track", LineString([(-5, 50), (95, 50)]), *track),
                ("free", LineString([(200, 0), (210, 0), (300, 0)]), *track),
                ("multi", MultiLineString([[(500, 0), (510, 0)], [(600, 0), (700, 0)]]), *path),
            ]
        )
        # The multi-line is 110 m long: its halfway point lies 45 m into its second part.
        self.assertEqual(
            self._group(feats),
            {
                ("site", "sports", frozenset({"center", "track"}), (50, 50), "center"),
                ("cluster", "sports", frozenset({"free"}), (250, 0), None),
                ("cluster", "leisure", frozenset({"multi"}), (645, 0), None),
            },
        )

    def test_overlapping_sites_resolved_by_priority(self):
        """A pitch inside three overlapping sites belongs to the one with the lowest priority
        value: the school (4), not the park (11) listed first, nor the sports center (20) of
        the pitch's own group. Equal priorities go to the site listed first.

        park 0..100, school 50..150, center 60..160 (y 20..80); p_overlap at x 70..90,
        p_park at x 10..30.
        """
        feats = _features(
            [
                ("park", box(0, 0, 100, 100), None, "park", "site", 11),
                ("school", box(50, 0, 150, 100), "education", "school", "site", 4),
                ("center", box(60, 20, 160, 80), "sports", "sports_center", "site", 20),
                ("p_overlap", box(70, 40, 90, 60), "sports", "pitch", "subdivision", None),
                ("p_park", box(10, 40, 30, 60), "sports", "pitch", "subdivision", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("site", "education", frozenset({"school"}), (100, 50), "school"),
                ("site", "sports", frozenset({"center"}), (110, 50), "center"),
                ("hosted", "sports", frozenset({"p_overlap"}), (80, 50), "school"),
                ("hosted", "sports", frozenset({"p_park"}), (20, 50), "park"),
            },
        )
        # Two overlapping parks of equal priority, neither containing the other's point.
        parks = [
            ("park_a", box(0, 0, 100, 100), None, "park", "site", 11),
            ("park_b", box(60, 0, 160, 100), None, "park", "site", 11),
        ]
        pitch = ("p", box(70, 40, 90, 60), "sports", "pitch", "subdivision", None)
        for rows in (parks, parks[::-1]):
            self.assertEqual(
                self._group(_features([*rows, pitch])),
                {("hosted", "sports", frozenset({"p"}), (80, 50), rows[0][0])},
            )

    def test_standalone_features_are_one_opportunity_each(self):
        """Standalone features stay one opportunity each, also inside a site of their group;
        a duplicate node inside a polygon of its kind merges into it."""
        feats = _features(
            [
                ("center", box(0, 0, 100, 100), "sports", "sports_center", "site", 0),
                ("fitness", Point(80, 80), "sports", "fitness_center", "standalone", None),
                ("restaurant", Point(20, 80), "food", "restaurant", "standalone", None),
                ("market", box(200, 0, 240, 30), "groceries", "supermarket", "standalone", None),
                ("market_node", Point(210, 10), "groceries", "supermarket", "standalone", None),
                ("bakery", Point(230, 20), "groceries", "bakery", "standalone", None),
            ]
        )
        self.assertEqual(
            self._group(feats),
            {
                ("site", "sports", frozenset({"center"}), (50, 50), "center"),
                ("standalone", "sports", frozenset({"fitness"}), (80, 80), None),
                ("standalone", "food", frozenset({"restaurant"}), (20, 80), None),
                ("standalone", "groceries", frozenset({"market", "market_node"}), (220, 15), None),
                ("standalone", "groceries", frozenset({"bakery"}), (230, 20), None),
            },
        )

    def test_integer_ids(self):
        """Integer feature ids stay integers in the `site` column."""
        feats = _features(
            [
                (7, box(0, 0, 100, 100), None, "park", "site", 11),
                (8, box(10, 10, 30, 30), "sports", "pitch", "subdivision", None),
                (9, box(300, 0, 320, 20), "sports", "pitch", "subdivision", None),
            ]
        )
        opps, membership = group_into_opportunities(feats)
        self.assertEqual(opps["site"].dtype, "Int64")
        self.assertEqual(opps.loc[membership[8], "site"], 7)
        self.assertTrue(pd.isna(opps.loc[membership[9], "site"]))

    def test_no_features(self):
        """No features give no opportunities."""
        pitch = ("p", box(0, 0, 10, 10), "sports", "pitch", "subdivision", None)
        opps, membership = group_into_opportunities(_features([pitch]).iloc[:0])
        self.assertEqual((len(opps), len(membership)), (0, 0))

    def test_nullable_integer_priorities(self):
        """Priorities as nullable integers (`Int64`, missing for the pitch) rank like floats:
        the pitch in the park (11) and the school (4) is hosted by the school."""
        feats = _features(
            [
                ("park", box(0, 0, 100, 100), None, "park", "site", 11),
                ("school", box(50, 0, 150, 100), "education", "school", "site", 4),
                ("p", box(70, 40, 90, 60), "sports", "pitch", "subdivision", None),
            ]
        )
        feats["priority"] = feats["priority"].astype("Int64")
        self.assertEqual(
            self._group(feats),
            {
                ("site", "education", frozenset({"school"}), (100, 50), "school"),
                ("hosted", "sports", frozenset({"p"}), (80, 50), "school"),
            },
        )

    def test_invalid_input_raises(self):
        """Unknown roles, missing kinds, features other than sites without a group, a kind
        with two roles, duplicate ids, and missing or empty geometries."""
        from aperta.errors import DataError

        good = ("p", box(0, 0, 10, 10), "sports", "pitch", "subdivision", None)
        for bad in [
            [good, ("q", None, "sports", "pitch", "subdivision", None)],
            [good, ("q", Point(), "sports", "pitch", "subdivision", None)],
            [("p", box(0, 0, 10, 10), "sports", "pitch", "court", None)],
            [("p", box(0, 0, 10, 10), "sports", None, "subdivision", None)],
            [("p", box(0, 0, 10, 10), None, "pitch", "subdivision", None)],
            [("p", box(0, 0, 10, 10), "", "shop", "standalone", None)],
            [
                ("s", box(0, 0, 200, 200), "sports", "sports_center", "standalone", None),
                ("t", box(10, 10, 100, 100), "sports", "sports_center", "site", 0),
            ],
            [good, good],
        ]:
            with self.assertRaises(DataError):
                group_into_opportunities(_features(bad))


@unittest.skipUnless(importlib.util.find_spec("rasterio"), "needs rasterio (`topo` extra)")
class SampleRasterAtPointsTestCase(unittest.TestCase):
    """`sample_raster_at_points` on a linear ramp, which bilinear interpolation reproduces
    exactly: value = col + 100 * row at pixel centres (1-unit pixels, top-left at (0, 20))."""

    def setUp(self):
        import rasterio
        from rasterio.transform import from_origin

        self._dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._dir.name, "ramp.tif")
        rows, cols = np.mgrid[0:20, 0:30]
        with rasterio.open(
            self.path,
            "w",
            driver="GTiff",
            height=20,
            width=30,
            count=1,
            dtype="float32",
            transform=from_origin(0.0, 20.0, 1.0, 1.0),
        ) as dst:
            dst.write((cols + 100 * rows).astype("float32"), 1)
        self.xs = np.array([5.2, 12.8, 20.4])
        self.ys = np.array([14.3, 9.9, 3.6])
        # Pixel centres sit at x = col + 0.5, y = 20 - row - 0.5.
        self.expected = (self.xs - 0.5) + 100 * (19.5 - self.ys)

    def tearDown(self):
        self._dir.cleanup()

    def test_bilinear_points_on_window_edge(self):
        """The outermost points of a sample (and a point sampled alone) need pixels beyond
        the sample's bounding box; they get the interpolated value, not NaN."""
        points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(self.xs, self.ys))
        np.testing.assert_allclose(
            sample_raster_at_points(points, self.path), self.expected, rtol=1e-6
        )
        for i in range(len(points)):
            alone = sample_raster_at_points(points.iloc[[i]], self.path)
            np.testing.assert_allclose(alone, self.expected[i : i + 1], rtol=1e-6)

    def test_nearest_and_outside(self):
        """Nearest returns the containing pixel; points off the raster are NaN."""
        points = gpd.GeoDataFrame(geometry=gpd.points_from_xy([5.2, -3.0], [14.3, 5.0]))
        result = sample_raster_at_points(points, self.path, method="nearest")
        self.assertEqual(result.iloc[0], 5 + 100 * 5)
        self.assertTrue(np.isnan(result.iloc[1]))


if __name__ == "__main__":
    unittest.main()
