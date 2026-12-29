"""Tests for `aperta.flows`: the origins and destinations of a sample of trips, and how the trips
move when the network changes.

Expected probabilities and weights are worked out by hand. What is drawn at random is compared
with them on fixed seeds, within four standard errors for a share and by a chi-square test with p
above 1e-4 for a whole distribution. Weights are compared within 1e-9 of the expected value, which
allows for rounding, and to the last bit where a trip is to keep the weight it had.
"""

import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import chisquare

import aperta as ap
from aperta.costs import door_to_door
from aperta.errors import DataError
from aperta.flows import move_destinations, sample_destinations, sample_origins
from aperta.routing import route
from aperta.traffic_flows import _bin_adjusted_scores
from tests.test_route import INF, NAN, pairs_of, random_town, three_streets


def assert_same(found, expected):
    """The two samples have the same rows, with weights that are equal to the last bit."""
    pd.testing.assert_frame_equal(found, expected, check_exact=True)


def assert_close(found, expected, err_msg=""):
    """Equal within 1e-9 of the expected value, which allows for rounding."""
    np.testing.assert_allclose(found, expected, rtol=1e-9, err_msg=err_msg)


class ShareTestCase(unittest.TestCase):
    def assert_shares(self, drawn, expected):
        """Each id is drawn as often as `{id: probability}` says, and no other id at all."""
        counts = pd.Series(drawn).value_counts()
        self.assertLessEqual(set(counts.index), set(expected))
        for one, p in expected.items():
            error = np.sqrt(p * (1 - p) / len(drawn))
            self.assertAlmostEqual(
                counts.get(one, 0) / len(drawn), p, delta=4 * error, msg=f"the share of {one}"
            )


class OriginTests(ShareTestCase):
    WEIGHT = pd.Series({"y": 0, "a": 10, "b": 30, "c": 0, "d": 60, "z": 0})

    def test_every_draw_is_a_row_that_stands_for_an_equal_part_of_the_trips(self):
        origins = ap.flows.sample_origins(self.WEIGHT, 50, seed=1)
        self.assertEqual(list(origins), ["orig", "weight"])
        self.assertEqual(origins.index.tolist(), list(range(50)))
        self.assertEqual(origins["weight"].tolist(), [2.0] * 50)  # 100 trips on 50 draws

    def test_places_are_drawn_in_proportion_to_their_weight(self):
        # Never one without a weight, be it the first, the last or in between
        origins = sample_origins(self.WEIGHT, 20_000, seed=1)
        self.assert_shares(origins["orig"], {"a": 0.1, "b": 0.3, "d": 0.6})

    def test_the_seed_decides_the_draws(self):
        first, again, other = (
            sample_origins(self.WEIGHT, 100, seed=seed)["orig"].tolist() for seed in (1, 1, 2)
        )
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_a_seed_that_is_no_whole_number_from_0_up_raises(self):
        # numpy would take `None` for a new seed on every call
        for seed in (None, -1, 1.5, "1"):
            with self.subTest(seed=seed), self.assertRaisesRegex(DataError, "`seed`"):
                sample_origins(self.WEIGHT, 5, seed=seed)
        self.assertEqual(len(sample_origins(self.WEIGHT, 5, seed=np.int64(0))), 5)

    def test_what_cannot_be_drawn_from_raises(self):
        for name, weight, n, message in [
            ("a negative weight", pd.Series([1, -1]), 1, "`orig_weight`.*1 value"),
            ("a missing weight", pd.Series([1, NAN]), 1, "`orig_weight`.*1 value"),
            ("an infinite weight", pd.Series([1, INF]), 1, "`orig_weight`.*1 value"),
            ("no weight at all", pd.Series([0, 0]), 1, "no place"),
            ("no places", pd.Series([], dtype=float), 1, "no place"),
            ("a repeated id", pd.Series([1, 1], index=["a", "a"]), 1, "repeats"),
            ("values without ids", [1, 2], 1, "Series"),
            ("no draws", pd.Series([1, 1]), 0, "`n`"),
            ("half a draw", pd.Series([1, 1]), 2.5, "`n`"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                sample_origins(weight, n, seed=1)


def table_of(costs):
    """`{origin: {destination: cost, ...}, ...}` as a table between places."""
    pairs = pairs_of({orig: list(dests) for orig, dests in costs.items()})
    cost = [cost for dests in costs.values() for cost in dests.values()]
    return ap.ODTable.from_arrays(
        pairs.orig_ids, pairs.dest_ids, pairs.offsets, pairs.dest_pos, {"time": cost}
    )


def origins_of(*places, weight=1.0):
    """Origin draws as `sample_origins` returns them, of the places given."""
    return pd.DataFrame({"orig": places, "weight": weight})


class DestinationTests(ShareTestCase):
    """Five bins of 100 s each, so a fifth of the trips belongs in each of them. The destinations
    a to f weigh 1, except for c, which weighs 3, and z, which weighs nothing. By bin:

        origin     0-100  100-200  200-300  300-400  400-500  reach   what an empty bin does
        all        a      b, c     d        e        f        5 of 5
        first             b, c     d        e        f        5 of 5  to b and c
        middle     a      b                 e        f        5 of 5  to e
        short      a      b        d                          3 of 5  leaves, twice
        both              b                                   2 of 5  to b; leaves, 3 times
        weightless a                                 z        1 of 5  leaves, 4 times
        nowhere                                               0 of 5  has no trips
    """

    COSTS = {
        "all": {"f": 450, "a": 50, "b": 150, "c": 150, "d": 250, "e": 350},
        "first": {"b": 150, "c": 150, "d": 250, "e": 350, "f": 450},
        "middle": {"a": 50, "b": 150, "e": 350, "f": 450},
        "short": {"a": 50, "b": 150, "d": 250, "e": INF, "f": NAN},
        "both": {"b": 150},
        "weightless": {"a": 50, "z": 450},
        "nowhere": {"a": -1, "b": 500, "c": 501, "d": INF, "e": NAN},
    }
    WEIGHT = pd.Series({"a": 1, "b": 1, "c": 3, "d": 1, "e": 1, "f": 1, "z": 0, "unused": 5})
    BINS = [0, 100, 200, 300, 400, 500]

    def sample(self, origins, costs=COSTS, **kwargs):
        args = {"dest_weight": self.WEIGHT, "bins": self.BINS, "seed": 1} | kwargs
        return sample_destinations(table_of(costs), "time", origins=origins, **args)

    def test_trips_follow_the_bins_and_within_a_bin_the_weights(self):
        for orig, expected in {
            "all": {"a": 0.2, "b": 0.05, "c": 0.15, "d": 0.2, "e": 0.2, "f": 0.2},
            "first": {"b": 0.1, "c": 0.3, "d": 0.2, "e": 0.2, "f": 0.2},
            "middle": {"a": 0.2, "b": 0.2, "e": 0.4, "f": 0.2},
            "short": {"a": 1 / 3, "b": 1 / 3, "d": 1 / 3},
            "both": {"b": 1},
            "weightless": {"a": 1},
        }.items():
            with self.subTest(orig):
                trips = self.sample(origins_of(orig), n_dest=20_000)
                self.assertEqual(len(trips), 20_000)
                self.assert_shares(trips["dest"], expected)

    def test_the_share_of_the_bins_beyond_the_reach_leaves_through_the_weights(self):
        # Two draws of 10 trips each, on five trips per draw
        origins = origins_of(*np.repeat(list(self.COSTS), 2), weight=10.0)
        trips = self.sample(origins, n_dest=5)
        weight = trips.groupby("orig")["weight"].agg(["count", "min", "max"]).T
        expected = {"all": 2, "first": 2, "middle": 2, "short": 1.2, "both": 0.8, "weightless": 0.4}
        for orig, each in expected.items():
            assert_close(weight[orig], [10, each, each], err_msg=orig)
        self.assertEqual(set(trips["orig"]), set(expected))
        # What left: 2 x 10 x (0 + 0 + 0 + 2/5 + 3/5 + 4/5 + 1)
        assert_close(origins["weight"].sum() - trips["weight"].sum(), 56)

    def test_the_trips_of_each_draw_follow_it_in_the_order_drawn(self):
        # Draws at two rates, put into one table; its index has repeated values
        origins = pd.concat([origins_of("all", "nowhere", "both"), origins_of("all", weight=6.0)])
        trips = self.sample(origins, n_dest=2)
        self.assertEqual(list(trips), ["orig", "dest", "weight"])
        self.assertEqual(trips.index.tolist(), list(range(6)))
        self.assertEqual(trips["orig"].tolist(), ["all", "all", "both", "both", "all", "all"])
        assert_close(trips["weight"], [0.5, 0.5, 0.2, 0.2, 3, 3])
        self.assertEqual(len(self.sample(origins)), 3)  # by default one trip per draw
        self.assertEqual(len(self.sample(origins.iloc[:0])), 0)

    def test_a_bin_starts_at_its_edge_and_two_equal_edges_pass_their_share_on(self):
        # In three bins, the second of them empty between two equal edges: b, at its start, has
        # the third. At the last edge no bin starts
        costs = {"A": {"a": 99, "b": 100, "c": 200}}
        trips = self.sample(origins_of("A"), costs, bins=[0, 100, 100, 200], n_dest=9_000)
        self.assert_shares(trips["dest"], {"a": 1 / 3, "b": 2 / 3})
        assert_close(trips["weight"].sum(), 1)
        # An open end takes in whatever is reached
        costs = {"A": {"a": 99, "b": 1e9, "c": INF}}
        trips = self.sample(origins_of("A"), costs, bins=[0, 100, INF], n_dest=9_000)
        self.assert_shares(trips["dest"], {"a": 1 / 2, "b": 1 / 2})

    def test_where_every_bin_counts_the_probabilities_are_those_of_0_4(self):
        rng = np.random.default_rng(3)
        cost, weight, bins = rng.uniform(0, 80, 60), rng.uniform(0, 5, 60), np.arange(0, 71, 10)
        score = _bin_adjusted_scores(cost, weight, bins)
        self.assertEqual(len(np.unique(np.digitize(cost, bins))), 8)  # every bin, and beyond
        origins, costs = origins_of("A", weight=100.0), {"A": dict(enumerate(cost))}
        args = {"dest_weight": pd.Series(weight), "bins": bins}
        trips = self.sample(origins, costs, n_dest=50_000, **args)
        drawn = np.bincount(trips["dest"], minlength=60)
        possible = score > 0
        self.assertEqual(drawn[~possible].sum(), 0)
        expected = score[possible] / score.sum() * 50_000
        self.assertGreater(chisquare(drawn[possible], expected).pvalue, 1e-4)
        assert_close(trips["weight"].sum(), 100)

    def test_two_equal_edges_at_the_end_take_their_share_from_every_origin(self):
        # As where observed costs are capped: no bin starts at the last edge
        origins, costs = origins_of("A", weight=6.0), {"A": {"a": 50, "b": 150, "c": 200}}
        trips = self.sample(origins, costs, bins=[0, 100, 200, 200], n_dest=9_000)
        self.assert_shares(trips["dest"], {"a": 1 / 2, "b": 1 / 2})
        assert_close(trips["weight"].sum(), 4)

    def test_the_first_draws_have_the_same_trips_without_the_others(self):
        # Heavy and light places; one of them has no trips, so its draws have no rows
        weight = pd.Series({"all": 50, "nowhere": 5, "both": 1, "short": 20, "first": 3})
        origins = sample_origins(weight, 400, seed=1)
        whole, part = (self.sample(some, n_dest=3) for some in (origins, origins.iloc[:100]))
        n_rows = 3 * (origins["orig"].iloc[:100] != "nowhere").sum()
        self.assertLess(n_rows, 300)
        self.assertEqual(len(part), n_rows)
        assert_same(part, whole.iloc[:n_rows])

    def test_the_first_draws_scaled_up_are_a_smaller_sample(self):
        # Every origin reaches every bin, so all of the 80 trips stay
        weight = pd.Series({"all": 60, "first": 15, "middle": 5})
        origins = sample_origins(weight, 20_000, seed=1)
        part = self.sample(origins.iloc[:5_000], n_dest=2)
        part["weight"] *= 20_000 / 5_000
        assert_close(part["weight"].sum(), 80)
        assert_close(self.sample(origins, n_dest=2)["weight"].sum(), 80)
        shares = {"all": 0.75, "first": 0.1875, "middle": 0.0625}
        self.assert_shares(part["orig"].iloc[::2], shares)

    def test_one_seed_serves_origins_and_destinations(self):
        # Two places, each as likely to be an origin as a destination. On the same random numbers
        # every trip would end where it starts
        half = pd.Series({"x": 1.0, "y": 1.0})
        origins, costs = sample_origins(half, 10_000, seed=7), dict.fromkeys("xy", {"x": 1, "y": 1})
        trips = self.sample(origins, costs, dest_weight=half, bins=[0, 2], seed=7)
        ends = trips["orig"] + trips["dest"]
        self.assert_shares(ends, dict.fromkeys(["xx", "xy", "yx", "yy"], 0.25))

    def test_what_cannot_be_drawn_from_raises(self):
        some, weight = origins_of("all"), self.WEIGHT
        for name, origins, kwargs, message in [
            ("an origin that the table lacks", origins_of("elsewhere"), {}, "'elsewhere'"),
            ("origins without weights", some[["orig"]], {}, "`origins`.*`weight`"),
            ("origins as a list", ["all"], {}, "`origins`.*`weight`"),
            ("a missing origin weight", origins_of("all", weight=NAN), {}, "`origins.*'all'"),
            ("a place without a weight", some, {"dest_weight": weight.drop("b")}, "'b'"),
            ("a negative weight", some, {"dest_weight": weight - 2}, "`dest_weight`.*'f'"),
            ("weights without ids", some, {"dest_weight": weight.to_list()}, "Series"),
            ("bins that fall", some, {"bins": [0, 200, 100]}, "`bins`"),
            ("a missing edge", some, {"bins": [0, NAN, 100]}, "`bins`"),
            ("a single edge", some, {"bins": [0]}, "`bins`"),
            ("no trips", some, {"n_dest": 0}, "`n_dest`"),
            ("no seed", some, {"seed": None}, "`seed`"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                self.sample(origins, **kwargs)

    def test_a_pair_that_the_table_lists_twice_raises(self):
        # It would be drawn twice as often. Only the rows that are read are checked
        layers = list("AB"), list("xy")
        table = ap.ODTable.from_arrays(*layers, [0, 2, 4], [0, 1, 1, 1], {"time": [1] * 4})
        args = {"dest_weight": pd.Series(1, list("xy")), "bins": [0, 2], "seed": 1}
        trips = sample_destinations(table, "time", origins=origins_of("A"), **args)
        self.assertEqual(len(trips), 1)
        with self.assertRaisesRegex(DataError, "more than once"):
            sample_destinations(table, "time", origins=origins_of("B"), **args)
        once = ap.ODTable.from_arrays(*layers, [0, 2, 4], [0, 1, 0, 1], {"time": [1] * 4})
        some = sample_destinations(once, "time", origins=origins_of("B"), **args)
        with self.assertRaisesRegex(DataError, "more than once"):
            move_destinations(some, once, table, "time", **args)


class MoveTests(ShareTestCase):
    """Trips from A to the places a to d, and n, when the times change. Every place weighs 1."""

    WEIGHT = pd.Series(1.0, list("abcdn"))
    BINS = [0, 100, 200, 300]

    def trips(self, times, n=8_000, **kwargs):
        args = {"dest_weight": self.WEIGHT, "bins": self.BINS, "seed": 1} | kwargs
        origins = origins_of(*times, weight=float(n))
        return sample_destinations(table_of(times), "time", origins=origins, n_dest=n, **args)

    def move(self, trips, before, after, **kwargs):
        args = {"dest_weight": self.WEIGHT, "bins": self.BINS, "seed": 1} | kwargs
        return move_destinations(trips, table_of(before), table_of(after), "time", **args)

    def test_only_trips_to_a_place_that_lost_share_move_and_only_to_one_that_gained(self):
        # Two bins. Before, a has the first alone, and b and c share the second: 1/2, 1/4, 1/4.
        # Then b comes into the first: 1/4, 1/4, 1/2. So half of the trips to a go to c
        before, after = {"A": {"a": 50, "b": 150, "c": 150}}, {"A": {"a": 50, "b": 50, "c": 150}}
        bins = [0, 100, 200]
        trips = self.trips(before, bins=bins)
        moved = self.move(trips, before, after, bins=bins)
        to_a = trips["dest"] == "a"
        assert_same(moved[~to_a], trips[~to_a])
        self.assert_shares(moved["dest"][to_a], {"a": 1 / 2, "c": 1 / 2})
        self.assert_shares(moved["dest"], {"a": 1 / 4, "b": 1 / 4, "c": 1 / 2})
        self.assertEqual(moved["weight"].tolist(), trips["weight"].tolist())

    def test_trips_move_in_proportion_to_what_the_others_gain(self):
        # One bin, with shares of 0.4, 0.3, 0.2 and 0.1. Without c they are 0.5, 0.375, 0 and
        # 0.125, so the gains are 0.1, 0.075 and 0.025: 4 to 3 to 1
        before = {"A": {"a": 10, "b": 20, "c": 30, "d": 40}}
        args = {"dest_weight": pd.Series({"a": 4, "b": 3, "c": 2, "d": 1}), "bins": [0, 100]}
        trips = self.trips(before, n=40_000, **args)
        moved = self.move(trips, before, {"A": before["A"] | {"c": INF}}, **args)
        to_c = trips["dest"] == "c"
        assert_same(moved[~to_c], trips[~to_c])
        self.assert_shares(moved["dest"][to_c], {"a": 1 / 2, "b": 3 / 8, "d": 1 / 8})

    def test_a_shorter_reach_takes_weight_away_and_a_longer_one_gives_it_back(self):
        # a, b and c have a bin each. Without c, a third of the trips has nowhere to go
        before = {"A": {"a": 50, "b": 150, "c": 250}}
        after = {"A": before["A"] | {"c": INF}}
        trips = self.trips(before)
        assert_close(trips["weight"], 1)
        shorter = self.move(trips, before, after)
        assert_close(shorter["weight"], 2 / 3)
        self.assert_shares(shorter["dest"], {"a": 1 / 2, "b": 1 / 2})
        back = self.move(shorter, after, before, seed=2)
        assert_close(back["weight"], 1)
        self.assert_shares(back["dest"], {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})

    def test_a_bin_that_empties_below_the_reach_moves_trips_and_takes_no_weight(self):
        # Without b, c has two of the three bins
        before = {"A": {"a": 50, "b": 150, "c": 250}}
        trips = self.trips(before)
        moved = self.move(trips, before, {"A": before["A"] | {"b": INF}})
        assert_same(moved, trips.replace({"dest": {"b": "c"}}))

    def test_places_are_matched_by_id_where_the_tables_have_other_rows(self):
        # In one bin: a is no longer reached, n is new, and the tables and the weights list b at
        # three positions
        before, after = {"A": {"a": 50, "b": 50}}, {"A": {"n": 50, "c": INF, "b": 50}}
        args = {"bins": [0, 100], "dest_weight": self.WEIGHT[::-1]}
        trips = self.trips(before, **args)
        moved = self.move(trips, before, after, **args)
        assert_same(moved, trips.replace({"dest": {"a": "n"}}))

    def test_large_ids_stay_exact_where_the_tables_hold_two_types_of_integers(self):
        # Two H3 cells whose ids are the same number as floats, which is how pandas compares and
        # joins int64 and uint64. The first is reached before, the second after
        ids = 0x8A1F82200227FFF + np.arange(2)
        before, after = (
            ap.ODTable.from_arrays(["A"], ids.astype(kind), [0, 2], [0, 1], {"time": time})
            for kind, time in [(np.int64, [50, INF]), (np.uint64, [INF, 50])]
        )
        args = {"dest_weight": pd.Series(1, ids.astype(np.uint64)), "bins": [0, 100], "seed": 1}
        trips = sample_destinations(before, "time", origins=origins_of("A"), n_dest=3, **args)
        moved = move_destinations(trips, before, after, "time", **args)
        self.assertEqual(trips["dest"].tolist(), [ids[0]] * 3)
        self.assertEqual(moved["dest"].tolist(), [ids[1]] * 3)
        # The column keeps its type, so that the two samples can be joined
        self.assertEqual([one["dest"].dtype for one in (trips, moved)], [np.int64] * 2)

    def test_trips_of_an_origin_that_reaches_nothing_are_dropped(self):
        before = {"A": {"a": 50, "b": 150}, "B": {"a": 150, "b": 50}}
        trips = self.trips(before, n=10).sample(frac=1, random_state=1)  # in any order
        trips["purpose"] = "work"
        for name, nothing in [("no rows", {}), ("no way", {"a": INF, "b": NAN})]:
            with self.subTest(name):
                moved = self.move(trips, before, before | {"A": nothing})
                assert_same(moved, trips[trips["orig"] == "B"])
        assert_same(self.move(trips.iloc[:0], before, before), trips.iloc[:0])

    def test_the_moves_of_the_first_trips_do_not_depend_on_the_others(self):
        # From A, the shares of a and b go from 1/2 each to 1/6, and c and d get 1/3 each: two
        # thirds of the trips move, half of them to c. From B, a and b keep half each
        before = {"A": {"a": 50, "b": 50}, "B": {"a": 50, "b": 50}}
        after = {"A": {"a": 50, "b": 50, "c": 150, "d": 250, "n": 50}, "B": {"a": 150, "b": 50}}
        trips = self.trips(before, n=2_000).sample(frac=1, random_state=1)
        weight = self.WEIGHT.where(self.WEIGHT.index != "n", 0)
        whole, part = (
            self.move(some, before, after, dest_weight=weight)
            for some in (trips, trips.iloc[:1_500])
        )
        assert_same(part, whole.iloc[:1_500])
        from_a = part["orig"] == "A"
        self.assert_shares(part["dest"][from_a], {"a": 1 / 6, "b": 1 / 6, "c": 1 / 3, "d": 1 / 3})
        same = part["dest"] == trips["dest"].iloc[:1_500]
        self.assert_shares(same[from_a], {True: 1 / 3, False: 2 / 3})
        self.assertTrue(same[~from_a].all())

    def test_each_origin_has_probabilities_of_its_own(self):
        # In one bin. A loses x and gains z, B the other way round: what A had at x before, and has
        # at z after, must not count for B
        weight = pd.Series(1.0, list("xyz"))
        before = {"A": {"x": 50, "y": 50}, "B": {"y": 50, "z": 50}}
        after = {"A": {"y": 50, "z": 50}, "B": {"x": 50, "y": 50}}
        args = {"dest_weight": weight, "bins": [0, 100]}
        trips = self.trips(before, n=100, **args)
        moved = self.move(trips, before, after, **args)
        self.assertEqual(set(trips["orig"] + trips["dest"]), {"Ax", "Ay", "By", "Bz"})
        assert_same(moved, trips.replace({"dest": {"x": "z", "z": "x"}}))

    def test_one_seed_serves_destinations_and_moves(self):
        # One trip for each seed. The shares of a and b go from 1/2 each to 1/4, and c gets 1/2.
        # On the same random numbers, the trips to a would all stay and those to b all move
        before, after = {"A": {"a": 50, "b": 50}}, {"A": {"a": 50, "b": 50, "c": 150}}
        bins, ends = [0, 100, 200], []
        for seed in range(300):
            trips = self.trips(before, n=1, bins=bins, seed=seed)
            moved = self.move(trips, before, after, bins=bins, seed=seed)
            ends.append(trips["dest"].item() + moved["dest"].item())
        self.assert_shares(ends, {"aa": 1 / 4, "ac": 1 / 4, "bb": 1 / 4, "bc": 1 / 4})

    def test_moved_trips_follow_the_probabilities_of_0_4_with_the_fewest_moves(self):
        rng = np.random.default_rng(4)
        times, weight, bins = rng.uniform(0, 80, (2, 60)), rng.uniform(0, 5, 60), range(0, 71, 10)
        p, q = (_bin_adjusted_scores(one, weight, np.array(bins)) / 7 for one in times)
        assert_close([p.sum(), q.sum()], 1)  # each of the 7 bins counts
        before, after = ({"A": dict(enumerate(one))} for one in times)
        args = {"dest_weight": pd.Series(weight), "bins": bins}
        trips = self.trips(before, n=50_000, **args)
        moved = self.move(trips, before, after, **args)
        drawn = np.bincount(moved["dest"], minlength=60)
        self.assertEqual(drawn[q == 0].sum(), 0)
        self.assertGreater(chisquare(drawn[q > 0], q[q > 0] * 50_000).pvalue, 1e-4)
        share = np.maximum(p - q, 0).sum()  # no rule that ends at q moves fewer
        self.assert_shares(moved["dest"] != trips["dest"], {True: share, False: 1 - share})

    def test_what_cannot_be_moved_raises(self):
        before = {"A": {"a": 50, "b": INF}}
        trips = pd.DataFrame({"orig": ["A"], "dest": ["a"], "weight": [1.0]})
        for name, some, after, message in [
            ("a trip that `base` rules out", trips.assign(dest="b"), before, "'A' to 'b'"),
            ("a trip to a new place", trips.assign(dest="n"), {"A": {"n": 1}}, "'A' to 'n'"),
            ("a place in neither table", trips.assign(dest="d"), before, "'d'"),
            ("an origin that `base` lacks", trips.assign(orig="C"), before, "`base`.*'C'"),
            ("an origin that `scenario` lacks", trips, {"B": {"a": 50}}, "`scenario`.*'A'"),
            ("trips without weights", trips[["orig", "dest"]], before, "`trips`.*`weight`"),
            ("a missing trip weight", trips.assign(weight=NAN), before, "`trips.*weight.*'A'"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(DataError, message):
                self.move(some, before, after)
        with self.assertRaisesRegex(DataError, "`seed`"):
            self.move(trips, before, before, seed=None)


class NetworkTests(unittest.TestCase):
    """The sample on routed tables, where a closed street is an `inf` weight."""

    def assert_ends(self, trips, expected):
        """The trips are between the pairs of `{origin and destination: weight}`, and each has
        the weight of its pair."""
        pair = trips["orig"] + trips["dest"]
        self.assertEqual(set(pair), set(expected))
        assert_close(trips["weight"], pair.map(expected))

    def tables(self, net, places, weights, cutoff, overhead=None):
        """The table from door to door for each set of edge weights, once with the pairs of a
        radius and once with those that are reached. The overhead is the same at both ends."""
        for pairs in (ap.od.flat(places, places, 1e6), ap.od.all_reached(places)):
            yield [
                door_to_door(
                    route(net, pairs, edge_weight=weight, snap=places, cutoff=cutoff),
                    pairs,
                    "time_net",
                    access=places,
                    orig_overhead=overhead,
                    dest_overhead=overhead,
                    out="time",
                )
                for weight in weights
            ]

    def test_trips_when_streets_are_closed(self):
        # A <--> B <--> C, 1 from each to the next. The bins are around 1 and 2, so nobody stays
        # at home. By hand, with the weights of 60 trips from each place:
        #   open:             A to B or C     B to A or C, reach 1 of 2      C to A or B
        #   B to C closed:    A to B, 1 of 2  B to A                         the same
        #   A cut off:        none            B to C                         C to B, 1 of 2
        net, everywhere = three_streets(dict.fromkeys(["AB", "BA", "BC", "CB"], 1))
        one_way = three_streets(dict.fromkeys(["AB", "BA", "CB"], 1))[1]
        cut_off = three_streets(dict.fromkeys(["BC", "CB"], 1))[1]
        places = net.nodes.sort_index()
        places["node_id"] = places.index
        demand = {"dest_weight": pd.Series(1, list("ABC")), "bins": [0.5, 1.5, 2.5], "seed": 1}
        weights = [everywhere, one_way, cut_off]
        for base, closed, isolated in self.tables(net, places, weights, cutoff=10):
            trips = sample_destinations(
                base, "time", origins=origins_of(*"ABC", weight=60.0), n_dest=60, **demand
            )
            self.assert_ends(trips, {"AB": 1, "AC": 1, "BA": 0.5, "BC": 0.5, "CA": 1, "CB": 1})
            moved = move_destinations(trips, base, closed, "time", **demand)
            self.assert_ends(moved, {"AB": 0.5, "BA": 0.5, "CA": 1, "CB": 1})
            assert_same(moved[120:], trips[120:])
            moved = move_destinations(trips, base, isolated, "time", **demand)
            self.assert_ends(moved, {"BC": 0.5, "CB": 0.5})
            self.assertEqual(moved.index.tolist(), list(range(60, 180)))

    def test_trips_of_a_cut_off_place_stay_there_if_a_bin_holds_its_cost_to_itself(self):
        # The same streets, with 0.3 at each end: 0.6 within a place, 1.6 to the next, 2.6 to the
        # one after, and a bin for each. By hand, with the weights of 60 trips from each place:
        #   open:         A to A, B or C      B to A, B or C, reach 2 of 3   C to A, B or C
        #   A cut off:    A to A, 1 of 3      B to B or C, 2 of 3            C to B or C, 2 of 3
        net, everywhere = three_streets(dict.fromkeys(["AB", "BA", "BC", "CB"], 1))
        cut_off = three_streets(dict.fromkeys(["BC", "CB"], 1))[1]
        places = net.nodes.sort_index()
        places["node_id"] = places.index
        weight = pd.Series(1, list("ABC"))
        demand = {"dest_weight": weight, "bins": [0.5, 1.5, 2.5, 3.5], "seed": 1}
        some = self.tables(net, places, [everywhere, cut_off], cutoff=10, overhead=0.3 * weight)
        for base, isolated in some:
            origins = origins_of(*"ABC", weight=60.0)
            trips = sample_destinations(base, "time", origins=origins, n_dest=60, **demand)
            from_b = dict.fromkeys(["BA", "BB", "BC"], 2 / 3)
            self.assert_ends(trips, dict.fromkeys(["AA", "AB", "AC", "CA", "CB", "CC"], 1) | from_b)
            moved = move_destinations(trips, base, isolated, "time", **demand)
            self.assertEqual(len(moved), 180)
            self.assert_ends(moved, {"AA": 1 / 3} | dict.fromkeys(["BB", "BC", "CB", "CC"], 2 / 3))

    def test_in_a_town_trip_times_follow_the_bins_and_no_trip_moves_without_a_change(self):
        rng = np.random.default_rng(11)
        net = random_town(rng).prune()
        at = net.nodes.sample(300, replace=True, random_state=11)
        places = gpd.GeoDataFrame({"node_id": at.index}, geometry=at.geometry.to_numpy())
        weight = pd.Series(rng.uniform(0, 9, 300))
        bins = np.quantile(rng.lognormal(5, 0.4, 1000), np.arange(11) / 10)  # a tenth in each
        demand = {"dest_weight": weight, "bins": bins, "seed": 1}
        origins = sample_origins(weight, 4_000, seed=1)
        for (table,) in self.tables(net, places, ["time"], cutoff=INF):
            time = np.full((300, 300), INF)
            time[np.repeat(np.arange(300), np.diff(table.offsets)), table.dest_pos] = table["time"]
            trips = sample_destinations(table, "time", origins=origins, n_dest=5, **demand)
            # Of the origins that have a destination in every bin
            has_all = np.array([(np.histogram(row, bins)[0] > 0).all() for row in time])
            some = trips[has_all[trips["orig"]]]
            self.assertGreater(len(some), 10_000)
            counts = np.histogram(time[some["orig"], some["dest"]], bins)[0]
            self.assertEqual(counts.sum(), len(some))
            self.assertGreater(chisquare(counts).pvalue, 1e-4)
            assert_close(some["weight"], weight.sum() / 20_000)
            assert_same(move_destinations(trips, table, table, "time", **demand), trips)

    def test_a_seed_draws_the_same_trips_whether_the_pairs_were_listed_or_reached(self):
        # Straight on the costs between nodes. No bin goes beyond the lower cutoff
        net = random_town(np.random.default_rng(12)).prune()
        places, weight = net.nodes, pd.Series(1.0, net.nodes.index)
        demand = {"dest_weight": weight, "bins": [0, 40, 80, 120], "seed": 1}
        origins = sample_origins(weight, 4_000, seed=1)
        listed, *reached = [
            sample_destinations(
                route(net, pairs, edge_weight="time", cutoff=cutoff),
                "time_net",
                origins=origins,
                **demand,
            )
            for pairs, cutoff in [
                (ap.od.flat(places, places, 1e6), None),
                (ap.od.all_reached(places), 120),
                (ap.od.all_reached(places), INF),
            ]
        ]
        self.assertEqual(len(listed), 4_000)
        for trips in reached:
            assert_same(trips, listed)


if __name__ == "__main__":
    unittest.main()
