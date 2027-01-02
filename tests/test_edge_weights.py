"""Tests for `aperta.calibration.edge_weights`. The comparison with 0.4 is in
`test_old_against_new`.

The cases worked by hand use this network (one-way edges, with their seconds at free flow and,
where there is one, a light):

    A ----10, light---> C ---30---> D ---10, light---> E
    A --7--> B ---7---> C
    A <-----------------------500------------------- E

A light takes 20 s. So at free flow the way from A to C is the direct one (10 s), and with the
light the one over B (14 s instead of 30 s).
"""

import io
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as t_distribution

import aperta as ap
from aperta.calibration import edge_weights
from aperta.errors import DataError
from tests.towns import TRUTH, leg_times, town_legs, trips_of


def lights_network():
    return ap.Network.from_arrays(
        list("ABCDE"),
        range(0, 500, 100),
        [0] * 5,
        u=list("AABCDE"),
        v=list("CBCDEA"),
        edge_columns={
            "t_free": [10.0, 7.0, 7.0, 30.0, 10.0, 500.0],
            "light": [1, 0, 0, 0, 1, 0],
            "length": [100.0] * 5 + [5000.0],
        },
    )


def legs_of(times, **columns):
    """Legs from `{"AC": seconds, ...}`."""
    legs = trips_of(*times, time_measured=list(times.values()), **columns)
    return legs.rename(columns={"orig": "orig_node", "dest": "dest_node"})


# What the legs take with lights of 20 s and nothing else to add, on the fastest way
TRUE_TIMES = {"AC": 14.0, "CD": 30.0, "AB": 7.0, "DE": 30.0, "AE": 74.0}


def coefs_of(fit):
    """The coefficient of each term of a fitted model."""
    return fit.coefficients.set_index("term")["coef"]


class LightsTests(unittest.TestCase):
    """The network above."""

    def fit(self, times=TRUE_TIMES, columns=None, **options):
        net = lights_network().with_edge_columns(**(columns or {}))
        options = {"baseline": "t_free", "additive_features": ["light"], **options}
        return edge_weights(net, legs_of(times), snap_distance=False, **options)

    def test_the_baseline_is_scored_on_its_own_routes(self):
        # Without the light the legs take 10, 30, 7, 10 and 50 s, which is 4, 0, 0, 20 and 24 s
        # too short: 992 squared. The observed times are 17, 1, 24, 1 and 43 s from their mean of
        # 31 s: 2716 squared. Over B, as with the light, A to C would be 14 s and the 992 be 800
        scores = self.fit(start={"light": 20}).diagnostics
        np.testing.assert_allclose(
            scores.loc["baseline", ["r2", "rmse", "bias"]].astype(float),
            [1 - 992 / 2716, np.sqrt(992 / 5), 107 / 155],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            scores.loc["start", ["r2", "rmse", "bias"]].astype(float), [1, 0, 1], atol=1e-6
        )

    def test_each_fit_is_scored_on_the_routes_that_it_leads_to(self):
        sets = self.fit(start={"light": 3}, r2_tolerance=None).diagnostics
        # With lights of 3 s, the first routes are those at free flow. On these, the legs from A to
        # C, D to E and A to E are 4, 20 and 24 s longer than without the 1, 1 and 2 lights on
        # their way: 12 s per light fit best, (4 + 20 + 2 * 24) / 6, and the baseline as it is.
        # With 12 s the way over B is the faster one, and the last two legs are 8 s too short. The
        # second fit is made on that way, and right.
        for name, coefs, squared_error in [
            ("baseline", [1, 0], 992),
            ("start", [1, 3], 1**2 + 17**2 + 18**2),
            ("fit 1", [1, 12], 8**2 + 8**2),
            ("fit 2", [1, 20], 0),
            ("fit 3", [1, 20], 0),
        ]:
            with self.subTest(name):
                np.testing.assert_allclose(
                    sets.loc[name, ["t_free", "light"]].astype(float), coefs, atol=1e-5
                )
                self.assertAlmostEqual(sets.loc[name, "r2"], 1 - squared_error / 2716, places=6)
        self.assertEqual(len(sets), 5)

    def test_the_best_fit_is_returned_not_the_last(self):
        # These times go with no route. On the direct way from A to C, 26 s per light fit best, the
        # mean of 50 and 2, and then the way over B is the faster one. Without a light on that way,
        # only the 2 s between D and E are left, and then the direct way is. So every other fit is
        # the same. With 26 s, the first and the fourth leg are 46 and 24 s off (2692 squared);
        # with 2 s, the first one 48 s (2304) and the others hardly
        times = {"AC": 60.0, "CD": 30.0, "AB": 7.0, "DE": 12.0, "EA": 500.0}
        fit = self.fit(times, r2_tolerance=None)
        lights = fit.diagnostics["light"]
        np.testing.assert_allclose(lights, [0, 0, 26, 2, 26], atol=0.03)
        self.assertEqual(coefs_of(fit)["light"], lights["fit 2"])
        self.assertEqual(list(lights.index[fit.diagnostics["returned"]]), ["fit 2"])
        # The first fit is worse than the start, which does not end the search
        self.assertEqual(coefs_of(self.fit(times))["light"], lights["fit 2"])

    def test_the_best_fit_is_returned_if_all_legs_take_equally_long(self):
        # There is no R² then. At free flow, A to C takes 10 s and has a light, C to D 14 s, and D
        # to E 8 s and has a light: the first fit, with 5.09 s per light, is not right for these
        # three. With it the way over B (14 s) is the faster one, and on that one 6 s are right
        t_free = lights_network().edges.set_index(["u", "v"])["t_free"]
        t_free[("C", "D")], t_free[("D", "E")] = 14, 8
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # of the division by 0 in R²
            fit = self.fit(
                dict.fromkeys(["AC", "CD", "DE"], 14.0), columns={"t_free": t_free.to_numpy()}
            )
        self.assertAlmostEqual(fit.diagnostics.loc["fit 1", "light"], 56 / 11, places=5)
        np.testing.assert_allclose(coefs_of(fit)[["t_free", "light"]], [1, 6], rtol=1e-5)

    def test_it_stops_when_a_fit_is_no_better_than_the_one_before(self):
        for options, n_fits in [
            ({"iterations": 6}, 3),  # the second is right, and the third as good
            ({"iterations": 6, "r2_tolerance": None}, 6),
            ({"iterations": 2}, 2),
            ({"iterations": 1}, 1),
            ({"iterations": 6, "start": {"light": 20}}, 2),  # the first one is right
        ]:
            with self.subTest(options):
                self.assertEqual(len(self.fit(**options).diagnostics), 2 + n_fits)

    def test_the_p_value_is_that_of_a_t_test(self):
        # Of one coefficient, for the times y of legs that take x at free flow: the squared errors
        # around its line through 0, over n - 1, over the squares of x, are its squared error
        y = {"AB": 9.0, "CD": 30.0, "DE": 14.0, "AC": 8.0}
        x = np.array([7.0, 30.0, 10.0, 10.0])
        observed = np.array(list(y.values()))
        coef = (x @ observed) / (x @ x)
        error = np.sqrt(((observed - coef * x) ** 2).sum() / 3 / (x @ x))
        row = self.fit(y, additive_features=[]).coefficients.iloc[0]
        self.assertAlmostEqual(row["coef"], coef, places=6)
        self.assertAlmostEqual(row["p"], 2 * t_distribution.sf(coef / error, 3), places=9)

    def test_coefficients_that_the_legs_do_not_determine_raise(self):
        t_free = lights_network().edges["t_free"]
        for columns, options, terms in [
            # The baseline once more: only the sum of the two coefficients shows in the times
            ({"main": np.ones(6)}, {"multiplier_features": ["main"]}, "`t_free`, `main`"),
            # The same in another unit. Rounded to float32, its sums are not quite proportional
            ({"min": t_free / 60}, {"additive_features": ["light", "min"]}, "`t_free`, `min`"),
            # A mix of two terms
            (
                {"both": 0.1 * t_free + 0.7 * lights_network().edges["light"]},
                {"additive_features": ["light", "both"]},
                "`t_free`, `light`, `both`",
            ),
            # No light at all
            ({"light": np.zeros(6)}, {}, "`light`"),
        ]:
            message = f"do not determine the coefficients of {terms}:"
            with self.subTest(terms), self.assertRaisesRegex(DataError, message):
                self.fit(columns=columns, **options)

    def test_arguments_that_do_not_fit_raise(self):
        for options, message in [
            ({"start": {"lights": 20}}, "`start`.*`lights`.*`t_free`, `light`"),
            ({"start": {"light": np.nan}}, "`coef` is missing or infinite.*light"),
            ({"additive_features": ["light", "light"]}, "more than once.*`light`"),
            ({"multiplier_features": ["light"]}, "more than once.*`light`"),
            # Their coefficients would be lost among the scores
            ({"multiplier_features": ["r2"], "baseline": "returned"}, "named `returned`, `r2`"),
            ({"additive_features": ["slope"]}, "No edge column `slope`"),
            ({"baseline": "t_peak"}, "No edge column `t_peak`"),
            ({"min_speed_kph": 130}, "`min_speed_kph` and `max_speed_kph`"),
            ({"iterations": 0}, "`iterations` must be a whole number from 1 up"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                self.fit(**options)


class TownTests(unittest.TestCase):
    """Legs in a random town with closed streets and parallel ones, made with `TRUTH`, each on the
    way that SciPy finds to be the fastest one under it."""

    @classmethod
    def setUpClass(cls):
        cls.net, cls.noisy = town_legs(12)
        cls.exact = cls.noisy.assign(time_measured=cls.noisy["exact"])

    def fit(self, legs, **options):
        features = {"multiplier_features": ["stress"], "additive_features": ["signal"]}
        return edge_weights(self.net, legs, baseline="time", **features, **options)

    def test_it_finds_the_coefficients_that_the_legs_were_made_with(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # NumPy's, of a closed street's `inf`
            fit = self.fit(self.exact, iterations=8)
        np.testing.assert_allclose(coefs_of(fit)[[*TRUTH]], [*TRUTH.values()], rtol=1e-4)
        # Scored with the coefficient of each end: with the mean of the two at both, the times
        # would be 0.25 s off per meter that one end is farther from its node than the other
        self.assertLess(fit.diagnostics["rmse"].min(), 1e-3)

    def test_the_score_is_that_of_the_routes_on_its_own_times(self):
        fit = self.fit(self.noisy)
        predicted = leg_times(self.net, fit.apply(self.net), self.noisy, coefs_of(fit))
        observed = self.noisy["time_measured"]
        error = predicted - observed
        expected = {
            "r2": 1 - (error**2).mean() / observed.var(ddof=0),
            "rmse": np.sqrt((error**2).mean()),
            "bias": predicted.mean() / observed.mean(),
        }
        (score,) = fit.diagnostics[fit.diagnostics["returned"]].to_dict("records")
        for name, value in expected.items():
            self.assertAlmostEqual(score[name], value, places=6)
        self.assertEqual(score["r2"], fit.diagnostics.filter(like="fit", axis=0)["r2"].max())
        self.assertTrue(0.5 < score["r2"] < 0.99)

    def test_a_leg_with_a_weight_of_3_counts_as_three_legs(self):
        weight = np.random.default_rng(1).integers(1, 4, len(self.noisy))
        weighted, repeated, alike = (
            self.fit(legs, leg_weight=name).diagnostics[["r2", "rmse", "bias", *TRUTH]]
            for legs, name in [
                (self.noisy.assign(weight_person=weight), "weight_person"),
                (self.noisy.loc[self.noisy.index.repeat(weight)], None),
                (self.noisy, None),
            ]
        )
        np.testing.assert_allclose(weighted, repeated, rtol=1e-9)
        self.assertGreater((weighted - alike).loc["fit 1"].abs().min(), 1e-4)

    def test_the_result_is_a_model_to_save_and_to_apply(self):
        fit = self.fit(self.noisy, min_speed_kph=8, max_speed_kph=60)
        table = fit.coefficients
        self.assertEqual(
            list(table[["kind", "term"]].itertuples(index=False, name=None)),
            [
                ("baseline", "time"),
                ("multiplier", "stress"),
                ("additive", "signal"),
                ("endpoint", "orig_snap_distance"),
                ("endpoint", "dest_snap_distance"),
                ("setting", "min_speed_kph"),
                ("setting", "max_speed_kph"),
            ],
        )
        self.assertEqual(table["coef"].tolist()[-2:], [8, 60])
        self.assertEqual(table["p"].isna().tolist(), [False] * 5 + [True] * 2)
        self.assertEqual(set(table["model"]), {"edge_weights"})
        self.assertTrue(table["profile"].isna().all())
        file = io.StringIO(table.assign(profile="walk").to_csv(index=False))
        again = ap.FitResult.from_coefficients(pd.read_csv(file))
        time = fit.apply(self.net)
        np.testing.assert_allclose(again.apply(self.net), time, rtol=1e-9)
        self.assertIsNone(again.diagnostics)
        is_open = np.isfinite(self.net.edges["time"])
        np.testing.assert_array_equal(np.isfinite(time), is_open)
        speed = (self.net.edges["length"] / time * 3.6)[is_open]
        np.testing.assert_allclose([speed.min(), speed.max()], [8, 60])

    def test_the_legs_stay_as_they_are(self):
        legs = self.noisy.copy()
        self.fit(legs)
        pd.testing.assert_frame_equal(legs, self.noisy)

    def test_legs_that_cannot_be_used_raise(self):
        def changed(column, value):
            legs = self.noisy.assign(weight=1.0)
            legs.loc[705, column] = value
            return legs

        cut_off = self.net.nodes.index[
            self.net.nodes["eligible"] & ~ap.network.eligible_nodes(self.net, edge_weight="time")
        ]
        for legs, message in [
            (self.noisy.drop(columns="dest_node"), "`legs` must be a table with.*`dest_node`"),
            (self.noisy.drop(columns="orig_snap_distance"), "must.*`orig_snap_distance`"),
            (self.noisy, "must be a table with.*`weight`"),
            (changed("time_measured", np.nan), r"`time_measured`.*missing.*\[705\]"),
            (changed("dest_snap_distance", np.nan), r"`dest_snap_distance`.*missing.*\[705\]"),
            (changed("weight", -1), r"`weight`.*negative.*\[705\]"),
            # It would count as an observation, and make the p-values smaller than they are
            (changed("weight", 0), r"`weight` is 0 for 1 legs.*\[705\]"),
            (changed("orig_node", pd.NA), r"1 legs have no route.*\[705\]"),
            (changed("dest_node", cut_off[0]), r"1 legs have no route.*\[705\]"),
            (changed("weight", 1)[:5], "5 legs.*5 coefficients"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                self.fit(legs, leg_weight="weight")


if __name__ == "__main__":
    unittest.main()
