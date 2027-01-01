"""Tests for `aperta.calibration.FitResult`. The comparison with 0.4 is in `test_old_against_new`.

They use one street of three edges, each 100 m long and 10 s at free flow:

    A ----> B ----> C ----> D
    density    0       0.5      1
    lights     0        1       2

and the model: time = 10 s * (1.2 + 0.4 * density) + 5 s * lights. By hand:

    AB  10 * 1.2       = 12 s
    BC  10 * 1.4 + 5   = 19 s
    CD  10 * 1.6 + 10  = 26 s
"""

import io
import unittest

import numpy as np
import pandas as pd

import aperta as ap
from aperta.errors import DataError
from tests.towns import by_street

TIMES = {"AB": 12, "BC": 19, "CD": 26}


def street(**columns):
    """The street above, with edge columns added or replaced."""
    return ap.Network.from_arrays(
        list("ABCD"),
        range(0, 400, 100),
        [0] * 4,
        u=list("ABC"),
        v=list("BCD"),
        edge_columns={
            "length": [100.0] * 3,
            "t_free": [10.0] * 3,
            "density": [0, 0.5, 1],
            "lights": [0, 1, 2],
            **columns,
        },
    )


def table(*rows, model="edge_weights", profile="car", slowest=1, fastest=120):
    """The table of the model above, with its two speeds and further rows `(term, kind, coef)`."""
    rows = [
        ("t_free", "baseline", 1.2),
        ("density", "multiplier", 0.4),
        ("lights", "additive", 5),
        ("min_speed_kph", "setting", slowest),
        ("max_speed_kph", "setting", fastest),
        *rows,
    ]
    return pd.DataFrame(rows, columns=["term", "kind", "coef"]).assign(
        model=model, profile=profile, p=np.nan
    )


def assert_times(net, coefficients, expected):
    """Builds a model from its table, applies it and compares the time of every edge."""
    found = by_street(net, ap.FitResult.from_coefficients(coefficients).apply(net))
    np.testing.assert_allclose(
        [found[edge] for edge in expected], list(expected.values()), rtol=1e-12
    )


class ApplyTests(unittest.TestCase):
    def test_times_worked_by_hand(self):
        assert_times(street(), table(), TIMES)

    def test_speeds_stay_within_the_two_limits(self):
        # 18 km/h are 5 m/s, so at most 20 s for 100 m; 28.8 km/h are 8 m/s, so at least 12.5 s
        limits = table(slowest=18, fastest=28.8)
        assert_times(street(), limits, {"AB": 12.5, "BC": 19, "CD": 20})
        # Twice as long, an edge takes from 25 to 40 s. A time below 0 becomes the shortest one
        longer = street(length=[200, 200, 200])
        assert_times(longer, limits, {"AB": 25, "BC": 25, "CD": 26})
        downhill = street(lights=[0, -10, 0])
        assert_times(downhill, limits, {"AB": 12.5, "BC": 12.5, "CD": 16})

    def test_the_terms_of_the_trip_ends_are_not_part_of_an_edge(self):
        ends = [("orig_snap_distance", "endpoint", 0.7), ("dest_snap_distance", "endpoint", 0.4)]
        assert_times(street(), table(*ends), TIMES)

    def test_a_closed_edge_stays_closed(self):
        closed = street(t_free=[10, np.inf, 10])
        assert_times(closed, table(), {**TIMES, "BC": np.inf})
        self.assertEqual(by_street(closed, closed.edges["t_free"])["BC"], np.inf)

    def test_columns_that_do_not_fit_raise(self):
        fit = ap.FitResult.from_coefficients(table())
        for net, message in [
            (ap.Network.from_arrays(["A"], [0], [0], [], []), "No edge column `t_free`"),
            (street(t_free=[10, np.nan, 10]), r"`t_free` is negative or missing.*B:C:0"),
            (street(t_free=[10, -1, 10]), r"`t_free` is negative or missing.*B:C:0"),
            (street(density=[0, np.nan, 1]), r"`density` is missing or infinite on 1.*B:C:0"),
            (street(lights=[0, np.inf, 1]), r"`lights` is missing or infinite on 1.*B:C:0"),
            (street(length=[100, np.nan, 100]), r"`length` is missing or infinite on 1.*B:C:0"),
            (street(density=["low", "low", "high"]), "`density` holds text"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                fit.apply(net)
        fit = ap.FitResult.from_coefficients(table(("slope", "multiplier", 2)))
        with self.assertRaisesRegex(DataError, "No edge column `slope`"):
            fit.apply(street())

    def test_a_table_that_is_no_complete_edge_model_raises(self):
        whole = table()
        for coefficients, message in [
            (table(model="overheads"), "`overheads`"),
            (table(("density", "multiplyer", 1)), "`multiplyer`"),
            (table(("density", None, 1)), "kind"),
            (whole[whole["kind"] != "baseline"], "one row of kind `baseline`"),
            (table(("t_other", "baseline", 1)), "one row of kind `baseline`"),
            (whole[whole["term"] != "min_speed_kph"], "`min_speed_kph` and `max_speed_kph`"),
            (table(("t_ref", "setting", 1)), "`min_speed_kph` and `max_speed_kph`"),
            (table(slowest=0), "`min_speed_kph`"),
            (table(slowest=50, fastest=40), "`min_speed_kph`"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                ap.FitResult.from_coefficients(coefficients).apply(street())

    def test_a_table_with_a_term_twice_raises(self):
        # Given to the class itself, which does not check a table as `from_coefficients` does
        one = table()
        for coefficients, message in [
            (pd.concat([one, table(profile="car_night")]), "`t_free` twice"),
            (pd.concat([one, one[one["term"] == "density"]]), "`density` twice"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                ap.FitResult(coefficients).apply(street())


class CoefficientTests(unittest.TestCase):
    def test_a_file_with_two_profiles_gives_both_models_back(self):
        # The second profile: 10 * (1/3 + 0.1 * density) + 0.7 * lights
        slow, fast = table(), table(profile="car_night")
        fast["coef"] = [1 / 3, 0.1, 0.7, 1, 120]
        file = io.StringIO()
        pd.concat([slow, fast]).to_csv(file)
        file.seek(0)
        both = pd.read_csv(file)
        for profile, expected in [
            ("car", TIMES),
            ("car_night", {"AB": 10 / 3, "BC": 10 / 3 + 1.2, "CD": 10 / 3 + 2.4}),
        ]:
            with self.subTest(profile):
                assert_times(street(), both[both["profile"] == profile], expected)

    def test_the_table_has_the_rows_and_values_it_was_made_from(self):
        # In another order of columns, on another index, and with one more column
        made_from = table(("dest_snap_distance", "endpoint", 0.1 + 0.2)).assign(note="by hand")
        made_from["p"] = [0.01, 0.5, 0, np.nan, np.nan, 0.2]
        made_from.index += 7
        found = ap.FitResult.from_coefficients(made_from).coefficients
        columns = ["model", "profile", "term", "kind", "coef", "p"]
        pd.testing.assert_frame_equal(
            found, made_from[columns].reset_index(drop=True), check_exact=True
        )

    def test_a_profile_without_a_name(self):
        # As a fitter leaves it, and as a file gives it back
        for profile in (None, np.nan, ""):
            assert_times(street(), table(profile=profile), TIMES)

    def test_changing_a_table_does_not_change_the_model(self):
        made_from = table()
        fit = ap.FitResult.from_coefficients(made_from)
        made_from["coef"] = 7.0
        derived = fit.coefficients
        derived.loc[derived["term"] == "lights", "coef"] *= 2
        assert_times(street(), fit.coefficients, TIMES)
        # The derived model is one of its own, with 10 s per light
        assert_times(street(), derived, {"AB": 12, "BC": 24, "CD": 36})

    def test_a_table_that_is_not_one_model_raises(self):
        one = table()
        for coefficients, message in [
            (pd.concat([one, table(profile="walk")]), "2 models.*walk"),
            (pd.concat([one, table(profile=None)]), "2 models"),
            (pd.concat([one, table(model="overheads")]), "2 models.*overheads"),
            (one[:0], "0 models"),
            (pd.concat([one, one]), "more than once.*t_free"),
            (one.drop(columns="kind"), "must be a table with the columns"),
            (one["coef"], "must be a table with the columns"),
            (table(("slope", "multiplier", np.nan)), "`coef` is missing or infinite.*slope"),
            (table(("slope", "multiplier", np.inf)), "`coef` is missing or infinite.*slope"),
            (one.assign(coef="1.2"), "`coef` holds text"),
        ]:
            with self.subTest(message), self.assertRaisesRegex(DataError, message):
                ap.FitResult.from_coefficients(coefficients)


if __name__ == "__main__":
    unittest.main()
