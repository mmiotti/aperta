"""
Calibration: models fitted to observations, such as travel times to those of observed trips.

A `FitResult` holds a fitted model as the table of its coefficients. It can be written to a file,
read back and applied to any `Network` that has the columns of the model. `edge_weights` fits the
times on the edges of a `Network`.

The other functions work on a `networkx.Graph`.

`calibrate_edge_weights` fits a linear model relating observed point-to-point
trip times to features collected along the routed shortest path plus features
at trip endpoints. The same feature set defines both the per-edge weight
formula used for routing AND the regression — keeping the two consistent
(a subtle pitfall in earlier ad-hoc calibration code).

Model:

    time_trip = α · baseline_time
              + Σ_m coef_m · (Σ over the path's edges of baseline_time_e · m_e)
              + Σ_a coef_a · (sum of a along path)
              + Σ_e coef_e · (endpoint value of e)
              + constant

where features come in three classes (matching how they enter the per-edge
duration formula in `examples/swiss/prepare/4_edge_weights.ipynb`):

- **multiplier**: scales baseline speed (so it multiplies baseline time per
  edge — appears in the regression as `baseline_time · feature_avg`).
  Examples: local density, traffic flow.
- **additive_route**: adds seconds per unit summed along the path. Examples:
  intersection counts (sec per intersection), elevation gain (sec per metre).
- **additive_endpoint**: adds seconds based on the value of a node attribute
  at the origin and at the destination. Examples: snap distance, local
  density.

Iteration (option A from the design discussion): re-route after each OLS fit,
since updated coefficients change edge weights and therefore the chosen path
+ feature aggregates. Cheap to repeat — usually converges in 2-3 passes.

This module does NOT compute betweenness / traffic flows itself. Treat the
traffic estimate as just another per-edge attribute the caller supplies (e.g.
via `network_processing.get_nested_edge_betweenness`). Then include it in
`multiplier_features` (if it scales duration like density) or
`additive_route_features` (if seconds-per-unit).
"""

import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Callable, NamedTuple

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from aperta import data_processing, geo_mapping, network_snap, routing
from aperta._checks import _as_numbers, _as_weights, _check_columns, _check_count
from aperta.errors import DataError
from aperta.network import Network
from aperta.routing import RouteFeature, one_to_one

# Used to convert km/h → m/s.
_KMH_TO_MS = 1.0 / 3.6

# ---------------------------------------------------------------------------
# Fitted models, on a `Network`
# ---------------------------------------------------------------------------

# The columns of a coefficient table, and the kinds of its rows for the times of edges
_COLUMNS = ["model", "profile", "term", "kind", "coef", "p"]
_EDGE_KINDS = ["baseline", "multiplier", "additive", "endpoint", "setting"]


class FitResult:
    """A fitted model, as the table of its coefficients.

    The table has one row per coefficient, with the columns `model` (which fit it is from),
    `profile`, `term`, `kind`, `coef` and `p` (the p-value, missing where there is none). Several
    models can be in one file. `FitResult.from_coefficients` builds one from its rows, and checks
    them.

    The model `edge_weights` gives the time on an edge. Its kinds of rows are:

    - `baseline` (one row): `term` is the edge column with the time before calibration, in
      seconds, and `coef` the factor on it.
    - `multiplier`: `term` is an edge column; `coef` times its value is added to that factor.
    - `additive`: `term` is an edge column; `coef` is in seconds per unit of it.
    - `endpoint`: seconds per meter between an end of a trip and its node. Not part of an edge.
    - `setting`: `min_speed_kph` and `max_speed_kph`, the limits of the speed on an edge.

    Attributes:
        diagnostics: How the fit came about, a table that the function that made the fit describes.
            None for a model that was built from its coefficients.

    Example:
        Two calibrated profiles in one file, and one of them applied to another network::

            pd.concat([
                fit_night.coefficients.assign(profile="car_night"),
                fit_peak.coefficients.assign(profile="car_peak"),
            ]).to_csv("car.csv", index=False)

            table = pd.read_csv("car.csv")
            fit = ap.FitResult.from_coefficients(table[table["profile"] == "car_peak"])
            net = net.with_edge_columns(t_peak=fit.apply(net))
    """

    def __init__(self, coefficients: pd.DataFrame, diagnostics: pd.DataFrame | None = None):
        """Internal: takes over a table in the form in which `from_coefficients` leaves it."""
        self._coefficients = coefficients
        self.diagnostics = diagnostics

    @classmethod
    def from_coefficients(cls, table: pd.DataFrame) -> "FitResult":
        """A model from the table of its coefficients, such as one read from a file.

        Args:
            table: The rows of one model and one profile, with the columns above. The profile can
                be empty. Other columns and the index are left out.

        Raises:
            DataError: If a column is missing, if the rows are not those of one model and one
                profile, if a kind has a term twice, or if a coefficient is missing or infinite.
        """
        _check_columns(table, "table", _COLUMNS)
        table = table[_COLUMNS].reset_index(drop=True)
        models = table[["model", "profile"]].drop_duplicates()
        if len(models) != 1:
            raise DataError(
                "`table` must have the rows of one model and one profile. These are of "
                f"{len(models)} models: {list(models.itertuples(index=False, name=None))}."
            )
        repeated = table.duplicated(["kind", "term"])
        if repeated.any():
            raise DataError(
                f"`table` has terms more than once, e.g. {list(table['term'][repeated][:3])}."
            )
        coef = _as_numbers(table["coef"], "coef")
        invalid = ~np.isfinite(coef)
        if invalid.any():
            raise DataError(
                f"`coef` is missing or infinite for {list(table['term'][invalid][:3])}."
            )
        return cls(table.assign(coef=coef))

    @property
    def coefficients(self) -> pd.DataFrame:
        """The table of the coefficients: a copy, so that changing it does not change the model."""
        return self._coefficients.copy()

    def apply(self, net: Network) -> pd.Series:
        """The time on each edge of a network, which need not be the one of the fit.

        With the `coef` of the row of each term::

            time = baseline * (coef + sum of coef * multiplier) + sum of coef * additive

        It is then limited to what the edge takes at the highest and at the lowest speed. An edge
        whose baseline is `inf` is closed and stays so.

        Args:
            net: The network. It needs the edge columns that the model names, and `length` in
                meters.

        Returns:
            Seconds per edge, in the order of `net.edges`, to add with `with_edge_columns`.

        Raises:
            DataError: If the rows are not those of one complete model of edge times, if the
                network lacks a column of it, or if such a column holds text or missing values.
        """
        coefs = self._edge_coefficients()
        ((baseline, alpha),) = coefs["baseline"].items()
        multipliers, additives = coefs["multiplier"], coefs["additive"]
        coef_of_term = [alpha, *multipliers.values(), *additives.values()]
        base = net._edge_weight(baseline, baseline)
        time = np.zeros(len(base))
        terms = _edge_terms(net, base, multipliers, additives)
        for coef, values in zip(coef_of_term, terms, strict=True):
            time += coef * values
        length = _edge_feature(net, "length")
        speed = {name: kph * _KMH_TO_MS for name, kph in coefs["setting"].items()}
        time = np.clip(time, length / speed["max_speed_kph"], length / speed["min_speed_kph"])
        time[np.isinf(base)] = np.inf
        return pd.Series(time)

    def _edge_coefficients(self) -> dict[str, dict[str, float]]:
        """The coefficient of each term, by kind; raises unless they make a model of edge times."""
        table = self._coefficients
        model = table["model"].iloc[0]
        if model != "edge_weights":
            raise DataError(f"`apply` is for a model `edge_weights`, and this one is `{model}`.")
        coefs: dict[str, dict[str, float]] = {kind: {} for kind in _EDGE_KINDS}
        for kind, term, coef in table[["kind", "term", "coef"]].itertuples(index=False):
            if kind not in coefs:
                raise DataError(
                    f"A model `edge_weights` has no kind `{kind}`; its kinds are "
                    f"`{'`, `'.join(_EDGE_KINDS)}`."
                )
            if term in coefs[kind]:
                raise DataError(
                    f"The table has the {kind} `{term}` twice. `apply` takes the rows of one "
                    "profile, which `FitResult.from_coefficients` checks."
                )
            coefs[kind][term] = coef
        if len(coefs["baseline"]) != 1:
            raise DataError(
                "A model `edge_weights` has one row of kind `baseline`, and this one has "
                f"{len(coefs['baseline'])}."
            )
        speeds = coefs["setting"]
        slowest, fastest = speeds.get("min_speed_kph", 0), speeds.get("max_speed_kph", 0)
        if len(speeds) != 2 or not 0 < slowest <= fastest:
            raise DataError(
                "A model `edge_weights` has two settings, `min_speed_kph` and `max_speed_kph`, the "
                f"first above 0 and not above the second. This one has {speeds}."
            )
        return coefs


def edge_weights(
    net: Network,
    legs: pd.DataFrame,
    *,
    baseline: str,
    multiplier_features: Iterable[str] = (),
    additive_features: Iterable[str] = (),
    snap_distance: bool = True,
    leg_weight: str | None = None,
    start: Mapping[str, float] | None = None,
    min_speed_kph: float = 1.0,
    max_speed_kph: float = 120.0,
    iterations: int = 3,
    r2_tolerance: float | None = 1e-4,
    threads: int | None = None,
) -> FitResult:
    """Fits the time on each edge to the measured times of legs, such as the trips of a survey.

    The model is that of `FitResult.apply`, and a coefficient for the way between each end of a leg
    and its node::

        time of an edge = baseline * (coef + sum of coef * multiplier) + sum of coef * additive
        time of a leg   = sum over the edges of its route
                          + coef * orig_snap_distance + coef * dest_snap_distance

    There is no constant. The coefficients depend on the routes that the legs take, and the routes
    on the coefficients, so the two are found in turns:

    1. The legs are routed with the coefficients of `start`.
    2. The coefficients are fitted by least squares, each leg on the route it has. The limits of
       the speed are left out here: every edge counts with the time of the formula above.
    3. The legs are routed with the fitted coefficients. The fit is scored by how well the times on
       these new routes agree with the measured ones.
    4. Steps 2 and 3 are repeated, each time from the routes of the last fit.

    The fit with the best score is returned. That need not be the last one, as the routes can go
    back and forth. Its score is what the model achieves in use: routing on `fit.apply(net)`, with
    the two ends added, gives the times that were scored. So the score has the limits of the speed
    in it, and the least squares have not: where the formula puts many edges beyond a limit, the
    coefficients are not the best ones for the model, and a fit can score below the baseline.

    Args:
        net: The network. It needs `length` in meters, for the limits of the speed.
        legs: One row per leg, with its nodes `orig_node` and `dest_node` and its `time_measured`
            in seconds. With `snap_distance`, also the meters from its two ends to these nodes,
            `orig_snap_distance` and `dest_snap_distance`. `snap.to_nodes` gives both, the
            distances in the units of the coordinate system: convert them if it is not in meters.
            All legs are used as they are, so leave out those that the model is not for, such as
            legs with an end far from the network.
        baseline: Edge column with the time before calibration, in seconds. `inf` closes an edge.
        multiplier_features: Edge columns that make the baseline longer or shorter by a share, such
            as the density around the edge.
        additive_features: Edge columns that add seconds per unit, such as the number of traffic
            lights. A value of the nodes becomes an edge column with `prep.nodes_to_edges`.
        snap_distance: Whether to fit the seconds per meter at each end of a leg.
        leg_weight: Column of `legs` with the weight of each, in the fit and in the scores: a
            weight of 3 gives the coefficients and scores of three such legs. None: all count alike.
        start: Coefficients for the first routes, by term. Others start at 0, and the baseline at 1.
        min_speed_kph, max_speed_kph: The limits of the speed on an edge, in the routes and in the
            scores. The least squares do not know them (step 2).
        iterations: How many fits to make at most.
        r2_tolerance: Stop when a fit raises the R² of the one before by less than this. None: make
            all fits.
        threads: As in `routing.route`.

    Returns:
        The model. Its p-values take the routes of the legs as given, though these depend on the
        coefficients too. Its `diagnostics` have a row for each set of coefficients that the legs
        were routed with: `baseline` (the baseline alone), `start`, `fit 1`, `fit 2` and so on. The
        columns are how well the modeled times of the legs agree with the measured ones (`r2`,
        `rmse` in seconds, and `bias`, the sum of the modeled over that of the measured ones), the
        coefficient of each term, and whether the set is the one `returned`. Coefficients of `start`
        that score better than every fit are not returned.

    Raises:
        DataError: On terms that are there twice or that `start` names and the model does not have;
            on an edge column with the name of a column of the diagnostics (`r2`, `rmse`, `bias`,
            `returned`); on a column that is missing; on a time, distance or weight that is
            negative, missing or infinite; on a weight of 0; on a leg without a route; on no more
            legs than coefficients; on coefficients that the legs do not determine, as of a term
            that is 0 along all routes or a multiple of another; and on features and limits of the
            speed as in `FitResult.apply`.

    Example:
        Legs whose ends are snapped first, in a coordinate system in meters::

            for end, points in [("orig", origins), ("dest", destinations)]:
                snap = ap.snap.to_nodes(net, points, max_distance=300)
                legs[f"{end}_node"] = snap["node_id"]
                legs[f"{end}_snap_distance"] = snap["distance"]
            fit = ap.calibration.edge_weights(
                net,
                legs.dropna(subset=["orig_node", "dest_node"]),
                baseline="t_free",
                multiplier_features=["density"],
                additive_features=["signal"],
            )
            net = net.with_edge_columns(t_car=fit.apply(net))
    """
    # Not at the top: most uses of aperta do not need it
    from statsmodels.regression.linear_model import WLS

    multipliers, additives = list(multiplier_features), list(additive_features)
    on_edges = [baseline, *multipliers, *additives]
    ends = ["orig_snap_distance", "dest_snap_distance"] if snap_distance else []
    names = [*on_edges, *ends]
    repeated = [name for name in names if names.count(name) > 1]
    if repeated:
        raise DataError(f"The model has terms more than once: `{'`, `'.join(repeated)}`.")
    taken = [name for name in on_edges if name in (*_Scores._fields, "returned")]
    if taken:
        raise DataError(
            f"An edge column of the model is named `{'`, `'.join(taken)}`, which is a column of "
            "the diagnostics. Give it another name."
        )
    start = {baseline: 1.0, **(start or {})}
    unknown = [name for name in start if name not in names]
    if unknown:
        raise DataError(
            f"`start` has values for `{'`, `'.join(unknown)}`, and the terms of the model are "
            f"`{'`, `'.join(names)}`."
        )
    _check_count(iterations, "iterations")

    needed = ["orig_node", "dest_node", "time_measured", *ends]
    _check_columns(legs, "legs", needed if leg_weight is None else [*needed, leg_weight])
    if len(legs) <= len(names):
        raise DataError(f"{len(legs)} legs are too few to fit {len(names)} coefficients.")
    observed = _as_weights(legs["time_measured"], "time_measured", legs.index)
    end_distances = {name: _as_weights(legs[name], name, legs.index) for name in ends}
    weight = np.ones(len(legs))
    if leg_weight is not None:
        weight = _as_weights(legs[leg_weight], leg_weight, legs.index)
        unused = weight == 0
        if unused.any():
            raise DataError(
                f"`{leg_weight}` is 0 for {unused.sum()} legs, e.g. "
                f"{list(legs.index[unused][:3])}. Leave them out: the p-values would count them "
                "as observations."
            )

    # The legs are routed on a network that has each term of the model as the column of its name
    base = net._edge_weight(baseline, baseline)
    terms = _edge_terms(net, base, multipliers, additives)
    net_of_terms = net.with_edge_columns(**dict(zip(on_edges, terms, strict=True)))

    def route(edge_weight, coef: pd.Series) -> tuple[pd.DataFrame, _Scores]:
        """The sum of each term along the fastest way of each leg, with the distances at its ends;
        and how well the time on that way, with what `coef` adds at the ends, fits the observed."""
        sums = one_to_one(
            net_of_terms,
            legs["orig_node"],
            legs["dest_node"],
            edge_weight=edge_weight,
            features=[RouteFeature(name) for name in on_edges],
            threads=threads,
        )
        time = sums.pop("time_net").to_numpy()
        without = ~np.isfinite(time)
        if without.any():
            raise DataError(
                f"{without.sum()} legs have no route, e.g. {list(legs.index[without][:3])}: a node "
                "is missing or not eligible, or no open way leads to it. Leave them out."
            )
        time = time + sum(coef[name] * end_distances[name] for name in ends)
        return sums.assign(**end_distances), _score(observed, time, weight)

    def model(coef: pd.Series, p: Iterable[float]) -> FitResult:
        table = {
            "model": "edge_weights",
            "profile": None,
            "term": [*names, "min_speed_kph", "max_speed_kph"],
            "kind": np.repeat(_EDGE_KINDS, [1, len(multipliers), len(additives), len(ends), 2]),
            "coef": [*coef, min_speed_kph, max_speed_kph],
            "p": [*p, np.nan, np.nan],
        }
        return FitResult.from_coefficients(pd.DataFrame(table))

    # Each set of coefficients that the legs are routed with: how well it fits, and its values
    sets = {}
    coef = pd.Series({baseline: 1.0}).reindex(names, fill_value=0.0)
    _, score = route(base, coef)
    sets["baseline"] = [*score, *coef]
    coef = pd.Series(start).reindex(names, fill_value=0.0)
    sums, score = route(model(coef, p=[np.nan] * len(names)).apply(net), coef)
    sets["start"] = [*score, *coef]

    fits = {}
    r2_before = -np.inf
    for n in range(1, iterations + 1):
        # The coefficients that fit best along the routes of the set before
        _check_determined(sums)
        fitted = WLS(observed, sums, weights=weight).fit()
        fits[f"fit {n}"] = model(fitted.params, fitted.pvalues)
        # The routes that they lead to, and how well they fit on these
        sums, score = route(fits[f"fit {n}"].apply(net), fitted.params)
        sets[f"fit {n}"] = [*score, *fitted.params]
        if r2_tolerance is not None and score.r2 < r2_before + r2_tolerance:
            break
        r2_before = score.r2

    diagnostics = pd.DataFrame.from_dict(sets, orient="index", columns=[*_Scores._fields, *names])
    # The one with the highest R², which is not defined if all legs take equally long
    best = diagnostics.loc[[*fits], "rmse"].idxmin()
    diagnostics["returned"] = diagnostics.index == best
    return FitResult(fits[best].coefficients, diagnostics)


class _Scores(NamedTuple):
    """How well predicted times fit observed ones."""

    r2: float
    rmse: float
    bias: float


def _score(observed: np.ndarray, predicted: np.ndarray, weight: np.ndarray) -> _Scores:
    """The scores of all legs together, each counting with its weight."""
    squared_errors = weight @ (predicted - observed) ** 2
    mean = np.average(observed, weights=weight)
    return _Scores(
        r2=1 - squared_errors / (weight @ (observed - mean) ** 2),
        rmse=np.sqrt(squared_errors / weight.sum()),
        bias=weight @ predicted / (weight @ observed),
    )


def _check_determined(sums: pd.DataFrame) -> None:
    """Raises if the sums of the terms, a row per leg, leave some coefficients open: where a term is
    0 for every leg, or a mix of others, many coefficients give the legs the same times."""
    values = sums.to_numpy(float)
    norm = np.linalg.norm(values, axis=0)
    _, singular, mixes = np.linalg.svd(values / np.where(norm > 0, norm, 1), full_matrices=False)
    # 0 but for the rounding of the sums to float32, which hides such a mix from statsmodels
    is_open = singular < len(norm) * np.finfo(np.float32).eps
    if is_open.any():
        terms = sums.columns[(np.abs(mixes[is_open]) > 1e-3).any(axis=0)]
        raise DataError(
            f"The legs do not determine the coefficients of `{'`, `'.join(terms)}`: along their "
            "routes, such a term is always 0 or a mix of the others. Leave one out."
        )


def _edge_terms(
    net: Network, base: np.ndarray, multipliers: Iterable[str], additives: Iterable[str]
) -> Iterator[np.ndarray]:
    """What the coefficients of a model of edge times multiply, an array per term with a value per
    edge: the baseline, then the baseline times each multiplier, then each additive. Times the
    coefficients and added up, they are the times in `FitResult.apply`; `edge_weights` fits the
    coefficients to their sums along the routes. `base` has the values of the baseline. A closed
    edge, where it is `inf`, counts as 0 here, so the caller closes it."""
    base = np.where(np.isinf(base), 0, base)
    yield base
    for name in multipliers:
        yield base * _edge_feature(net, name)
    for name in additives:
        yield _edge_feature(net, name)


def _edge_feature(net: Network, name: str) -> np.ndarray:
    """An edge column as float64; raises on missing and infinite values."""
    values = net._numbers(name, "edges")
    invalid = ~np.isfinite(values)
    if invalid.any():
        raise DataError(
            f"`{name}` is missing or infinite on {invalid.sum()} edges, e.g. "
            f"{list(net._edge_id_index[invalid][:3])}."
        )
    return values


# ---------------------------------------------------------------------------
# Calibration on a `networkx` graph
# ---------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    """Outcome of `calibrate_edge_weights`.

    Attributes:
        coefficients: DataFrame indexed by feature name with columns
            `coef` (fitted value) and `p` (p-value). Includes the OLS
            constant (`const`, if `constant` was set), `baseline_time`
            (the α scale on baseline duration), and one row per
            multiplier / additive_route / additive_endpoint feature.

        n_used: Number of ground-truth trips that survived snap +
            distance filters and entered the OLS fit.

        Three per-distance-band metrics frames are reported, each a
        DataFrame indexed by distance band (`"all"`, `"< 5 km"`,
        `"5-25 km"`, `">= 25 km"`) with columns `r2`, `rmse`, `bias`.
        Each measures fit between observed times and a different
        prediction mechanism on the same trip set:

          * `metrics_baseline` — predict via routing with
            `length / speed_kph` only (the un-calibrated graph). Invariant
            to the user's prior coefficient choices. Quantifies the lift
            the calibration provides over the raw speed_kph attribute.
          * `metrics_calibrated` — predict via routing on the
            CALIBRATED graph (final α + coefs applied to edge weights;
            Dijkstra re-runs to pick paths under those weights, and the
            sum of weights along the chosen path is the prediction). This
            is the production-relevant number — what you'd actually get
            if you deployed the calibrated graph for routing.
          * `metrics_regression` — OLS R² of the final iteration's
            linear-model fit. The OLS sits on the iteration-N routing's
            paths (NOT the final-coefs routing's paths), so this is an
            upper bound on calibrated R². The gap between regression and
            calibrated R² is a convergence diagnostic: small gap →
            calibration converged at this `n_iterations`; large gap →
            bumping `n_iterations` would tighten things.

        Quick overall-fit access: `result.metrics_calibrated.loc['all', 'r2']`.
    """

    coefficients: pd.DataFrame
    metrics_baseline: pd.DataFrame
    metrics_calibrated: pd.DataFrame
    metrics_regression: pd.DataFrame
    n_used: int


def apply_edge_durations(
    graph: nx.MultiGraph,
    *,
    multiplier_features: dict[str, float] | None = None,
    additive_route_features: dict[str, float] | None = None,
    alpha: float = 1.0,
    out_attr: str = "duration",
    baseline_duration_attr: str = "speed_kph",
    min_speed_kph: float = 1.0,
    max_speed_kph: float = 120.0,
) -> None:
    """Write per-edge duration to `out_attr` (mutates `graph` in place):

        edge_duration = α · base + base · Σ_m c_m · m_value + Σ_a c_a · a_value

    where `base = baseline_duration_attr` (usually: speed limit for
    cars, a fixed speed for active modes) before any features are added.

    Term semantics:
      - **α · base** — global scale on the network-derived baseline. `α=1.0`
        (default) is the prior; trust the network's `speed_kph` as-is.
        After calibration, pass the fitted `α` (from
        `CalibrationResult.coefficients` row `baseline_time`) to apply
        the calibrated weights to a fresh graph for downstream routing.
      - **base · multiplier_features[f] · edge[f]** — speed-like correction:
        per-feature coefficient scales the baseline by `f`'s value on
        that edge (e.g. `slope_climb · 8.0` on a 10 % climb adds 80 %
        to that edge's baseline time).
      - **additive_route_features[f] · edge[f]** — raw seconds per edge,
        independent of length / speed (e.g. `is_traffic_signal · 5.0`
        adds 5 s on signalised intersections).
    """
    multiplier_features = multiplier_features or {}
    additive_route_features = additive_route_features or {}
    for u, v, k, data in graph.edges(keys=True, data=True):
        length = float(data["length"])
        base = float(data[baseline_duration_attr])
        mult_term = base * sum(c * float(data.get(f, 0.0)) for f, c in multiplier_features.items())
        add_term = sum(c * float(data.get(f, 0.0)) for f, c in additive_route_features.items())
        duration = alpha * base + mult_term + add_term
        max_duration = length / (min_speed_kph * _KMH_TO_MS)
        min_duration = length / (max_speed_kph * _KMH_TO_MS)
        data[out_attr] = max(min(duration, max_duration), min_duration)


def _base_times_name(feature: str) -> str:
    """Edge attribute holding `baseline_duration · feature` (see `_build_predictors`)."""
    return f"__base_x_{feature}"


def _build_predictors(
    routed: pd.DataFrame,
    baseline_edge_attr: str,
    multiplier_features: list[str],
    additive_route_features: list[str],
    additive_endpoint_features: list[str],
    constant: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build the OLS design matrix `X` and the list of feature column names.

    Multiplier features enter as `Σ_e base_e · feature_e` along the path (the
    baseline time each feature scales, as in `apply_edge_durations`).
    Additive route features enter as raw sums. Endpoint features become two
    columns each: `<f>_orig` and `<f>_dest`.

    Returns `(X, feature_columns, kinds_per_column)`. The first column is
    always `cost` (baseline duration along the routed path) — its OLS
    coefficient is the calibrated multiplier on the per-edge baseline (the
    `α` term in the model docstring).
    """
    rows = {"baseline_time": routed[baseline_edge_attr].astype(float)}
    kinds = ["baseline"]
    feat_cols = ["baseline_time"]
    for f in multiplier_features:
        rows[f] = routed[_base_times_name(f)].astype(float)
        kinds.append("multiplier")
        feat_cols.append(f)
    for f in additive_route_features:
        rows[f] = routed[f].astype(float)
        kinds.append("additive_route")
        feat_cols.append(f)
    for f in additive_endpoint_features:
        for side in ("orig", "dest"):
            col = f"{f}_{side}"
            rows[col] = routed[col].astype(float)
            kinds.append("additive_endpoint")
            feat_cols.append(col)
    X = pd.DataFrame(rows)
    if constant:
        X.insert(0, "const", 1.0)
        kinds.insert(0, "const")
        feat_cols.insert(0, "const")
    return X, feat_cols, kinds


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² (coefficient of determination). Matches sklearn.metrics.r2_score
    for a single-output regression: `1 − SS_res / SS_tot`, where `SS_tot`
    uses the mean of the observed values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return 0.0 if ss_res == 0.0 else float("-inf")
    return 1.0 - ss_res / ss_tot


def _root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error. Matches sklearn.metrics.root_mean_squared_error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(((y_true - y_pred) ** 2).mean()))


def _metrics_by_distance(
    observed: pd.Series, predicted: pd.Series, dist_line: pd.Series
) -> pd.DataFrame:
    """Error metrics for all trips and per distance band."""

    bands = [
        ("all", dist_line > 0),
        ("< 5 km", dist_line < 5_000),
        ("5-25 km", (dist_line >= 5_000) & (dist_line < 25_000)),
        (">= 25 km", dist_line >= 25_000),
    ]
    rows = {}
    for label, mask in bands:
        if mask.sum() < 3:
            rows[label] = {
                "r2": np.nan,
                "rmse": np.nan,
                "bias": np.nan,
            }
        else:
            rows[label] = {
                "r2": _r2_score(observed[mask], predicted[mask]),
                "rmse": _root_mean_squared_error(observed[mask], predicted[mask]),
                "bias": predicted[mask].sum() / observed[mask].sum(),
                "n": mask.sum(),
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def _apply_and_route(
    graph: nx.MultiDiGraph,
    trips: pd.DataFrame,
    multiplier_features: dict[str, float] | None = None,
    additive_route_features: dict[str, float] | None = None,
    endpoint_features: dict[str, float] | None = None,
    baseline_duration_attr: str = "__baseline_duration",
    min_speed_kph: float = 1.0,
    max_speed_kph: float = 120.0,
    edge_duration_attr: str = "duration_calibrated",
    edge_feature_aggs: dict[str, str] | None = None,
    alpha: float = 1.0,
    const: float = 0.0,
):

    # Apply edge weights
    apply_edge_durations(
        graph,
        multiplier_features=multiplier_features,
        additive_route_features=additive_route_features,
        alpha=alpha,
        out_attr=edge_duration_attr,
        baseline_duration_attr=baseline_duration_attr,
        min_speed_kph=min_speed_kph,
        max_speed_kph=max_speed_kph,
    )

    # Route and collect travel times + features
    routed = routing.shortest_path_metrics_one_to_one(
        graph,
        list(trips.index),
        trips["nx_node_orig"],
        trips["nx_node_dest"],
        weight=edge_duration_attr,
        length_attr="length",
        edge_features=edge_feature_aggs,
    )

    routed["cost_net"] = routed["cost"]
    routed["cost"] = routed["cost_net"] + const

    # Apply origin/destination costs
    if not endpoint_features:
        return routed
    routed = routed.join(
        trips[["nx_node_orig", "nx_node_dest", "snap_dist_orig", "snap_dist_dest"]]
    )
    nodes_iter = graph.nodes(data=True)
    node_attrs = pd.DataFrame.from_dict(
        {n: {f: d.get(f, np.nan) for f in endpoint_features} for n, d in nodes_iter},
        orient="index",
    )
    features = []
    values = []
    for side in ("orig", "dest"):
        for f in endpoint_features:
            features.append(f"{f}_{side}")
            values.append(endpoint_features[f])
            # Snap distance was read directly from trips table
            if f == "snap_dist":
                continue
            routed[f"{f}_{side}"] = routed[f"nx_node_{side}"].map(node_attrs[f]).values
    routed["cost"] = routed["cost"] + (routed[features] * np.array(values)[np.newaxis, :]).sum(
        axis=1
    )

    return routed


def calibrate_edge_weights(
    graph: nx.MultiDiGraph,
    ground_truth: pd.DataFrame,
    *,
    baseline_speed_attr: str = "speed_kph",
    multiplier_features: dict[str, float] | None = None,
    additive_route_features: dict[str, float] | None = None,
    additive_endpoint_features: dict[str, float] | None = None,
    min_speed_kph: float = 1.0,
    max_speed_kph: float = 120.0,
    constant: float | None = None,
    n_iterations: int = 3,
    r2_tolerance: float = 0.0001,
    max_distance: float = 300.0,
    max_dist_to_line_ratio: float = 4.0,
    edge_duration_attr: str = "duration_calibrated",
    eligible_node_ids=None,
    eligible_node_flag: str | None = None,
    weight_col: str | None = None,
) -> CalibrationResult:
    """Iteratively calibrate per-edge durations against observed trip times.

    See module docstring for the model. Each iteration:
      1. Writes per-edge duration to `edge_duration_attr` from the current
         coefficients (or initial guesses on iteration 1).
      2. Routes each ground-truth trip on those weights, aggregating features
         along the path.
      3. Fits an OLS model of `time_measured` ~ baseline_time + features +
         endpoint terms.
      4. Updates coefficients to the OLS fit.

    Args:
        graph: routable networkx graph. Must carry `length` and
            `baseline_speed_attr` on every edge, plus every attribute named
            in the feature dicts.
        ground_truth: DataFrame with columns `orig_x`, `orig_y`, `dest_x`,
            `dest_y`, `time_measured` (seconds). Optional `dist_measured`
            enables the dist-ratio filter. Optional `dist_line` is computed
            from coords if not provided.
        baseline_speed_attr: per-edge speed in km/h (e.g. from
            `osmnx.add_edge_speeds`). Not modified by this function.
        multiplier_features: `{edge_attr: initial_coef}`. Each scales the
            baseline duration (`new_dur = old_dur · (1 + Σ coef · feat)`).
            Use for density-like features.
        additive_route_features: `{edge_attr: initial_coef}`. Each contributes
            `coef · feat_value` seconds per edge (summed along path). Use for
            intersection counts, elevation gain, etc.
        additive_endpoint_features: `{node_attr: initial_coef}`. Each adds
            `coef · value_at_origin + coef · value_at_destination` to total
            trip duration. Use for snap distance, local density at endpoints.
        min_speed_kph: minimum edge speed (including node effects) in km/h.
        max_speed_kph: maximum edge speed (including node effects) in km/h.
        constant: include an intercept in the OLS fit.
        n_iterations: number of route-fit cycles. 2-3 usually converges.
        r2_tolerance: minimum R² improvement (calibration a-priori gross,
            "all" band) required to accept an iteration's coefficient
            update and continue to the next iteration. Default 1e-4 —
            fits typically stop before `n_iterations` because sub-1e-4
            improvements aren't practically meaningful. Lower this to
            keep iterating past marginal gains; raise it to stop earlier.
        max_distance: drop trips where origin or destination is farther
            than this from any network node (metres).
        max_dist_to_line_ratio: if `dist_measured` is present, drop trips
            where `dist_measured / dist_line` exceeds this (long detours are
            usually data noise).
        edge_duration_attr: name of the per-edge duration attribute written
            on `graph` (overwritten each iteration).
        eligible_node_ids: optional set / list / Index of node IDs to restrict
            trip-endpoint snap targets to. Forwarded to
            `snap_to_network_nodes`. Typically `prepared.snap_eligible_nodes`
            from `routing_prep.prepare_network` — prevents trips from
            snapping to trapped nodes and contaminating the calibration fit.
        eligible_node_flag: alternative to `eligible_node_ids` — name of a
            per-node bool attribute on `graph` marking eligible snap targets
            (e.g., `prepared.snap_eligible_flag`). Ignored if
            `eligible_node_ids` is also given.
        weight_col: optional column name on `ground_truth` carrying
            per-trip sample weights (e.g. `'weight_person'` for surveys
            with stratified sampling like MZMV/MTMC). When set, the OLS
            fit is replaced by weighted least squares. Trips with NaN
            or non-positive weight are dropped from the fit. Pass `None`
            (default) for unweighted OLS.

    Returns:
        `CalibrationResult` — see its docstring.

    Raises:
        ValueError: if any required column is missing or every trip filters
            out before fitting.
    """

    import statsmodels.api as sm

    multiplier_features = dict(multiplier_features or {})
    additive_route_features = dict(additive_route_features or {})
    additive_endpoint_features = dict(additive_endpoint_features or {})

    # 1: Data preparation
    required = {"orig_x", "orig_y", "dest_x", "dest_y", "time_measured"}
    missing = required - set(ground_truth.columns)
    n_in = len(ground_truth)
    if missing:
        raise ValueError(f"`ground_truth` is missing required columns: {sorted(missing)}")
    if n_iterations < 1:
        raise ValueError("`n_iterations` must be at least 1")
    trips = ground_truth
    if "dist_line" not in trips.columns:
        trips = data_processing.add_straight_line_dist(trips)
    if "dist_measured" in trips.columns and max_dist_to_line_ratio:
        ratio = trips["dist_measured"] / trips["dist_line"]
        trips = trips[ratio < max_dist_to_line_ratio]
    elif max_dist_to_line_ratio:
        raise ValueError(
            "`ground_truth` is missing `dist_measured` (required for `max_dist_to_line_ratio`)"
        )

    # 2: Snap origins and destinations
    for side in ("orig", "dest"):
        geom = gpd.points_from_xy(trips[f"{side}_x"], trips[f"{side}_y"])
        points = gpd.GeoDataFrame(geometry=geom, index=trips.index)
        node_ids, dists = network_snap.snap_to_network_nodes(
            points,
            graph,
            max_distance=max_distance,
            eligible_node_ids=eligible_node_ids,
            eligible_node_flag=eligible_node_flag,
        )
        trips[f"nx_node_{side}"] = node_ids
        trips[f"snap_dist_{side}"] = dists

    trips = trips.dropna(subset=["nx_node_orig", "nx_node_dest"])
    if len(trips) == 0:
        raise ValueError("No trips remain after snap + filter.")
    logging.info(f"  {n_in:,} → {len(trips):,} trips left after filters.")

    alpha = 1.0
    cur_mult = dict(multiplier_features)
    cur_add = dict(additive_route_features)
    cur_end = dict(additive_endpoint_features)
    const = constant if constant is not None else 0

    # 3: write baseline duration
    baseline_duration_attr = "__baseline_duration"
    length = nx.get_edge_attributes(graph, "length")
    baseline_speed = nx.get_edge_attributes(graph, baseline_speed_attr)
    baseline_duration = {
        k: length[k] / (np.minimum(max_speed_kph, np.maximum(min_speed_kph, v)) * _KMH_TO_MS)
        for k, v in baseline_speed.items()
    }
    nx.set_edge_attributes(graph, baseline_duration, baseline_duration_attr)
    # Multiplier features scale each edge's baseline time, so their regressor
    # is Σ_e base_e · m_e along the path: precompute the per-edge product.
    for f in multiplier_features:
        nx.set_edge_attributes(
            graph,
            {
                (u, v, k): d[baseline_duration_attr] * float(d.get(f, 0.0))
                for u, v, k, d in graph.edges(keys=True, data=True)
                if baseline_duration_attr in d
            },
            _base_times_name(f),
        )

    # Aggregation per feature: multiplier features get their summed
    # baseline-time products (the regressors) and a length-weighted average
    # (for the log); additive route features get summed along the path.
    edge_feature_aggs: dict[str, str] = {
        **{baseline_duration_attr: "sum"},
        **{_base_times_name(f): "sum" for f in multiplier_features},
        **{f: "length_weighted" for f in multiplier_features},
        **{f: "sum" for f in additive_route_features},
    }
    r2_prev = 0.0

    # `final_*` track the latest fit; updated every iteration. Guarantees a
    # valid result even when convergence stops on iter 1 (e.g. when the
    # initial guess produces R² below `r2_tolerance` and the conditional
    # branch below doesn't fire).
    final_coefs: pd.DataFrame | None = None
    final_m_baseline = final_m_calib = final_m_regr = None

    for iteration in range(1, n_iterations + 2):
        # 4.1: Apply edge weights based on current coefficient values and route trips
        routed = _apply_and_route(
            graph,
            trips,
            cur_mult,
            cur_add,
            cur_end,
            baseline_duration_attr,
            min_speed_kph,
            max_speed_kph,
            edge_duration_attr,
            edge_feature_aggs,
            alpha,
            const,
        )

        # 4.2: Build OLS design matrix
        X, feat_cols, kinds = _build_predictors(
            routed,
            baseline_duration_attr,
            list(cur_mult),
            list(cur_add),
            list(cur_end),
            constant is not None,
        )

        # 4.3: Run OLS (or WLS when sample weights are supplied — surveys
        # with stratified sampling like MZMV carry per-respondent weights
        # in `weight_col`; MOBIS-style GPS panels set weights to 1 so
        # WLS reduces to OLS)
        y = trips.loc[routed.index, "time_measured"]
        valid = X.notna().all(axis=1) & y.notna()
        X_f, y_f = X[valid], y[valid]
        if weight_col is not None:
            w = trips.loc[routed.index, weight_col].loc[valid].astype(float)
            valid_w = w.notna() & (w > 0)
            w_final = w[valid_w]
            logging.info(
                f"    WLS on {weight_col!r}: n={len(w_final):,}  "
                f"weights min/mean/max = "
                f"{w_final.min():.3g} / {w_final.mean():.3g} / {w_final.max():.3g}  "
                f"CV = {w_final.std() / w_final.mean():.3f}"
            )
            fit_result = sm.WLS(y_f[valid_w], X_f[valid_w], weights=w_final).fit()
        else:
            logging.info("    OLS (no weight_col)")
            fit_result = sm.OLS(y_f, X_f).fit()

        # 4.4: Gather error metrics
        dist_line = ground_truth.loc[valid.index, "dist_line"]
        # TODO: this is baseline duration summed along the route chosen with the CURRENT
        # weights; route once on the baseline weights instead (true speed-limit shortest path).
        m_baseline = _metrics_by_distance(y_f, routed[baseline_duration_attr][valid], dist_line)
        m_calib_net = _metrics_by_distance(y_f, routed["cost_net"][valid], dist_line)
        m_calib = _metrics_by_distance(y_f, routed["cost"][valid], dist_line)
        m_regr = _metrics_by_distance(y_f, fit_result.fittedvalues, dist_line)

        # 4.5: Record this iteration's result unconditionally — the
        # convergence check below decides whether to *continue*, but a valid
        # result is always available.
        final_coefs = pd.DataFrame({"coef": fit_result.params, "p": fit_result.pvalues}).round(3)
        final_m_baseline, final_m_calib, final_m_regr = m_baseline, m_calib, m_regr

        # 4.6: Decide whether to update coefficients for the next iteration.
        if iteration <= n_iterations and m_calib.at["all", "r2"] >= r2_prev + r2_tolerance:
            logging.info(
                f"  Iter {iteration}/{n_iterations}: "
                f"R² (baseline) = {m_baseline.at['all', 'r2']:.3f}, "
                f"R² (calibration, a-priori, net) = {m_calib_net.at['all', 'r2']:.3f}, "
                f"R² (calibration, a-priori, gross) = {m_calib.at['all', 'r2']:.3f}, "
                f"R² (regression) = {m_regr.at['all', 'r2']:.3f}, n={len(y_f):,}"
            )
            r2_prev = m_calib.at["all", "r2"]
            c = fit_result.params
            if constant is not None:
                const = float(c["const"])
            alpha = c["baseline_time"]
            for name in cur_mult:
                cur_mult[name] = float(c[name])
            for name in cur_add:
                cur_add[name] = float(c[name])
            for name in cur_end:
                # Average origin and destination impact
                cur_end[name] = (float(c[f"{name}_orig"]) + float(c[f"{name}_dest"])) / 2
            baseline_avg = float(routed[baseline_duration_attr].mean())
            for name, r in final_coefs.iterrows():
                # `effect_avg` = average per-trip time contribution of this
                # term, computed differently by term kind so multiplier
                # features (which enter as coef·baseline_time·feature) are
                # reported as their actual seconds-per-trip impact rather
                # than the tiny raw-feature product. Term kinds:
                #   - baseline_time: enters as α·base    → coef·avg(base)
                #   - const:         enters as intercept → coef (added
                #                    unconditionally to every trip)
                #   - multiplier:    enters as coef·Σ base·feat → scales
                #                    baseline; effect = coef·avg(Σ base·feat)
                #   - additive route/endpoint: enters as coef·feat → coef·feat_avg
                if name == "baseline_time":
                    avg = baseline_avg
                    effect_avg = r["coef"] * avg
                elif name == "const":
                    avg = const
                    effect_avg = r["coef"]
                else:
                    avg = float(routed[name].mean())
                    if name in cur_mult:
                        effect_avg = r["coef"] * float(routed[_base_times_name(name)].mean())
                    else:
                        effect_avg = r["coef"] * avg
                logging.info(
                    f"    {name:.<20s}: {r['coef']:7.3f} (p={r['p']:.3g}, "
                    f"feat_avg={avg:.3g}, effect_avg={effect_avg:+.1f}s)"
                )
        else:
            logging.info(f".  Calibration completed after {iteration} iterations")
            for band in m_calib.index:
                logging.info(
                    f"    {band:.<10s}: {m_baseline.at[band, 'r2']:.3f} → {m_calib.at[band, 'r2']:.3f}"
                )
            break

    return CalibrationResult(
        coefficients=final_coefs,
        metrics_baseline=final_m_baseline,
        metrics_calibrated=final_m_calib,
        metrics_regression=final_m_regr,
        n_used=int(valid.sum()),
    )


# --- Traffic-counter calibration -----------------------------------------
#
# Calibration of a modeled traffic-flow estimate (e.g. the flows
# output from `traffic_flows.nested_node_sample` + betweenness) against
# observed point counters. Two primitives:
#
#   * `snap_counters_to_edges` — assign each counter to the right network
#     edge using a bearing-aware nearest-line match. The "right edge"
#     part is critical: a counter sits next to two or more parallel
#     edges (opposite directions, service roads, frontage roads) and
#     naïve nearest-line picks the wrong one most of the time.
#
#   * `evaluate_against_counters` — compute correlation R², regression
#     slope, and RMSE between modeled and observed AADT on the snapped
#     edges. R² is scale-invariant (use it to pick distribution-shape
#     params); slope tells the caller how to rescale absolute volumes
#     (e.g. derive `trips_per_person_per_day`).
#
# Together these let a notebook do simple coordinate-descent calibration:
# vary one parameter at a time, re-simulate flows, evaluate, plot the
# error curve, user picks the minimum. The library doesn't ship a
# coordinate-descent driver — too project-specific (simulation cost,
# parameter set, stopping criterion vary too much).


def snap_counters_to_edges(
    counters: gpd.GeoDataFrame,
    graph: nx.MultiDiGraph,
    *,
    max_distance: float | pd.Series = 50.0,
    bearing_tol_deg: float = 20.0,
    bearing_column: str = "bearing_deg",
    eligible_edges: Callable[[pd.Series, gpd.GeoDataFrame], gpd.GeoDataFrame] | None = None,
    bidirectional: bool | None = None,
) -> pd.DataFrame:
    """Snap directional traffic counters to the correct network edges.

    Counters typically sit next to several parallel candidate edges (opposite
    directions on the same road; service roads; frontage roads), so naïve
    nearest-line matching picks the wrong edge most of the time. This
    function adds a **bearing tolerance** filter — only edges whose local
    bearing matches the counter's `bearing_deg` (within `bearing_tol_deg`)
    are eligible. For directed graphs the bearing comparison is directional
    (a counter at bearing 90° won't snap to an edge pointing at 270°),
    which correctly assigns the two counters of a two-way road to the two
    directional edges.

    Uses `d['geometry']` from every edge — guaranteed by
    `consolidate_intersections`. Edges without a `geometry` attribute
    (e.g. raw OSMnx graphs with `simplify=True`) are silently skipped;
    consolidate first or call `osmnx.graph_to_gdfs(..., fill_edge_geometry=True)`.

    Args:
        counters: GeoDataFrame of point geometries with a `bearing_column`
            (degrees, OSM/north-clockwise convention). Same CRS as the
            graph node coordinates.
        graph: routable nx graph. Edge attributes must include `geometry`
            (LineString) and whatever `eligible_edges` reads.
        max_distance: max cartesian distance for candidate edges (CRS
            units). Pass a scalar for one global radius or a `pd.Series`
            aligned to `counters.index` for per-counter radii (e.g. wider
            for highway counters which sit further from the carriageway).
        bearing_tol_deg: max angular difference between counter bearing
            and local edge bearing at the snap point.
        bearing_column: counter column holding the directional bearing
            (default `'bearing_deg'`).
        eligible_edges: optional `(counter_row, candidate_edges_gdf) -> subset`
            callback. Use to restrict matches by class — typically a
            highway counter only matches highway edges, a local counter
            only matches local edges. Forwarded to
            [[geo_mapping.map_points_to_filtered_lines]].
        bidirectional: how to compare bearings. `True` collapses opposite
            bearings (counter at 90° matches edges at 90° AND 270°) —
            correct for undirected graphs where one edge represents both
            directions of a road. `False` is directional — correct for
            directed graphs (the default `nx.MultiDiGraph`). `None`
            auto-detects from `graph.is_directed()`.

    Returns:
        DataFrame indexed like `counters` with columns:
          - `u`, `v`, `k`: matched edge ID (or `pd.NA` if no acceptable
            match within radius);
          - `snap_dist`: cartesian distance counter → edge (or `NaN`);
          - `dist_along`: along-edge distance from edge start to nearest
            point on edge (or `NaN`).

    Unmatched counters get all-NA rows — drop with `result.dropna(subset=['u'])`.
    """
    from aperta import geo_processing  # not at the top: it needs the package, which needs us

    if bidirectional is None:
        bidirectional = not graph.is_directed()
    if bearing_column not in counters.columns:
        raise ValueError(
            f"`counters` is missing required column `{bearing_column!r}` "
            f"(have: {list(counters.columns)})"
        )

    # Build edges GDF from graph. Drop edges without geometry — they can't
    # be snapped to anyway, and the caller is responsible for consolidating
    # / filling geometry beforehand.
    edge_records = []
    for u, v, k, d in graph.edges(keys=True, data=True):
        geom = d.get("geometry")
        if geom is None:
            continue
        rec = dict(d)
        rec["u"], rec["v"], rec["k"] = u, v, k
        rec["geometry"] = geom
        edge_records.append(rec)
    if not edge_records:
        raise ValueError(
            "No edges have a `geometry` attribute. Consolidate the graph "
            "via `network_processing.consolidate_intersections` first, or "
            "use `osmnx.graph_to_gdfs(..., fill_edge_geometry=True)`."
        )
    edges_gdf = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=counters.crs)
    # Linear integer index so `map_points_to_filtered_lines`'s `line_id`
    # outputs lift back to (u, v, k) via a single .iloc lookup.
    edges_gdf = edges_gdf.reset_index(drop=True)

    def _accept(counter_row, edge_row, ctx) -> bool:
        edge_bearing = geo_processing.line_segment_bearing_at(edge_row.geometry, ctx["dist_along"])
        if np.isnan(edge_bearing):
            return False
        diff = geo_processing.angular_diff_deg(
            counter_row[bearing_column], edge_bearing, undirected=bidirectional
        )
        return float(diff) <= bearing_tol_deg

    matches = geo_mapping.map_points_to_filtered_lines(
        counters,
        edges_gdf,
        max_distance=max_distance,
        eligible_lines=eligible_edges,
        accept=_accept,
    )

    # Lift `line_id` (positional row in edges_gdf) back to (u, v, k).
    out = pd.DataFrame(index=counters.index)
    matched = matches["line_id"].notna()
    out["u"] = pd.NA
    out["v"] = pd.NA
    out["k"] = pd.NA
    if matched.any():
        idxs = matches.loc[matched, "line_id"].astype(int).to_numpy()
        out.loc[matched, "u"] = edges_gdf.iloc[idxs]["u"].to_numpy()
        out.loc[matched, "v"] = edges_gdf.iloc[idxs]["v"].to_numpy()
        out.loc[matched, "k"] = edges_gdf.iloc[idxs]["k"].to_numpy()
    out["snap_dist"] = matches["distance"]
    out["dist_along"] = matches["dist_along"]
    n_match = int(matched.sum())
    logging.info(
        f"snap_counters_to_edges: {n_match:,} of {len(counters):,} counters "
        f"matched ({n_match / max(len(counters), 1) * 100:.1f}%); "
        f"bidirectional={bidirectional}, tol={bearing_tol_deg}°."
    )
    return out


def evaluate_against_counters(
    modeled: pd.Series,
    counters: pd.DataFrame,
    *,
    observed_column: str = "traffic_cars",
) -> dict:
    """Compare modeled per-edge AADT against snapped counter observations.

    Args:
        modeled: per-edge modeled AADT, indexed by `(u, v, k)` tuples (the
            output of `traffic_flows.nested_node_sample` + betweenness +
            AADT scaling).
        counters: DataFrame with `u`, `v`, `k` columns (from
            `snap_counters_to_edges`) and an observed-AADT column. Rows
            with NA in `u`/`v`/`k` are dropped (unmatched counters).
        observed_column: name of the observed-AADT column (default
            `'traffic_cars'`, matching the Swiss counter schema).

    Returns:
        Dict with:
          - `r2`: Pearson correlation² between modeled and observed —
            **scale-invariant**, so use this to pick distribution-shape
            params (lognormal σ, μ).
          - `slope`: slope from a no-intercept regression
            `modeled = slope · observed`. Tells you how to rescale
            absolute volumes — e.g. multiply `trips_per_person_per_day`
            by `1 / slope` to bring the modeled total in line with
            counters.
          - `rmse`: root-mean-square error on the matched set, in
            counter-units (veh/day).
          - `n_matched`: number of counters used in the comparison.
          - `merged`: DataFrame with `observed`, `modeled`, `(u, v, k)`
            for every matched counter — convenient for scatter plots.
    """
    matched = counters.dropna(subset=["u", "v", "k"]).copy()
    if observed_column not in matched.columns:
        raise ValueError(
            f"`counters` is missing observed column `{observed_column!r}` "
            f"(have: {list(matched.columns)})"
        )
    # Build the index lookup. `modeled` may be a Series with a MultiIndex
    # or a tuple-keyed flat index — handle both via .reindex with tuples.
    keys = list(zip(matched["u"].astype(int), matched["v"].astype(int), matched["k"].astype(int)))
    if isinstance(modeled.index, pd.MultiIndex):
        modeled_values = modeled.reindex(keys).to_numpy()
    else:
        modeled_values = np.array([modeled.get(k, np.nan) for k in keys])
    matched["modeled"] = modeled_values
    matched["observed"] = matched[observed_column].astype(float)
    matched = matched.dropna(subset=["modeled", "observed"])
    if len(matched) == 0:
        return {"r2": np.nan, "slope": np.nan, "rmse": np.nan, "n_matched": 0, "merged": matched}

    obs = matched["observed"].to_numpy()
    mod = matched["modeled"].to_numpy()
    r = float(np.corrcoef(obs, mod)[0, 1]) if np.std(obs) > 0 and np.std(mod) > 0 else np.nan
    r2 = r**2 if not np.isnan(r) else np.nan
    # No-intercept regression: slope = Σ(x·y) / Σ(x²) with x=observed.
    denom = float((obs**2).sum())
    slope = float((obs * mod).sum() / denom) if denom > 0 else np.nan
    rmse = float(np.sqrt(((mod - obs) ** 2).mean()))
    return {
        "r2": r2,
        "slope": slope,
        "rmse": rmse,
        "n_matched": int(len(matched)),
        "merged": matched[["u", "v", "k", "observed", "modeled"]],
    }
