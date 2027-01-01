"""
aperta — cross-modal accessibility analysis on transport networks.

The library is organized around a six-phase workflow:

  1. Load and prepare data  — networks (per mode), land use, elevation.
  2. Map data to units      — `cells → zones` aggregation hierarchy
                              (`geo_mapping`, `network_snap.snap_to_network_nodes`,
                              `network_snap.insert_projected_nodes`,
                              `network_snap.transport_centroid`).
  3. Build sparse OD pairs  — `od_pairs.get_pairs` returns a `TieredODNodePairs`
                              (three distance tiers: cells_to_cells,
                              cells_to_zones, zones_to_zones). Lift to
                              `TieredODGeoPairs` via
                              `od_pairs.reindex_by_geo_unit` for cross-modal
                              alignment / geo-unit-keyed overheads.
  4. Estimate traffic flows — `traffic_flows.nested_node_sample` +
                              `network_processing.get_*_betweenness*`.
  5. Estimate travel costs  — `routing.tiered_path_costs` /
                              `routing.tiered_path_aggregate` (Dijkstra on any
                              networkx graph; the latter also aggregates
                              per-edge / per-node features along realised
                              routes via `PathAggregation` / `NodeAggregation`)
                              + the `overhead` module
                              (`overhead.add_geo_overheads` for geo-keyed
                              overhead application; `aggregate_dest_overhead_per_node`
                              and `aggregate_dest_overhead_per_group` helpers for
                              zone-tier last-mile aggregation).
                              `utility.route_utility` +
                              `utility.add_endpoint_utility` for utility-based
                              costs. `routing.aggregate_along_paths` is the
                              path-walker primitive when you have a pre-computed
                              list of paths rather than a `TieredODPairs`.
  6. Calculate accessibility — `accessibility.cumulative_opportunities`,
                               `accessibility.gravity`, `accessibility.nearest_k`.
                               Cross-modal: combine per-mode `TieredODGeoPairs`
                               with `od_pairs.aggregate_across_modes` first.

All algorithm modules (`od_pairs`, `routing`, `overhead`, `accessibility`,
`utility`, `traffic_flows`, `geo_processing`, `geo_mapping`,
`network_processing`, `network_snap`, `routing_prep`, `data_processing`,
`visualization`, `osm_helpers`, `calibration`, `errors`) operate on plain
numpy / pandas / networkx inputs — no filesystem assumptions, no
opinionated project structure. See `tests/test_workflow.py` for the
~150-line end-to-end toy-world example,
`examples/minimal/accessibility.ipynb` for a ~50-line OSM quickstart,
`examples/walkthrough/accessibility.ipynb` for the full guided tour, and
`examples/calibration/` for production-scale calibration demos (edge
weights + traffic flows, Bern + 40 km).

Key types:
  - `od_pairs.TieredODNodePairs` — three-tier OD dict-of-arrays keyed by network
                                   node IDs. Output of routing.
  - `od_pairs.TieredODGeoPairs`  — three-tier OD dict-of-arrays keyed by
                                   geo-unit IDs (cells / zones).
                                   Mode-agnostic; required for cross-modal
                                   accessibility and geo-unit-keyed overhead.
  - `od_pairs.TieredODPairs`     — abstract base of the two above; use as a
                                   type hint when key space doesn't matter.
  - `accessibility.Bin`       — half-open cost bin for `cumulative_opportunities`.
  - `accessibility.Decay`     — named cost-decay callable for `gravity`.
  - `utility.Utility`         — linear utility spec (constant + cost + route
                                + origin + destination feature coefficients).
"""

import logging
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from aperta import calibration, costs, errors, flows, network, od, prep, routing, snap
from aperta.calibration import FitResult
from aperta.network import Network
from aperta.od import ODTable
from aperta.routing import RouteFeature, RouteSet

try:
    __version__ = _pkg_version("aperta")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"


# Custom NOTE log level (25 — between INFO=20 and WARNING=30). For
# observations that are worth surfacing but often benign — where the
# emphasis of `⚠ WARNING` would be too strong. Standalone `aperta`
# users see it as plain "NOTE"; the `aperta_atlas` scaffolding
# overrides the level name at basicConfig time to render it in bold
# yellow with a `⚠ NOTE` prefix (see `aperta_atlas.context.init_context`).
NOTE: int = 25
logging.addLevelName(NOTE, "NOTE")


def _logging_note(msg, *args, **kwargs) -> None:
    logging.log(NOTE, msg, *args, **kwargs)


if not hasattr(logging, "note"):
    logging.note = _logging_note  # type: ignore[attr-defined]


__all__ = [
    "__version__",
    "NOTE",
    "FitResult",
    "Network",
    "ODTable",
    "RouteFeature",
    "RouteSet",
    "calibration",
    "costs",
    "errors",
    "flows",
    "network",
    "od",
    "prep",
    "routing",
    "snap",
]
