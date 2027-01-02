"""From places to the network: the node that each place is connected to.

Routes lead from node to node. A **snap** says which node stands for each place, such as a cell, a
home or the end of a trip, and how far away it is. `to_nodes` makes one, as the table that
`routing.route` takes as `snap` and `costs.door_to_door` as `access`.
"""

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from aperta._checks import _check_same_crs, _places
from aperta.errors import DataError
from aperta.network import Network


def to_nodes(
    net: Network, points, *, max_distance: float | None = None, eligible=None
) -> pd.DataFrame:
    """The nearest eligible node of each point, and how far away it is in a straight line.

        nodes = snap.to_nodes(net, cells, max_distance=500)
        table = routing.route(net, pairs, edge_weight="time", snap=nodes)

    Args:
        net: The network.
        points: A GeoDataFrame or a GeoSeries, indexed by unique ids, in the coordinate system of
            the network, which has to be a projected one. Lines and polygons count from their
            centroid.
        max_distance: A point that is farther than this from every eligible node gets none. In
            the units of the coordinate system; None: no limit.
        eligible: The nodes to choose from, as one boolean per node in the order of `net.nodes`,
            such as `network.eligible_nodes` returns for weights that close edges. None: the node
            column `eligible`. Routes cannot start at a node outside that column, so a rule of
            your own narrows it: with `nodes = net.nodes`, for instance
            `nodes["eligible"] & ~nodes["is_motorway"]`.

    Returns:
        A table with the columns `node_id` and `distance`, in the units of the coordinate system,
        with one row per point, in their order and indexed by their ids. Both are missing for a
        point without a node. Integer node ids have a type that can be missing, such as `Int64`.
        Of several nodes at the same distance, such as two at one place, it is any one, but the
        same one each time for the same network and `eligible`.

    Raises:
        DataError: on points in degrees or in another coordinate system than the network, on ids
            that are repeated or missing, on a point without a geometry, on a `max_distance` below
            0, and on an `eligible` that is not one boolean per node or leaves no node.
    """
    ids, xy = _places(points, "points")
    _check_same_crs(points.crs, "`points`", net.crs, "the network")
    limit = np.inf if max_distance is None else max_distance
    if not limit >= 0:
        raise DataError(f"`max_distance` must be a distance from 0 up, not {max_distance!r}.")
    if eligible is None:
        eligible = net._eligible
    net._check_order(eligible, "eligible", "nodes")
    eligible = np.asarray(eligible)
    if eligible.dtype != bool or eligible.ndim != 1:
        raise DataError("`eligible` must hold one True or False per node, no other values.")
    nodes = np.flatnonzero(eligible)
    if not len(nodes):
        raise DataError("There is no node to snap to: `eligible` is False for all of them.")

    tree = KDTree(np.column_stack([net._x[nodes], net._y[nodes]]))
    distance, nearest = tree.query(xy)
    node_id = net._node_id[nodes[nearest]].to_series(ids)
    if node_id.dtype.kind in "iu":  # a type that has gaps: as floats, large ids would change
        node_id = node_id.convert_dtypes()
    snap = pd.DataFrame({"node_id": node_id, "distance": distance})
    snap.loc[distance > limit] = np.nan
    return snap
