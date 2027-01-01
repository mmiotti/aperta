"""Preparing the features of a network: new columns made from those that it has.

Each function takes a `Network` and returns values for its nodes or edges, which
`Network.with_node_columns` and `Network.with_edge_columns` add to it.
"""

from collections.abc import Iterable

import pandas as pd

from aperta.errors import DataError
from aperta.network import Network


def nodes_to_edges(net: Network, columns: Iterable[str], *, how: str) -> pd.DataFrame:
    """Node columns as values of the edges: what the two end nodes of each edge have together.

        net = net.with_edge_columns(**prep.nodes_to_edges(net, ["signal", "density"], how="mean"))

    This is how a feature of the nodes gets into the travel time of the edges, such as in a fit of
    edge weights. With the mean, each node passes half of its value to the edge that a route
    arrives on and half to the one it leaves on. So the sum along a route counts every node
    between its two ends once, and half of those two.

    Args:
        net: The network.
        columns: Names of node columns, of numbers or booleans.
        how: "mean", "sum", "min" or "max" of the two values. Where one of them is missing, the
            other one counts alone. Where both are, the result is missing, and a sum is 0. If a
            missing value stands for 0, such as for no signal, fill it in first: a mean would
            otherwise count a signal twice, beside a node without a value.

    Returns:
        A table on the index of `net.edges`, with a column of floats for each name.

    Raises:
        DataError: on a column that the network lacks or that holds text, and on another `how`.
    """
    if how not in ("mean", "sum", "min", "max"):
        raise DataError(f"`how` must be mean, sum, min or max, not {how!r}.")
    table = {}
    for name in columns:
        values = net._numbers(name, "nodes")
        ends = pd.DataFrame({"u": values[net._tail], "v": values[net._head]})
        table[name] = ends.agg(how, axis=1)
    return pd.DataFrame(table, index=range(len(net._key)), copy=False)
