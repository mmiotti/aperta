"""Test of a whole workflow on a `Network`: pairs of places, their routes and costs from door to
door, a sample of trips, the volume of each edge, and the trips again once these slow them down.

Each function has tests of its own. Here, what one returns goes into the next as it is, between
places that have ids of their own and partly share a node.
"""

import unittest

import numpy as np
import pandas as pd

import aperta as ap
from tests.test_route import by_pair, random_town


class TripWorkflowTests(unittest.TestCase):
    """2,000 trips between 150 places of a random town, some streets of which are closed."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(13)
        cls.net = random_town(rng).prune()
        columns = {
            "node_id": rng.choice(cls.net.nodes.index, 150),
            "trips": rng.uniform(0, 50, 150),
            "jobs": rng.uniform(0, 9, 150),
            "to_street": rng.uniform(5, 30, 150),
            "from_street": rng.uniform(30, 90, 150),
        }
        cls.places = pd.DataFrame(columns, [f"place {i}" for i in range(150)])
        cls.bins = np.quantile(rng.lognormal(5, 0.4, 1000), np.arange(11) / 10)
        cls.origins = ap.flows.sample_origins(cls.places["trips"], 2_000, seed=1)
        cls.pairs = ap.od.all_reached(cls.places.loc[cls.origins["orig"].unique()], cls.places)
        cls.demand = {"dest_weight": cls.places["jobs"], "bins": cls.bins, "seed": 1}

    def door_to_door(self, time):
        table = ap.routing.route(
            self.net, self.pairs, edge_weight=time, snap=self.places, cutoff=self.bins[-1]
        )
        return ap.costs.door_to_door(
            table,
            self.pairs,
            "time_net",
            access=self.places,
            orig_overhead=self.places["to_street"],
            dest_overhead=self.places["from_street"],
        )

    def assert_same_times(self, trips, table, time):
        """The time that each trip takes in `table`, less that at its two ends, is the time along
        its route, and all trips together spend as much on the edges by their volumes."""
        gross = by_pair(table, "time_gross")
        at_ends = trips["orig"].map(self.places["to_street"])
        at_ends += trips["dest"].map(self.places["from_street"])
        on_street = [gross[pair] for pair in zip(trips["orig"], trips["dest"])] - at_ends
        args = {"edge_weight": time, "snap": self.places}
        routes = ap.routing.route_set(self.net, trips, **args)
        np.testing.assert_allclose(routes.sum_over(time), on_street, rtol=0, atol=1e-3)
        volumes = ap.flows.edge_volumes(self.net, trips, **args)
        loaded = volumes > 0  # a closed edge is not, and takes forever
        np.testing.assert_allclose(
            (volumes * time)[loaded].sum(), (trips["weight"] * on_street).sum(), rtol=1e-6
        )

    def test_the_trips_spend_on_the_edges_the_time_of_their_pairs(self):
        time = self.net.edges["time"]
        base = self.door_to_door(time)
        trips = ap.flows.sample_destinations(
            base, "time_gross", origins=self.origins, **self.demand
        )
        self.assertGreater(len(trips), 1_500)
        self.assert_same_times(trips, base, time)

        def update(volumes):
            vc = ap.flows.congestion_index(volumes, np.full(len(volumes), 200.0), beta=2, max_vc=2)
            return time * (1 + vc)

        _, slower = ap.flows.assign(
            self.net, trips, edge_weight="time", update=update, iterations=2, snap=self.places
        )
        scenario = self.door_to_door(slower)
        moved = ap.flows.move_destinations(trips, base, scenario, "time_gross", **self.demand)
        self.assertGreater((moved["dest"] != trips["dest"][moved.index]).sum(), 100)
        self.assert_same_times(moved, scenario, slower)


if __name__ == "__main__":
    unittest.main()
