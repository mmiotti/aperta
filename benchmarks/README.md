# Benchmarks

Performance benchmarks for aperta. They are not part of the test suite or CI:
run them by hand on an otherwise idle machine before a release, and keep one
JSON record per run in `runs/`
(`<date>-<HHMMSS>_<git sha>_<machine>_<benchmark>.json`; `-dirty` after the sha
means that tracked files were changed). A run that is more than 20 % slower than
the last record of the same benchmark, on the same machine and input, fails the
check.

| Script | What it times | Kernel |
|---|---|---|
| `bluecity_routing.py` | A set of OD pairs, as a web backend routes them | aperta's |
| `all_reached.py` | The pairs that a cutoff defines, on a large network | aperta's |
| `pandana_accessibility.py` | Sums within a horizon and OD costs, against Pandana | Prototype |

Each script's docstring describes its input and options.

**The input.** A record holds the end of the edge table's path and its SHA-256
hash, so that only runs on the same file are compared. The three records of
October 2026 are older than this: they have the file name alone, which is the same
for Bern (45,834 nodes) and Switzerland (693,285), and no `reference_loop_ms`
(below). They show what was measured then, but a new run can't be checked against
them.

**The machine.** A laptop can run several times slower than it should, because of
heat or other work, and the load average doesn't always show it. So a record also
holds the time of a fixed loop on one thread, before and after the run
(`reference_loop_ms`, 183 to 200 ms on an Apple M4 at full speed). If one of the
two is clearly longer than in the record you compare with, repeat the run.

## `bluecity_routing.py`

aperta's routing on an OD set shaped like a request of
[bluecity-viz](https://github.com/EPFL-ENAC/bluecity-viz): 307 origins × 249
destinations = 76,443 pairs, as in its Lausanne baseline, drawn at random from the
largest strongly connected component of the network. The node ids of the pairs are
in `runs/od_<hash>.csv.gz`, which the record names. The kernel by itself and the
public functions are timed separately, so a slowdown can be placed in one or the
other.

```bash
python benchmarks/bluecity_routing.py \
    --edges "<DATA_DIR_PUBLIC>/atlas/bern-metro-car-public/properties/edges_car_core.csv"
```

It takes about half a minute.

Of the records in `runs/`, those of 2026-12-29 compare aperta's kernel with the
prototype it was built from, on the same pairs: aperta's takes about 60 % of the
time. This comparison can't be run again: the prototype was timed with a version of
the script that is not kept, and `_prototype_kernel.py` holds only what
`pandana_accessibility.py` needs. The record of 2026-10-08 is of the prototype, on another state of the
network, and has the times of igraph next to it.

## `all_reached.py`

The pairs of `od.all_reached`: every node that an origin reaches within a cutoff.
`routing.route` routes some origins at a time to all nodes, with memory reserved
for every pair of them, of which it uses only what is reached. The benchmark shows
what these blocks of memory cost on top of the searches, from 1,000 origins at a
cutoff of 10 and of 60 minutes.

```bash
python benchmarks/all_reached.py --weight duration_calibrated_rbike \
    --edges "<DATA_DIR_PUBLIC>/atlas/res-h10/properties/edges_bike_calibrated.csv"
python benchmarks/all_reached.py --weight duration_calibrated_rbike \
    --edges "<DATA_DIR_PRIVATE>/atlas/switzerland-h10/properties/edges_bike_calibrated.csv"
```

The peak memory is that of the process so far, so it includes reading the edge
table. If `peak_rss_gb` of a run equals `peak_rss_gb_loaded`, the run needed no
more than that.

## `pandana_accessibility.py`

A comparison with [Pandana](https://github.com/UDST/pandana), by workload category.
It sums node weights over everything within a horizon without writing out the
pairs, which aperta has no function for yet. So **"the kernel" is the prototype of
aperta's in this section and in the two after it** (`_prototype_kernel.py`), and
the numbers are those of October 2026. aperta's own kernel is faster on OD pairs
(see `bluecity_routing.py`); how far that shifts the break-even points below has
not been measured.

The prototype renumbers its nodes so that nodes close in the graph sit close in
memory, as `Network` does. On the Swiss car network this made it 1.2–1.3× faster
at 10 threads, for 0.2 s of renumbering.

| Category | Workload |
|---|---|
| Few or many destinations per origin, far away | 10 or 1,000 per origin, anywhere |
| Few or many destinations per origin, nearby | 10 or 1,000 per origin, within 15 min |
| Everything within 15 or 60 min, from all nodes | Sum of node weights in reach, from every node |
| Everything within 15 or 60 min, from 10 % of nodes | The same sums, from a random 10 % of nodes |

OD rows start from 307 origins (`--od-origins`, as in bluecity-viz). The 10 % rows are aperta's
typical case: origins are only the nodes that cells in the area of interest snap to. In the Bern
atlas scenario (`res-h10`) that's 19 % of the car network's nodes; a city within a national
network is about 2 %. The kernel's time scales with the share. Pandana always computes every node,
so these rows get its all-nodes time.

The kernel runs one Dijkstra search per origin and has no preprocessing. Pandana is timed twice,
each with a verdict on which tool is faster ("about equal" within 10 %):

- **CH reused**: queries (`shortest_path_lengths`) or `aggregate` only, as on unchanged edge
  weights;
- **incl. CH build**: plus Pandana's network build, as in a one-off pipeline run or any re-run
  after a change that affects the edge weights.

Not benchmarked: re-using stored catchments. Pandana's `precompute` stores every node's range, so
a new opportunity column on unchanged weights costs only a summation (42–58 ms on `res-h10`).
That's caching, not CH; aperta's equivalent is a stored OD table, and on a national network
neither fits in memory for every node.

The large horizon from every node is the slowest category: several minutes per tool on the Swiss
car network. For a quick run, use a smaller network.

Fixed settings:

- the kernel renumbers its nodes (see above);
- Pandana runs without `precompute`. It would hold every node's range in memory, too much on a
  national network, and a second call on the same network doubles every sum (Pandana 0.8).
  Without it, `aggregate` computes the same ranges in the same total time;
- Pandana gets parallel edges collapsed to the cheapest, which leaves shortest distances
  unchanged, and zero coordinates, which it only uses for nearest-node lookups.

Every Pandana step runs on all OpenMP threads (measured on `res-h10`: network build 3×, aggregate
7×, point-to-point queries 6× faster than on one thread), and the kernel on all numba threads.
For a single-thread comparison, run with `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.

The kernel's results are checked against SciPy (a sample of sums, and the nearby OD costs) and
match exactly. Pandana's distances come out slightly short (up to 0.8 s on cross-country Swiss
routes), so nodes right at the horizon can count for Pandana but not for the kernel. Expect
84–91 % of nodes with equal sums at the small horizon and a tiny `p99_rel_diff_vs_pandana`.

Requires `pandana` (benchmark only, not an aperta dependency):

```bash
pip install pandana
python benchmarks/pandana_accessibility.py \
    --edges "<DATA_DIR_PUBLIC>/atlas/res-h10/properties/edges_car_core.csv"
python benchmarks/pandana_accessibility.py --reps 1 \
    --edges "<DATA_DIR_PRIVATE>/atlas/switzerland-h10/properties/edges_car_core.csv"
```

The first takes a few minutes, the second (Switzerland, one repetition) roughly half an hour.

The older end-to-end benchmark in `examples/benchmarks/benchmark.py` (aperta 0.4's SciPy routing
with tiered OD vs Pandana, Bern walk and car via osmnx) still backs the numbers quoted in the
README and `docs/benchmark.md`.

## The kernel vs contraction hierarchies

Pandana is one implementation of contraction hierarchies (CH), and most of what the benchmark
shows follows from how CH and the kernel work, not from Pandana in particular.

- **The kernel** runs one Dijkstra search per origin, visiting nodes in order of travel time
  until it has reached the origin's farthest destination. Its cost is the number of nodes closer
  than that destination, and every destination inside that area comes for free. With random
  destinations, the farthest one is almost always near the edge of the horizon, so the cost
  hardly depends on the number of destinations.
- **CH** preprocesses the network once: it ranks nodes by importance and adds shortcut edges that
  skip whole stretches of road. A point-to-point query climbs the ranking from both ends and meets
  in the middle, visiting a few hundred nodes whatever the distance. Its cost is per pair.

On the Swiss car network (693k nodes, both at 10 threads, kernel with renumbered nodes), one kernel
search within 60 minutes costs about as much as 600 Pandana queries. So with destinations within
60 minutes, Pandana wins below roughly 600 destinations per origin and the kernel above. Within
15 minutes a kernel search is about 25× cheaper.

The OD rows of the two records, from 307 origins at 10 threads, with Pandana's hierarchy reused:

| Destinations per origin | Bern (46k nodes): kernel / Pandana | Switzerland (693k): kernel / Pandana |
|---|---|---|
| 10, nearby | 5.9 / 3.0 ms | 15 / 32 ms |
| 1,000, nearby | 7.1 / 105 ms | 15 / 171 ms |
| 10, far away | 147 / 4.5 ms | 4,031 / 35 ms |
| 1,000, far away | 160 / 249 ms | 4,261 / 639 ms |

| Situation | Faster | Why |
|---|---|---|
| Few destinations per origin, far away | CH | Cheap queries at any distance |
| Few destinations per origin, nearby | Either, by about 2× | Both take a few milliseconds |
| Many destinations per origin, nearby | Kernel | One search, shared by all destinations |
| Many destinations per origin, far away | Bern: kernel; Switzerland: CH | A search covers most of the network, however large it is |
| Everything within a horizon | Same work | Both visit every node in reach once (see below) |
| New edge weights | Kernel | No preprocessing; CH redoes it (Pandana, Switzerland: 4.6 s) |
| Paths and per-edge features | Kernel | From the search tree; CH unpacks its shortcuts |

Why "many destinations, far away" and "everything within a horizon" come out differently: both
ask for many destinations per origin, and the kernel does the same in both, one search per origin
covering everything in reach. The difference is on Pandana's side, which uses a different method
for each question:

- for an OD list, one point-to-point query per pair, so its cost grows with the number of
  destinations;
- for "everything within a horizon", one range query per origin, which visits every node in reach
  once, like the kernel's search.

Per origin on Bern, on one thread:

| Question | Kernel | Pandana |
|---|---|---|
| 1,000 destinations, far away | One search, most of the network: 5.5 ms | 1,000 queries: 8 ms |
| Everything within 60 min | One search, 31k nodes: 3.8 ms | One range query, 31k nodes: 2.5 ms |

- **All 31,000 destinations as an OD list:** Pandana would need about 250 ms per origin, so the
  kernel would win by roughly 65×.
- **"Everything":** both do the same work, and Pandana's range query is about 1.5× faster per
  visited node (0.08 vs 0.12 µs). Its range queries likely run on a reduced graph (its log
  reports removing about half the edges) with integer weights. The prototype kernel also records
  predecessor edges and the settle order, which a sum doesn't need.

That gap is in the implementation, not the method.

Specific to Pandana rather than to CH:

- **No origin subset.** `aggregate` always computes every node; any CH implementation could
  restrict the origins. The rows from 10 % of nodes reflect Pandana's interface.
- **OD lists pair by pair.** Pandana answers each pair with its own query. CH variants built for
  many destinations per origin (bucket-based many-to-many queries, RPHAST) share work across an
  origin's destinations and would narrow the kernel's lead in that regime.
- **Precompute memory.** `precompute` holds every node's range in memory, which is why the
  benchmark runs without it.
- **Weight changes.** Customizable CH (CCH) replaces full preprocessing with a faster
  re-weighting step; Pandana doesn't offer it.

## Why aperta's design suits the kernel

Three design choices, each made for other reasons, keep aperta's routing in the regimes where the
kernel is strong.

**1. Area of interest vs network.** Origins come only from the area of interest; the surrounding
network only supplies routes and destinations. Searches stop at their cutoff or their last
destination, so a larger network costs almost nothing extra: tripling the Bern network made
searches 2 % slower.

**2. Cells snapped to nodes.** Routing runs once per node that a cell snaps to, not per cell and
not per network node. On sparse car networks, several cells share a node; on dense walk and bike
networks, most nodes have no cell at all. In the Bern atlas scenario (`res-h10`, H3 resolution 10;
its networks of October 2026):

| Mode | Network nodes | Nodes with a cell | Nodes with a cell in the area of interest |
|---|---:|---:|---:|
| Car | 45,834 | 82 % | 19 % (1.7 cells per node) |
| Bike | 118,198 | 35 % | 12 % (1.1 cells per node) |
| Walk | 101,172 | 31 % | 15 % (1.0 cells per node) |

The benchmark's 10 % rows show what such shares mean: the kernel is 7–11× faster than Pandana,
which always computes every node.

**3. Tiers.** Without tiers, every origin would search the whole horizon, as in "everything within
60 min, from all nodes": 830 s on the Swiss car network, against 703 s for Pandana. With tiers, the
work splits in two:

- each origin node searches only out to the medium ring (its cell and cell-to-zone targets, about
  15 km by car) and stops at the farthest target. That's comparable to the 15-min row: 33 s for
  all 693k Swiss nodes;
- each zone runs one wide search for the zone-to-zone pairs, shared by all cells in the zone. That's
  about 7,800 searches, roughly 9 s at the 60-min row's rate per origin.

That's about 40 s instead of 830 s, a rough estimate from the benchmark rows rather than a
measurement. Both parts fall where the kernel holds its own: many nearby destinations per origin
(with 1,000 of them, 11× faster than CH queries on the Swiss network and 15× on Bern), and many
destinations from few origins.

CH's sweet spot, few distant destinations per origin, is exactly what the tiers remove from the
workload: far pairs become zone-to-zone pairs, with many destinations each.

The tiers' precision, zone-level travel times for far pairs, is a separate question with its own
validation; this benchmark doesn't cover it.
