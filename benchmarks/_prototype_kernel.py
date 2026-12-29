"""Prototype of aperta's routing kernel (`aperta._kernel`), for `pandana_accessibility.py` only.

That benchmark sums node weights over every node within a cutoff, without a table of pairs.
aperta has no function for this yet; once it has, the script moves to it and this module goes.

An indexed binary heap, a cutoff, an early stop once all targets are settled and work arrays per
thread, plus range queries (no targets: every node within the cutoff), predecessor edges and the
tie rule "lower edge position wins". Nodes are renumbered for cache locality.

Graph layout: CSR with edges sorted by tail, so an edge's id is its CSR position.
`indptr` (n+1), `head` (per edge), `w` (per-edge weight, float64).
"""

import numba
import numpy as np
from numba import get_thread_id, njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee


@njit(nogil=True, cache=True)
def _sift_up(heap, pos, dist, i):
    node = heap[i]
    key = dist[node]
    while i > 0:
        parent = (i - 1) >> 1
        p_node = heap[parent]
        if dist[p_node] <= key:
            break
        heap[i] = p_node
        pos[p_node] = i
        i = parent
    heap[i] = node
    pos[node] = i


@njit(nogil=True, cache=True)
def _sift_down(heap, pos, dist, i, size):
    node = heap[i]
    key = dist[node]
    while True:
        child = 2 * i + 1
        if child >= size:
            break
        right = child + 1
        if right < size and dist[heap[right]] < dist[heap[child]]:
            child = right
        c_node = heap[child]
        if dist[c_node] >= key:
            break
        heap[i] = c_node
        pos[c_node] = i
        i = child
    heap[i] = node
    pos[node] = i


@njit(nogil=True, cache=True)
def _search(indptr, head, w, src, targets, cutoff, dist, pos, heap, touched, slot, pred, order):
    """Dijkstra from `src` up to `cutoff`, stopping once every target is settled; with no
    targets, settles every node within `cutoff`. Records each node's predecessor edge and the
    settle order. Returns (n_touched, n_settled); call `_reset` after.
    Work arrays (length n_nodes): dist (inf), pos (-1; -2 = settled), heap, touched,
    slot (-1), pred, order."""
    n_t = targets.shape[0]
    for j in range(n_t):
        slot[targets[j]] = j
    remaining = n_t
    dist[src] = 0.0
    pred[src] = -1
    touched[0] = src
    n_touched = 1
    heap[0] = src
    pos[src] = 0
    size = 1
    n_set = 0
    while size > 0:
        u = heap[0]
        size -= 1
        if size > 0:
            heap[0] = heap[size]
            pos[heap[0]] = 0
            _sift_down(heap, pos, dist, 0, size)
        pos[u] = -2
        order[n_set] = u
        n_set += 1
        if slot[u] >= 0:
            remaining -= 1
            if remaining == 0:
                break
        du = dist[u]
        for e in range(indptr[u], indptr[u + 1]):
            v = head[e]
            if pos[v] == -2:
                continue
            nd = du + w[e]
            if nd > cutoff:
                continue
            if nd < dist[v]:
                if dist[v] == np.inf:
                    touched[n_touched] = v
                    n_touched += 1
                dist[v] = nd
                pred[v] = e
                if pos[v] == -1:
                    heap[size] = v
                    pos[v] = size
                    size += 1
                _sift_up(heap, pos, dist, pos[v])
            elif nd == dist[v] and e < pred[v]:
                pred[v] = e  # tie rule: lower edge position wins
    return n_touched, n_set


@njit(nogil=True, cache=True)
def _reset(targets, n_touched, dist, pos, touched, slot):
    for i in range(n_touched):
        dist[touched[i]] = np.inf
        pos[touched[i]] = -1
    for j in range(targets.shape[0]):
        slot[targets[j]] = -1


@njit(nogil=True, cache=True)
def _settled_sum(ns, order, node_w):
    s = 0.0
    for j in range(ns):
        s += node_w[order[j]]
    return s


@njit(parallel=True, cache=True)
def _cumulative_batch(
    indptr, head, w, sources, cutoff, node_w, out, dist, pos, heap, touched, slot, pred, order
):
    no_targets = np.empty(0, np.int64)
    for i in prange(sources.shape[0]):
        k = get_thread_id()
        nt, ns = _search(
            indptr,
            head,
            w,
            sources[i],
            no_targets,
            cutoff,
            dist[k],
            pos[k],
            heap[k],
            touched[k],
            slot[k],
            pred[k],
            order[k],
        )
        out[i] = _settled_sum(ns, order[k], node_w)
        _reset(no_targets, nt, dist[k], pos[k], touched[k], slot[k])


@njit(parallel=True, cache=True)
def _costs_batch(
    indptr, head, w, sources, t_ptr, t_nodes, out, dist, pos, heap, touched, slot, pred, order
):
    for i in prange(sources.shape[0]):
        k = get_thread_id()
        a, b = t_ptr[i], t_ptr[i + 1]
        tg = t_nodes[a:b]
        nt, ns = _search(
            indptr,
            head,
            w,
            sources[i],
            tg,
            np.inf,
            dist[k],
            pos[k],
            heap[k],
            touched[k],
            slot[k],
            pred[k],
            order[k],
        )
        for j in range(b - a):
            out[a + j] = dist[k][tg[j]]
        _reset(tg, nt, dist[k], pos[k], touched[k], slot[k])


class Router:
    """Per-origin target lists (`t_ptr` / `t_nodes` CSR, unique targets per origin) routed in
    parallel on the graph of `n` nodes with an edge from each `tail` to its `head`. Work arrays
    are allocated once per thread count and reused across calls: every search resets the entries
    it touched.

    The nodes are renumbered in reverse Cuthill-McKee order, so that nodes close in the graph sit
    close in memory: 1.2-1.3x faster on the Swiss car network at 10 threads. Node ids are
    translated at the boundary, so inputs and outputs keep the caller's ids. Exact ties between
    equal-cost paths may resolve differently, since the tie rule follows the internal edge
    positions."""

    def __init__(self, n, head, tail, w):
        self.n = n
        self._ws = {}
        # Built from (row, col) pairs, which merges parallel edges: SciPy's graph tools can hang
        # on duplicate entries
        A = csr_matrix((np.ones(len(head)), (tail, head)), shape=(n, n))
        self.node_pos = np.empty(n, np.int64)  # caller node -> internal node
        self.node_pos[reverse_cuthill_mckee(A)] = np.arange(n)
        tail, head = self.node_pos[tail], self.node_pos[head]
        order = np.argsort(tail, kind="stable")
        self.head, self.w = head[order], w[order]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(tail, minlength=n))])
        self.indptr = indptr.astype(np.int64)

    def _work(self):
        t, n = numba.get_num_threads(), self.n
        if t not in self._ws:
            self._ws[t] = dict(
                dist=np.full((t, n), np.inf),
                pos=np.full((t, n), -1, np.int64),
                heap=np.empty((t, n), np.int64),
                touched=np.empty((t, n), np.int64),
                slot=np.full((t, n), -1, np.int64),
                pred=np.full((t, n), -1, np.int64),
                order=np.empty((t, n), np.int64),
            )
        return self._ws[t]

    def cumulative(self, sources, cutoff, node_w):
        """Per source: the summed `node_w` of every node within `cutoff` (source included)."""
        out = np.empty(sources.shape[0])
        internal_w = np.empty_like(node_w)
        internal_w[self.node_pos] = node_w
        _cumulative_batch(
            self.indptr,
            self.head,
            self.w,
            self.node_pos[sources],
            cutoff,
            internal_w,
            out,
            **self._work(),
        )
        return out

    def costs(self, sources, t_ptr, t_nodes):
        out = np.empty(t_nodes.shape[0])
        sources, t_nodes = self.node_pos[sources], self.node_pos[t_nodes]
        _costs_batch(self.indptr, self.head, self.w, sources, t_ptr, t_nodes, out, **self._work())
        return out
