"""
Toy geometric graphs and simple distances between them (Hausdorff between edge sets and between
vertex sets), used as fixtures by the tests of the approximation scheme.

Run: python experiments/distances/toy_geometric_graphs.py
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class GeometricGraph:
    """Vertices as an (n,2)/(n,3) array; edges as index pairs."""
    V: np.ndarray
    E: list  # list of (i, j)

    def segments(self):
        return [(self.V[i], self.V[j]) for i, j in self.E]


# ---- example graphs -------------------------------------------------------
def path(n, spacing=1.0):
    V = np.c_[np.arange(n) * spacing, np.zeros(n)]
    return GeometricGraph(V, [(i, i + 1) for i in range(n - 1)])


def cycle(n, r=1.0):
    a = 2 * np.pi * np.arange(n) / n
    V = np.c_[r * np.cos(a), r * np.sin(a)]
    return GeometricGraph(V, [(i, (i + 1) % n) for i in range(n)])


def y_graph():
    V = np.array([(0, 0), (1, 0), (2, 1), (2, -1)], float)
    return GeometricGraph(V, [(0, 1), (1, 2), (1, 3)])


# ---- distance 1: Hausdorff between edge sets (exact, O(|E|^2)) -------------
def _pt_seg(p, a, b):
    ab = b - a
    t = 0.0 if np.allclose(ab, 0) else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def _seg_directed(e, f):
    # max over points of e of dist(., f); attained at an endpoint of e
    (a, b), (c, d) = e, f
    return max(_pt_seg(a, c, d), _pt_seg(b, c, d))


def _seg_hausdorff(e, f):
    return max(_seg_directed(e, f), _seg_directed(f, e))


def hausdorff_edge_distance(G, H):
    """max_{e in E} min_{f in E'} d_H(e,f), symmetrized. The draft's fixed
    (in-place, not modulo isometry) distance; O(|E||E'|)."""
    Eg, Eh = G.segments(), H.segments()
    def directed(A, B):
        return max(min(_seg_hausdorff(e, f) for f in B) for e in A)
    return max(directed(Eg, Eh), directed(Eh, Eg))


def hausdorff_vertex_distance(G, H):
    """Vertex analogue: max_{v in V} min_{v' in V'} |v - v'|, symmetrized."""
    D = np.linalg.norm(G.V[:, None, :] - H.V[None, :, :], axis=2)
    return max(D.min(axis=1).max(), D.min(axis=0).max())


def hausdorff_graph_distance(G, H, combine=max):
    """Hausdorff distance between the edge sets combined with that between the vertex sets."""
    return combine(hausdorff_edge_distance(G, H), hausdorff_vertex_distance(G, H))


# ---- distances 2-4: to implement (see the papers / research plan) ----------
def geometric_graph_distance(G, H):
    """GED/GGD (arXiv:2209.12869). Metric; GGD is NP-hard. TODO: exact + poly bounds."""
    raise NotImplementedError("GED/GGD -- arXiv:2209.12869")


def graph_movers_distance(G, H):
    """GMD (arXiv:2306.02133): see gmd.py. O(n^3) pseudo-metric on ORDERED
    graphs; in place (not rigid-invariant) and order-dependent."""
    from gmd import gmd
    return gmd(G.V, G.E, H.V, H.E)


def frechet_graph_distance(G, H):
    """Frechet distance for graphs. TODO: arXiv:2308.00900."""
    raise NotImplementedError("Frechet for graphs -- arXiv:2308.00900")


if __name__ == "__main__":
    P, C, Y = path(5), cycle(6), y_graph()
    print("Hausdorff edge distance (fixed, in-place):")
    print(f"  path(5) vs cycle(6): {hausdorff_edge_distance(P, C):.3f}")
    print(f"  path(5) vs Y-graph : {hausdorff_edge_distance(P, Y):.3f}")
    print(f"  path(5) vs path(5) : {hausdorff_edge_distance(P, P):.3f}  (== 0)")
    print("\nWith the vertex term (edge, vertex, combined=max):")
    for name, X in [("cycle(6)", C), ("Y-graph", Y)]:
        print(f"  path(5) vs {name}: {hausdorff_edge_distance(P, X):.3f}, "
              f"{hausdorff_vertex_distance(P, X):.3f}, "
              f"{hausdorff_graph_distance(P, X):.3f}")
    print("\nGED/GGD, Frechet: stubs -- see research plan and the cited papers.")
