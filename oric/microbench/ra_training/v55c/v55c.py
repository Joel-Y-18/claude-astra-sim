"""ctypes wrapper for the exact C port of MoX's V5.5 tree builder (v55_planner.c)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "v55_planner.c"
SO = HERE / "build" / "libv55.so"
MAXE = 64


def _build() -> None:
    if SO.exists() and SO.stat().st_mtime >= SRC.stat().st_mtime:
        return
    SO.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                    str(SRC), "-o", str(SO), "-lm"], check=True)


class V55C:
    def __init__(self, adjacency, n: int, threads: int = 1):
        _build()
        self.n, self.threads = n, threads
        nbrs = [sorted(adjacency.get(v, ())) for v in range(n)]
        self.off = np.zeros(n + 1, dtype=np.int32)
        self.off[1:] = np.cumsum([len(x) for x in nbrs])
        self.nbr = np.array([w for x in nbrs for w in x], dtype=np.int32)
        lib = ctypes.CDLL(str(SO))
        P = np.ctypeslib.ndpointer
        lib.v55_plan.argtypes = [ctypes.c_int, P(np.int32), P(np.int32), P(np.float64), P(np.int32),
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 P(np.int16), P(np.int32), ctypes.c_int]
        lib.v55_plan.restype = ctypes.c_int
        self.lib = lib

    def cost_matrix(self, costs) -> np.ndarray:
        """Dense cost matrix; arcs missing from `costs` cost 1.0 as in the Python policy."""
        M = np.ones((self.n, self.n), dtype=np.float64)
        for (u, v), c in costs.items():
            M[u, v] = c
        return M

    def route(self, picks: np.ndarray, experts_per_gpu: int, cost: np.ndarray, max_hops: int = 3):
        """picks: (n sources, T, k) expert ids. Returns edges (n, T, MAXE, 2) int16 and counts (n, T)."""
        picks = np.ascontiguousarray(picks, dtype=np.int32)
        n_src, T, k = picks.shape
        assert n_src == self.n
        edges = np.zeros((self.n, T, MAXE, 2), dtype=np.int16)
        counts = np.zeros((self.n, T), dtype=np.int32)
        status = self.lib.v55_plan(self.n, self.off, self.nbr, np.ascontiguousarray(cost, dtype=np.float64),
                                   picks, T, k, experts_per_gpu, max_hops, edges, counts, self.threads)
        if status != 0:
            raise RuntimeError(f"v55_plan failed with status {status}")
        return edges, counts

    def loads(self, edges: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Per-arc copy counts as an (n, n) matrix."""
        valid = np.arange(MAXE)[None, None, :] < counts[:, :, None]
        u = edges[..., 0][valid].astype(np.int64)
        v = edges[..., 1][valid].astype(np.int64)
        return np.bincount(u * self.n + v, minlength=self.n * self.n).reshape(self.n, self.n)
