#!/usr/bin/env python3
"""ctypes wrapper for the exact directed Steiner-arborescence oracle (steiner_exact.c).

``ExactSteiner(n, tails, heads).solve(weights, roots, terms)`` returns, for every
request, an optimal out-arborescence (arc indices) and its price.  The DP is
exponential only in the number of terminals (|D| <= 14), and the library is
rebuilt automatically when the C source changes.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "steiner_exact.c"
LIB = HERE / "build" / "libsteiner_exact.so"
KMAX = 14

_lib = None


def _library():
    global _lib
    if _lib is not None:
        return _lib
    LIB.parent.mkdir(exist_ok=True)
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        subprocess.run(["cc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                        "-o", str(LIB), str(SRC)], check=True)
    lib = ctypes.CDLL(str(LIB))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.steiner_batch.restype = ctypes.c_int
    lib.steiner_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, i32, i32, f64,
        ctypes.c_int, i32, i32, i32, ctypes.c_int,
        i32, ctypes.c_int, i32, f64, ctypes.c_int,
    ]
    _lib = lib
    return lib


class ExactSteiner:
    """Exact min-price out-arborescences on a fixed directed graph."""

    def __init__(self, n: int, tails: Sequence[int], heads: Sequence[int],
                 threads: int = 0):
        self.n = int(n)
        self.tails = np.ascontiguousarray(tails, dtype=np.int32)
        self.heads = np.ascontiguousarray(heads, dtype=np.int32)
        self.m = len(self.tails)
        self.threads = int(threads or os.cpu_count() or 1)
        self.lib = _library()

    def pack(self, terms: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
        R = len(terms)
        kcount = np.fromiter((len(t) for t in terms), dtype=np.int32, count=R)
        kstride = max(1, int(kcount.max()) if R else 1)
        packed = np.zeros((R, kstride), dtype=np.int32)
        for i, t in enumerate(terms):
            packed[i, :len(t)] = t
        return kcount, packed

    def solve(self, weights: np.ndarray, roots: Sequence[int],
              terms: Sequence[Sequence[int]] = None, packed=None
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (arcs [R, n-1] padded with -1, narcs [R], cost [R])."""
        w = np.ascontiguousarray(weights, dtype=np.float64)
        if np.any(w <= 0) or not np.all(np.isfinite(w)):
            raise ValueError("arc prices must be positive and finite")
        roots = np.ascontiguousarray(roots, dtype=np.int32)
        kcount, tpack = packed if packed is not None else self.pack(terms)
        R = len(roots)
        stride = max(1, self.n - 1)
        arcs = np.full((R, stride), -1, dtype=np.int32)
        narcs = np.zeros(R, dtype=np.int32)
        cost = np.zeros(R, dtype=np.float64)
        rc = self.lib.steiner_batch(self.n, self.m, self.tails, self.heads, w,
                                    R, roots, kcount, np.ascontiguousarray(tpack),
                                    tpack.shape[1], arcs, stride, narcs, cost, self.threads)
        if rc != 0:
            raise RuntimeError(f"steiner_batch failed (code {rc})")
        return arcs, narcs, cost


def loads_from(arcs: np.ndarray, narcs: np.ndarray, m: int) -> np.ndarray:
    mask = np.arange(arcs.shape[1])[None, :] < narcs[:, None]
    return np.bincount(arcs[mask], minlength=m).astype(np.int64)
