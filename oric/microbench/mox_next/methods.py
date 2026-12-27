#!/usr/bin/env python3
"""Across-call routing methods. Each has .name and .step(batch, t) -> dict of metrics; `<name>_max`
is the busiest link's relative load of the routing it deployed for this call, `<name>_copies` the
total copies. A method only ever sees a call's loads after it has planned that call."""
from __future__ import annotations

import numpy as np

from lab import Batch, Exact, Graph, Greedy, MoX, mox_update


class MoXFixed:
    """V5.5 with MoX's offline (uniform-traffic) weights, never updated."""

    def __init__(self, g: Graph, mox: MoX, prior, name="mox"):
        self.g, self.mox, self.logc, self.name = g, mox, prior, name

    def step(self, b: Batch, t: int):
        L = self.mox.loads(b, self.logc) / self.g.cap
        return {f"{self.name}_max": float(L.max()), f"{self.name}_copies": float(L.sum()), "mean": float(L.mean())}


class MoXUpdated:
    """V5.5 whose weights get MoX's own update after every call (learning rate eta)."""

    def __init__(self, g: Graph, mox: MoX, prior, eta, name=None):
        self.g, self.mox, self.logc, self.eta = g, mox, prior.copy(), eta
        self.name = name or f"moxu{eta:g}"

    def step(self, b: Batch, t: int):
        L = self.mox.loads(b, self.logc) / self.g.cap
        self.logc = mox_update(self.logc, L, self.eta)
        return {f"{self.name}_max": float(L.max()), f"{self.name}_copies": float(L.sum())}


class Pool:
    """Price-vector mixture across calls ("B" of the earlier study, generalised).

    State: MWU log-prices over arcs and a pool of past price vectors. Each call: a new price vector
    p_t = softmax(log q + eps C / W); every token takes its cheapest tree (by `oracle`) under ONE
    vector of the pool, chosen by striping its index; C accumulates the best-response loads of p_t.
      est = "shadow": one extra planning pass gives the exact best-response loads of p_t;
      est = "sub":    no extra pass: scale up the loads of the tokens that drew p_t.
      form = "epoch": pool = previous epoch (H vectors) + current epoch so far; C resets and prices
                      warm-start from the previous epoch's mean at every epoch switch;
      form = "window": pool = last H vectors, C discounted by gamma every call (no epochs).
    """

    def __init__(self, g: Graph, oracle, inst, H=8, eps=0.5, est="shadow", form="epoch", gamma=1.0, T0=512,
                 name="B", deploy=None):
        self.g, self.oracle, self.H, self.eps, self.est, self.form, self.gamma, self.name = \
            g, oracle, H, eps, est, form, gamma, name
        self.deploy = deploy or oracle          # builder used for the routing that is actually sent
        self.W = 1.0
        b = Batch(inst.offline(T0, 0xB0B))
        logq, C, pool = np.zeros(g.m), np.zeros(g.m), []
        for _ in range(H):                                   # offline rounds on uniform-random tokens
            p = self.price(logq, C)
            pool.append(p)
            L, _ = oracle.route(b, (p / g.cap)[None, :], by_table=False)
            C += L / g.cap
            self.W = max(self.W, float((L / g.cap).max()))
        self.prev, self.cur = pool, []
        if form == "epoch":
            self.logq, self.C = self.warm(pool), np.zeros(g.m)
        else:
            self.logq, self.C = np.zeros(g.m), C * (T0 and 1.0)

    def price(self, logq, C):
        x = logq + self.eps * C / self.W
        p = np.exp(x - x.max())
        return p / p.sum()

    def warm(self, pool):
        q = 0.9 * np.mean(pool, axis=0) + 0.1 / self.g.m
        return np.log(q / q.sum())

    def step(self, b: Batch, t: int):
        g = self.g
        p_new = self.price(self.logq, self.C)
        self.cur.append(p_new)
        pool = (self.prev + self.cur) if self.form == "epoch" else (self.prev + self.cur)[-self.H:]
        choice = b.choice(t, len(pool))
        L, tab = self.deploy.route(b, np.array(pool) / g.cap, choice)
        out = {f"{self.name}_max": float((L / g.cap).max()), f"{self.name}_copies": float(L.sum())}
        if self.est == "shadow":
            Lbr, _ = self.oracle.route(b, (p_new / g.cap)[None, :], by_table=False)
            out[f"{self.name}_dual"] = float((Lbr * p_new / g.cap).sum())   # LP lower bound if the oracle is exact
        else:
            j = len(pool) - 1
            Lbr = tab[j] * (b.R / max(1, int((choice == j).sum())))
        out[f"{self.name}_br_max"] = float((Lbr / g.cap).max())
        scale = 1.0
        if self.form == "window":
            self.C *= self.gamma
        self.C += scale * Lbr / g.cap
        self.W = max(self.W, float((Lbr / g.cap).max()))
        if self.form == "epoch" and len(self.cur) == self.H:
            self.prev, self.cur = self.cur, []
            self.logq, self.C = self.warm(self.prev), np.zeros(g.m)
        elif self.form == "window":
            self.prev, self.cur = pool, []
        return out


class Quantal:
    """One price vector, randomised trees ("Q").

    State: log-costs per arc (geometric mean 1, so a copy costs about 1). Each call every token
    samples its own tree with the soft-min lookahead greedy (lab.Greedy mode 2, beta > 0) under
    costs exp(logc); afterwards the costs get MoX's multiplicative update from the observed loads.
    No pool, no shadow pass, no counters: tokens are independent given the single cost table.
    """

    def __init__(self, g: Graph, oracle, inst, eta=0.25, clamp=10.0, T0=1000, iters=30, eta0=0.05, name="Q"):
        self.g, self.oracle, self.eta, self.name = g, oracle, eta, name
        self.lo, self.hi = -np.log(clamp), np.log(clamp)
        self.logc = np.zeros(g.m)
        b = Batch(inst.offline(T0, 0x0BADF00D))
        best = None
        for it in range(iters + 1):                           # offline: MoX's recipe on uniform traffic
            L = self.loads(b, 1000 + it)
            if best is None or L.max() < best[0]:
                best = (float(L.max()), self.logc.copy())
            self.update(L, eta0)
        self.logc = best[1]

    def loads(self, b, seed):
        L, _ = self.oracle.route(b, np.exp(self.logc)[None, :], by_table=False, seed=seed)
        return L / self.g.cap

    def update(self, L, eta):
        x = self.logc + eta * (L / L.mean() - 1.0)
        self.logc = np.clip(x - x.mean(), self.lo, self.hi)

    def step(self, b: Batch, t: int):
        L = self.loads(b, t)
        self.update(L, self.eta)
        return {f"{self.name}_max": float(L.max()), f"{self.name}_copies": float(L.sum() )}


class Trained:
    """Background trainer + fast planner ("T").

    The pool of price vectors used for call t is trained on the tokens of call t-1 only (the call
    before the first one: uniform-random tokens), off the critical path: R rounds of multiplicative
    weights with `train` as the best-response oracle, on a 1/stride sample of that call's tokens.
    The pool is the trajectory's R price vectors (or every (R/H)-th of them). Call t is then planned
    in one fully parallel pass: token i takes the tree `plan` builds under pool vector (hash of i).
    warm > 0 starts each training from that mix of the previous pool's mean price and uniform.
    """

    def __init__(self, g: Graph, train, plan, inst, R=16, H=0, eps=0.5, stride=4, warm=0.0, T0=512, name="T",
                 split=0, every=1, same=0, lb=0):
        """split=1: sample-split training: round r plans only the tokens with index % R == r (disjoint
        slices, so the whole training costs ONE planning pass; this is the form the theory covers).
        every=k: retrain only every k-th call (the pool is up to k calls stale)."""
        self.g, self.train_o, self.plan_o, self.R, self.H, self.eps, self.stride, self.warm, self.name = \
            g, train, plan, R, H or R, eps, stride, warm, name
        self.split, self.every, self.same = split, every, same   # same=1: train on the call itself (hindsight)
        self.exact = Exact(g) if lb else None    # lb=1: certified LP bound of every call (exact oracle, slow)
        self.pool = None
        self.fit(Batch(inst.offline(T0, 0xB0B)), 1)

    def fit(self, b: Batch, stride: int):
        g = self.g
        if self.split:
            slices = [b.subset(np.flatnonzero(b.tok % self.R == r)) for r in range(self.R)]
        else:
            if stride > 1:                               # every stride-th token of every source
                b = b.subset(np.flatnonzero(b.tok % stride == 0))
            slices = [b] * self.R
        logq = np.zeros(g.m)
        if self.warm > 0 and self.pool is not None:
            q = self.warm * np.mean(self.pool, axis=0) + (1 - self.warm) / g.m
            logq = np.log(q / q.sum())
        C, W, traj = np.zeros(g.m), 1.0, []
        for r in range(self.R):
            x = logq + self.eps * C / W
            p = np.exp(x - x.max())
            p /= p.sum()
            traj.append(p)
            L, _ = self.train_o.route(slices[r], (p / g.cap)[None, :], by_table=False)
            C += L / g.cap
            W = max(W, float((L / g.cap).max()))
        step = max(1, self.R // self.H)
        self.pool = traj[step - 1::step]

    def step(self, b: Batch, t: int):
        g = self.g
        if self.same:
            self.fit(b, self.stride)
        L, _ = self.plan_o.route(b, np.array(self.pool) / g.cap, b.choice(t, len(self.pool)), by_table=False)
        out = {f"{self.name}_max": float((L / g.cap).max()), f"{self.name}_copies": float(L.sum())}
        if self.exact is not None:               # weak duality: valid for this call whatever the prices
            out["lb_dual"] = self.exact.dual(b, np.mean(self.pool, axis=0))
        if t % self.every == 0 and not self.same:
            self.fit(b, self.stride)
        return out
