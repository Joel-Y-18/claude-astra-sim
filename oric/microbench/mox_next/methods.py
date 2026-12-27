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
                 split=0, every=1, same=0, lb=0, keep=1, hist=1, block=0, fixw=0.0, guard=0):
        """split=1: sample-split training: round r plans only the tokens with index % R == r (disjoint
        slices, so the whole training costs ONE planning pass; this is the form the theory covers).
        every=k: retrain only every k-th call (the pool is up to k calls stale)."""
        self.g, self.train_o, self.plan_o, self.R, self.H, self.eps, self.stride, self.warm, self.name = \
            g, train, plan, R, H or R, eps, stride, warm, name
        self.split, self.every, self.same = split, every, same   # same=1: train on the call itself (hindsight)
        self.exact = Exact(g) if lb else None    # lb=1: certified LP bound of every call (exact oracle, slow)
        self.keep, self.pools = keep, []         # keep=j: deploy the union of the last j trained pools
        self.hist, self.past = hist, []          # hist=j: round r trains on slice r of call t-1-(r mod j)
        self.block = block                       # block=1: slices are contiguous blocks of positions, not mod R
        self.guard, self.last = guard, None      # guard=1: also plan every call with ONE uniform cost table
        #   (in the background, "shadow") and deploy whichever of the two did better on the previous call
        self.fixw, self.Wprev = fixw, None       # fixw=s: width fixed to s x (previous training's largest
        #                                          slice load), gains clipped at width / eps (the theorem's form)
        self.pool = None
        self.fit(Batch(inst.offline(T0, 0xB0B)), 1)

    def fit(self, b: Batch, stride: int):
        g = self.g
        if self.split:
            self.past = (self.past + [b])[-self.hist:] if stride != 1 or self.pool is not None else [b]
            src = self.past[::-1]                # newest first
            if self.block:
                per = [int(x.tok.max()) // self.R + 1 for x in src]
                slices = [src[r % len(src)].subset(np.flatnonzero(src[r % len(src)].tok // per[r % len(src)] == r))
                          for r in range(self.R)]
            else:
                slices = [src[r % len(src)].subset(np.flatnonzero(src[r % len(src)].tok % self.R == r))
                          for r in range(self.R)]
        else:                                    # full rounds: round r plans (a sample of) a whole recent call
            if stride > 1:                               # every stride-th token of every source
                b = b.subset(np.flatnonzero(b.tok % stride == 0))
            self.past = (self.past + [b])[-self.hist:] if self.pool is not None else [b]
            src = self.past[::-1]
            slices = [src[r % len(src)] for r in range(self.R)]
        logq = np.zeros(g.m)
        if self.warm > 0 and self.pool is not None:
            q = self.warm * np.mean(self.pool, axis=0) + (1 - self.warm) / g.m
            logq = np.log(q / q.sum())
        fixed = self.fixw > 0 and self.Wprev is not None
        C, W, traj, wmax = np.zeros(g.m), (self.fixw * self.Wprev if fixed else 1.0), [], 0.0
        for r in range(self.R):
            x = logq + self.eps * C / W
            p = np.exp(x - x.max())
            p /= p.sum()
            traj.append(p)
            L, _ = self.train_o.route(slices[r], (p / g.cap)[None, :], by_table=False)
            gain = L / g.cap
            wmax = max(wmax, float(gain.max()))
            if fixed:
                C += np.minimum(gain, W / self.eps)
            else:
                C += gain
                W = max(W, float(gain.max()))
        self.Wprev = wmax
        step = max(1, self.R // self.H)
        self.pools = (self.pools + [traj[step - 1::step]])[-self.keep:]
        self.pool = [p for pool in self.pools for p in pool]

    def step(self, b: Batch, t: int):
        g = self.g
        if self.same:
            self.fit(b, self.stride)
        L, _ = self.plan_o.route(b, np.array(self.pool) / g.cap, b.choice(t, len(self.pool)), by_table=False)
        out = {f"{self.name}_max": float((L / g.cap).max()), f"{self.name}_copies": float(L.sum())}
        if self.guard:
            Lf, _ = self.plan_o.route(b, (np.ones(g.m) / g.cap)[None, :], by_table=False)
            pool_max, flat_max = out[f"{self.name}_max"], float((Lf / g.cap).max())
            if self.last is not None and self.last[1] < self.last[0]:      # flat won the previous call
                out[f"{self.name}_max"], out[f"{self.name}_copies"] = flat_max, float(Lf.sum())
            out[f"{self.name}_flat"] = int(self.last is not None and self.last[1] < self.last[0])
            self.last = (pool_max, flat_max)
        if self.exact is not None:               # weak duality: valid for this call whatever the prices
            out["lb_dual"] = self.exact.dual(b, np.mean(self.pool, axis=0))
        if t % self.every == 0 and not self.same:
            self.fit(b, self.stride)
        return out


class Waves(Trained):
    """MoX-T plus in-call, source-local adaptation ("W").

    The call's tokens are planned in K waves (wave w = positions congruent to w mod K), each wave
    fully parallel. After a wave every source knows how many copies ITS OWN tokens have put on each
    link so far (no communication), and multiplies the pool's link costs for its next wave by
    exp(eloc * own load / own max load): it steers away from links it has itself loaded in this
    call, as MoX's per-source counters do, but in K parallel batches instead of token by token.
    K = 1 is MoX-T. Needs a planner that takes one cost vector per (source, pool vector): the
    hop-lookahead planner (no all-pairs tables).
    """

    def __init__(self, *a, K=2, eloc=1.0, name="W", **kw):
        super().__init__(*a, name=name, **kw)
        self.K, self.eloc = K, eloc

    def step(self, b: Batch, t: int):
        g, R = self.g, len(self.pool)
        base = np.array(self.pool) / g.cap                       # (R, m)
        hsel = b.choice(t, R)
        own = np.zeros((g.n, g.m))
        total = np.zeros(g.m)
        for w in range(self.K):
            idx = np.flatnonzero(b.tok % self.K == w)
            sub = b.subset(idx)
            if w == 0:
                tables, tbl = base, hsel[idx]
            else:
                fac = np.exp(self.eloc * own / np.maximum(own.max(axis=1, keepdims=True), 1.0))   # (n, m)
                tables = (base[None, :, :] * fac[:, None, :]).reshape(g.n * R, g.m)
                tbl = sub.roots.astype(np.int64) * R + hsel[idx]
            L, _, arcs, na = self.plan_o.route(sub, tables, tbl, by_table=False, trees=True)
            total += L
            if w + 1 < self.K:
                valid = arcs >= 0
                np.add.at(own, (np.repeat(sub.roots, arcs.shape[1]).reshape(arcs.shape)[valid], arcs[valid]), 1.0)
        out = {f"{self.name}_max": float((total / g.cap).max()), f"{self.name}_copies": float(total.sum())}
        if t % self.every == 0:
            self.fit(b, self.stride)
        return out


class GWaves(Trained):
    """MoX-T plus K-1 in-call all-reduces ("G"): the call is planned in K waves; after each wave the
    link loads so far are all-reduced (m integers) and every pool vector is multiplied by
    exp(eglob * load so far / its maximum) for the next wave. Each token is still planned once, so
    the planning work is one pass, but in K sequential phases with K-1 all-reduces between them.
    K = 1 is MoX-T. This is the round-allreduce idea in sample-split form, started from the pool."""

    def __init__(self, *a, K=2, eglob=2.0, name="G", **kw):
        super().__init__(*a, name=name, **kw)
        self.K, self.eglob = K, eglob

    def step(self, b: Batch, t: int):
        g, R = self.g, len(self.pool)
        base = np.array(self.pool) / g.cap
        hsel = b.choice(t, R)
        total = np.zeros(g.m)
        for w in range(self.K):
            idx = np.flatnonzero(b.tok % self.K == w)
            rel = total / g.cap
            tables = base * np.exp(self.eglob * rel / max(rel.max(), 1.0))[None, :] if w else base
            L, _ = self.plan_o.route(b.subset(idx), tables, hsel[idx], by_table=False)
            total += L
        out = {f"{self.name}_max": float((total / g.cap).max()), f"{self.name}_copies": float(total.sum())}
        if t % self.every == 0:
            self.fit(b, self.stride)
        return out
