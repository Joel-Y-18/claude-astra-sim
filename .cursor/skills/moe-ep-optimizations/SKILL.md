---
name: moe-ep-optimizations
description: Explains the two MLSynth MoE expander optimizations (piggyback and FWD combine in-network reduce, often called all-reduce style fusion). Use when the user asks what these optimizations do, how they differ, or how to enable/disable them in configs and runs.
disable-model-invocation: true
---

# MoE EP Optimizations

Use this skill to explain the two optimizations added for MoE EP traffic on the
expander path:

1. **Piggyback** (`ep_routing: direct_piggyback`)
2. **FWD combine in-network reduce** (`ep_fwd_combine_reduce: true`)

## Quick mapping

- **Switch baseline**: plain direct trace (no piggyback)
  - config family name includes `file-dist`
  - routing mode is default `direct`
- **Expander + piggyback**: dispatch-direction piggyback enabled
  - trace/config names include `expander-piggyback`
- **Expander + piggyback + all-reduce style combine fusion**:
  piggyback plus FWD combine reduce
  - trace/config names include `expander-piggyback-fwdreduce`

`file-dist` means token distribution comes from a file. It is not itself a
topology. Topology is decided by simulator stage/network selection.

## Optimization 1: Piggyback

### What it does

For a multi-hop expert pair `A -> C`, piggyback picks a direct neighbor `D`
that can relay and rewrites traffic as:

- `A -> D` direct send (existing plus residual bytes)
- `D -> C` forward send

The fraction that can "ride for free" is `f_pig`. The non-piggybackable part
is billed as residual bytes on the direct leg.

### Where it applies

- **FWD dispatch**
- **BWD grad_combine**

In plain piggyback mode, combine-direction traffic is still plain multi-hop.

### Why it helps

It removes packet-sprayed long-path pressure from dispatch-direction traffic and
moves most bytes onto controlled direct hops.

## Optimization 2: FWD combine in-network reduce ("all-reduce style")

### What it does

For FWD combine, instead of sending separate expert outputs all the way back to
root `A`, leaf `C` sends to mid `D`, and `D` fuses into its `D -> A` send:

- `C -> D` forward part
- `D -> A` fused direct send

The piggybackable part of combine incurs no additional wire bytes; residual is
billed on `D -> A`, mirroring dispatch residual accounting.

### Where it applies

- **FWD combine** — implemented today (`ep_fwd_combine_reduce: true`).
- **BWD grad_dispatch** — *fusible by the same mechanism, but not yet
  implemented in MLSynth.* The trace currently emits BWD grad_dispatch as plain
  multi-hop. This is an implementation gap, **not** a fundamental limit (see the
  correction below).

### BWD grad_dispatch can also fuse (correction)

Earlier notes claimed combine fusion is "intentionally not applied to BWD
grad_dispatch because the gating root needs individual expert outputs `o_i` to
compute router gradients." That reasoning is wrong: the router-gradient term
does **not** require the full `o_i` vectors at the root.

BWD grad_dispatch carries each expert's input-gradient `dx_i` back to the token
owner `A`, which sums `dx = Σ_i dx_i`. This is an associative sum — and because
the gate weight `g_i` was already folded in upstream (BWD grad_combine delivers
`dy_i = g_i · dOut`, so `dx_i` is pre-weighted) — a relay `D` shared by leaves
can sum `dx` contributions and forward one fused `D -> A`, byte-for-byte
mirroring FWD combine.

The router gradient is the only thing that looked like a blocker, and it is
avoidable with a **per-expert scalar**:

- The root needs `dL/dr_i = ⟨dOut, o_i⟩` (one scalar per `(token, expert)`).
- The expert still holds `o_i` (cached from FWD combine) and already receives
  `dy_i = g_i · dOut` in BWD grad_combine, so it computes
  `dL/dr_i = ⟨dy_i, o_i⟩ / g_i` **locally** and returns just the scalar.
- Those scalars are **gathered** (not summed — each feeds a distinct
  softmax-Jacobian row) alongside the fused `dx_i`. Volume is `O(K_eff)`
  scalars/token ≈ `1/hidden` ≈ 0.014% of the vector traffic at `hidden=7168`.

So all four EP all-to-alls can piggyback symmetrically: FWD dispatch (#1) and
BWD grad_combine (#3) via free-ride relays, FWD combine (#2) and BWD
grad_dispatch (#4) via in-network reduce. Backward does **not** pay a doubled or
separate byte tax once #4 fusion is implemented.

**Cost the byte count hides (applies to FWD combine too):** a reduction relay
is heavier than a multicast relay. It must buffer and **wait for all
contributions to a token** before it can sum and forward (a per-`(token, D)`
join — a straggler leaf stalls the fused send), needs a token-grouping tag, and
performs adds + accumulator memory at `D`. Dispatch / grad_combine relays
forward on first receipt. So #4 fusion trades latency-coupling and relay compute
for the byte saving, not extra wire bytes.

### Why it helps

It reduces combine-direction multi-hop pressure and further lowers EP exposure
versus dispatch-only piggyback. Extending the same reduce to BWD grad_dispatch
would make the backward pass as byte-efficient as the forward pass.

## Required routes-file behavior

Use a min-hops routes file that includes:

- 1-hop entries (for decomposed direct legs)
- 2-hop entries (for remaining non-neighbor paths)

Example used in this repo:
`oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json`

## Config knobs

### Enable dispatch-only piggyback

```yaml
moe:
  ep_routing: "direct_piggyback"
```

### Enable piggyback + FWD combine reduce

```yaml
moe:
  ep_routing: "direct_piggyback"
  ep_fwd_combine_reduce: true
```

### Disable both optimizations

```yaml
moe:
  ep_routing: "direct"
  # omit ep_fwd_combine_reduce (or set false)
```

After changing either knob, regenerate and preprocess traces before running.

## Common user-facing explanation (short)

- **Piggyback**: cuts dispatch-direction multi-hop cost by rewriting `A -> C`
  via direct relay legs and only charging residual bytes.
- **All-reduce style combine fusion**: extends the same idea to **FWD combine**
  by fusing at the intermediate node, so less combine traffic is exposed.
