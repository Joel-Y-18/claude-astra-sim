# Expander Relay Routing Optimization

This note explains the routing optimization used for expert traffic on the
expander. 
The important setting is: a source GPU has a token that must reach several
destination GPUs. Some destinations are directly connected to the source and are
simple. The interesting case is a non-direct destination, where the token must
go through a relay GPU that is connected to both the source and the destination.

## Two Relay Cases

For a source GPU `A`, destination GPU `C`, and possible relay GPU `D`, there are
two different cases.

### Case 1: A Free Relay Is Already Available

This happens when one of the common neighbors of `A` and `C` is already receiving
the same token as a direct destination from `A`.

```text
         token already goes here
              for free

        +-------------+
        |             v
      Source A ----> Relay D
                       |
                       | paid second hop
                       v
                  Destination C
```

The source already had to send the token to `D`, so using `D` as the relay does
not add a new first-hop cost. The only extra bandwidth is the second hop:

```text
Relay D -> Destination C
```

This is the dominant case for top-k=8. In the simulator-style sampling we used,
about `89.4%` of the non-direct relay traffic has a free relay available.

### Case 2: No Free Relay Is Available

This happens when none of the common neighbors of `A` and `C` is already
receiving the token.

```text
      Source A
         |
         | paid first hop
         v
      Relay D
         |
         | paid second hop
         v
  Destination C
```

Now the relay path costs two links:

```text
Source A -> Relay D
Relay D  -> Destination C
```

We call this the residual bandwidth case. It is the part that still pays the
bandwidth tax. For top-k=8, when 8 distinct expert picks are mapped onto GPUs
with 4 experts per GPU and then deduplicated, this residual branch is about
`9.0%` of the non-direct relay traffic.

This distinction matters because the two cases should not be optimized the same
way. In the first case, choosing a relay only changes the second-hop link. In the
second case, choosing a relay fixes both a first-hop link and a second-hop link.

## Why the Expander Is Naturally Imbalanced

The expander is regular in degree, but it is not symmetric from the perspective
of relay choices. Some physical links are naturally eligible for more relay
traffic than others.

There are two causes.

First, a link may be part of many source-destination relay groups. Consider the
physical second-hop link:

```text
Relay 0 -> Destination 3
```

This link can be used by several different sources that need to reach
destination `3` through a common neighbor. In this topology, it is available for
five source groups:

```text
source 4  -> destination 3, common relays {0, 9, 12}
source 5  -> destination 3, common relays {0, 12, 15}
source 6  -> destination 3, common relays {0, 2, 8, 9, 11}
source 7  -> destination 3, common relays {0, 1, 9, 12}
source 13 -> destination 3, common relays {0, 8, 9}
```

Second, the size of each group matters. If a source-destination pair has only
three possible relays, each relay tends to receive about one third of that
traffic. If it has five possible relays, each relay tends to receive about one
fifth.

For the `0 -> 3` link, a simple structural pressure estimate is:

```text
1/3 + 1/3 + 1/5 + 1/4 + 1/3 = 1.45
```

That is a high-pressure link. A low-pressure link can look very different. For
example, the physical second-hop link:

```text
Relay 5 -> Destination 4
```

is only available for two source groups:

```text
source 7  -> destination 4, common relays {0, 5, 6, 9, 12, 13, 14}
source 15 -> destination 4, common relays {0, 5, 10, 12, 14}
```

So not only does `5 -> 4` appear in fewer groups than `0 -> 3`, those groups are
also larger. When many relays are available, each relay naturally receives a
smaller share of the traffic. Its structural pressure estimate is:

```text
1/7 + 1/5 = 0.343
```

So even before looking at any runtime randomness, the graph structure says that
some second-hop links are much more likely to become stragglers.

## Using Weights Against the Natural Imbalance

The basic intuition is to avoid treating all candidate relays as equally good.
If one candidate relay would use a naturally hot second-hop link, and another
candidate relay would use a naturally cold second-hop link, we should prefer the
cold one more often.

For example, suppose source `A` needs to reach destination `C`, and it can relay
through either `D1` or `D2`:

```text
Source A
   |
   +---- already has token at Relay D1 ----> Destination C
   |
   +---- already has token at Relay D2 ----> Destination C
```

If the link `D1 -> C` is used by many other source-destination groups, while
`D2 -> C` is rarely useful elsewhere, then `D2 -> C` should receive more of this
traffic. That is exactly what the weights express.

The decision must remain local. At runtime, a GPU should not need a global view
of what all other GPUs are doing in the current batch. The offline optimizer can
look at the whole expander, but the runtime decision for source `A` must be made
using only:

```text
the destination C
the currently available relay set
the precomputed weights owned by source A
```

So the global optimization produces a local table for each source GPU. Each GPU
uses only its own table when it routes tokens.

## Optimizing the Free-Relay Case

We start with the free-relay case because it is the majority of the traffic. For
top-k=8 in the simulator-style sampling, this is about `89.4%` of the non-direct
relay traffic.

In this case, choosing a relay only adds traffic to the second-hop link:

```text
Relay D -> Destination C
```

That makes the problem clean. For every source, destination, and currently
available relay set, we choose probabilities for the relays. The probabilities
for that local choice must sum to one. Across the whole expander, we add up the
expected traffic contributed to every physical second-hop link, and we minimize
the maximum load on any one of those links.

In plain English, the optimizer asks:

```text
What local relay probabilities should each source GPU use so that the worst
physical second-hop link in the entire expander is as small as possible?
```

This is a linear minimax problem. The result is not a global runtime algorithm.
It is a set of local weights. The global part happens offline when the weights
are computed. The runtime part is local. The appendix gives a longer explanation
of the linear problem and its constraints.

For the distinct top-k=8 verifier, before this optimization, the local
least-used-link policy still left a large global second-hop imbalance:

```text
average link load: 466.7 tokens
maximum link load: 780 tokens
maximum / average: 1.67x
```

The optimized free-relay table reduced the maximum second-hop load in this
free-relay model to about `1.11x` the average:

```text
average link load: 466.7 tokens
maximum link load: 517 tokens
maximum / average: 1.108x
```

This number is only for the part of the problem modeled here: second-hop traffic
when the relay decision is free. It showed that the structural imbalance in the
free-relay case can be countered by precomputed local probabilities. It did not
yet mean that the entire hybrid traffic pattern was balanced, because the
residual branch was still handled separately.

## Handling Residual Bandwidth

The free-relay optimization was not the end of the problem. The `1.108x` result
above was for the free-relay second-hop model only. When we ran the entire
traffic with round-robin residual handling, the total second-hop imbalance was
still around `1.3x`. So there was still work to do: the residual branch was
smaller, but it was creating a fixed second-hop skew that the first optimization
did not know about.

The residual case is trickier because choosing the relay binds two links
together:

```text
Source A -> Relay D -> Destination C
```

For a fixed source and destination, choosing relay `D` determines both:

```text
first hop:  Source A -> Relay D
second hop: Relay D  -> Destination C
```

We do not get to choose the first hop and second hop independently.

A simple optimizer could try to balance the second hop in the residual case too.
In practice, that can hurt because it may concentrate the paid first-hop traffic.
The better runtime policy for residual traffic was to use round-robin across the
possible relays. This mostly optimizes the first hop, which is important because
the residual case is exactly the case where we pay the first-hop bandwidth tax.

But round-robin residual routing still creates a second-hop imbalance. The key
difference from the free-relay case is that we no longer want the optimizer to
choose the residual relays. We have already decided that residual relays should
be round-robin. Therefore the second-hop imbalance from the residual branch is
static: it is determined by the topology and by the probability that each
source-destination pair falls into the residual case.

So we compute that expected residual second-hop load first:

```text
for each source A and destination C:
  probability = probability that C is selected and no free relay exists
  for each common relay D between A and C:
    add probability / number of common relays to link D -> C
```

That gives a fixed background load for every second-hop link. Then we solve the
free-relay linear problem again, but the objective now includes this background:

```text
residual background on the link + optimized free-relay traffic on the link
```

In other words, the free-relay weights are chosen to counterbalance the static
second-hop imbalance created by residual round-robin.

This is the important final form of the optimization:

```text
Residual traffic:
  use round-robin locally, protecting the paid first hop

Free-relay traffic:
  use optimized local weights, chosen offline to balance:
    residual second-hop background + free-relay second-hop traffic
```

This worked well because the large free-relay part has enough freedom to
compensate for the smaller residual part.

The residual-background optimization is the step that tells the free-relay
weights about the residual skew.

In the simplified distinct top-k=8 token-count verifier, adding the residual
background produced:

```text
target link load: 466.7 tokens
maximum link load: 512 tokens
maximum / target: 1.097x
```

## What Is Global And What Is Local

The optimization is global. When computing weights, we consider the whole
expander and sum the expected traffic on each physical link across all possible
sources, destinations, and relays. The objective is the worst physical link in
the whole graph.

The runtime decision is local. Each source GPU stores only its own weights. When
it sees a token and a set of available relays, it uses the relevant local weights
to choose the relay. It does not need to communicate with other GPUs or observe
their current queues.

That split is what makes the method practical:

```text
offline:
  global graph-aware optimization

runtime:
  local per-source weighted relay choice
```

## Appendix: The Linear Minimax Problem

This appendix gives the longer mathematical description of the free-relay
optimization.

For each source GPU, non-direct destination GPU, and available relay set, define
a routing probability for each relay in that set. These probabilities are the
unknowns solved by the linear problem.

For every local decision, the probabilities must sum to one:

```text
sum of probabilities over relays in the available relay set = 1
```

Every probability must be non-negative:

```text
probability >= 0
```

For each physical second-hop link, we compute its expected load by summing all
the local decisions that can use that link. A local decision contributes:

```text
probability that this available relay set occurs
times
probability that this relay is chosen
```

The optimizer introduces one extra value: the maximum allowed load on any
physical second-hop link. For every physical second-hop link, we add the
constraint:

```text
expected load on this link <= maximum allowed load
```

Then the optimizer minimizes that maximum allowed load.

For the residual-background version, the only change is in the link-load
constraint. Each link already has a fixed expected residual contribution from
round-robin residual routing. The constraint becomes:

```text
fixed residual load on this link
+ expected free-relay load on this link
<= maximum allowed load
```

The probability constraints do not change. They still describe only the
free-relay choices that the weights control. The residual branch is not another
decision variable in this formulation; it is fixed background load.

This is why the final method can optimize the combined second-hop load while
still preserving round-robin behavior for the residual case.
