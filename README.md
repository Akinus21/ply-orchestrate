# Ply Orchestrate

The server half of **Ply**: a coordinator that splits one large language model across a pool of machines on the internet and orchestrates each request through them.

A model too big for any single machine is cut into consecutive layer blocks (plies). Each registered machine runs a [Ply Agent](https://github.com/Akinus21/ply-agent) responsible for one block, sized to what that machine can actually hold and compute. Orchestrate keeps the registry, plans the pipeline for each model, routes tokens through the stages in order, and deals with machines that arrive, leave, or die mid-request.

## Why pipeline parallelism

It is the one distribution strategy that tolerates internet latency:

- **Tensor parallelism** needs an all-reduce inside every layer. Dead on WAN latency.
- **Pipeline parallelism** (this design) passes one activation vector per stage boundary per token. Kilobytes per hop, so bandwidth is a non-issue. The cost is additive latency per hop, which is the right trade for running a huge model across a volunteer pool, and throughput recovers by keeping several sequences in flight at different stages.

## Status

Concept stage, Dec 31, 2026. Design notes live in [docs/concept.md](docs/concept.md). Nothing here runs yet.

## Prior art to study before designing

- **Petals** — the closest existing system: volunteer machines serving BLOOM layer blocks over the internet, DHT discovery, fault tolerance when a stage drops mid-generation.
- **exo** — same idea across local devices.
- **Prima.cpp**, **Distributed Llama**, **Parallax** (Gradient) — other splits worth reading.

## Hard problems (the design lives or dies on these)

1. Partitioning layers across unequal machines (VRAM, compute, bandwidth, reliability).
2. A stage dying mid-generation: reroute, recompute, or fail the request cleanly.
3. KV cache ownership and what happens to it when the pipeline changes shape.
4. Trust: intermediate activations can leak information about the prompt. A pool of strangers is a different threat model from a pool of your own machines.
5. Scheduling: matching a request to a pipeline that has the right model already loaded.

## Layout (planned)

- Agent registry and capability store
- Pipeline planner: model manifest to layer-block assignment
- Request router and per-request state
- Health and eviction

Rust, per house convention.
