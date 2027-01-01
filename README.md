# Ply Orchestrate

The server half of **Ply**: a coordinator that splits one large language model across a pool of machines on the internet and orchestrates each request through them.

A model too big for any single machine is cut into consecutive layer blocks (plies). Each registered machine runs a [Ply Agent](https://github.com/Akinus21/ply-agent) responsible for one block, sized to what that machine can actually hold and compute. Orchestrate keeps the registry, plans the pipeline for each model, routes tokens through the stages in order, and deals with machines that arrive, leave, or die mid-request.

## Why pipeline parallelism

It is the one distribution strategy that tolerates internet latency:

- **Tensor parallelism** needs an all-reduce inside every layer. Dead on WAN latency.
- **Pipeline parallelism** (this design) passes one activation vector per stage boundary per token. Kilobytes per hop, so bandwidth is a non-issue. The cost is additive latency per hop, which is the right trade for running a huge model across a volunteer pool, and throughput recovers by keeping several sequences in flight at different stages.

## Status

**v0.1 built, Jan 1, 2027.** The registry, capacity planner and
assignment messenger run end to end (see
[docs/e2e-test-v01.md](docs/e2e-test-v01.md) and
[docs/build-report-v01.md](docs/build-report-v01.md)). Design:
[docs/design-build-v01.md](docs/design-build-v01.md) (build spec),
[docs/design-product.md](docs/design-product.md) (product design, as
corrected Jan 1).

What v0.1 does:

- Workers register with a capability probe and heartbeat on a lease
  (45 s); the server keeps a live registry and a capacity snapshot.
- A tier manifest (`tiers.json`, 0.5B → 70B, Q4_K_M GGUF) is embedded;
  the planner picks the highest tier that fits with headroom **and**
  clears a predicted-speed floor, and assigns layer ranges to workers
  proportional to their offer. The plan is delivered to each worker as
  an **assignment message** (model + source URL + its layer range).
- **This server never holds the model.** It coordinates only.
- Tier changes are deliberate: upgrades need a 30 min continuous
  stability window plus a 1 h minimum dwell; a worker loss first
  triggers a same-model re-split after a 10 min grace, and contraction
  happens only when the current tier cannot be placed at all. All
  timers are env-tunable (`PLY_UPGRADE_STABLE_SECS`,
  `PLY_MIN_TIER_DWELL_SECS`, `PLY_REPLAN_GRACE_SECS`, `PLY_LEASE_SECS`).

Install:

```bash
brew install akinus21/tap/ply-orchestrate
brew services start ply-orchestrate
```

Config is env only: `PLY_PORT` (7950), `PLY_STATE_DIR`
(`~/.local/share/ply-orchestrate`, holds `workers.json`, `plan.json`,
`events.log`), `PLY_TIERS` (alternate manifest), `PLY_TOKEN` (optional
shared registration token).

API: `GET /health`, `POST /register`, `POST /heartbeat`,
`POST /deregister`, `GET /workers`, `GET /capacity`, `GET /plan`,
`GET /v1/models` (the stable client name is `ply-auto`).

Current limits: registry transport is HTTP/1.1 JSON (the gRPC design in
docs/design-m1.md is a later step; the JSON shapes are the contract);
the worker runtime underneath is llama.cpp RPC pinned at b13876,
tailnet/LAN only (RPC has no auth); release assets are Linux x86_64 +
aarch64.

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
