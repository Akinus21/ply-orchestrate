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
`events.log`, `keys.json`), `PLY_TIERS` (alternate manifest),
`PLY_TOKEN` (optional shared token for the registry/control plane
only — it does not authenticate the `/v1` API), `PLY_DRIVER_URL`
(the OpenAI gateway's serving pipeline endpoint, below) and
`PLY_DRIVER_ADDR` (where the built-in stage driver listens,
default `127.0.0.1:7951`), `PLY_TLS_PLATFORM_ROOTS` (verify the
tokenizer download against the system root store instead of
WebPKI roots — for networks whose TLS is intercepted by a proxy
CA the machine itself trusts).

API: `GET /health`, `POST /register`, `POST /heartbeat`,
`POST /deregister`, `GET /workers`, `GET /capacity`, `GET /plan`,
plus the OpenAI-compatible gateway below.

## OpenAI gateway

Orchestrate exposes an OpenAI-compatible API so off-the-shelf tools
can point at the pool:

- `GET /v1/models` — the model list is the plan: one entry whose
  `id` is the tier the pool is currently serving (empty list when
  no tier is serving).
- `POST /v1/chat/completions`, `POST /v1/completions` — proxied,
  streaming (SSE passes through chunk-by-chunk), to the serving
  pipeline endpoint named by `PLY_DRIVER_URL`. When no tier is
  serving, no endpoint is configured, or the endpoint is
  unreachable, the answer is a `503` with an OpenAI-style
  `{"error": {...}}` body naming the cause.

**Auth is per-consumer API keys, OpenAI-style** — separate from the
registry token. Clients send `Authorization: Bearer <key>`. Keys
are managed with CLI subcommands against the state dir:

```bash
ply-orchestrate keys create <name>   # prints the key ONCE; store it then
ply-orchestrate keys list            # id, name, created, revoked, requests, last used
ply-orchestrate keys revoke <id>
```

Keys look like `ply-` + 48 hex chars. `keys.json` in the state dir
stores **SHA-256 hashes only**, plus per-key attribution
(`request_count`, `last_used_at`). The running server reloads
`keys.json` when the file changes, so create/revoke work against a
live server with no restart and no IPC. Usage counts are updated
in memory on every authenticated `/v1` request and flushed to disk
at most every ~10 s — a crash may lose a few counts rather than
paying an fsync per request. Missing, unknown, and revoked keys
all get the same `401 {"error":{"message":"invalid api
key","type":"invalid_request_error","code":"invalid_api_key"}}`.
The planes are separate credentials: `PLY_TOKEN` never
authenticates `/v1`, and an API key never authenticates registry
routes. Where the server is exposed through a tunnel, the tunnel
provides transport only — the API-key check at this endpoint is
the access control for the API.

**Serving shape.** The gateway itself holds no weights and no
model file: it authenticates the key, answers `/v1/models` from
the plan, and proxies completion bytes. Since 0.4.0 the serving
pipeline endpoint is built in: the **stage driver** runs in this
same process on `PLY_DRIVER_ADDR` (default `127.0.0.1:7951`), so
the standard deployment sets `PLY_DRIVER_URL=http://127.0.0.1:7951`
and the gateway proxies to it. The driver executes each request
by driving the plan's stages — stage 0 embeds, each stage runs
only its own layers over HTTP, the last stage samples — and
streams the result back in the OpenAI protocol, SSE chunk by
chunk when the client asks for streaming. It holds **no weights
and no model file**: the only model-adjacent artifact it keeps is
the tier's `tokenizer.json`, which is **vocabulary data** (token
strings and merge rules), downloaded once from the tier's
`tokenizer_url` in the manifest and cached under
`<state dir>/tokenizers/`. Tokenization is not the model; the
model itself exists only as per-stage slices on the workers (see
[docs/design-product.md](docs/design-product.md), "Revised serving
design"). No machine ever holds the whole model file.

Assignments carry `runtime: "native"` when the tier is marked
`"native": true` in the manifest (qwen-0.5b today — the native
runtime implements the qwen2 architecture) **and** the worker's
agent reports version >= 0.4.0; native agents range-fetch only
their own slice and serve their stage in-process. Everyone else
keeps the ggml-rpc path. Generation in the native runtime is
greedy (the stages sample argmax); sampling parameters are
accepted for compatibility but do not change the output yet.

Current limits: registry transport is HTTP/1.1 JSON (the gRPC design in
docs/design-m1.md is a later step; the JSON shapes are the contract);
the native per-stage runtime covers the qwen2 architecture (other
tiers still ride llama.cpp RPC pinned at b13876, tailnet/LAN only —
RPC has no auth); release assets are Linux x86_64 + aarch64.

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
