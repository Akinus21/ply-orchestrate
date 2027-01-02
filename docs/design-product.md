# Ply — product design: automatic server/worker, capacity tiers

Draft Jan 1, 2027, from Gabriel's voice-call direction in the main chat.
This is the **end state** he wants; the manual phase-2 spike remains only as
proof of the llama.cpp RPC mechanism. Build go given Jan 1, 2027 ("build the
whole thing like you were saying, in the order that you mentioned").

> **Corrected Jan 1 per Gabriel (binding, overrides the text below where
> they conflict):**
> 1. **Orchestrate never holds the model.** It is registry + planner +
>    assignment messenger only — no server-side `llama-server`, no weights
>    on the server. The "reload supervisor around llama-server" framing
>    below is removed.
> 2. **Expand/contract = assignment messages.** Each worker is told which
>    layers of which model to hold; it fetches **only its slice**.
> 3. **One-slice storage rule:** a worker holds exactly one set of layers
>    at a time. **Prefetch of the next tier is removed** — the prefetch
>    paragraph below is struck. A tier change replaces the held slice.
> 4. **Tier changes are extremely deliberate:** upgrade stability window
>    30 min (`PLY_UPGRADE_STABLE_SECS=1800`), minimum dwell 1 h
>    (`PLY_MIN_TIER_DWELL_SECS=3600`), and on worker loss the first
>    response is a same-model re-split after a 10 min grace
>    (`PLY_REPLAN_GRACE_SECS=600`), not a contraction. Full policy in
>    `docs/design-build-v01.md`.

Gabriel's requirements, restated:

1. Two Homebrew packages. Install the server package -> that machine is the
   server, automatically. Install the worker package -> worker, automatically.
   No manual setup steps.
2. The server hosts the registry that workers query, in a regulated way.
3. On install, a worker probes its own capability, registers on the tailnet,
   and registers itself in the server's registry as available. All automatic.
4. Anyone can download the worker, join the network, and more workers =
   bigger ultimate LLM capacity. The server knows the network's total capacity.
5. A tiered list of LLMs. The server automatically expands or contracts the
   served LLM based on the whole network's capacity.

Verdict: it makes sense, and it maps cleanly onto the M1 design — with three
hard implications worked through below (aggregate capacity is not a single
number, expand/contract is a reload not a live resize, and zero-touch has
two specific gaps to close).

## Packaging: two formulas in akinus21/tap

- `ply-orchestrate` — server binary + service definition + tier manifest.
- `ply-agent` — agent binary + service definition. The agent is a supervisor
  sidecar: it probes, registers, heartbeats, and starts/stops the actual
  inference worker (`ggml-rpc-server` in v1, the native Candle agent later)
  when Orchestrate assigns it work. Registry, packages, and protocol do not
  change when the runtime underneath is swapped.
- **Version pinning is part of the product:** ggml RPC breaks across llama.cpp
  versions (spike: b13876, RPC protocol v12.0.0), so the packages pin one
  llama.cpp build and the agent reports its build version at registration.
  Orchestrate refuses mismatched workers. That refusal is part of "regulated."
- Pattern precedent: Flux is already distributed exactly this way
  (akinus21/tap + brew services + tailnet trust).

### Zero-touch gaps (be honest about these two)

1. **Service start.** A Homebrew formula can declare a service, but
   `brew install` alone does not reliably start it; the Flux flow needed
   `brew services start`. Options: (a) accept one command
   (`brew install akinus21/tap/ply-agent && brew services start ply-agent`)
   as "the install", (b) investigate post-install service start in our own
   tap (our tap, our machines — homebrew/core policy does not bind us, but
   the mechanism must be verified, not assumed). Everything *after* service
   start is fully automatic either way.
2. **Finding the server.** A worker with no config must discover Orchestrate.
   Design: the server advertises itself on the tailnet (Tailscale peer
   capability/tag, e.g. `ply-server`). The agent enumerates tailnet peers via
   the local tailscale daemon, finds the advertised server, and connects to
   its registry endpoint. No IP to type, works across LANs, identity comes
   from the tailnet itself. Fallback: a well-known MagicDNS name if Gabriel
   names the server machine predictably.

## Registry (server side)

- SQLite store behind a gRPC registry API (same tonic stack as M1 design).
- Worker record: tailnet node identity (stable node ID + hostname — the
  server resolves the connecting peer through the local tailscale API, so a
  worker cannot claim another node's identity), agent + llama.cpp versions,
  capability profile (below), state, current assignment, last heartbeat.
- States: `probing -> available -> assigned -> draining -> offline`.
- Lease: heartbeat ~15 s, expiry ~45 s. Expiry is how a dead laptop leaves
  the network without telling anyone — capacity recomputes automatically.
- Planned stop is different from death: service stop sends a deregister,
  the worker enters `draining`, and the server plans around its departure
  instead of being surprised by it.

## Capability probing (worker side, on first run and on change)

Static facts alone lie (thermal throttling, shared machines), so the probe
is facts **plus a measurement**:

- Facts: RAM and VRAM free/total, GPU model/class, CPU cores, disk free
  (for the model cache), OS/arch.
- Measurement: a short self-benchmark — decode time for a reference layer
  block at the reference model's hidden size/quant — producing a per-worker
  **layers/sec score** and a per-layer memory cost. Re-probed on service
  start, on hardware change, and periodically (a machine that gets busy
  should report less capacity, not silently slow the pipeline).
- The agent reports an *offer*, not a demand: "I can hold N GB of layers at
  score S." Orchestrate decides the assignment; a worker never assigns itself
  layers. That is the regulated part.

## Aggregate capacity: a snapshot, not a sum

"Total capacity" is computed by Orchestrate as a versioned
**CapacitySnapshot**, recomputed (debounced, a few seconds) on every
join/leave/probe update. It is deliberately not just total GB:

- **Usable memory:** sum over available workers of (free weight memory −
  reserve), where reserve covers KV budget, activations, and fragmentation.
- **Feasibility is per-worker, not just aggregate:** a model tier fits only
  if a placement exists — every stage block must fit whole on one worker,
  including the special first block (embedding) and last block (norm/head).
  Ten 4 GB workers cannot serve a tier whose smallest sane stage is 6 GB.
- **Predicted speed:** pipeline throughput is governed by the *slowest*
  stage plus hop latency, so the snapshot carries a predicted decode tok/s
  for each tier under the best placement, not just a fit/no-fit bit.
- A tier qualifies only if it fits **and** predicted tok/s clears a floor
  in the manifest (a 70B at 0.5 tok/s is capacity on paper only).

## Tiered model list

A manifest shipped with the server package (and editable by the owner):
ordered tiers, each entry carrying everything placement needs.

```yaml
tiers:
  - id: qwen-0.5b
    model: Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
    weights_gb: 0.47        # total, all stages
    layers: 24
    min_aggregate_gb: 1
    min_worker_gb: 0.5
    min_tok_s: 8
    kv_gb_per_1k_ctx: ...
  - id: llama-8b
    model: ...-8B-GGUF:Q4_K_M
    weights_gb: ~4.9
    layers: 32
    ...
  - id: llama-70b
    model: ...-70B-GGUF:Q4_K_M
    weights_gb: ~40
    layers: 80
    ...
```

Candidate ladder (sizes to be verified at build time, not trusted from
memory): 0.5B -> 1B -> 3B -> 8B -> 14B -> 32B -> 70B, all Q4_K_M GGUF,
Llama/Qwen architecture only while the runtime supports only those.
MoE models are excluded until the runtime handles expert layers; their
"active vs total" memory math breaks the simple per-layer model above.

Selection rule: serve the **highest tier that qualifies with headroom**
(e.g. fits at <= 85% of usable capacity). Headroom is not waste — it is
what absorbs a worker leaving without an instant downgrade.

## Expand / contract: what it mechanically is

The hard truth first: **there is no live resize.** In llama.cpp RPC the
split (`--rpc` list, `-ngl`) is fixed at `llama-server` launch. In the
native Candle design it is the same — layer assignment is a load-time fact,
weights must be resident, and KV cache is per-layer state tied to that
assignment. Any membership change that changes the served tier means:

1. **Re-plan:** compute the new placement from the new CapacitySnapshot.
2. **Prepare:** every assigned worker fetches its slice of the new model
   from the model source named in its assignment message (under the
   one-slice rule it holds no other model's weights, so a tier change
   always costs this download for the changed slices). Downloading a
   40 GB tier's slices over home internet is the dominant cost; this is
   why tier changes are gated by the stability window and dwell below.
3. **Drain:** in-flight requests finish on the old pipeline up to a drain
   timeout; anything past it ends with a retryable error. KV cache does not
   migrate in v1 (Petals-style replay/rebuild is the later answer).
4. **Switch:** stop the old pipeline, start the new one, router flips.
   Clients address a stable virtual model name (`ply-auto`); the actual
   model behind it is reported in metadata, so a swap does not break
   client configs.

Ways to make that cost acceptable:

- ~~**Prefetch:** workers cache weights on disk for the *next tier up*~~
  **Removed by the Jan 1 correction:** the one-slice rule forbids holding
  anything but the current assignment. Expand costs a slice download;
  that is exactly why the hysteresis below is strong.
- **Asymmetric hysteresis:** upgrade only when the higher tier has
  qualified continuously for a stability window (default 30 minutes,
  plus a 1 h minimum dwell between tier changes) — a laptop joining for
  two minutes must not trigger a change. On worker loss, re-split the
  same model across survivors first (after a 10 min grace); downgrade
  only when the current tier cannot be placed at all. Without this, lid
  open/close churn would thrash the served model constantly.
- **Epochs, not reactions:** membership changes accumulate and are applied
  at a re-plan epoch (debounced, and preferentially when the pipeline is
  idle or between requests), not one restart per join event.

With the native runtime later, drain improves (cleaner sequence teardown,
eventually KV replay), but steps 1–4 stay. Anyone promising live resizing
is hiding a restart somewhere.

### What extra capacity does when it does not cross a tier

Nothing is wasted: spare workers are (a) hot standbys that make a stage
death recoverable by re-plan instead of downgrade, (b) prefetch holders
for the next tier, and (c) candidates for a second replica pipeline for
throughput — in that priority order. Model size first, per Gabriel's
concept; replicas are a policy option, not the default.

## Trust / who "anyone" is

- **v1: anyone on the tailnet.** Tailnet membership is the gate and the
  identity. That covers Gabriel's machines and invited friends' machines,
  and it is a real boundary, not a placeholder.
- A public, no-tailnet volunteer pool is a later, separate decision:
  enrollment approval in the registry, activation-privacy exposure
  (activations can leak prompt content), and bad-result verification all
  arrive with it. The registry API is designed so enrollment approval can
  be switched on without a protocol change (server may hold a worker in
  `probing` pending owner approval).

## How this reorders the work

1. Phase-2 spike (manual, two machines) — unchanged, proves the RPC
   mechanism and gives real two-machine numbers.
2. `ply-agent` sidecar over ggml-rpc-server: probe, register, heartbeat,
   start/stop on assignment. Orchestrate: registry + capacity snapshot +
   tier manifest + planner that sends assignment messages. Orchestrate
   never runs an inference server itself (Jan 1 correction).
3. Homebrew formulas + service definitions; discovery via tailnet.
4. Native Candle agent replaces the RPC runtime underneath the same
   packages and registry (the original M1 runtime plan, now sequenced
   after a working product instead of before it).

## Open, needing Gabriel's call (at build go, not now)

- A: One-command install (`brew install` + `brew services start`) vs
  spending effort on true zero-command service start from the tap.
- B: Tier ladder contents and the tok/s floor per tier.
- C: Stability window for upgrades (suggested: 5 min) and drain timeout.
- D: Is `ply-auto` (server swaps model under a stable name) the right
  client contract, or should clients see the tier name change?

## Good-neighbor governor (binding principle, Gabriel, Jan 2, 2027)

Ply is crowdsourced onto other people's machines — hundreds or
thousands of volunteers. The agent is a guest on their hardware and
must never dominate it. This is a product principle, not a tuning
knob:

- The capacity offer is HEADROOM ONLY: what the GPU has free (VRAM and
  compute) after what the owner is already using, minus a standing
  reserve for the owner (max(2 GB, 25% of total VRAM)). Never the
  card's total. A card in active owner use (utilisation >= 50% at
  probe time) is offered as zero: Ply does not pile onto a busy GPU.
- At runtime the agent YIELDS: if the owner's own load rises — a game
  launches, design work starts, another compute process appears, the
  card runs hot — the agent pauses its stage rather than competing,
  and resumes only when headroom has clearly returned (hysteresis, no
  flapping). The registry therefore sees offer = available, not
  theoretical, and a worker's state can be `yielding`.
- This subsumes the Bloom thermal constraint (Jan 2, 2027): sustained
  maximum load is out on principle everywhere, not just on one old
  gaming PC. Temperature is a yield trigger on every machine.

Implementation lands in ply-agent 0.3.0 (offer math + utilisation /
temperature / external-process sampling in the heartbeat probe, and a
SIGSTOP/SIGCONT pause-resume governor around the supervised
ggml-rpc-server). CPU-only machines are unaffected.

## Continuous headroom reporting, damped planning (Gabriel, Jan 2, 2027)

The governor and the capacity system are one mechanism, not two:

- Headroom is the capacity signal. Because an agent's offer is only
  what its machine has free right now, and that changes as the owner
  uses the machine, registration is not a one-time figure. Every
  agent reports its current available capacity on every heartbeat
  (GPU free VRAM / utilisation / temperature, available RAM, the
  recomputed offer, busy/yielding state), and the server's capacity
  snapshot is the live aggregate of those reports. The pool's total
  capacity is a fluctuating number by design.
- Planning stays deliberate. The continuous stream feeds the Jan 1
  damped planner unchanged: upgrades need a sustained stability
  window (30 min default), tier changes respect a minimum dwell
  (1 h), a shrinking worker first triggers a re-split of the SAME
  model across the survivors after a grace period (10 min), and a
  tier contraction happens only when the current model cannot be
  placed at all. Reported constantly, acted on slowly.
- Reporting must itself be a good neighbor: the expensive parts of
  the probe (CPU benchmark, hardware identity) are measured once and
  cached; only the cheap dynamic headroom fields refresh per
  heartbeat.

Status: v0.1 already implements the loop (heartbeat carries a fresh
probe; the server replaces the stored probe and re-plans on every
heartbeat, and /capacity exposes the live snapshot). ply-agent
0.3.0 adds the governor sampling (utilisation, temperature, external
processes), the headroom offer math, and the static/dynamic probe
split.
