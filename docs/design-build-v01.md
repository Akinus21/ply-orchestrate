# Ply v0.1 — build spec

Jan 1, 2027. Implements `design-product.md` as corrected by Gabriel the same
day (see "Binding invariants" below — they override the earlier drafts).
Scope: `ply-orchestrate` (server) + `ply-agent` (worker), Rust, two repos.

## Binding invariants (Gabriel, Jan 1 — override all earlier drafts)

1. **Orchestrate never holds the model.** It is registry + planner +
   assignment messenger only. No model weights on the server, no
   `llama-server` on the server loading a whole model and farming out ops.
   Client requests in the end design route to stage workers; the server
   never sits in the data path.
2. **Expand/contract = assignment messages.** A plan change is delivered to
   each worker as an assignment: *which layers of which model to hold now*.
   The worker fetches **only its slice** of that model (see Assignment
   shape: model id + source URL + layer range; slice fetch is by
   range-request against the model file or pre-split per-range slice
   files — the manifest carries the source URL, the assignment carries
   the byte/layer range).
3. **One-slice storage rule (hard).** A worker holds exactly ONE set of
   layers at a time — its current assignment. No caching of other layers,
   other models, or the next tier. A tier change **replaces** the held
   slice; it never accumulates. (This kills the prefetch idea from the
   original product draft; that doc is corrected with a note.)
   Agent implementation: a single `slice/` directory in the agent state
   dir; on assignment change the old slice is deleted and replaced.
   The agent downloads nothing except its currently assigned slice.
4. **Tier changes are expensive and extremely deliberate.** Every worker
   must download a new slice on a tier change, so the policy is:
   - Upgrade only after the higher tier has qualified **continuously**
     for `PLY_UPGRADE_STABLE_SECS` (default **1800** s / 30 min).
   - Minimum dwell between tier changes: `PLY_MIN_TIER_DWELL_SECS`
     (default **3600** s / 1 h). During dwell, no tier change at all —
     except when the current tier is completely infeasible (no placement
     exists on the surviving workers).
   - A worker joining does **not** by itself trigger a model change.
     Joins/leaves update the capacity snapshot and are recorded; the
     candidate tier is recorded as *pending*; the policy above decides.
   - On worker **loss**, first response is a **re-split of the same
     model** across survivors (same tier, new layer ranges), and only
     after a grace period `PLY_REPLAN_GRACE_SECS` (default **600** s)
     in case the worker returns. Contract to a lower tier only if the
     same model cannot be placed on the survivors after that grace.

## v0.1 simplifications (deliberate, documented)

- **Transport is plain HTTP/1.1 JSON over std `TcpListener`/`TcpStream`**,
  thread per connection, hand-rolled minimal HTTP on the agent side.
  Deps in both crates: `serde` + `serde_json` + `libc` only. No
  tokio/axum/tonic. Rationale: v0.1 registry traffic is tiny (register,
  15 s heartbeats); the JSON shapes below are the protocol contract and
  stay stable when the gRPC/tonic transport from `design-m1.md` lands.
- **Runtime under the agent is llama.cpp RPC (pinned b13876)** as in the
  spike: on assignment, the agent supervises a local `ggml-rpc-server`
  child. Slice *download* by range is designed (above) but not yet
  implemented in v0.1: the agent records its one slice (manifest of the
  assignment) in `slice/current.json`, and `ggml-rpc-server` loads
  weights through llama.cpp's own mechanism. The one-slice rule is
  enforced for everything the agent itself stores. Native slice fetch
  arrives with the native runtime.
- Server state is JSON files, not SQLite: `workers.json`, `plan.json`,
  append-only `events.log` under the state dir.
- In-flight request draining on a plan switch is llama-server's concern
  in the RPC runtime world; v0.1 plan switches change assignments only
  and say so honestly — no request router exists yet (invariant 1).

## Config (env only, no config files)

Server (`ply-orchestrate`):

| Env | Default | Meaning |
|---|---|---|
| `PLY_PORT` | 7950 | registry listen port (0.0.0.0) |
| `PLY_STATE_DIR` | `~/.local/share/ply-orchestrate` | workers.json / plan.json / events.log |
| `PLY_TIERS` | embedded `tiers.json` | path to an alternate tier manifest |
| `PLY_UPGRADE_STABLE_SECS` | 1800 | continuous-qualification window before an upgrade |
| `PLY_MIN_TIER_DWELL_SECS` | 3600 | minimum time between tier changes (infeasibility excepted) |
| `PLY_REPLAN_GRACE_SECS` | 600 | wait after a loss before re-split / contraction |
| `PLY_LEASE_SECS` | 45 | heartbeat lease; expired workers leave the snapshot |
| `PLY_TOKEN` | unset | if set, register/heartbeat/deregister require header `x-ply-token` |

Agent (`ply-agent`):

| Env | Default | Meaning |
|---|---|---|
| `PLY_SERVER` | discovery | registry base URL override |
| `PLY_STATE_DIR` | `~/.local/share/ply-agent` | install_id + `slice/` |
| `PLY_HEARTBEAT_SECS` | 15 | heartbeat interval |
| `PLY_OFFER_GB` | probe | test/simulation override of the probe's offer |
| `PLY_BENCH_GFLOPS` | probe | test/simulation override of the benchmark score |
| `PLY_NAME` | hostname | display name |
| `PLY_RPC_SERVER_BIN` | search | path to `ggml-rpc-server` |
| `PLY_RPC_PORT` | 50052 | port the supervised `ggml-rpc-server` binds |
| `PLY_TOKEN` | unset | sent as `x-ply-token` when set |

Both binaries: `--version` prints `<name> <version>` and exits 0.

## Registry API (HTTP/1.1, JSON bodies, `Connection: close`)

- `GET /health` → `{"ok":true,"version":"0.1.0"}`
- `POST /register` — body: `{"worker_id","name","peer_hint"?,"probe":{...}}`
  → `{"worker_id","assignment": <stage|null>}`. Re-registering an existing
  id refreshes it.
- `POST /heartbeat` — body: `{"worker_id","probe":{...},"runtime_status":"..."}`
  → `{"worker_id","assignment": <stage|null>}`. Unknown worker → **404**
  `{"error":"unknown_worker"}`; the agent must re-register (and does).
- `POST /deregister` — body: `{"worker_id"}` → `{"ok":true}`. The record
  is dropped immediately (chosen over a timed draining record: the
  re-split grace timer, not the worker record, is what protects the
  plan); the departure is logged and re-planning follows policy.
- `GET /workers` → `{"workers":[<worker>, ...]}` — live workers only
  (lease pruning runs on every API call and on a 5 s background tick).
- `GET /capacity` → capacity snapshot (below).
- `GET /plan` → `{"plan": <plan|null-fields>, "pending": <pending|null>,
  "policy": {...}}` — pending records the current candidate tier, since
  when, and why it has not been applied (stability window / dwell /
  re-split grace). This is what "a join does not by itself change the
  model" looks like from outside.
- `GET /v1/models` → OpenAI-ish list: `ply-auto` (the stable client
  name) plus an entry for the current tier's model id with the tier and
  predicted tok/s in metadata. No tier → only `ply-auto`, tier null.

### Worker record

```json
{
  "worker_id": "fedora-1a2b3c4d",       // agent-supplied: hostname + install id
  "name": "fedora",
  "peer_ip": "100.109.167.13",          // from the TCP connection, not claimed
  "state": "available|assigned",        // assigned iff it holds a stage in the plan
  "probe": { ... },                     // latest probe, verbatim
  "runtime_status": "rpc-running:1234|rpc-missing|unassigned",
  "registered_at": 1767225600,
  "last_seen": 1767225615
}
```

States in v0.1 are `available` / `assigned`; `draining` from the product
doc collapses into immediate drop on deregister (above), and `offline`
is lease expiry (record pruned). Lease: `now - last_seen >
PLY_LEASE_SECS` → pruned on the next tick/call.

### Probe (agent → server, in register + every heartbeat)

```json
{
  "hostname": "fedora", "os": "linux", "arch": "x86_64",
  "kernel": "7.3.6-1.surface.fc44.x86_64",
  "cpu_model": "12th Gen Intel(R) Core(TM) i5-1235U", "cores": 10,
  "ram_total_gb": 7.6, "ram_avail_gb": 1.3,
  "gpu": {"name": "...", "vram_total_gb": 0.0, "vram_free_gb": 0.0} | null,
  "disk_free_gb": 62.0,
  "benchmark_gflops": 12.34,
  "offer_gb": 0.78,
  "llama_cpp_tag": "b13876",
  "agent_version": "0.1.0"
}
```

Probe facts: hostname/kernel from `/proc/sys/kernel/*`, CPU model from
`/proc/cpuinfo`, RAM from `/proc/meminfo`, GPU via `nvidia-smi` when it
succeeds (else `null` — honest v0.1), disk via `df -k .`.
Benchmark: f32 512×512 multiply-accumulate loop, ~300 ms after warmup;
score = measured GFLOP/s. **Offer:** GPU present → VRAM free × 0.9;
else RAM available × 0.6. Env overrides exist for tests/simulation.

### Capacity snapshot

```json
{
  "usable_gb": 50.4,          // sum of offer_gb over live workers
  "max_worker_gb": 48.0,      // largest single offer (per-worker feasibility)
  "total_score": 25.1,        // sum of benchmark_gflops
  "worker_count": 2,
  "tiers": [{"tier_id": "llama-1b", "qualifies": true, "predicted_tok_s": 7.4}, ...]
}
```

### Tier manifest

`tiers.json` at the ply-orchestrate repo root, embedded with
`include_str!`, overridable via `PLY_TIERS`. Per tier: `id`, `model`
(HF id), `source_url` (GGUF file URL the slices are fetched from),
`weights_gb` (approximate, Q4_K_M), `layers`, `hidden`, `min_worker_gb`,
`min_tok_s`, `kv_gb_per_1k_ctx` (estimate). Ladder: qwen-0.5b, llama-1b,
llama-3b, llama-8b, qwen-14b, qwen-32b, llama-70b.

### Qualification + predicted speed

A tier qualifies iff a placement exists (planner, below) **and**
`weights_gb <= 0.85 * usable_gb` **and** `min_worker_gb <=
max_worker_gb` **and** `predicted_tok_s >= min_tok_s`.

Predicted tok/s (v1 estimate, documented as such):

```
per_token_s = layers / total_score * (hidden/2048)^2 * REF
            + (stages - 1) * 0.005
predicted_tok_s = 1 / per_token_s        (0 if total_score == 0)
```

Calibration: REF is set so a single worker with this VM's probe score
predicts the spike's measured baseline for qwen-0.5b (llama-bench tg64
**13.09 t/s**, 24 layers, hidden 896): REF = score_vm × (1/13.09) /
(24 × (896/2048)^2) ≈ score_vm × 0.01663. The VM probe score and the
resulting REF are recorded in the build report.

### Planner

Pick the highest qualifying tier. Layer ranges are assigned to live
workers proportional to `offer_gb`, with an iterative cap: a worker's
slice (`weights_gb × layers_i / tier_layers`) may not exceed its
`offer_gb`; violators are capped at `floor(offer_gb / per_layer_gb)`
layers and the remainder is redistributed among the rest, up to N
passes. If total assignable layers < tier layers, the tier does not
qualify. Workers receiving 0 layers are not stages. First stage gets
`is_first` (embedding), last gets `is_last` (norm/head).

Plan:

```json
{
  "tier_id": "llama-1b", "model": "...", "source_url": "...",
  "predicted_tok_s": 7.4,
  "stages": [{"worker_id": "...", "layer_start": 0, "layer_end": 3,
              "slice_gb": 0.2, "is_first": true, "is_last": false}],
  "created_at": 1767225600, "reason": "upgrade: stable candidate llama-1b"
}
```

On every plan change: write `plan.json`, append one JSON line to
`events.log` (`{ts, event, from_tier, to_tier, reason}`), log to stdout.

### Assignment (the per-worker view of a plan stage)

What register/heartbeat return to a worker in the plan — this is the
expand/contract mechanism itself (invariant 2):

```json
{
  "tier_id": "llama-1b", "model": "bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
  "source_url": "https://huggingface.co/.../llama-3.2-1b-instruct-q4_k_m.gguf",
  "layer_start": 0, "layer_end": 3, "layers_total": 16,
  "slice_gb": 0.2, "is_first": true, "is_last": false
}
```

### Tier-change state machine

Recompute runs on every register/heartbeat/deregister, every prune, and
a 5 s background tick. Let `candidate` = highest qualifying tier +
placement on the live set, `current` = the served plan.

- **No current plan** → apply candidate immediately (initial placement
  is not a "tier change"; dwell does not block first service).
- **candidate == current tier, current placement still feasible**
  (every stage worker live, slices within offers) → keep plan as-is.
  Membership churn alone changes nothing.
- **candidate == current tier, placement infeasible** (a stage worker
  was lost) → record pending re-split; after `PLY_REPLAN_GRACE_SECS`
  of continuous infeasibility, apply the new placement for the **same
  tier** (reason `resplit: worker lost`). If the same tier cannot be
  placed at all after grace → contract (below).
- **candidate > current** → record pending candidate with its first-seen
  time (reset if the candidate changes). Apply only when it has stayed
  higher continuously for `PLY_UPGRADE_STABLE_SECS` **and** at least
  `PLY_MIN_TIER_DWELL_SECS` have passed since the last tier change
  (reason `upgrade: stable candidate <tier>`).
- **candidate < current** → happens only when the current tier no
  longer qualifies. If a placement for the current tier still exists
  (e.g. only the tok/s floor dipped), keep serving it — do not thrash.
  If **no placement exists** for the current tier: after the re-split
  grace, contract to candidate (or to a null plan if nothing qualifies)
  — this is the dwell exception, because the current tier is
  completely infeasible (reason `contract: current tier infeasible`).

## Discovery (agent)

1. `PLY_SERVER` env, if set.
2. `tailscale status --json`: first peer with a tag `tag:ply-server`,
   else first peer whose HostName contains `ply` → `http://<first
   TailscaleIP>:7950`.
3. `http://127.0.0.1:7950`.

If the server is unreachable at register time, the agent retries every
10 s forever with a log line — a worker installed before the server
exists still joins later with zero touches.

## Agent daemon behaviour

Register, then heartbeat every `PLY_HEARTBEAT_SECS` with a fresh probe.
On each response, compare the assignment with what is running:

- Assignment names a stage and `ggml-rpc-server` is available
  (`PLY_RPC_SERVER_BIN`, else PATH, else the spike build path) → ensure
  a child `ggml-rpc-server -H 0.0.0.0 -p <PLY_RPC_PORT>` is running;
  `runtime_status = "rpc-running:<pid>"`. Binary unavailable →
  `"rpc-missing"` (reported honestly, never faked).
- Assignment gone or tier/range changed → kill the child, replace the
  one slice (`slice/` holds only the current assignment's manifest).
- No assignment → `"unassigned"`, no child.

SIGTERM/SIGINT (via libc signal flag): kill the child, deregister,
exit 0.

## Build report

Per-stage results, e2e evidence, CI/release status, and the
not-yet-proven list live in `docs/build-report-v01.md`.
