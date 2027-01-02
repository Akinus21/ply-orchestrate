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

Ply is crowdsourced onto other people's machines \u2014 hundreds or
thousands of volunteers. The agent is a guest on their hardware and
must never dominate it: no inference may max out a volunteer's card
while the owner is doing graphic-design schoolwork or playing a
game. This is a product principle, not a tuning knob.

### Fixed percentage cap (the capacity model, Gabriel, Jan 2, 2027)

The agent may use no more than a fixed percentage of the machine
(`PLY_CAP_PCT`, default 10 \u2014 Gabriel's example figure, configurable,
not a locked constant). That capped share of total VRAM (or of total
RAM on CPU-only machines) is the machine's offer, and it determines
how many layers the machine can hold. The offer is computed once at
registration (bounded by what is actually free at join time) and is
then STABLE: pool capacity changes when machines join or leave, not
minute to minute, and tier planning works off a mostly static pool
with the Jan 1 hysteresis (stability window, minimum dwell, re-split
before contract) unchanged.

Why not dynamic headroom: an earlier draft of this section (same
day) derived the offer from moment-to-moment free VRAM. Gabriel
rejected it \u2014 at hundreds or thousands of volunteers, continuous
re-measurement means continuous capacity churn and constant slice
downloading and shifting, which he doubts is doable at that scale.
Stability is the feature: a volunteer machine contributes a small,
fixed, predictable slice.

Mechanism note, stated honestly: the cap governs the memory share /
layer count Ply claims, which is what the agent actually controls;
a stage holding cap% of the layers does roughly cap% of the model's
work. No consumer GPU API enforces an instantaneous SM-utilisation
percentage, so momentary contention is not the cap's job \u2014 it is
the yield governor's.

### Yield governor (runtime safety valve)

If the owner's own load rises \u2014 a game launches, design work
starts, another compute process appears on the card, utilisation
sustains high, the card runs hot \u2014 the agent pauses its stage
(SIGSTOP, not kill; the assignment and process survive) rather than
competing, reports `yielding`, and resumes (SIGCONT) only after
headroom has clearly returned (hysteresis, no flapping). With a
small fixed share, yields should be rare. Temperature is a yield
trigger on every machine, which subsumes the Bloom thermal
constraint (Jan 2, 2027): sustained maximum load is out on
principle everywhere, not just on one old gaming PC.

### Reporting

Heartbeats reduce to liveness plus the stable offer plus runtime
state (running / yielding / unassigned). The expensive probe parts
(CPU benchmark, hardware identity) are measured once; per-heartbeat
GPU sampling (utilisation, temperature, external compute processes)
feeds only the yield governor, never the offer. The server is
unchanged: it already stores each heartbeat's probe and re-plans on
every heartbeat \u2014 with stable offers, that loop simply sees a
mostly static pool.

Implementation lands in ply-agent 0.3.0 (fixed-cap offer, yield
sampling + SIGSTOP/SIGCONT governor, static/dynamic probe split).

## The bottom rung is unconditional (Gabriel, Jan 2, 2027)

The smallest tier (qwen-0.5b) is the pool's unconditional fallback.
It carries no effective speed gate: while at least one worker is
live and a placement fits, the pool always serves the smallest
tier. A pool too slow for every floor does not serve nothing — it
serves the smallest tier slowly. Speed floors keep their job for
every tier above the bottom: they choose how far up the ladder the
pool can climb, and they can never gate the bottom rung out of
existence.

His reasoning, in substance: the smallest tier should be able to
run no matter what. A live pool that serves nothing is the one
state that must not exist.

Implemented structurally in ply-orchestrate 0.2.0, not as manifest
data: the tier with the smallest weights is exempt from
`min_tok_s` in qualification (placement — aggregate fit and
per-worker minimum — is still required), its manifest floor is
0.0, and the exemption survives a manifest edit that raises the
floor again. Verified live: a worker benchmarking 0.5 GFLOPS
(predicted 0.56 tok/s, far under the old 5.0 floor) is assigned
qwen-0.5b immediately, with every higher tier correctly gated.

## Initial placement settles (ply-orchestrate 0.2.1, Jan 2, 2027)

The anti-churn rule (a join never re-splits an existing plan) has
one sharp edge: the FIRST placement. Without a guard, the first
worker to register wins a single-stage plan, and every worker that
joins seconds later is frozen out of it — a pool that starts
together must place together. So while the pool has no plan at
all, the initial placement waits out a settle window
(`PLY_INITIAL_SETTLE_SECS`, default 45) measured from the newest
live registration, then places across everyone who arrived. The
window applies only to the first placement: restarts of a pool
with restored workers place immediately (their registrations are
already old), and existing plans are never churned by it.

## OpenAI-compatible endpoint (first-class requirement, Gabriel, Jan 2, 2027)

Ply serves an OpenAI-compatible HTTP API from the server side, so
off-the-shelf AI tools can point at Ply and the request is executed
by the worker pool's layer split. The endpoint is the product
surface; the pool is the engine. It was implied by the design from
the start; Gabriel stated it as a deliverable on Jan 2, 2027.

Surface:
- `POST /v1/chat/completions` (including streaming responses),
  `POST /v1/completions`, `GET /v1/models`, behaving the way
  OpenAI clients expect (including OpenAI-style error bodies).
- `/v1/models` reflects the tier the pool is CURRENTLY serving
  (the plan's tier id), so a client sees the model the pool can
  actually answer for. No plan -> empty list / 503 on completions.
- Auth is API KEYS, OpenAI-style (Gabriel's correction, Jan 2,
  2027: "it should be run by API key, just like OpenAI is").
  Clients authenticate with a per-consumer key as
  `Authorization: Bearer <key>` — an off-the-shelf OpenAI client
  needs only a base URL and a key. Keys are issued per consumer
  (a person, a tool, a machine), are individually revocable, and
  usage is attributable per key (request count, last used). Key
  management lives on the server side: `ply-orchestrate keys
  create|list|revoke` against the state dir; keys are stored
  SHA-256 hashed, plaintext shown once at creation, never logged.
  The API's access control is this key check AT THE ENDPOINT —
  the Cloudflare Tunnel provides transport and reachability for
  ply.akinus21.com, not the API's gate, and the Caddy token gate
  that fronts the registry reads does NOT front /v1/* (it would
  break key-bearing clients). The registry's PLY_TOKEN remains
  the worker control-plane credential and does not authenticate
  the API; an API key does not register workers. Two planes, two
  credentials, neither substitutes for the other.

Request flow (confirmed by Gabriel, Jan 2, 2027, in his own
words): AI tools point at the endpoint; the request goes to the
orchestrator; the orchestrator begins the inference, which sends
it out to all the workers; the orchestrator gets the answer back
and serves it back to the requester through the OpenAI protocol.
His confirmation covers this flow and the API-key model above.
It is NOT a ruling on the RPC-era driver deviation below, which
stays an open decision until he addresses it directly.

Placement:
- The gateway lives in ply-orchestrate (it already serves threaded
  per-connection, so a streaming proxy does not block heartbeats):
  it answers /v1/models from the plan and reverse-proxies
  completions, streaming, to a SERVING DRIVER.
- Behind the gateway there is no driver holding a model: the
  gateway hands the request to the first-stage worker and drives
  the per-stage pipeline (see "Revised serving design" below).
  Orchestrate holds no weights and no model file — it
  authenticates, routes, and proxies bytes.

RULING (Gabriel, Jan 2, 2027): NO. The driver cannot hold the
whole model file. No machine can hold the whole model file. Not
at any point. His words in substance: "The whole purpose of this
is that I should be able to serve a gigantic model that no one
machine can hold because I have all these different workers."
The invariant is absolute, with no RPC-era exception, and the
llama-server-as-driver shape is REJECTED: a driver host reading
the full GGUF to slice tensors out to RPC workers does not
satisfy the design, however the compute is distributed.

### Revised serving design (per-stage slices, native runtime)

The serving shape that complies, and the only one:

- The model exists, on disk and in memory, only as per-stage
  sections distributed across the pool. Each agent holds exactly
  its assigned slice file — nothing else (the one-slice rule,
  now applied to serving itself, not just storage policy).
- Slice acquisition never assembles a whole file anywhere: tier
  manifests publish per-stage slices, and the acquisition path of
  record is per-stage HTTP range reads against the source file —
  each agent fetches only the byte ranges of its own tensors and
  assembles its slice locally. (For the current test tiers the
  slices are produced once at publish time, outside the pool; no
  pool machine ever sees a whole file.)
- Execution is the native per-stage runtime (the M1 design,
  promoted from "later" to THE serving path): the first stage
  embeds, each stage runs only its layers' forward pass and hands
  hidden states to the next stage, the last stage applies the
  final norm + LM head and samples. Activations pass stage to
  stage; weights never move after placement.
- The orchestrator/gateway holds no weights and no model file:
  it authenticates the API key, hands the request to the first
  stage, drives the per-token pipeline across the stages, gets
  the answer back, and serves it to the requester through the
  OpenAI protocol — the flow Gabriel confirmed. Activations in
  transit through the gateway are not weights and are not stored.
- There is no driver component. llama.cpp RPC remains what it
  always was in this project: a spike that proved ggml's per-op
  RPC overhead made it wrong as the transport (Dec 31, 2026). It
  is not the serving engine, and a llama-cli/llama-server run
  that requires one machine to hold the whole GGUF is not a
  valid acceptance proof of this product.

### Acceptance test reshaped (Jan 2, 2027)

The two-worker Bloom/Ally acceptance is reshaped to comply: each
machine holds only its slice file of the tier on disk (sizes
verifiable, each strictly less than the whole model), a query
through the gateway returns a completion, and stage logs show
the activation handoff. The whole-file GGUF previously downloaded
to Bloom for the driver plan is removed from the serving path.
If a compliant shape hits a hard technical wall, that wall is
surfaced to Gabriel with specifics — a whole-file holder is never
quietly reintroduced.

Acceptance extension: an off-the-shelf OpenAI client pointed at
the endpoint (base_url + an issued API key) receives a completion
served by the split, and /v1/models names the tier the pool is
serving at that moment.

Sequencing: gateway code lands as ply-orchestrate 0.3.0 (the
proxy integration point is re-aimed at the gateway's own
stage-driver as the native runtime lands); the native per-stage
runtime in ply-agent is the serving build that follows, then the
reshaped two-worker acceptance, then the OpenAI client
acceptance.

## Contributor website and accounts (first-class requirement, Gabriel, Jan 2, 2027)

Ply needs a website Gabriel can serve where a prospective
contributor registers for an account — his words: "there needs
to be a website that I can serve where me as a user, I go in, I
register for an account." This is the front door of the
crowdsourced pool.

What it establishes:
- A served web front end for Ply at ply.akinus21.com alongside
  the API: sign up, sign in, and an account page. The website is
  public by design (anyone may register), so it is NOT behind
  the registry's token gate at Caddy; it carries its own session
  auth. Path split on the one host: web pages public, /v1/* under
  API-key check, registry paths under the worker token gate.
- The account is the contributor identity for the pool. Worker
  registrations attach to a person's account instead of being
  anonymous joins — that ownership is what makes a public pool
  governable: the good-neighbor governor, per-machine offers,
  and yielding all live under an owner, and abuse has an account
  to act on. This is the enrollment-approval hook the registry
  design anticipated (a worker can sit in `probing` until it is
  claimed by / approved under an account).

Placement: served by the Ply server side (ply-orchestrate, or a
small web component in the same deployment — implementation
choice at build time, the requirement is one served site on the
Ply host). Server-rendered pages, no SPA requirement. Passwords
stored argon2id-hashed; sessions are server-side tokens, hashed
at rest, revocable.

The onboarding flow, in the order Gabriel stated it (Jan 2,
2027) — account, API key, and worker install are ONE flow on
the website, not three separate features:

1. A user registers for an account on the Ply website.
2. The account is GRANTED, and an API key is created for them
   as part of that grant. Key issuance is tied to the account
   and automatic on grant — an ordinary user never touches the
   CLI. (The `ply-orchestrate keys` CLI from the endpoint design
   remains the admin/bootstrap path; the account flow is how
   public users get theirs.) The granted key is the account's
   first key, shown on the account page under the API-key rules
   already designed (hashed at rest, per-key usage, revocable);
   further keys are managed from the account page.
3. The user downloads the Ply worker (ply-agent) from the
   site.
4. The user registers the worker with the Ply network, SIGNING
   IN with their user account to do so. The worker's
   registration is authenticated by the account sign-in, and
   that sign-in is what ties the machine to the account; the
   machine then shows under that account. (The sign-in
   ceremony's mechanics are implementation detail — a sign-in
   flow may mint whatever token the agent then holds — but the
   model is sign-in with the user account, per his words.)
5. Only then can the user use the inference (access model
   below).

"Granted" is automatic on registration (decided Jan 2, 2027:
manual approval "would be a huge bottleneck if it was up to me
to approve accounts"), so in practice steps 1-2 land together:
the account exists, and its first API key is minted — INERT.
Under the access model below, the key does not work until the
account is contributing a worker; the grant creates the key,
contribution activates it.

### Access model: contribution is the price of admission

Gabriel's rule, stated plainly (Jan 2, 2027): "I only want
people to be able to use the inference that are contributing."
He re-confirmed it against the automatic grant in the same
breath: the account is granted and the API key is created
automatically, but the key does not work until that user is
contributing a worker — nobody uses the pool until they
themselves are contributing a worker. A key held by a
non-contributing account is inert.

Data model (as Gabriel specified it): every time a user
registers a worker, they sign that worker in using their own
credentials. The record of that worker is logged underneath
their username. Workers are records OWNED by the account, one
account to many workers.

Gate definition (precise, his wording governs): as long as
there is at least one worker logged under the account's
username that is ACTIVE, the account's keys can use the
inference. ACTIVE is the operative state — not merely
registered. If every worker under the account goes inactive,
the key stops serving until one is active again. The endpoint
check is exactly: API key -> account -> the account's worker
records -> at least one in ACTIVE state, evaluated on every
/v1 request alongside the key's own validity.

What ACTIVE means in registry terms: the worker's registration
lease is live (heartbeats current) and it has not deregistered.
A worker in good-neighbor yield is still ACTIVE — signed in,
offered, momentarily paused for its owner's own use; that is
the governor working as designed, not inactivity. Holding a
stage assignment is NOT required for ACTIVE: assignment is the
planner's choice, and a contributor does not lose access
because the pool did not need their machine for the current
tier. When the lease lapses or the worker deregisters, the
record goes inactive at that moment and, if it was the
account's last active worker, the keys stop serving (403,
OpenAI-style, code `contributor_inactive`) until a worker is
active again — access returns automatically, no re-grant, no
new key. Requests already in flight when the last worker goes
inactive complete. (This replaces an earlier design note that
added a separate 15-minute access grace after contribution
loss; Gabriel's precise condition supersedes it — the lease
window itself is the activity window.)

Operator keys issued through the `keys` CLI are the standing
exception: they are the admin/bootstrap path, not account keys,
and are not subject to the contribution check. Account keys,
including the one minted at grant, always are.

Open design questions — recorded, NOT silently decided (Gabriel
was mid-thought when he stated the requirement; his answers or
the build-time proposal below govern):
1. Account <-> agent linking. SETTLED as a model by step 4 of
   the flow, in Gabriel's words: "they sign in using their user
   account." The link is by ACCOUNT SIGN-IN, not by a bare
   enrollment token as the user-facing model. Mechanics are
   implementation detail: a sign-in flow may mint whatever
   token the agent then holds (browser-approved sign-in and a
   one-time code are both sign-in ceremonies; a raw token
   pasted at install with no sign-in is NOT the model). Until
   linking exists, workers on Gabriel's own machines are the
   closed pool they are today.
2. Account page contents. PROPOSAL (unconfirmed): their
   machines (name, offer, live status, current assignment),
   contribution status (serving / idle / yielding), and their
   API keys (create, revoke, per-key usage) — a contributor may
   also be a consumer, and one account holding both roles is
   the natural model: API keys belong to accounts, with the
   `keys` CLI as the bootstrap/admin path.
3. Email verification and password reset: needs a mail-sending
   story the deployment does not have yet. Open.
4. The grant step: DECIDED (Gabriel, Jan 2, 2027) — accounts
   are granted AUTOMATICALLY on registration. His reasoning:
   manual approval "would be a huge bottleneck if it was up to
   me to approve accounts." The grant is therefore not a human
   gate; the contributors-only access rule below is the real
   gate, and it is enforced by machine, at the endpoint, on
   every request. (Whether a granted account's workers may
   serve immediately or sit briefly in `probing` for health
   checks is an implementation detail of registration, not an
   approval policy.)

Sequencing: after the OpenAI gateway and the native-runtime
acceptance. The account system does not change the agent's
serving work; it changes who a registration belongs to.

## Android worker app (first-class requirement, Gabriel, Jan 2, 2027)

An Android app that lets a user run their phone as a
contributing Ply worker. In the model's terms it is a ply-agent
form factor, not a separate product:

- It signs in with the user's account credentials, registers
  the phone as a worker under their username, holds only its
  assigned slice, and runs its stage with the same stage
  protocol as any other worker. The pool does not distinguish
  it, and a phone counts toward the account's ACTIVE-worker
  gate exactly as a desktop worker does.
- The one-slice rule and the no-whole-file invariant apply
  unchanged. A phone will naturally hold small slices of small
  tiers; the planner's capability-proportional assignment
  already speaks in offers, and the phone's offer is simply
  small.

Good-neighbor rules matter MOST on a phone (Gabriel's
principle, applied): a phone worker that drains or cooks the
phone violates the same rule as one that maxes out a
volunteer's GPU. Phone-edition governor, defaults proposed
under his set principles:

- The fixed percentage cap (PLY_CAP_PCT) applies to the
  phone's resources as it does to a desktop GPU share.
- Battery: contribute while charging, or while battery is
  above a floor (proposed: pause below 30%, and respect
  battery-saver mode absolutely). Ply never makes a phone die
  early.
- Thermals: pause on SoC thermal pressure (OS thermal status /
  throttling signals), resume when clear — the yield
  governor's temperature rule in phone form.
- The owner's own use wins: interactive foreground use,
  calls, camera, and gaming yield the stage, as desktop use
  does. Metered connections and the user's data settings are
  respected for slice downloads and traffic.

Platform realities, recorded honestly: Android background
limits mean the worker runs as a foreground service with a
persistent notification while contributing; Doze and OEM
task-killers are a standing fight, so a phone worker's lease
will flap more than a desktop's — the registry's lease model
already treats that as normal churn, and the ACTIVE gate reads
it the same way. Implementation reuses the Rust agent core
(the stage runtime is shared); the Android piece is the shell
around it — sign-in, status, cap control, pause — built with
the NDK toolchain.

Sequencing (proposed): the Android app depends on two things
that do not exist yet — the native stage runtime (shared with
the desktop agent) and the account system to sign in against.
Order: native runtime proof and desktop acceptance, then
accounts/website, then the Android form factor on the same
core.
