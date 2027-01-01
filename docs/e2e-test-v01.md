# Ply v0.1 — end-to-end auto-flow test (this VM)

Run Jan 1, 2027, release binaries, temp state dirs under `/tmp/ply-e2e2`,
server port 7950, fast-timer phase env: `PLY_UPGRADE_STABLE_SECS=0`,
`PLY_MIN_TIER_DWELL_SECS=0`, `PLY_REPLAN_GRACE_SECS=0`, `PLY_LEASE_SECS=6`,
agents with `PLY_HEARTBEAT_SECS=1`. Script: `/tmp/ply-e2e-run2.sh`
(full output captured in the run log). One earlier run (run 1) was
invalid for step 5 only — the script killed the wrong PID by pattern
match and the "restarted" server died on AddrInUse; run 2 kills by
captured PID and re-does every step. A server self-deadlock found by
run 1 (four `lock()` calls inside one `println!`) was fixed first and
is recorded in the build report.

## Step 1 — fresh server: PASS

```
GET /health   {"ok":true,"version":"0.1.0"}
GET /workers  {"workers":[]}
GET /capacity {"usable_gb":-0.0,"max_worker_gb":0.0,"total_score":-0.0,"worker_count":0}
GET /plan     {"plan":{"tier_id":null,"stages":[]},"pending":null}
```

## Step 2 — agent A, real probe, no overrides: PASS with a caveat

Agent registered immediately. Its real probe on this VM at test time:

```
{"worker_id":"htch-runtime-32a231ec","name":"htch-runtime","state":"available",
 "runtime_status":"unassigned","offer_gb":0.22,"benchmark_gflops":11.73,
 "ram_avail_gb":0.37}
GET /capacity {"usable_gb":0.22,"max_worker_gb":0.22,"total_score":11.73,"worker_count":1}
GET /plan     {"tier_id":null,"predicted_tok_s":0.0,"stages":[],"reason":"no tier qualifies"}
```

**Caveat (actual, not a failure of the flow):** this VM's RAM is almost
fully consumed by the agent harness itself (7.6 of 8.0 GB used,
MemAvailable 0.37 GB at test time), so A's honest offer was 0.22 GB —
below the smallest tier's need (qwen-0.5b weights 0.47 GB must be
≤ 85% of usable). A standalone probe earlier the same day, with less
harness load, showed MemAvailable 1.19 GB / offer 0.71 GB, which *would*
qualify for qwen-0.5b. The planner declining to place a tier the worker
cannot hold is the formula working. Consequences for the steps below:
A's own tier in this run is "none", so contraction lands on a null plan
instead of a 0.5b plan, and the pool's first real placement happens
when B joins (step 3). The standing-tier + pending-candidate behaviour
is demonstrated with a labelled simulated small worker in step 6.

## Step 3 — agent B (sim-big, PLY_OFFER_GB=48, real benchmark): PASS

```
GET /workers  A: available/unassigned
              B: {"name":"sim-big","state":"assigned","runtime_status":"rpc-running:28127"}
GET /capacity {"usable_gb":48.22,"max_worker_gb":48.0,"total_score":22.41,"worker_count":2}
GET /plan     {"tier_id":"llama-1b","predicted_tok_s":7.39,
               "stages":[{"worker_id":"<B>","layer_start":0,"layer_end":16,
                           "slice_gb":0.81,"is_first":true,"is_last":true}],
               "reason":"initial placement"}
events.log    {"event":"plan_change","from_tier":null,"to_tier":"llama-1b","reason":"initial placement"}
```

- All 16 layers landed on B: A's proportional share rounds to 0 layers
  (16 × 0.22/48.22 ≈ 0.07), which is correct — A is not a stage.
- **Why llama-1b and not bigger:** with total_score 22.41 the predicted
  tok/s for every higher tier falls below its floor (llama-3b predicts
  ~1.9 t/s vs floor 4; qwen-32b ~0.3 vs floor 2; llama-70b ~0.09 vs
  floor 1.5). Memory would admit up to llama-70b (40 ≤ 0.85 × 48.22);
  the speed floor is what blocks it. That is the qualification rule
  working as designed, not a bug.
- Runtime truth check: agent B's supervised `ggml-rpc-server` (the
  spike build, found automatically) — **TCP connect to its port 50053
  ANSWERED**, and `/workers` shows `rpc-running:28127`.
- One-slice rule: B's slice dir contains exactly one file,
  `slice/current.json`, holding the assignment (tier llama-1b, model,
  source_url, layers 0–16, slice_gb 0.81, is_first/is_last true).

## Step 4a — SIGTERM B (graceful deregister): PASS

```
B log:  rpc server started pid 28127 for llama-1b:0-16
        deregistered
        exit
GET /workers  [A only]
GET /plan     {"tier_id":null,"stages":[],"reason":"no tier qualifies"}
events.log    {"from_tier":"llama-1b","to_tier":null,
               "reason":"contract: current tier infeasible, nothing qualifies"}
```

## Step 4b — agent C joins, then kill -9 (lease expiry): PASS

```
after C joins: plan llama-1b ("initial placement")
server log:   [ply-orchestrate] worker htch-runtime-32d53876 lease expired, pruned
GET /workers  [A only]
GET /plan     {"tier_id":null,"reason":"no tier qualifies"}
events.log    {"from_tier":"llama-1b","to_tier":null,
               "reason":"contract: current tier infeasible, nothing qualifies"}
```

Note: C's `ggml-rpc-server` child was orphaned by the SIGKILL (a killed
agent cannot reap its child) and had to be killed by the test cleanup.
Recorded as a known v0.1 wart in the build report.

## Step 5 — server restart, agent recovery: PASS

Server killed by captured PID and restarted with the same state dir.
Agent A's log shows the whole recovery path:

```
[ply-agent] heartbeat failed: connect 127.0.0.1:7950: Connection refused (os error 111)
[ply-agent] heartbeat: unknown worker, re-registering
[ply-agent] re-registered
GET /workers after restart  [A present, available]
GET /plan after restart     {"tier_id":null,"reason":"no tier qualifies"}
```

## Step 6 — strong defaults: a join does NOT change the tier: PASS

Second server on port 7951 with **default timers** — `/plan` policy
block confirms: `{"lease_secs":45,"min_tier_dwell_secs":3600,
"replan_grace_secs":600,"upgrade_stable_secs":1800}`.

Standing worker `sim-small` (labelled simulation, `PLY_OFFER_GB=2`,
real benchmark) alone → plan `qwen-0.5b`. Then `sim-big`
(`PLY_OFFER_GB=48`) joins and 6 s pass:

```
GET /capacity {"usable_gb":50.0,"max_worker_gb":48.0,"total_score":21.92,"worker_count":2}
GET /plan     {"tier_id":"qwen-0.5b",
               "pending":{"candidate_tier":"llama-1b","since":1798824603,
                 "reason":"upgrade pending: stable 5s of 1800s required, dwell 10s of 3600s required"}}
events.log    only: {"from_tier":null,"to_tier":"qwen-0.5b","reason":"initial placement"}
```

Capacity updated and the candidate was recorded as pending; the served
tier did not move. Exactly the deliberate-tier-change policy from the
Jan 1 correction.

## Cleanup

All ply-orchestrate / ply-agent / ggml-rpc-server processes stopped
(verified by exact-name pgrep after the run).
