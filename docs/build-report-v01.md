# Ply v0.1 — build report

Jan 1, 2027. Built end to end on Gabriel's go ("build the whole thing
like you were saying, in the order that you mentioned"), with the
Jan 1 binding correction folded in before any code was written (no
code existed with the old defaults — both crates were still skeletons
when the correction arrived).

## The Jan 1 correction — where each point lives

1. **Orchestrate never holds the model.** `ply-orchestrate` has no
   model-loading or inference code at all; it is registry + planner +
   assignment messenger. Invariant stated in `design-build-v01.md`,
   the server source header, and both READMEs. The "reload supervisor
   around llama-server" framing was removed from `design-product.md`
   with a correction note at the top of that doc.
2. **Expand/contract = assignment messages.** Register/heartbeat
   responses carry an `assignment` per worker: `{tier_id, model,
   source_url, layer_start, layer_end, layers_total, slice_gb,
   is_first, is_last}` (shape in `design-build-v01.md`; verified live
   in the e2e — agent B's slice manifest is quoted there). Slice fetch
   (range-request / pre-split files against `source_url`) is the
   designed mechanism; v0.1 does not download slices yet (see
   Not yet proven).
3. **One-slice rule.** Agent `apply_slice()` keeps exactly one file,
   `slice/current.json`, in the agent state dir; a changed assignment
   deletes the old slice before writing the new one, and no assignment
   removes the directory. Covered by a unit test
   (`slice_replacement_keeps_exactly_one`) and verified in the e2e
   (B's slice dir held exactly one file). Prefetch was removed from
   `design-product.md` with the correction note.
4. **Deliberate tier changes.** Defaults: `PLY_UPGRADE_STABLE_SECS=1800`,
   `PLY_MIN_TIER_DWELL_SECS=3600`, `PLY_REPLAN_GRACE_SECS=600`
   (confirmed in the strong-server `/plan` policy block during the
   e2e). Joins/leaves update the snapshot and record a *pending*
   candidate only; on loss the planner first re-splits the **same**
   tier after the grace period; contraction only when the current tier
   has no placement. E2E step 6 proves the join-does-not-expand case
   with the strong defaults in force.

## Stage results

### Stage 1 — design/build spec: PASS
`docs/design-build-v01.md` written (registry API + JSON shapes, worker
record/lease, probe spec, capacity snapshot, tier qualification,
planner, tier-change state machine, discovery, v0.1 simplifications).
`docs/design-product.md` corrected (prefetch struck, supervisor
framing removed, correction note added). `tiers.json` shipped at the
repo root and embedded via `include_str!`.

### Stage 2 — ply-orchestrate: PASS
`cargo test`: **5 passed** (tier qualification incl. aggregate /
min-worker / speed-floor cases; planner proportional split +
zero-cap exclusion; planner cap infeasibility; predicted tok/s
monotonicity + calibration check vs the spike's 13.09 t/s; lease
pruning). `cargo build --release` clean. `--version` works.
REF calibration: agent probe on this VM measured **11.59 GFLOPS**;
REF = 11.59 × (1/13.09) / (24 × (896/2048)²) = **0.1927**, and the
unit test asserts a single VM-class worker predicts 13.09 ± 0.2 t/s
for qwen-0.5b.

Bug found by the e2e and fixed: the startup `println!` locked the
state mutex four times in one statement (format-arg guards live to
end of statement; std Mutex is not reentrant) — the server
self-deadlocked before accepting connections. Fixed by reading cfg
into locals first; verified by curl afterwards.

### Stage 3 — ply-agent: PASS
`cargo test`: **6 passed** (meminfo parsing, offer calculation,
discovery tagged-peer + hostname fallback, benchmark > 0, slice
replacement). `cargo build --release` clean. Real probe on this VM:
AMD EPYC 9D64, 4 cores, RAM 7.81 GB total, benchmark 11.59 GFLOPS,
llama_cpp_tag b13876. Daemon registers, heartbeats, re-registers on
404, supervises `ggml-rpc-server` when assigned (found automatically
at the spike build path), reports `rpc-missing` when unavailable,
deregisters on SIGTERM.

### Stage 4 — e2e auto-flow: PASS (one honest caveat)
Full record with actual JSON in `docs/e2e-test-v01.md`. Summary:
fresh server → agent A (real probe) → sim-big B joins → plan
**llama-1b** (predicted 7.39 t/s; higher tiers blocked by the speed
floor, not memory) → B's RPC port answers TCP, B holds exactly one
slice → SIGTERM B deregisters, plan contracts → C joins, kill -9,
lease expiry prunes it, plan contracts → server restart, A recovers
via heartbeat-404 re-register → strong-default phase: sim-big joining
a standing qwen-0.5b pool updates capacity to 50.0 GB and records
pending candidate llama-1b, tier unchanged.
Caveat: agent A's *real* offer on this VM was only 0.22 GB (the
harness itself holds ~7.6 of 8 GB RAM), so A alone qualified for no
tier in this run; an earlier same-day standalone probe (offer
0.71 GB) would have qualified for qwen-0.5b. The planner refusing an
unholdable tier is correct behaviour, recorded as-is.

### Stage 5 — Homebrew packaging + CI: PASS (tap pushed by hand)
- Workflows + formula templates in both repos, adapted from Flux.
  CI runs (GitHub API-verified):
  - ply-orchestrate run 53174025951 — success → release **v0.1.0**
  - ply-agent run 53174030154 — success → release **v0.1.0**
  Both releases carry `linux-x86_64` and `linux-aarch64` tarballs.
  Assets were downloaded and checked: x86_64 agent binary runs and
  prints `ply-agent 0.1.0`; the aarch64 asset is a genuine ARM aarch64
  ELF (`file`-verified).
- Bug found and fixed: the Flux-derived tag logic made the first
  release **v0.0.0** and synced the crate version down to 0.0.0. Tag
  derivation now comes from Cargo.toml with patch bumps on collision.
  The v0.0.0 releases remain on GitHub, superseded (deleting them
  needs an API path the local GitHub helper doesn't cover).
- Tap: the CI tap step cannot push — **TAP_DEPLOY_KEY is not set on
  the two new repos** (the step warns and the release proceeds, as
  designed). Formulas were therefore written by hand: tap commit
  `39b27f9` on master adds `Formula/ply-orchestrate.rb` and
  `Formula/ply-agent.rb` rendered from the templates with the real
  v0.1.0 URLs + sha256s; `ruby -c` passes on both; both files verified
  live via raw.githubusercontent.com.
  - ply-orchestrate x86_64 sha256 `ae4bbce8f4e12d234438c41df65a911d09927c6d2b26228f5a349c7db9cb0e7d`, aarch64 `020f25db493c03d29b17da43b361442ef8326260ef78b33de31e948312e53a99`
  - ply-agent x86_64 sha256 `b32317c708b5f59e3d1db5a232712b68ee3737a25694cb9c3d5c9bcf04065963`, aarch64 `19e7baace2e682946e348e719c4e159278412bb2ea2f5be785e6f60a302a8704`
- brew is **not installed on this VM**, so no `brew install` test was
  run or claimed.

### Stage 6 — record: this file + GOAL.md updated.

## Not yet proven

- A fresh `brew install akinus21/tap/ply-agent` + `brew services
  start` on a real second machine (no brew on this VM; formulas are
  syntax-checked and live, nothing more).
- Two-machine RPC through the agent supervisor (the e2e ran multiple
  agents on one VM; the underlying llama.cpp RPC split was proven on
  loopback in the spike, phase 2's real two-machine run is still
  Gabriel's unnamed pair).
- Slice download by layer range (assignments carry model + source URL
  + range; v0.1 agents record the slice manifest and ggml-rpc-server
  loads weights via llama.cpp's own cache).
- TAP_DEPLOY_KEY secret on ply-orchestrate / ply-agent repos — until
  Gabriel adds it, every release needs the manual tap update done
  above (the CI step warns instead of failing).
- Predicted tok/s is a calibrated estimate (single-point calibration
  at qwen-0.5b on this VM), not measured per tier or per machine mix.
- A SIGKILLed agent orphans its ggml-rpc-server child (observed in
  e2e step 4b; killed by test cleanup). Needs a supervisor-side fix
  (e.g. PR_SET_PDEATHSIG in the agent's spawn path) in a later version.
- The v0.0.0 superseded releases still exist on both repos.
- Everything past v0.1 by design: gRPC transport, native Candle
  runtime, NAT/public volunteer pool, KV-cache migration, drain of
  in-flight requests on a plan switch.

## Jan 2, 2027 — TAP_DEPLOY_KEY set; CI tap update PROVEN (no hand edits)

Gabriel directed that releases update the Homebrew tap automatically,
with the tap updated by CI alone this time. Setup followed the Flux
pattern exactly (per-repo ed25519 keypair; public half as a write
deploy key on Akinus21/homebrew-tap; private half only as the
TAP_DEPLOY_KEY Actions secret on the source repo).

### Inventory before setup
- homebrew-tap deploy keys: flux-ci (172214702), apprentice-ci
  (172218431), slag-ci (172221893), patina-ci (172236605),
  niello-settings (172441042). No Ply keys existed — nothing to delete.
- Actions secrets on ply-agent and ply-orchestrate: none.

### Setup (status codes only; no key material recorded)
- ply-orchestrate-ci deploy key on homebrew-tap: id **175279728**,
  created 201.
- ply-agent-ci deploy key on homebrew-tap: id **175279739**,
  created 201.
- TAP_DEPLOY_KEY secret set on ply-orchestrate: 201. Verified present
  in the repo's Actions secrets list afterwards.
- TAP_DEPLOY_KEY secret set on ply-agent: 201. Verified present
  afterwards.
- Local private/public key files in /tmp were deleted after both
  proof runs passed; GitHub holds the only copies.

### Proof — ply-agent FIRST
- Re-ran latest successful build run **53174030154** (attempt 2) via
  the API: completed **success**. Steps "Checkout homebrew-tap" and
  "Update homebrew tap" both **success** (previously warn+skip).
  https://github.com/Akinus21/ply-agent/actions/runs/53174030154
- New release: **v0.1.1**.
- Tap commit **07d293d11de7860094893c04809ae4ad58f7f8e8** on
  homebrew-tap master, author Ply Bot, message "Update ply-agent to
  v0.1.1" — the CI's commit, not a human/local one.
- Formula/ply-agent.rb on tap master: version 0.1.1, x86_64 sha256
  `1dadf44e44bb23c0fe5ad59f8e0dd3b27362fee60aeec7077a1965839f3411b5`
  — matches a freshly downloaded
  ply-agent-linux-x86_64.tar.gz (v0.1.1) sha256sum exactly.

### Proof — ply-orchestrate
- First re-run of run 53174025951 (attempt 2) **failed** at "Tag and
  create GitHub release": the bump-commit push was rejected
  non-fast-forward, because that rerun was based on the original
  Jan 1 head (709ca34) while main had since advanced (167a908, the
  v0.1 build-report commit). Not a tap/key problem; tap steps were
  skipped as a consequence.
- Fallback per plan: pushed a trivial commit to main from the current
  HEAD (9001736, "Note TAP_DEPLOY_KEY tap automation enabled",
  adds CHANGELOG.md), triggering a fresh run from current main.
- Fresh run **53308586575**: completed **success**. Steps "Checkout
  homebrew-tap" and "Update homebrew tap" both **success**.
  https://github.com/Akinus21/ply-orchestrate/actions/runs/53308586575
- New release: **v0.1.1**.
- Tap commit **64ee38adc915ac3f88438b3d5d97d2d823f37051** on
  homebrew-tap master, author Ply Bot, message "Update
  ply-orchestrate to v0.1.1".
- Formula/ply-orchestrate.rb on tap master: version 0.1.1, x86_64
  sha256 `b9b1be792e3cc8bf3711102e1cf977a8b491f636ec89a35d4364487997cadabf`
  — matches a freshly downloaded
  ply-orchestrate-linux-x86_64.tar.gz (v0.1.1) sha256sum exactly.

### Conclusion
- The "TAP_DEPLOY_KEY not set / manual tap update" item is closed:
  both Ply repos now update akinus21/tap by CI alone on release.
  No Formula file was edited by hand in this run.
