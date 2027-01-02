// ply-orchestrate: registry + capacity planner + assignment messenger.
// INVARIANT: this server never holds the model. It coordinates only —
// workers are told which layers of which model to hold (assignment
// messages), and each worker fetches/holds only its own slice.
// See docs/design-build-v01.md.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Predicted-speed calibration (v1 estimate, see design doc):
/// REF chosen so a single worker with this VM's measured probe score
/// (benchmark_gflops = 11.59, ply-agent probe, Jan 1 2027) predicts the
/// spike's measured baseline for qwen-0.5b (llama-bench tg64 = 13.09 t/s,
/// 24 layers, hidden 896):
///   REF = 11.59 * (1/13.09) / (24 * (896/2048)^2) = 0.1927
const REF: f64 = 0.1927;
const HOP_SECS: f64 = 0.005;

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

// ---------- tiers ----------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Tier {
    pub id: String,
    pub model: String,
    pub source_url: String,
    pub weights_gb: f64,
    pub layers: u32,
    pub hidden: u32,
    pub min_worker_gb: f64,
    pub min_tok_s: f64,
    pub kv_gb_per_1k_ctx: f64,
    /// True when the native per-stage runtime (ply-agent's slice
    /// runtime) can serve this tier's architecture. Native
    /// assignments are only issued for native tiers to agents that
    /// report a native-capable version.
    #[serde(default)]
    pub native: bool,
    /// Where the stage driver fetches this tier's tokenizer.json
    /// (vocabulary data — token strings and merge rules; NOT model
    /// weights and NOT a model file).
    #[serde(default)]
    pub tokenizer_url: Option<String>,
}

#[derive(Deserialize)]
struct TiersFile {
    tiers: Vec<Tier>,
}

fn load_tiers() -> Vec<Tier> {
    let text = match std::env::var("PLY_TIERS") {
        Ok(path) => std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("PLY_TIERS {}: {}", path, e)),
        Err(_) => include_str!("../tiers.json").to_string(),
    };
    let parsed: TiersFile = serde_json::from_str(&text).expect("tiers manifest parses");
    parsed.tiers
}

// ---------- workers / plan ----------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Worker {
    pub worker_id: String,
    pub name: String,
    pub peer_ip: String,
    pub probe: serde_json::Value,
    pub runtime_status: String,
    pub registered_at: u64,
    pub last_seen: u64,
    /// host:port of the worker's native stage server, advertised by
    /// the agent while a native stage is live (None otherwise). The
    /// stage driver dials stages at these addresses.
    #[serde(default)]
    pub stage_addr: Option<String>,
}

impl Worker {
    fn offer_gb(&self) -> f64 {
        self.probe
            .get("offer_gb")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }
    fn score(&self) -> f64 {
        self.probe
            .get("benchmark_gflops")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Stage {
    pub worker_id: String,
    pub layer_start: u32,
    pub layer_end: u32, // exclusive
    pub slice_gb: f64,
    pub is_first: bool,
    pub is_last: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Plan {
    pub tier_id: Option<String>,
    pub model: Option<String>,
    pub source_url: Option<String>,
    pub predicted_tok_s: f64,
    pub stages: Vec<Stage>,
    pub created_at: u64,
    pub reason: String,
}

impl Plan {
    fn null(reason: &str) -> Plan {
        Plan {
            tier_id: None,
            model: None,
            source_url: None,
            predicted_tok_s: 0.0,
            stages: vec![],
            created_at: now(),
            reason: reason.to_string(),
        }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct Assignment {
    pub tier_id: String,
    pub model: String,
    pub source_url: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub layers_total: u32,
    pub slice_gb: f64,
    pub is_first: bool,
    pub is_last: bool,
    /// "native" when this stage must be served by the agent's
    /// native per-stage runtime (slice range-fetched, stage run
    /// in-process); None for the ggml-rpc path. Issued only when
    /// the tier is native-capable AND the agent reports a
    /// native-capable version (>= 0.4.0).
    pub runtime: Option<String>,
}

#[derive(Clone)]
pub struct Config {
    pub settle_secs: u64,
    pub lease_secs: u64,
    pub stable_secs: u64,
    pub dwell_secs: u64,
    pub grace_secs: u64,
    pub token: Option<String>,
    /// Serving pipeline endpoint (PLY_DRIVER_URL, e.g.
    /// http://127.0.0.1:8080): where the OpenAI gateway hands
    /// authenticated completion requests to the serving pipeline
    /// (the native per-stage runtime; see docs/design-product.md,
    /// "Revised serving design"). Orchestrate itself holds no
    /// weights and no model file — it authenticates, routes, and
    /// proxies bytes. None = gateway cannot serve completions.
    pub driver_url: Option<String>,
}

pub struct State {
    pub workers: HashMap<String, Worker>,
    pub plan: Plan,
    pub plan_changed_at: u64,
    pub upgrade_candidate: Option<(String, u64)>, // tier_id, first seen
    pub loss_since: Option<u64>,
    pub pending: Option<serde_json::Value>,
    pub tiers: Vec<Tier>,
    pub cfg: Config,
    pub dir: PathBuf,
    pub keys: KeyStore,
}

// ---------- capacity + planner ----------

pub struct Snapshot {
    pub usable_gb: f64,
    pub max_worker_gb: f64,
    pub total_score: f64,
    pub live: Vec<Worker>,
}

pub fn snapshot(workers: &HashMap<String, Worker>) -> Snapshot {
    let mut live: Vec<Worker> = workers.values().cloned().collect();
    // Deterministic stage order: biggest offer first, then worker_id.
    live.sort_by(|a, b| {
        b.offer_gb()
            .partial_cmp(&a.offer_gb())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.worker_id.cmp(&b.worker_id))
    });
    Snapshot {
        usable_gb: round2(live.iter().map(|w| w.offer_gb()).sum()),
        max_worker_gb: round2(live.iter().map(|w| w.offer_gb()).fold(0.0, f64::max)),
        total_score: round2(live.iter().map(|w| w.score()).sum()),
        live,
    }
}

pub fn predicted_tok_s(tier: &Tier, total_score: f64, stages: usize) -> f64 {
    if total_score <= 0.0 || stages == 0 {
        return 0.0;
    }
    let ratio = tier.hidden as f64 / 2048.0;
    let per_token = tier.layers as f64 / total_score * ratio * ratio * REF
        + (stages - 1) as f64 * HOP_SECS;
    if per_token <= 0.0 {
        0.0
    } else {
        round2(1.0 / per_token)
    }
}

/// Assign layer ranges proportional to offer_gb with an iterative cap:
/// a worker's slice may not exceed its offer; violators are capped at
/// floor(offer / per-layer GB) layers and the rest redistributed.
/// Returns None if the tier's layers cannot all be placed.
pub fn place(tier: &Tier, live: &[Worker]) -> Option<Vec<Stage>> {
    if live.is_empty() || tier.layers == 0 {
        return None;
    }
    let per_layer = tier.weights_gb / tier.layers as f64;
    let cap = |w: &Worker| -> u32 {
        if per_layer <= 0.0 {
            tier.layers
        } else {
            (w.offer_gb() / per_layer).floor() as u32
        }
    };
    let mut assigned: HashMap<String, u32> = HashMap::new();
    let mut remaining = tier.layers;
    let mut pool: Vec<&Worker> = live.iter().collect();
    while remaining > 0 && !pool.is_empty() {
        let total_offer: f64 = pool.iter().map(|w| w.offer_gb()).sum();
        if total_offer <= 0.0 {
            return None;
        }
        // Proportional shares: floors + largest remainder.
        let mut shares: Vec<(String, u32, f64)> = pool
            .iter()
            .map(|w| {
                let raw = remaining as f64 * w.offer_gb() / total_offer;
                (w.worker_id.clone(), raw.floor() as u32, raw.fract())
            })
            .collect();
        let given: u32 = shares.iter().map(|s| s.1).sum();
        let mut leftover = remaining - given;
        shares.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        for s in shares.iter_mut() {
            if leftover == 0 {
                break;
            }
            s.1 += 1;
            leftover -= 1;
        }
        // Cap check.
        let mut capped_any = false;
        let mut next_pool: Vec<&Worker> = Vec::new();
        for w in &pool {
            let share = shares
                .iter()
                .find(|s| &s.0 == &w.worker_id)
                .map(|s| s.1)
                .unwrap_or(0);
            let already = *assigned.get(&w.worker_id).unwrap_or(&0);
            let max = cap(w);
            if already + share > max {
                let take = max.saturating_sub(already);
                if take > 0 {
                    *assigned.entry(w.worker_id.clone()).or_insert(0) += take;
                    remaining -= take;
                }
                capped_any = true;
                // capped workers leave the pool
            } else {
                next_pool.push(w);
            }
        }
        if !capped_any {
            for (wid, share, _) in &shares {
                if *share > 0 {
                    *assigned.entry(wid.clone()).or_insert(0) += share;
                }
            }
            remaining = 0;
            break;
        }
        pool = next_pool;
    }
    if remaining > 0 {
        return None;
    }
    let mut stages = Vec::new();
    let mut cursor = 0u32;
    for w in live {
        let n = *assigned.get(&w.worker_id).unwrap_or(&0);
        if n == 0 {
            continue;
        }
        stages.push(Stage {
            worker_id: w.worker_id.clone(),
            layer_start: cursor,
            layer_end: cursor + n,
            slice_gb: round2(tier.weights_gb * n as f64 / tier.layers as f64),
            is_first: false,
            is_last: false,
        });
        cursor += n;
    }
    if let Some(first) = stages.first_mut() {
        first.is_first = true;
    }
    if let Some(last) = stages.last_mut() {
        last.is_last = true;
    }
    Some(stages)
}

/// Placement feasibility without the speed floor (used by the
/// re-split / contraction policy).
fn placeable(tier: &Tier, snap: &Snapshot) -> Option<Vec<Stage>> {
    if tier.weights_gb > 0.85 * snap.usable_gb || tier.min_worker_gb > snap.max_worker_gb {
        return None;
    }
    place(tier, &snap.live)
}

/// The smallest tier (by weights) is the unconditional fallback
/// (Gabriel, Jan 2, 2027): it carries NO speed gate. While at least
/// one worker is live and a placement fits, the pool always serves
/// the smallest tier — "nothing runs" must not exist. Speed floors
/// govern only how far ABOVE the bottom rung the pool can climb.
pub fn qualifies(tier: &Tier, snap: &Snapshot, floor_exempt: bool) -> Option<(Vec<Stage>, f64)> {
    let stages = placeable(tier, snap)?;
    let predicted = predicted_tok_s(tier, snap.total_score, stages.len());
    if floor_exempt || predicted >= tier.min_tok_s {
        Some((stages, predicted))
    } else {
        None
    }
}

fn bottom_tier_id(tiers: &[Tier]) -> Option<String> {
    tiers
        .iter()
        .min_by(|a, b| {
            a.weights_gb
                .partial_cmp(&b.weights_gb)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|t| t.id.clone())
}

fn candidate(state: &State, snap: &Snapshot) -> Option<(Tier, Vec<Stage>, f64)> {
    let bottom = bottom_tier_id(&state.tiers);
    let mut tiers = state.tiers.clone();
    tiers.sort_by(|a, b| {
        b.weights_gb
            .partial_cmp(&a.weights_gb)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for tier in tiers {
        let exempt = bottom.as_deref() == Some(tier.id.as_str());
        if let Some((stages, predicted)) = qualifies(&tier, snap, exempt) {
            return Some((tier, stages, predicted));
        }
    }
    None
}

fn tier_by_id<'a>(tiers: &'a [Tier], id: &str) -> Option<&'a Tier> {
    tiers.iter().find(|t| t.id == id)
}

fn tier_rank(tiers: &[Tier], id: &str) -> f64 {
    tier_by_id(tiers, id).map(|t| t.weights_gb).unwrap_or(0.0)
}

// ---------- persistence + events ----------

impl State {
    fn save_workers(&self) {
        let mut list: Vec<&Worker> = self.workers.values().collect();
        list.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        if let Ok(text) = serde_json::to_string_pretty(&list) {
            let _ = std::fs::write(self.dir.join("workers.json"), text);
        }
    }
    fn save_plan(&self) {
        if let Ok(text) = serde_json::to_string_pretty(&self.plan) {
            let _ = std::fs::write(self.dir.join("plan.json"), text);
        }
    }
    fn event(&self, from: Option<&str>, to: Option<&str>, reason: &str) {
        let line = serde_json::json!({
            "ts": now(), "event": "plan_change",
            "from_tier": from, "to_tier": to, "reason": reason
        });
        println!(
            "[ply-orchestrate] plan change: {:?} -> {:?} ({})",
            from, to, reason
        );
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("events.log"))
        {
            let _ = writeln!(f, "{}", line);
        }
    }
    fn apply_plan(&mut self, plan: Plan, reason: &str) {
        let from = self.plan.tier_id.clone();
        let to = plan.tier_id.clone();
        if from == to && self.plan.stages == plan.stages {
            return; // no actual change
        }
        self.plan = Plan {
            reason: reason.to_string(),
            ..plan
        };
        self.plan_changed_at = now();
        self.upgrade_candidate = None;
        self.loss_since = None;
        self.pending = None;
        self.save_plan();
        self.event(from.as_deref(), to.as_deref(), reason);
    }
}

// ---------- lease + tier-change state machine ----------

fn prune(state: &mut State, t: u64) {
    let lease = state.cfg.lease_secs;
    let dead: Vec<String> = state
        .workers
        .values()
        .filter(|w| t.saturating_sub(w.last_seen) > lease)
        .map(|w| w.worker_id.clone())
        .collect();
    for id in &dead {
        println!("[ply-orchestrate] worker {} lease expired, pruned", id);
        state.workers.remove(id);
    }
    if !dead.is_empty() {
        state.save_workers();
    }
}

/// Initial-placement settle: while the pool has no plan at all, the
/// first placement waits until the newest live worker registered at
/// least `settle` seconds ago, so machines that start together are
/// placed together instead of the first registrant winning a
/// single-stage plan the anti-churn rule would then freeze.
/// Returns the seconds remaining, or None when placement may proceed.
pub fn settle_remaining(t: u64, newest_registered_at: u64, settle: u64) -> Option<u64> {
    if settle == 0 {
        return None;
    }
    let waited = t.saturating_sub(newest_registered_at);
    if waited < settle {
        Some(settle - waited)
    } else {
        None
    }
}

/// The deliberate tier-change policy (design-build-v01.md): joins and
/// leaves update the snapshot immediately, but tier changes wait for
/// the stability window + dwell; a loss first triggers a same-tier
/// re-split after the grace period; contraction only when the current
/// tier has no placement at all.
fn replan(state: &mut State, t: u64) {
    prune(state, t);
    let snap = snapshot(&state.workers);
    let cand = candidate(state, &snap);
    let cur_id = state.plan.tier_id.clone();

    let cur_id = match cur_id {
        None => {
            state.upgrade_candidate = None;
            state.loss_since = None;
            // Settle window for the FIRST placement only (see
            // settle_remaining): a pool assembling right now places
            // together; an existing plan is never churned by this.
            let newest_reg = state
                .workers
                .values()
                .map(|w| w.registered_at)
                .max()
                .unwrap_or(0);
            if !state.workers.is_empty() {
                if let Some(rem) = settle_remaining(t, newest_reg, state.cfg.settle_secs) {
                    state.pending = Some(serde_json::json!({
                        "candidate_tier": cand.as_ref().map(|c| c.0.id.clone()),
                        "since": newest_reg,
                        "reason": format!(
                            "initial placement: settling {}s more (pool assembling)",
                            rem
                        )
                    }));
                    return;
                }
            }
            if let Some((tier, stages, predicted)) = cand {
                let plan = Plan {
                    tier_id: Some(tier.id.clone()),
                    model: Some(tier.model.clone()),
                    source_url: Some(tier.source_url.clone()),
                    predicted_tok_s: predicted,
                    stages,
                    created_at: t,
                    reason: String::new(),
                };
                state.pending = None;
                state.apply_plan(plan, "initial placement");
            } else if !state.plan.stages.is_empty() || state.plan.reason != "no tier qualifies" {
                state.plan = Plan::null("no tier qualifies");
                state.plan_changed_at = t;
                state.save_plan();
            }
            return;
        }
        Some(id) => id,
    };

    let cur_tier = match tier_by_id(&state.tiers, &cur_id) {
        Some(tier) => tier.clone(),
        None => return,
    };
    // Is the current placement still feasible on the live set?
    let stage_workers_live = state
        .plan
        .stages
        .iter()
        .all(|s| state.workers.contains_key(&s.worker_id));
    let slices_fit = state.plan.stages.iter().all(|s| {
        state
            .workers
            .get(&s.worker_id)
            .map(|w| s.slice_gb <= w.offer_gb() + 1e-9)
            .unwrap_or(false)
    });
    let cur_feasible = stage_workers_live && slices_fit && !state.plan.stages.is_empty();

    if cur_feasible {
        state.loss_since = None;
        match &cand {
            Some((tier, stages, predicted))
                if tier_rank(&state.tiers, &tier.id) > tier_rank(&state.tiers, &cur_id) =>
            {
                // Upgrade candidate: record it, wait out stability + dwell.
                let since = match &state.upgrade_candidate {
                    Some((id, since)) if *id == tier.id => *since,
                    _ => {
                        state.upgrade_candidate = Some((tier.id.clone(), t));
                        t
                    }
                };
                let stable_for = t.saturating_sub(since);
                let dwell_for = t.saturating_sub(state.plan_changed_at);
                state.pending = Some(serde_json::json!({
                    "candidate_tier": tier.id,
                    "since": since,
                    "reason": format!(
                        "upgrade pending: stable {}s of {}s required, dwell {}s of {}s required",
                        stable_for, state.cfg.stable_secs, dwell_for, state.cfg.dwell_secs
                    )
                }));
                if stable_for >= state.cfg.stable_secs && dwell_for >= state.cfg.dwell_secs {
                    let plan = Plan {
                        tier_id: Some(tier.id.clone()),
                        model: Some(tier.model.clone()),
                        source_url: Some(tier.source_url.clone()),
                        predicted_tok_s: *predicted,
                        stages: stages.clone(),
                        created_at: t,
                        reason: String::new(),
                    };
                    let reason = format!("upgrade: stable candidate {}", tier.id);
                    state.apply_plan(plan, &reason);
                }
            }
            _ => {
                // Candidate <= current and current placement is fine:
                // membership churn alone changes nothing.
                state.upgrade_candidate = None;
                state.pending = None;
            }
        }
        return;
    }

    // Current placement infeasible (a stage worker was lost or shrank).
    state.upgrade_candidate = None;
    let loss_since = *state.loss_since.get_or_insert(t);
    let waited = t.saturating_sub(loss_since);
    state.pending = Some(serde_json::json!({
        "candidate_tier": cand.as_ref().map(|c| c.0.id.clone()),
        "since": loss_since,
        "reason": format!(
            "current placement infeasible: re-split grace {}s of {}s elapsed",
            waited, state.cfg.grace_secs
        )
    }));
    if waited < state.cfg.grace_secs {
        return;
    }
    state.loss_since = None;
    state.pending = None;
    // First response: re-split the SAME tier across the survivors.
    if let Some(stages) = placeable(&cur_tier, &snap) {
        let predicted = predicted_tok_s(&cur_tier, snap.total_score, stages.len());
        let plan = Plan {
            tier_id: Some(cur_tier.id.clone()),
            model: Some(cur_tier.model.clone()),
            source_url: Some(cur_tier.source_url.clone()),
            predicted_tok_s: predicted,
            stages,
            created_at: t,
            reason: String::new(),
        };
        state.apply_plan(plan, "resplit: same tier after worker loss, grace elapsed");
        return;
    }
    // Same tier cannot be placed at all: contract (dwell exception).
    match cand {
        Some((tier, stages, predicted)) => {
            let plan = Plan {
                tier_id: Some(tier.id.clone()),
                model: Some(tier.model.clone()),
                source_url: Some(tier.source_url.clone()),
                predicted_tok_s: predicted,
                stages,
                created_at: t,
                reason: String::new(),
            };
            state.apply_plan(plan, "contract: current tier infeasible");
        }
        None => {
            let mut plan = Plan::null("no tier qualifies");
            plan.created_at = t;
            state.apply_plan(plan, "contract: current tier infeasible, nothing qualifies");
        }
    }
}

/// Parse an agent_version probe string ("0.4.0") into (major, minor,
/// patch). Non-numeric suffixes are ignored per component.
fn parse_version(v: &str) -> (u64, u64, u64) {
    let mut parts = v.split('.').map(|p| {
        p.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse::<u64>()
            .unwrap_or(0)
    });
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

/// The native per-stage runtime shipped in ply-agent 0.4.0; an agent
/// is native-capable iff its reported version is >= that.
pub fn agent_native_capable(probe: &serde_json::Value) -> bool {
    probe
        .get("agent_version")
        .and_then(|v| v.as_str())
        .map(|v| parse_version(v) >= (0, 4, 0))
        .unwrap_or(false)
}

fn assignment_for(state: &State, worker_id: &str) -> Option<Assignment> {
    let stage = state.plan.stages.iter().find(|s| s.worker_id == worker_id)?;
    let tier_id = state.plan.tier_id.as_ref()?;
    let tier = tier_by_id(&state.tiers, tier_id)?;
    let native = tier.native
        && state
            .workers
            .get(worker_id)
            .map(|w| agent_native_capable(&w.probe))
            .unwrap_or(false);
    Some(Assignment {
        tier_id: tier.id.clone(),
        model: tier.model.clone(),
        source_url: tier.source_url.clone(),
        layer_start: stage.layer_start,
        layer_end: stage.layer_end,
        layers_total: tier.layers,
        slice_gb: stage.slice_gb,
        is_first: stage.is_first,
        is_last: stage.is_last,
        runtime: if native {
            Some("native".to_string())
        } else {
            None
        },
    })
}

// ---------- OpenAI gateway: API keys ----------
//
// The API plane (/v1/*) and the control plane (registry) use SEPARATE
// credentials (Gabriel, Jan 2, 2027): /v1/* is authenticated by
// per-consumer API keys, OpenAI-style (`Authorization: Bearer <key>`),
// issued/revoked with the `keys` CLI subcommands. The PLY_TOKEN
// registry token does NOT authenticate /v1 routes, and API keys do
// not authenticate registry routes.
//
// keys.json lives in the state dir and stores SHA-256 hashes only —
// a plaintext key exists exactly once, in the output of
// `keys create`. The running server re-reads the file when its
// (mtime, len) changes, so key admin works against a live server
// with no IPC. Usage counts are kept in memory and flushed to disk
// at most every ~10 s (and on the background tick): a crash may
// lose a few counts, by design (see README).

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApiKey {
    pub id: String,
    pub name: String,
    pub key_hash: String,
    pub created_at: u64,
    pub revoked: bool,
    pub request_count: u64,
    pub last_used_at: u64, // 0 = never used
}

#[derive(Serialize, Deserialize, Default)]
struct KeysFile {
    keys: Vec<ApiKey>,
}

fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    let mut f = std::fs::File::open("/dev/urandom").expect("open /dev/urandom");
    f.read_exact(&mut buf).expect("read /dev/urandom");
    buf
}

/// A fresh API key: `ply-` + 48 hex chars from 24 CSPRNG bytes.
fn generate_api_key() -> String {
    format!("ply-{}", hex_encode(&random_bytes(24)))
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub struct KeyStore {
    path: PathBuf,
    keys: Vec<ApiKey>,
    /// (mtime, len) of keys.json as last loaded or saved by us.
    stamp: Option<(std::time::SystemTime, u64)>,
    dirty: bool,
    last_flush: u64,
}

impl KeyStore {
    fn load(dir: &std::path::Path) -> KeyStore {
        let path = dir.join("keys.json");
        let keys = Self::read_keys(&path);
        let stamp = Self::file_stamp(&path);
        KeyStore {
            path,
            keys,
            stamp,
            dirty: false,
            last_flush: now(),
        }
    }

    fn file_stamp(path: &PathBuf) -> Option<(std::time::SystemTime, u64)> {
        std::fs::metadata(path)
            .ok()
            .and_then(|m| m.modified().ok().map(|mt| (mt, m.len())))
    }

    fn read_keys(path: &PathBuf) -> Vec<ApiKey> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str::<KeysFile>(&text)
                .map(|f| f.keys)
                .unwrap_or_default(),
            Err(_) => Vec::new(),
        }
    }

    /// Pick up external changes (the `keys` CLI run against a live
    /// server). Disk wins over unflushed in-memory counts.
    fn reload_if_changed(&mut self) {
        let cur = Self::file_stamp(&self.path);
        if cur != self.stamp {
            self.keys = Self::read_keys(&self.path);
            self.stamp = cur;
            self.dirty = false;
        }
    }

    fn save(&mut self) {
        let file = KeysFile {
            keys: self.keys.clone(),
        };
        if let Ok(text) = serde_json::to_string_pretty(&file) {
            // Write-then-rename so a concurrent reader never sees a
            // torn file.
            let tmp = self.path.with_extension("json.tmp");
            if std::fs::write(&tmp, text).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            }
        }
        self.stamp = Self::file_stamp(&self.path);
        self.dirty = false;
        self.last_flush = now();
    }

    /// Flush pending usage counts, at most once per ~10 s.
    fn maybe_flush(&mut self, t: u64) {
        if self.dirty && t.saturating_sub(self.last_flush) >= 10 {
            self.save();
        }
    }

    /// Check a presented plaintext key. On success, attribute the
    /// request (count + last-used) and return true. Missing, unknown
    /// and revoked keys are indistinguishable to the caller.
    fn authenticate(&mut self, presented: &str, t: u64) -> bool {
        self.reload_if_changed();
        let hash = sha256_hex(presented.as_bytes());
        let idx = self
            .keys
            .iter()
            .position(|k| !k.revoked && ct_eq(k.key_hash.as_bytes(), hash.as_bytes()));
        match idx {
            Some(i) => {
                self.keys[i].request_count += 1;
                self.keys[i].last_used_at = t;
                self.dirty = true;
                self.maybe_flush(t);
                true
            }
            None => false,
        }
    }

    /// Create a key, persist immediately, return (record, plaintext).
    /// The plaintext is shown once by the CLI and never stored.
    fn create(&mut self, name: &str, t: u64) -> (ApiKey, String) {
        self.reload_if_changed();
        let plain = generate_api_key();
        let rec = ApiKey {
            id: hex_encode(&random_bytes(4)),
            name: name.to_string(),
            key_hash: sha256_hex(plain.as_bytes()),
            created_at: t,
            revoked: false,
            request_count: 0,
            last_used_at: 0,
        };
        self.keys.push(rec.clone());
        self.save();
        (rec, plain)
    }

    fn revoke(&mut self, id: &str) -> bool {
        self.reload_if_changed();
        match self.keys.iter_mut().find(|k| k.id == id) {
            Some(k) => {
                k.revoked = true;
                self.save();
                true
            }
            None => false,
        }
    }
}

/// `ply-orchestrate keys ...` — admin against the state dir. Works
/// whether or not the server is running (a running server reloads
/// keys.json on change).
fn keys_cli(args: &[String]) -> i32 {
    let dir = state_dir();
    let _ = std::fs::create_dir_all(&dir);
    match args.first().map(|s| s.as_str()) {
        Some("create") => {
            let name = match args.get(1) {
                Some(n) => n.clone(),
                None => {
                    eprintln!("usage: ply-orchestrate keys create <name>");
                    return 2;
                }
            };
            let mut store = KeyStore::load(&dir);
            let (rec, plain) = store.create(&name, now());
            println!("API key created for '{}' (id {}):", name, rec.id);
            println!();
            println!("  {}", plain);
            println!();
            println!("Store it now — it will not be shown again.");
            println!("Revoke with: ply-orchestrate keys revoke {}", rec.id);
            0
        }
        Some("list") => {
            let store = KeyStore::load(&dir);
            if store.keys.is_empty() {
                println!("no API keys");
                return 0;
            }
            println!(
                "{:<10} {:<24} {:<12} {:<8} {:<9} {}",
                "ID", "NAME", "CREATED", "REVOKED", "REQUESTS", "LAST_USED"
            );
            for k in &store.keys {
                println!(
                    "{:<10} {:<24} {:<12} {:<8} {:<9} {}",
                    k.id,
                    k.name,
                    k.created_at,
                    k.revoked,
                    k.request_count,
                    if k.last_used_at == 0 {
                        "-".to_string()
                    } else {
                        k.last_used_at.to_string()
                    }
                );
            }
            0
        }
        Some("revoke") => {
            let id = match args.get(1) {
                Some(i) => i.clone(),
                None => {
                    eprintln!("usage: ply-orchestrate keys revoke <id>");
                    return 2;
                }
            };
            let mut store = KeyStore::load(&dir);
            if store.revoke(&id) {
                println!("revoked key {}", id);
                0
            } else {
                eprintln!("no such key id: {}", id);
                1
            }
        }
        _ => {
            eprintln!("usage: ply-orchestrate keys <create <name> | list | revoke <id>>");
            2
        }
    }
}

// ---------- OpenAI gateway: proxy ----------

const INVALID_KEY_BODY: &str = "{\"error\":{\"message\":\"invalid api key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}";

fn openai_error_json(message: &str) -> String {
    serde_json::json!({
        "error": {"message": message, "type": "server_error", "code": null}
    })
    .to_string()
}

/// Extract the Bearer credential. Request headers are lowercased
/// wholesale by read_request, so this is case-insensitive in effect;
/// API keys are lowercase hex by construction.
fn bearer_token(req: &Request) -> Option<String> {
    req.headers
        .lines()
        .find_map(|l| l.strip_prefix("authorization:"))
        .and_then(|v| v.trim().strip_prefix("bearer "))
        .map(|v| v.trim().to_string())
}

/// Authenticate a /v1 request against the API key store ONLY. The
/// PLY_TOKEN registry token is not consulted here, by design.
fn v1_auth(st: &mut State, req: &Request, t: u64) -> bool {
    match bearer_token(req) {
        Some(key) => st.keys.authenticate(&key, t),
        None => false,
    }
}

fn models_json(plan: &Plan) -> serde_json::Value {
    let data: Vec<serde_json::Value> = match &plan.tier_id {
        Some(tier_id) => vec![serde_json::json!({
            "id": tier_id,
            "object": "model",
            "created": plan.created_at,
            "owned_by": "ply"
        })],
        None => Vec::new(),
    };
    serde_json::json!({"object": "list", "data": data})
}

fn parse_driver_url(url: &str) -> Option<(String, u16)> {
    let rest = url.strip_prefix("http://")?;
    let authority = rest.split('/').next()?;
    match authority.rsplit_once(':') {
        Some((host, port)) => Some((host.to_string(), port.parse().ok()?)),
        None => Some((authority.to_string(), 80)),
    }
}

enum ProxyOutcome {
    /// Response relayed (or the client went away mid-relay).
    Done,
    /// Driver could not be reached before anything was sent to the
    /// client; the caller should answer 503.
    Unreachable(String),
}

/// Streaming reverse proxy to the serving pipeline endpoint. Its
/// status line and headers are relayed (Connection rewritten to
/// close), then the body is copied through in chunks as it arrives
/// — SSE chunk framing passes through untouched for the client to
/// decode. The client's credentials are NOT forwarded past the
/// gateway: the endpoint sits inside the deployment's trust
/// boundary and the gateway is the access-control point.
fn proxy_to_driver(
    client: &mut TcpStream,
    driver_url: &str,
    path: &str,
    content_type: &str,
    body: &str,
) -> ProxyOutcome {
    let (host, port) = match parse_driver_url(driver_url) {
        Some(v) => v,
        None => {
            return ProxyOutcome::Unreachable(format!("bad PLY_DRIVER_URL {:?}", driver_url));
        }
    };
    let mut drv = match TcpStream::connect((host.as_str(), port)) {
        Ok(s) => s,
        Err(e) => return ProxyOutcome::Unreachable(e.to_string()),
    };
    let _ = drv.set_nodelay(true);
    let fwd = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path, host, port, content_type, body.len(), body
    );
    if drv.write_all(fwd.as_bytes()).is_err() {
        return ProxyOutcome::Unreachable("failed to send request to driver".to_string());
    }
    // Read the driver's response head (status line + headers),
    // keeping any body bytes that arrived with it.
    let mut head: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    let header_end = loop {
        match drv.read(&mut byte) {
            Ok(0) => return ProxyOutcome::Done, // driver closed with no response
            Ok(_) => {
                head.push(byte[0]);
                if head.len() > 65536 {
                    return ProxyOutcome::Done;
                }
                if let Some(pos) = find_subslice(&head, b"\r\n\r\n") {
                    break pos + 4;
                }
            }
            Err(_) => return ProxyOutcome::Done,
        }
    };
    let head_text = String::from_utf8_lossy(&head[..header_end]).to_string();
    let mut out = String::new();
    for (i, line) in head_text.lines().enumerate() {
        if line.is_empty() {
            continue; // the terminating blank line is re-added below
        }
        if i > 0 && line.to_lowercase().starts_with("connection:") {
            continue; // rewritten below
        }
        out.push_str(line);
        out.push_str("\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");
    if client.write_all(out.as_bytes()).is_err() {
        return ProxyOutcome::Done;
    }
    if client.write_all(&head[header_end..]).is_err() {
        return ProxyOutcome::Done;
    }
    // Relay the body incrementally until the driver closes.
    let mut buf = [0u8; 8192];
    loop {
        match drv.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if client.write_all(&buf[..n]).is_err() {
                    break; // client disconnected mid-stream: stop
                }
                let _ = client.flush();
            }
            Err(_) => break,
        }
    }
    ProxyOutcome::Done
}

// ---------- stage driver (the serving pipeline endpoint) ----------
//
// The driver is what PLY_DRIVER_URL points at: a loopback listener
// (PLY_DRIVER_ADDR, default 127.0.0.1:7951) inside this same process
// that executes completion requests by driving the plan's stages —
// stage 0 embeds, each stage runs only its own layers, the last
// stage samples — and speaks the OpenAI protocol back to the
// gateway. It holds NO weights and NO model file. The only
// model-adjacent artifact it keeps is the tier's tokenizer.json,
// which is vocabulary data (token strings and merge rules, a few MB
// of JSON), downloaded once from the tier's `tokenizer_url` into the
// state dir and cached. Tokenization and orchestration are not
// weights; the model itself exists only as slices on the workers.
//
// Generation is greedy: the stages' /sample returns the argmax
// token. Sampling parameters in requests (temperature, top_p, ...)
// are accepted for client compatibility but do not change the
// output in this runtime.

const DRIVER_DEFAULT_MAX_TOKENS: u64 = 256;
const DRIVER_MAX_TOKENS_CAP: u64 = 1024;
const QWEN_CHATML_SYSTEM: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Wrap OpenAI chat messages in the Qwen2.5 ChatML template. If the
/// conversation has no system message, Qwen2.5's default system
/// prompt is supplied, matching the model's own chat template.
pub fn chatml_prompt(messages: &[serde_json::Value]) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".to_string());
    }
    let mut out = String::new();
    let has_system = messages
        .iter()
        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"));
    if !has_system {
        out.push_str("<|im_start|>system\n");
        out.push_str(QWEN_CHATML_SYSTEM);
        out.push_str("<|im_end|>\n");
    }
    for m in messages {
        let role = m
            .get("role")
            .and_then(|r| r.as_str())
            .ok_or("each message needs a role")?;
        let content = match m.get("content") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => {
                let mut s = String::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                        s.push_str(t);
                    }
                }
                s
            }
            _ => return Err("each message needs string content".to_string()),
        };
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
    }
    out.push_str("<|im_start|>assistant\n");
    Ok(out)
}

/// Incremental decode for streaming: decode all ids so far and emit
/// only the newly decodable suffix. Falls back to a common-prefix
/// diff if a decode ever rewrites an earlier character (partial
/// UTF-8 sequences at token boundaries).
pub fn decode_delta(
    tokenizer: &tokenizers::Tokenizer,
    ids: &[u32],
    emitted: &mut String,
) -> String {
    let full = tokenizer.decode(ids, true).unwrap_or_default();
    if let Some(rest) = full.strip_prefix(emitted.as_str()) {
        let d = rest.to_string();
        *emitted = full;
        return d;
    }
    let mut n = 0usize;
    for (a, b) in emitted.chars().zip(full.chars()) {
        if a == b {
            n += a.len_utf8();
        } else {
            break;
        }
    }
    let d = full[n..].to_string();
    *emitted = full;
    d
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Finish {
    Stop,
    Length,
}

impl Finish {
    fn as_str(&self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
        }
    }
}

/// One HTTP call to a stage server (raw TCP: stages speak plain
/// HTTP/1.1 with Content-Length and Connection: close).
fn stage_post(
    addr: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(u16, Vec<u8>), String> {
    let mut s = TcpStream::connect(addr)
        .map_err(|e| format!("stage {}: connect: {}", addr, e))?;
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(300)));
    let _ = s.set_write_timeout(Some(std::time::Duration::from_secs(60)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        path,
        addr,
        content_type,
        body.len()
    );
    s.write_all(req.as_bytes())
        .and_then(|_| s.write_all(body))
        .map_err(|e| format!("stage {}: write: {}", addr, e))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 16384];
    let header_end = loop {
        let n = s
            .read(&mut chunk)
            .map_err(|e| format!("stage {}: read: {}", addr, e))?;
        if n == 0 {
            return Err(format!("stage {}: closed without a response", addr));
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
            break p + 4;
        }
        if buf.len() > 1_000_000 {
            return Err(format!("stage {}: response head too large", addr));
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("stage {}: malformed status line", addr))?;
    let content_len: usize = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body_bytes = buf[header_end..].to_vec();
    while body_bytes.len() < content_len {
        let n = s
            .read(&mut chunk)
            .map_err(|e| format!("stage {}: read body: {}", addr, e))?;
        if n == 0 {
            break;
        }
        body_bytes.extend_from_slice(&chunk[..n]);
    }
    body_bytes.truncate(content_len);
    Ok((status, body_bytes))
}

fn stage_call(
    addr: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<Vec<u8>, String> {
    let (status, bytes) = stage_post(addr, path, content_type, body)?;
    if status != 200 {
        return Err(format!(
            "stage {} {} -> HTTP {}: {}",
            addr,
            path,
            status,
            String::from_utf8_lossy(&bytes)
        ));
    }
    Ok(bytes)
}

/// Drive one greedy generation through the stage pipeline: reset all
/// stages, prefill via stage 0's /embed + /forward through the rest,
/// then per token /sample at the last stage and feed the token back
/// through /embed. `on_token` fires for each generated (non-stop)
/// token. Returns the generated ids and why generation ended.
pub fn pipeline_tokens(
    stage_addrs: &[String],
    seq: &str,
    prompt_ids: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    mut on_token: impl FnMut(u32),
) -> Result<(Vec<u32>, Finish), String> {
    if stage_addrs.is_empty() {
        return Err("plan has no stages".to_string());
    }
    let q = format!("?seq={}", seq);
    for addr in stage_addrs {
        stage_call(addr, &format!("/reset{}", q), "application/json", b"")?;
    }
    let first = &stage_addrs[0];
    let last = &stage_addrs[stage_addrs.len() - 1];
    let embed = |ids: &[u32]| -> Result<Vec<u8>, String> {
        let body = serde_json::json!({"token_ids": ids}).to_string();
        stage_call(
            first,
            &format!("/embed{}", q),
            "application/json",
            body.as_bytes(),
        )
    };
    let forward_all = |mut hidden: Vec<u8>| -> Result<Vec<u8>, String> {
        for addr in &stage_addrs[1..] {
            hidden = stage_call(
                addr,
                &format!("/forward{}", q),
                "application/octet-stream",
                &hidden,
            )?;
        }
        Ok(hidden)
    };
    let mut hidden = forward_all(embed(prompt_ids)?)?;
    let mut generated: Vec<u32> = Vec::new();
    for _ in 0..max_tokens {
        let resp = stage_call(
            last,
            &format!("/sample{}", q),
            "application/octet-stream",
            &hidden,
        )?;
        let v: serde_json::Value =
            serde_json::from_slice(&resp).map_err(|e| format!("stage sample reply: {}", e))?;
        let token = v
            .get("token")
            .and_then(|t| t.as_u64())
            .ok_or("stage sample reply missing token")? as u32;
        if stop_ids.contains(&token) {
            return Ok((generated, Finish::Stop));
        }
        generated.push(token);
        on_token(token);
        if generated.len() >= max_tokens {
            break;
        }
        hidden = forward_all(embed(&[token])?)?;
    }
    Ok((generated, Finish::Length))
}

/// Download a URL's body (plain GET; redirects followed by ureq).
/// Used only for tokenizer.json — vocabulary data, never weights.
/// TLS roots are WebPKI by default; PLY_TLS_PLATFORM_ROOTS selects
/// the platform verifier (system root store) for networks whose TLS
/// is intercepted by a proxy CA the machine itself trusts.
fn http_get_bytes(url: &str) -> Result<Vec<u8>, String> {
    let mut tls = ureq::tls::TlsConfig::builder();
    if std::env::var_os("PLY_TLS_PLATFORM_ROOTS").is_some() {
        tls = tls.root_certs(ureq::tls::RootCerts::PlatformVerifier);
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(120)))
        .http_status_as_error(false)
        .tls_config(tls.build())
        .build()
        .into();
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("GET {}: {}", url, e))?;
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(format!("GET {} -> HTTP {}", url, status));
    }
    let mut body = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut body)
        .map_err(|e| format!("read {}: {}", url, e))?;
    Ok(body)
}

pub struct Driver {
    state: Arc<Mutex<State>>,
    tokenizers: Mutex<HashMap<String, Arc<tokenizers::Tokenizer>>>,
    seq_counter: std::sync::atomic::AtomicU64,
}

#[derive(Debug)]
struct ServingCtx {
    tier: Tier,
    stage_addrs: Vec<String>,
}

fn serving_ctx(state: &State) -> Result<ServingCtx, String> {
    let tier_id = state
        .plan
        .tier_id
        .clone()
        .ok_or_else(|| "no tier is currently serving".to_string())?;
    let tier = tier_by_id(&state.tiers, &tier_id)
        .ok_or_else(|| format!("serving tier {} not in the manifest", tier_id))?
        .clone();
    if state.plan.stages.is_empty() {
        return Err(format!("tier {} has an empty stage plan", tier_id));
    }
    let mut stage_addrs = Vec::with_capacity(state.plan.stages.len());
    for s in &state.plan.stages {
        let w = state
            .workers
            .get(&s.worker_id)
            .ok_or_else(|| format!("stage worker {} is not registered", s.worker_id))?;
        let addr = w.stage_addr.clone().ok_or_else(|| {
            format!(
                "stage worker {} has not advertised a native stage address",
                s.worker_id
            )
        })?;
        stage_addrs.push(addr);
    }
    Ok(ServingCtx { tier, stage_addrs })
}

impl Driver {
    /// The tier's tokenizer, downloaded once from its tokenizer_url
    /// and cached (memory + state dir). The file is vocabulary data —
    /// token strings and merge rules — not model weights.
    fn tokenizer_for(&self, tier: &Tier) -> Result<Arc<tokenizers::Tokenizer>, String> {
        if let Some(t) = self.tokenizers.lock().unwrap().get(&tier.id) {
            return Ok(Arc::clone(t));
        }
        let url = tier.tokenizer_url.as_ref().ok_or_else(|| {
            format!("tier {} has no tokenizer_url in the manifest", tier.id)
        })?;
        let dir = {
            let st = self.state.lock().unwrap();
            st.dir.join("tokenizers")
        };
        let path = dir.join(format!("{}.json", tier.id));
        if !path.exists() {
            let bytes = http_get_bytes(url)?;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
            println!(
                "[ply-orchestrate] driver: cached tokenizer for {} ({} bytes of vocabulary data) at {}",
                tier.id,
                bytes.len(),
                path.display()
            );
        }
        let tok = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| format!("load tokenizer {}: {}", path.display(), e))?;
        let tok = Arc::new(tok);
        self.tokenizers
            .lock()
            .unwrap()
            .insert(tier.id.clone(), Arc::clone(&tok));
        Ok(tok)
    }
}

fn respond_ct(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
}

fn driver_error(stream: &mut TcpStream, status: u16, message: &str) {
    respond_ct(
        stream,
        status,
        "application/json",
        openai_error_json(message).as_bytes(),
    );
}

fn write_chunk(stream: &mut TcpStream, data: &str) -> bool {
    let framed = format!("{:x}\r\n{}\r\n", data.len(), data);
    stream.write_all(framed.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: serde_json::Value,
    finish: Option<&str>,
) -> String {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
    })
    .to_string()
}

fn completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish: Option<&str>,
) -> String {
    serde_json::json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": finish}]
    })
    .to_string()
}

fn driver_handle(drv: &Arc<Driver>, mut stream: TcpStream) {
    let req = match read_request(&mut stream) {
        Some(r) => r,
        None => return,
    };
    let path = req.path.split('?').next().unwrap_or("").to_string();
    let is_chat = match path.as_str() {
        "/v1/chat/completions" => true,
        "/v1/completions" => false,
        _ => {
            driver_error(&mut stream, 404, "unknown driver route");
            return;
        }
    };
    if req.method != "POST" {
        driver_error(&mut stream, 400, "completions require POST");
        return;
    }
    let body: serde_json::Value = match serde_json::from_str(&req.body) {
        Ok(v) => v,
        Err(e) => {
            driver_error(&mut stream, 400, &format!("invalid JSON body: {}", e));
            return;
        }
    };
    let want_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(DRIVER_DEFAULT_MAX_TOKENS)
        .clamp(1, DRIVER_MAX_TOKENS_CAP) as usize;

    // Snapshot the serving context under a short lock (replanning
    // first so a just-formed plan is visible); generation itself
    // runs lock-free.
    let ctx = {
        let mut st = drv.state.lock().unwrap();
        replan(&mut st, now());
        serving_ctx(&st)
    };
    let ctx = match ctx {
        Ok(c) => c,
        Err(e) => {
            driver_error(&mut stream, 503, &e);
            return;
        }
    };
    let tokenizer = match drv.tokenizer_for(&ctx.tier) {
        Ok(t) => t,
        Err(e) => {
            driver_error(&mut stream, 503, &e);
            return;
        }
    };
    let prompt_text = if is_chat {
        let messages = match body.get("messages").and_then(|m| m.as_array()) {
            Some(m) => m.clone(),
            None => {
                driver_error(&mut stream, 400, "chat completions require a messages array");
                return;
            }
        };
        match chatml_prompt(&messages) {
            Ok(p) => p,
            Err(e) => {
                driver_error(&mut stream, 400, &e);
                return;
            }
        }
    } else {
        match body.get("prompt").and_then(|p| p.as_str()) {
            Some(p) => p.to_string(),
            None => {
                driver_error(&mut stream, 400, "completions require a string prompt");
                return;
            }
        }
    };
    let prompt_ids: Vec<u32> = match tokenizer.encode(prompt_text.as_str(), false) {
        Ok(enc) => enc.get_ids().to_vec(),
        Err(e) => {
            driver_error(&mut stream, 503, &format!("tokenize prompt: {}", e));
            return;
        }
    };
    if prompt_ids.is_empty() {
        driver_error(&mut stream, 400, "prompt tokenizes to zero tokens");
        return;
    }
    let mut stop_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .collect();
    if stop_ids.is_empty() {
        stop_ids = vec![151645, 151643];
    }
    let created = now();
    let model = ctx.tier.id.clone();
    let req_id = format!(
        "{}-{}-{}",
        if is_chat { "chatcmpl" } else { "cmpl" },
        created,
        drv.seq_counter
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    );
    let seq = format!("drv-{}-{}", created, req_id.rsplit('-').next().unwrap_or("0"));

    if !want_stream {
        match pipeline_tokens(&ctx.stage_addrs, &seq, &prompt_ids, max_tokens, &stop_ids, |_| {}) {
            Ok((generated, finish)) => {
                let text = tokenizer.decode(&generated, true).unwrap_or_default();
                let usage = serde_json::json!({
                    "prompt_tokens": prompt_ids.len(),
                    "completion_tokens": generated.len(),
                    "total_tokens": prompt_ids.len() + generated.len()
                });
                let resp = if is_chat {
                    serde_json::json!({
                        "id": req_id, "object": "chat.completion", "created": created,
                        "model": model,
                        "choices": [{"index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": finish.as_str()}],
                        "usage": usage
                    })
                } else {
                    serde_json::json!({
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": model,
                        "choices": [{"index": 0, "text": text,
                            "finish_reason": finish.as_str()}],
                        "usage": usage
                    })
                };
                respond_ct(
                    &mut stream,
                    200,
                    "application/json",
                    resp.to_string().as_bytes(),
                );
            }
            Err(e) => driver_error(&mut stream, 503, &e),
        }
        return;
    }

    // Streaming: SSE headers go out only once the first token is in
    // hand, so a pipeline failure before that still answers a clean
    // 503 JSON instead of a broken stream.
    let mut header_sent = false;
    let mut gen_ids: Vec<u32> = Vec::new();
    let mut emitted = String::new();
    let stream_ref = &mut stream;
    let result = pipeline_tokens(
        &ctx.stage_addrs,
        &seq,
        &prompt_ids,
        max_tokens,
        &stop_ids,
        |token| {
            gen_ids.push(token);
            if !header_sent {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                if stream_ref.write_all(head.as_bytes()).is_err() {
                    return;
                }
                header_sent = true;
                if is_chat {
                    let first = chat_chunk(
                        &req_id,
                        created,
                        &model,
                        serde_json::json!({"role": "assistant", "content": ""}),
                        None,
                    );
                    write_chunk(stream_ref, &format!("data: {}\n\n", first));
                }
            }
            let delta = decode_delta(&tokenizer, &gen_ids, &mut emitted);
            if delta.is_empty() {
                return;
            }
            let chunk = if is_chat {
                chat_chunk(
                    &req_id,
                    created,
                    &model,
                    serde_json::json!({"content": delta}),
                    None,
                )
            } else {
                completion_chunk(&req_id, created, &model, &delta, None)
            };
            write_chunk(stream_ref, &format!("data: {}\n\n", chunk));
        },
    );
    match result {
        Ok((_generated, finish)) => {
            if !header_sent {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(head.as_bytes());
                if is_chat {
                    let first = chat_chunk(
                        &req_id,
                        created,
                        &model,
                        serde_json::json!({"role": "assistant", "content": ""}),
                        None,
                    );
                    write_chunk(&mut stream, &format!("data: {}\n\n", first));
                }
            }
            let final_chunk = if is_chat {
                chat_chunk(
                    &req_id,
                    created,
                    &model,
                    serde_json::json!({}),
                    Some(finish.as_str()),
                )
            } else {
                completion_chunk(&req_id, created, &model, "", Some(finish.as_str()))
            };
            write_chunk(&mut stream, &format!("data: {}\n\n", final_chunk));
            write_chunk(&mut stream, "data: [DONE]\n\n");
            let _ = stream.write_all(b"0\r\n\r\n");
        }
        Err(e) => {
            if header_sent {
                // The stream is already committed; just end it.
                let _ = stream.write_all(b"0\r\n\r\n");
                eprintln!("[ply-orchestrate] driver: stream aborted mid-generation: {}", e);
            } else {
                driver_error(&mut stream, 503, &e);
            }
        }
    }
}

/// The stage-driver listener: PLY_DRIVER_ADDR (default
/// 127.0.0.1:7951). This is the endpoint PLY_DRIVER_URL names for
/// the gateway; it is loopback-only by default because the gateway
/// is the access-control point.
fn driver_main(state: Arc<Mutex<State>>) {
    let addr = std::env::var("PLY_DRIVER_ADDR")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1:7951".to_string());
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[ply-orchestrate] stage driver: bind {} failed: {}", addr, e);
            return;
        }
    };
    println!(
        "[ply-orchestrate] stage driver listening on {} (serving pipeline endpoint)",
        addr
    );
    let drv = Arc::new(Driver {
        state,
        tokenizers: Mutex::new(HashMap::new()),
        seq_counter: std::sync::atomic::AtomicU64::new(0),
    });
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let d = Arc::clone(&drv);
                std::thread::spawn(move || driver_handle(&d, s));
            }
            Err(e) => eprintln!("[ply-orchestrate] driver accept error: {}", e),
        }
    }
}

// ---------- HTTP ----------

struct Request {
    method: String,
    path: String,
    headers: String,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end;
    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 1_000_000 {
            return None;
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let headers = head.to_lowercase();
    let content_len: usize = headers
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body_bytes = buf[header_end..].to_vec();
    while body_bytes.len() < content_len {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body_bytes.extend_from_slice(&chunk[..n]);
    }
    body_bytes.truncate(content_len);
    Some(Request {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body_bytes).to_string(),
    })
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn respond(stream: &mut TcpStream, status: u16, body: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let out = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        body.len(),
        body
    );
    let _ = stream.write_all(out.as_bytes());
}

fn token_ok(state: &State, req: &Request) -> bool {
    match &state.cfg.token {
        None => true,
        Some(tok) => req
            .headers
            .lines()
            .find_map(|l| l.strip_prefix("x-ply-token:"))
            .map(|v| v.trim() == tok)
            .unwrap_or(false),
    }
}

fn worker_json(state: &State, w: &Worker) -> serde_json::Value {
    let assigned = state
        .plan
        .stages
        .iter()
        .any(|s| s.worker_id == w.worker_id);
    serde_json::json!({
        "worker_id": w.worker_id,
        "name": w.name,
        "peer_ip": w.peer_ip,
        "state": if assigned { "assigned" } else { "available" },
        "probe": w.probe,
        "runtime_status": w.runtime_status,
        "stage_addr": w.stage_addr,
        "registered_at": w.registered_at,
        "last_seen": w.last_seen
    })
}

fn handle(state: &Arc<Mutex<State>>, mut stream: TcpStream) {
    let req = match read_request(&mut stream) {
        Some(r) => r,
        None => return,
    };
    let peer_ip = stream
        .peer_addr()
        .map(|a| a.ip().to_string())
        .unwrap_or_default();
    let mut st = state.lock().unwrap();
    let t = now();
    let body_json: serde_json::Value =
        serde_json::from_str(&req.body).unwrap_or(serde_json::Value::Null);

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => respond(
            &mut stream,
            200,
            &serde_json::json!({"ok": true, "version": env!("CARGO_PKG_VERSION")}).to_string(),
        ),
        ("POST", "/register") => {
            if !token_ok(&st, &req) {
                respond(&mut stream, 403, "{\"error\":\"bad token\"}");
                return;
            }
            let worker_id = match body_json.get("worker_id").and_then(|v| v.as_str()) {
                Some(id) => id.to_string(),
                None => {
                    respond(&mut stream, 400, "{\"error\":\"worker_id required\"}");
                    return;
                }
            };
            let name = body_json
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(&worker_id)
                .to_string();
            let probe = body_json.get("probe").cloned().unwrap_or(serde_json::json!({}));
            let runtime_status = body_json
                .get("runtime_status")
                .and_then(|v| v.as_str())
                .unwrap_or("unassigned")
                .to_string();
            let stage_addr = body_json
                .get("stage_addr")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let registered_at = st
                .workers
                .get(&worker_id)
                .map(|w| w.registered_at)
                .unwrap_or(t);
            st.workers.insert(
                worker_id.clone(),
                Worker {
                    worker_id: worker_id.clone(),
                    name,
                    peer_ip,
                    probe,
                    runtime_status,
                    registered_at,
                    last_seen: t,
                    stage_addr,
                },
            );
            st.save_workers();
            replan(&mut st, t);
            let assignment = assignment_for(&st, &worker_id);
            respond(
                &mut stream,
                200,
                &serde_json::json!({"worker_id": worker_id, "assignment": assignment}).to_string(),
            );
        }
        ("POST", "/heartbeat") => {
            if !token_ok(&st, &req) {
                respond(&mut stream, 403, "{\"error\":\"bad token\"}");
                return;
            }
            let worker_id = match body_json.get("worker_id").and_then(|v| v.as_str()) {
                Some(id) => id.to_string(),
                None => {
                    respond(&mut stream, 400, "{\"error\":\"worker_id required\"}");
                    return;
                }
            };
            if !st.workers.contains_key(&worker_id) {
                respond(&mut stream, 404, "{\"error\":\"unknown_worker\"}");
                return;
            }
            if let Some(w) = st.workers.get_mut(&worker_id) {
                if let Some(p) = body_json.get("probe") {
                    w.probe = p.clone();
                }
                if let Some(rs) = body_json.get("runtime_status").and_then(|v| v.as_str()) {
                    w.runtime_status = rs.to_string();
                }
                // stage_addr is authoritative per heartbeat: an
                // agent that stops advertising it (or sends null)
                // has no live native stage.
                w.stage_addr = body_json
                    .get("stage_addr")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                w.peer_ip = peer_ip;
                w.last_seen = t;
            }
            st.save_workers();
            replan(&mut st, t);
            let assignment = assignment_for(&st, &worker_id);
            respond(
                &mut stream,
                200,
                &serde_json::json!({"worker_id": worker_id, "assignment": assignment}).to_string(),
            );
        }
        ("POST", "/deregister") => {
            if !token_ok(&st, &req) {
                respond(&mut stream, 403, "{\"error\":\"bad token\"}");
                return;
            }
            if let Some(id) = body_json.get("worker_id").and_then(|v| v.as_str()) {
                if st.workers.remove(id).is_some() {
                    println!("[ply-orchestrate] worker {} deregistered", id);
                    st.save_workers();
                }
            }
            replan(&mut st, t);
            respond(&mut stream, 200, "{\"ok\":true}");
        }
        ("GET", "/workers") => {
            replan(&mut st, t);
            let workers: Vec<serde_json::Value> =
                st.workers.values().map(|w| worker_json(&st, w)).collect();
            respond(
                &mut stream,
                200,
                &serde_json::json!({"workers": workers}).to_string(),
            );
        }
        ("GET", "/capacity") => {
            replan(&mut st, t);
            let snap = snapshot(&st.workers);
            let bottom = bottom_tier_id(&st.tiers);
            let tiers: Vec<serde_json::Value> = st
                .tiers
                .iter()
                .map(|tier| {
                    let q = qualifies(tier, &snap, bottom.as_deref() == Some(tier.id.as_str()));
                    serde_json::json!({
                        "tier_id": tier.id,
                        "qualifies": q.is_some(),
                        "predicted_tok_s": q.map(|(_, p)| p).unwrap_or_else(|| {
                            predicted_tok_s(tier, snap.total_score,
                                place(tier, &snap.live).map(|s| s.len()).unwrap_or(0))
                        })
                    })
                })
                .collect();
            respond(
                &mut stream,
                200,
                &serde_json::json!({
                    "usable_gb": snap.usable_gb,
                    "max_worker_gb": snap.max_worker_gb,
                    "total_score": snap.total_score,
                    "worker_count": snap.live.len(),
                    "tiers": tiers
                })
                .to_string(),
            );
        }
        ("GET", p) if p.starts_with("/assignment") => {
            // The agent polls this as a supplement to the assignment
            // carried in register/heartbeat responses. (The route was
            // missing until 0.4.0 — the poll silently 404'd and the
            // heartbeat copy did all the work.)
            let worker_id = p
                .split('?')
                .nth(1)
                .unwrap_or("")
                .split('&')
                .find_map(|kv| kv.strip_prefix("worker_id="))
                .unwrap_or("")
                .to_string();
            match assignment_for(&st, &worker_id) {
                Some(a) => respond(
                    &mut stream,
                    200,
                    &serde_json::json!({"assignment": a}).to_string(),
                ),
                None => respond(&mut stream, 404, "{\"error\":\"not found\"}"),
            }
        }
        ("GET", "/plan") => {
            replan(&mut st, t);
            respond(
                &mut stream,
                200,
                &serde_json::json!({
                    "plan": st.plan,
                    "pending": st.pending,
                    "policy": {
                        "upgrade_stable_secs": st.cfg.stable_secs,
                        "min_tier_dwell_secs": st.cfg.dwell_secs,
                        "replan_grace_secs": st.cfg.grace_secs,
                        "lease_secs": st.cfg.lease_secs
                    }
                })
                .to_string(),
            );
        }
        ("GET", "/v1/models") => {
            // API plane: API keys only (see the keys section). The
            // registry token does not work here.
            if !v1_auth(&mut st, &req, t) {
                respond(&mut stream, 401, INVALID_KEY_BODY);
                return;
            }
            replan(&mut st, t);
            respond(&mut stream, 200, &models_json(&st.plan).to_string());
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            if !v1_auth(&mut st, &req, t) {
                respond(&mut stream, 401, INVALID_KEY_BODY);
                return;
            }
            if st.plan.tier_id.is_none() {
                respond(
                    &mut stream,
                    503,
                    &openai_error_json("no tier is currently serving"),
                );
                return;
            }
            let driver_url = match &st.cfg.driver_url {
                Some(u) => u.clone(),
                None => {
                    respond(
                        &mut stream,
                        503,
                        &openai_error_json(
                            "no serving pipeline endpoint configured (PLY_DRIVER_URL is not set)",
                        ),
                    );
                    return;
                }
            };
            let content_type = req
                .headers
                .lines()
                .find_map(|l| l.strip_prefix("content-type:"))
                .map(|v| v.trim().to_string())
                .unwrap_or_else(|| "application/json".to_string());
            let path = req.path.clone();
            let body = req.body.clone();
            // Release the state lock before streaming: a completion
            // can run for minutes and must not block heartbeats.
            drop(st);
            if let ProxyOutcome::Unreachable(why) =
                proxy_to_driver(&mut stream, &driver_url, &path, &content_type, &body)
            {
                respond(
                    &mut stream,
                    503,
                    &openai_error_json(&format!("serving pipeline endpoint unreachable: {}", why)),
                );
            }
        }
        _ => respond(&mut stream, 404, "{\"error\":\"not found\"}"),
    }
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn state_dir() -> PathBuf {
    match std::env::var("PLY_STATE_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
            .join(".local/share/ply-orchestrate"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--version") {
        println!("ply-orchestrate {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("keys") {
        std::process::exit(keys_cli(&args[2..]));
    }
    let port = env_u64("PLY_PORT", 7950) as u16;
    let dir = state_dir();
    let _ = std::fs::create_dir_all(&dir);
    let cfg = Config {
        settle_secs: env_u64("PLY_INITIAL_SETTLE_SECS", 45),
        lease_secs: env_u64("PLY_LEASE_SECS", 45),
        stable_secs: env_u64("PLY_UPGRADE_STABLE_SECS", 1800),
        dwell_secs: env_u64("PLY_MIN_TIER_DWELL_SECS", 3600),
        grace_secs: env_u64("PLY_REPLAN_GRACE_SECS", 600),
        token: std::env::var("PLY_TOKEN").ok().filter(|s| !s.is_empty()),
        driver_url: std::env::var("PLY_DRIVER_URL")
            .ok()
            .filter(|s| !s.is_empty()),
    };
    // Restore the plan (dwell continuity across restarts). Workers are
    // NOT restored: leases make a restored registry meaningless — live
    // agents re-register via the heartbeat 404 path.
    let (plan, plan_changed_at) = match std::fs::read_to_string(dir.join("plan.json")) {
        Ok(text) => match serde_json::from_str::<Plan>(&text) {
            Ok(p) => {
                let created = p.created_at;
                (p, created)
            }
            Err(_) => (Plan::null("no tier qualifies"), 0),
        },
        Err(_) => (Plan::null("no tier qualifies"), 0),
    };
    let state = Arc::new(Mutex::new(State {
        workers: HashMap::new(),
        plan,
        plan_changed_at,
        upgrade_candidate: None,
        loss_since: None,
        pending: None,
        tiers: load_tiers(),
        cfg,
        keys: KeyStore::load(&dir),
        dir,
    }));

    // Background prune/recompute tick (lease expiry must fire even
    // when nobody calls the API).
    {
        let state = Arc::clone(&state);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let mut st = state.lock().unwrap();
            replan(&mut st, now());
            st.keys.maybe_flush(now());
        });
    }

    // Stage driver (the serving pipeline endpoint the gateway
    // proxies to via PLY_DRIVER_URL) on its own loopback listener.
    {
        let state = Arc::clone(&state);
        std::thread::spawn(move || driver_main(state));
    }

    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind registry port");
    // NB: read cfg into locals first — four lock() calls inside one
    // println! would self-deadlock (format-arg guards live to the end
    // of the statement; std Mutex is not reentrant).
    let (stable, dwell, grace, lease, driver) = {
        let st = state.lock().unwrap();
        (
            st.cfg.stable_secs,
            st.cfg.dwell_secs,
            st.cfg.grace_secs,
            st.cfg.lease_secs,
            st.cfg.driver_url.is_some(),
        )
    };
    println!(
        "[ply-orchestrate] listening on 0.0.0.0:{} (stable {}s, dwell {}s, grace {}s, lease {}s, serving pipeline endpoint configured: {})",
        port, stable, dwell, grace, lease, driver
    );
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let state = Arc::clone(&state);
                std::thread::spawn(move || handle(&state, stream));
            }
            Err(e) => eprintln!("[ply-orchestrate] accept error: {}", e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tier(id: &str, weights: f64, layers: u32, hidden: u32, min_w: f64, min_t: f64) -> Tier {
        Tier {
            id: id.into(),
            model: "m".into(),
            source_url: "u".into(),
            weights_gb: weights,
            layers,
            hidden,
            min_worker_gb: min_w,
            min_tok_s: min_t,
            kv_gb_per_1k_ctx: 0.1,
            native: false,
            tokenizer_url: None,
        }
    }

    fn worker(id: &str, offer: f64, score: f64, last_seen: u64) -> Worker {
        Worker {
            worker_id: id.into(),
            name: id.into(),
            peer_ip: "127.0.0.1".into(),
            probe: serde_json::json!({"offer_gb": offer, "benchmark_gflops": score}),
            runtime_status: "unassigned".into(),
            registered_at: last_seen,
            last_seen,
            stage_addr: None,
        }
    }

    fn snap_of(workers: Vec<Worker>) -> Snapshot {
        let map: HashMap<String, Worker> =
            workers.into_iter().map(|w| (w.worker_id.clone(), w)).collect();
        snapshot(&map)
    }

    #[test]
    fn qualification_needs_aggregate_and_worker_and_speed() {
        let t = tier("llama-1b", 0.81, 16, 2048, 0.6, 5.0);
        // Too little aggregate: usable 0.71 -> 0.85*0.71 = 0.60 < 0.81
        let small = snap_of(vec![worker("a", 0.71, 11.59, 0)]);
        assert!(qualifies(&t, &small, false).is_none());
        // Enough memory, too slow: score 1.0 -> predicted ~0.53 t/s < 5
        let slow = snap_of(vec![worker("a", 5.0, 1.0, 0)]);
        assert!(qualifies(&t, &slow, false).is_none());
        // Enough of both (score 20 -> predicted ~6.5 t/s >= 5).
        // Note: a single VM-class worker (score 11.59) predicts only
        // ~3.8 t/s for this tier and honestly does not qualify alone.
        let ok = snap_of(vec![worker("a", 5.0, 20.0, 0)]);
        assert!(qualifies(&t, &ok, false).is_some());
        // min_worker not met even with huge aggregate of tiny workers.
        let tiny = snap_of(vec![worker("a", 0.4, 50.0, 0), worker("b", 0.4, 50.0, 0)]);
        assert!(qualifies(&t, &tiny, false).is_none());
    }

    #[test]
    fn bottom_tier_has_no_speed_gate() {
        // Gabriel, Jan 2, 2027: the smallest tier is the unconditional
        // fallback. A pool far too slow for its manifest floor still
        // qualifies for the bottom tier when a placement fits...
        let t = tier("qwen-0.5b", 0.47, 24, 896, 0.3, 5.0);
        let slow = snap_of(vec![worker("a", 5.0, 0.5, 0)]);
        assert!(qualifies(&t, &slow, false).is_none());
        let (stages, predicted) = qualifies(&t, &slow, true).expect("bottom tier must qualify");
        assert!(predicted < 5.0, "predicted {} should be under the old floor", predicted);
        assert_eq!(stages.len(), 1);
        // ...but placement is still required: no worker big enough,
        // no bottom tier either.
        let tiny = snap_of(vec![worker("a", 0.2, 50.0, 0)]);
        assert!(qualifies(&t, &tiny, true).is_none());
    }

    #[test]
    fn planner_proportional_and_zero_cap_exclusion() {
        let t = tier("x", 4.0, 40, 2048, 0.0, 0.0);
        let snap = snap_of(vec![worker("big", 6.0, 10.0, 0), worker("small", 2.0, 10.0, 0)]);
        let stages = place(&t, &snap.live).unwrap();
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].worker_id, "big");
        assert_eq!(stages[0].layer_end - stages[0].layer_start, 30);
        assert_eq!(stages[1].layer_end - stages[1].layer_start, 10);
        assert!(stages[0].is_first && stages[1].is_last);
        // A worker whose offer is below one layer's size gets cap 0 and
        // is excluded; the other worker takes all layers.
        let t2 = tier("y", 2.0, 20, 2048, 0.0, 0.0); // per-layer 0.1 GB
        let snap2 = snap_of(vec![worker("big", 100.0, 10.0, 0), worker("tiny", 0.05, 10.0, 0)]);
        let stages2 = place(&t2, &snap2.live).unwrap();
        assert_eq!(stages2.len(), 1);
        assert_eq!(stages2[0].worker_id, "big");
        assert_eq!(stages2[0].layer_end, 20);
    }

    #[test]
    fn planner_cap_makes_tier_infeasible() {
        // per-layer 9.7 GB; caps are 2 + 7 = 9 layers < 10 needed.
        let t = tier("z", 97.0, 10, 8192, 0.0, 0.0);
        let snap = snap_of(vec![worker("a", 29.0, 10.0, 0), worker("b", 71.0, 10.0, 0)]);
        assert!(place(&t, &snap.live).is_none());
    }

    #[test]
    fn predicted_monotonic_in_score_and_stages() {
        let t = tier("qwen-0.5b", 0.47, 24, 896, 0.3, 5.0);
        let slow = predicted_tok_s(&t, 5.0, 1);
        let fast = predicted_tok_s(&t, 20.0, 1);
        assert!(fast > slow);
        let two_stage = predicted_tok_s(&t, 20.0, 2);
        assert!(two_stage < fast);
        assert_eq!(predicted_tok_s(&t, 0.0, 1), 0.0);
        // Calibration check: VM-class worker reproduces the spike number.
        let cal = predicted_tok_s(&t, 11.59, 1);
        assert!((cal - 13.09).abs() < 0.2, "calibration: got {}", cal);
    }

    #[test]
    fn settle_window_math() {
        assert_eq!(settle_remaining(100, 100, 45), Some(45));
        assert_eq!(settle_remaining(130, 100, 45), Some(15));
        assert_eq!(settle_remaining(145, 100, 45), None);
        assert_eq!(settle_remaining(200, 100, 45), None);
        assert_eq!(settle_remaining(100, 100, 0), None);
    }

    #[test]
    fn initial_placement_waits_for_pool_to_assemble() {
        let dir = std::env::temp_dir().join(format!("ply-orch-settle-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut st = State {
            workers: HashMap::new(),
            plan: Plan::null("test"),
            plan_changed_at: 0,
            upgrade_candidate: None,
            loss_since: None,
            pending: None,
            tiers: vec![tier("qwen-0.5b", 0.47, 24, 896, 0.3, 5.0)],
            cfg: Config {
                settle_secs: 45,
                lease_secs: 4500,
                stable_secs: 1800,
                dwell_secs: 3600,
                grace_secs: 600,
                token: None,
                driver_url: None,
            },
            keys: KeyStore::load(&dir),
            dir,
        };
        // Worker A registers at 100, worker B at 130. At t=140 the
        // pool is still assembling: no plan yet. At t=180 the settle
        // window has elapsed since the newest registration, and the
        // initial placement covers BOTH workers.
        st.workers.insert("a".into(), worker("a", 2.0, 20.0, 100));
        st.workers.insert("b".into(), worker("b", 2.0, 20.0, 130));
        replan(&mut st, 140);
        assert!(st.plan.tier_id.is_none(), "placed too early: {:?}", st.plan.tier_id);
        assert!(st.pending.is_some());
        // Keep both workers live at t=180 (lease 4500 in this config).
        st.workers.get_mut("a").unwrap().last_seen = 180;
        st.workers.get_mut("b").unwrap().last_seen = 180;
        replan(&mut st, 180);
        assert_eq!(st.plan.tier_id.as_deref(), Some("qwen-0.5b"));
        assert_eq!(st.plan.stages.len(), 2, "initial placement must split across both workers");
    }

    #[test]
    fn lease_pruning() {
        let dir = std::env::temp_dir().join(format!("ply-orch-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut st = State {
            workers: HashMap::new(),
            plan: Plan::null("test"),
            plan_changed_at: 0,
            upgrade_candidate: None,
            loss_since: None,
            pending: None,
            tiers: vec![],
            cfg: Config {
                settle_secs: 45,
                lease_secs: 45,
                stable_secs: 1800,
                dwell_secs: 3600,
                grace_secs: 600,
                token: None,
                driver_url: None,
            },
            keys: KeyStore::load(&dir),
            dir,
        };
        st.workers
            .insert("old".into(), worker("old", 1.0, 1.0, 100));
        st.workers
            .insert("fresh".into(), worker("fresh", 1.0, 1.0, 1000));
        prune(&mut st, 1000);
        assert!(!st.workers.contains_key("old"));
        assert!(st.workers.contains_key("fresh"));
    }

    // ---------- gateway (API keys + /v1) ----------

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ply-orch-gw-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn test_cfg() -> Config {
        Config {
            settle_secs: 0,
            lease_secs: 4500,
            stable_secs: 1800,
            dwell_secs: 3600,
            grace_secs: 600,
            token: None,
            driver_url: None,
        }
    }

    fn test_state(dir: PathBuf, cfg: Config) -> Arc<Mutex<State>> {
        let keys = KeyStore::load(&dir);
        Arc::new(Mutex::new(State {
            workers: HashMap::new(),
            plan: Plan::null("test"),
            plan_changed_at: 0,
            upgrade_candidate: None,
            loss_since: None,
            pending: None,
            tiers: vec![tier("qwen-0.5b", 0.47, 24, 896, 0.3, 5.0)],
            cfg,
            keys,
            dir,
        }))
    }

    fn set_plan(state: &Arc<Mutex<State>>, tier_id: &str, created: u64) {
        let mut st = state.lock().unwrap();
        st.plan = Plan {
            tier_id: Some(tier_id.to_string()),
            model: Some("m".into()),
            source_url: Some("u".into()),
            predicted_tok_s: 1.5,
            stages: vec![],
            created_at: created,
            reason: String::new(),
        };
    }

    /// Serve the real handle() on a loopback port; returns the addr.
    fn serve(state: Arc<Mutex<State>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for s in listener.incoming() {
                match s {
                    Ok(s) => {
                        let st = Arc::clone(&state);
                        std::thread::spawn(move || handle(&st, s));
                    }
                    Err(_) => break,
                }
            }
        });
        addr
    }

    fn http(addr: &str, raw: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    fn http_status(resp: &str) -> u16 {
        resp.split_whitespace()
            .nth(1)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    }

    fn http_body(resp: &str) -> serde_json::Value {
        let body = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        serde_json::from_str(body).unwrap_or(serde_json::Value::Null)
    }

    fn get_models(addr: &str, key: Option<&str>) -> String {
        let auth = match key {
            Some(k) => format!("Authorization: Bearer {}\r\n", k),
            None => String::new(),
        };
        http(
            addr,
            &format!("GET /v1/models HTTP/1.1\r\nHost: test\r\n{}\r\n", auth),
        )
    }

    fn post_completion(addr: &str, path: &str, key: &str, payload: &str) -> String {
        http(
            addr,
            &format!(
                "POST {} HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                path,
                key,
                payload.len(),
                payload
            ),
        )
    }

    #[test]
    fn v1_models_reflects_plan() {
        let dir = tmp_dir("models");
        let (_rec, key) = KeyStore::load(&dir).create("tester", 100);
        let state = test_state(dir, test_cfg());
        let addr = serve(state.clone());
        // No plan: still 200, with an empty list.
        let resp = get_models(&addr, Some(&key));
        assert_eq!(http_status(&resp), 200);
        let body = http_body(&resp);
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"].as_array().unwrap().len(), 0);
        // Plan serving a tier: the list names exactly that tier.
        set_plan(&state, "qwen-0.5b", 4242);
        let resp = get_models(&addr, Some(&key));
        assert_eq!(http_status(&resp), 200);
        let body = http_body(&resp);
        let data = body["data"].as_array().unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0]["id"], "qwen-0.5b");
        assert_eq!(data[0]["object"], "model");
        assert_eq!(data[0]["created"], 4242);
        assert_eq!(data[0]["owned_by"], "ply");
    }

    #[test]
    fn v1_auth_is_api_keys_only() {
        let dir = tmp_dir("auth");
        let (_rec, key) = KeyStore::load(&dir).create("tester", 100);
        let mut cfg = test_cfg();
        cfg.token = Some("registry-secret".to_string());
        let state = test_state(dir, cfg);
        let addr = serve(state);
        // A valid API key authenticates.
        assert_eq!(http_status(&get_models(&addr, Some(&key))), 200);
        // Unknown key: 401 with the OpenAI invalid-key body.
        let resp = get_models(
            &addr,
            Some("ply-000000000000000000000000000000000000000000000000"),
        );
        assert_eq!(http_status(&resp), 401);
        assert_eq!(http_body(&resp)["error"]["code"], "invalid_api_key");
        assert_eq!(
            http_body(&resp)["error"]["type"],
            "invalid_request_error"
        );
        // The PLY_TOKEN registry token does NOT work on /v1.
        assert_eq!(http_status(&get_models(&addr, Some("registry-secret"))), 401);
        // No credential at all: same 401.
        assert_eq!(http_status(&get_models(&addr, None)), 401);
        // The API key presented in the registry header does not
        // authenticate /v1 either.
        let resp = http(
            &addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: test\r\nx-ply-token: {}\r\n\r\n",
                key
            ),
        );
        assert_eq!(http_status(&resp), 401);
        // Registry plane is unchanged: x-ply-token works there,
        // Bearer does not, and an API key does not register a worker.
        let body = "{\"worker_id\":\"w1\",\"probe\":{\"offer_gb\":2.0,\"benchmark_gflops\":20.0}}";
        let register = |extra: &str| {
            http(
                &addr,
                &format!(
                    "POST /register HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}\r\n{}",
                    body.len(),
                    extra,
                    body
                ),
            )
        };
        assert_eq!(
            http_status(&register("x-ply-token: registry-secret\r\n")),
            200
        );
        assert_eq!(
            http_status(&register("Authorization: Bearer registry-secret\r\n")),
            403
        );
        assert_eq!(
            http_status(&register(&format!("x-ply-token: {}\r\n", key))),
            403
        );
    }

    #[test]
    fn v1_key_admin_against_live_server() {
        let dir = tmp_dir("reload");
        let (rec_a, key_a) = KeyStore::load(&dir).create("first", 100);
        let state = test_state(dir.clone(), test_cfg());
        let addr = serve(state);
        assert_eq!(http_status(&get_models(&addr, Some(&key_a))), 200);
        // A key created by a separate process (a fresh store over the
        // same dir, as the CLI does) is picked up by the running
        // server via the keys.json reload — no restart, no IPC.
        std::thread::sleep(std::time::Duration::from_millis(25));
        let (_rec_b, key_b) = KeyStore::load(&dir).create("second", 200);
        assert_eq!(http_status(&get_models(&addr, Some(&key_b))), 200);
        // Revocation by that separate process takes effect the same
        // way, with the same indistinguishable 401.
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(KeyStore::load(&dir).revoke(&rec_a.id));
        let resp = get_models(&addr, Some(&key_a));
        assert_eq!(http_status(&resp), 401);
        assert_eq!(http_body(&resp)["error"]["code"], "invalid_api_key");
    }

    #[test]
    fn v1_request_counting() {
        let dir = tmp_dir("count");
        let (rec, key) = KeyStore::load(&dir).create("counter", 100);
        let state = test_state(dir.clone(), test_cfg());
        let addr = serve(state.clone());
        // A failed authentication does not count.
        let _ = get_models(&addr, Some("ply-wrong"));
        for _ in 0..3 {
            assert_eq!(http_status(&get_models(&addr, Some(&key))), 200);
        }
        {
            let mut st = state.lock().unwrap();
            let k = st.keys.keys.iter().find(|k| k.id == rec.id).unwrap();
            assert_eq!(k.request_count, 3);
            assert!(k.last_used_at > 0);
            st.keys.save();
        }
        let reloaded = KeyStore::load(&dir);
        let k = reloaded.keys.iter().find(|k| k.id == rec.id).unwrap();
        assert_eq!(k.request_count, 3);
        assert!(k.last_used_at > 0);
    }

    #[test]
    fn keys_file_stores_hashes_only() {
        let dir = tmp_dir("hashonly");
        let (rec, plain) = KeyStore::load(&dir).create("secretive", 100);
        assert!(plain.starts_with("ply-"));
        assert_eq!(plain.len(), 4 + 48);
        assert_eq!(rec.id.len(), 8);
        assert_eq!(rec.key_hash, sha256_hex(plain.as_bytes()));
        let text = std::fs::read_to_string(dir.join("keys.json")).unwrap();
        assert!(
            !text.contains(&plain),
            "plaintext key must never be written to keys.json"
        );
        assert!(text.contains(&rec.key_hash));
    }

    /// A fake serving endpoint: captures the forwarded body, then
    /// replies with a chunked SSE-style stream in two flushes
    /// separated by a delay.
    fn fake_driver() -> (String, Arc<Mutex<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let captured = Arc::new(Mutex::new(String::new()));
        let cap = Arc::clone(&captured);
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end = loop {
                    let n = s.read(&mut chunk).unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
                        break p + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
                let clen: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                let mut body = buf[header_end..].to_vec();
                while body.len() < clen {
                    let n = s.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    body.extend_from_slice(&chunk[..n]);
                }
                body.truncate(clen);
                *cap.lock().unwrap() = String::from_utf8_lossy(&body).to_string();
                let part1 = "data: {\"n\":1}\n\n";
                let part2 = "data: [DONE]\n\n";
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n")
                    .unwrap();
                s.write_all(format!("{:x}\r\n{}\r\n", part1.len(), part1).as_bytes())
                    .unwrap();
                s.flush().unwrap();
                std::thread::sleep(std::time::Duration::from_millis(800));
                s.write_all(format!("{:x}\r\n{}\r\n0\r\n\r\n", part2.len(), part2).as_bytes())
                    .unwrap();
                s.flush().unwrap();
            }
        });
        (url, captured)
    }

    #[test]
    fn v1_proxy_streams_verbatim() {
        let dir = tmp_dir("proxy");
        let (_rec, key) = KeyStore::load(&dir).create("streamer", 100);
        let (driver_url, captured) = fake_driver();
        let mut cfg = test_cfg();
        cfg.driver_url = Some(driver_url);
        let state = test_state(dir, cfg);
        set_plan(&state, "qwen-0.5b", 777);
        let addr = serve(state);
        let payload =
            "{\"model\":\"qwen-0.5b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let mut s = TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                key,
                payload.len(),
                payload
            )
            .as_bytes(),
        )
        .unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        // The first chunk must arrive well before the endpoint sends
        // the second (800 ms later): that is what makes the relay a
        // stream rather than a buffered copy.
        let mut acc: Vec<u8> = Vec::new();
        let mut buf = [0u8; 4096];
        let started = std::time::Instant::now();
        while !String::from_utf8_lossy(&acc).contains("\"n\":1") {
            let n = s.read(&mut buf).unwrap();
            assert!(n > 0, "gateway closed before the first chunk");
            acc.extend_from_slice(&buf[..n]);
            assert!(
                started.elapsed() < std::time::Duration::from_millis(700),
                "first chunk arrived too late to prove streaming"
            );
        }
        assert!(!String::from_utf8_lossy(&acc).contains("[DONE]"));
        loop {
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => acc.extend_from_slice(&buf[..n]),
                Err(_) => break,
            }
        }
        let full = String::from_utf8_lossy(&acc).to_string();
        assert!(full.starts_with("HTTP/1.1 200"), "status relayed: {}", full);
        assert!(full.contains("data: {\"n\":1}"), "chunk 1 verbatim: {}", full);
        assert!(full.contains("data: [DONE]"), "chunk 2 verbatim: {}", full);
        assert!(
            full.to_lowercase().contains("transfer-encoding: chunked"),
            "chunked framing preserved: {}",
            full
        );
        // The endpoint received the client's JSON body byte for byte.
        assert_eq!(*captured.lock().unwrap(), payload);
    }

    #[test]
    fn v1_proxy_503_shapes() {
        // Plan serving, but no serving endpoint configured.
        let dir = tmp_dir("nodriver");
        let (_rec, key) = KeyStore::load(&dir).create("tester", 100);
        let state = test_state(dir, test_cfg());
        set_plan(&state, "qwen-0.5b", 777);
        let addr = serve(state);
        let resp = post_completion(&addr, "/v1/chat/completions", &key, "{}");
        assert_eq!(http_status(&resp), 503);
        let body = http_body(&resp);
        assert_eq!(body["error"]["type"], "server_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("PLY_DRIVER_URL"),
            "message names the cause: {}",
            body
        );
        // Endpoint configured, but no tier is serving.
        let dir2 = tmp_dir("notier");
        let (_rec2, key2) = KeyStore::load(&dir2).create("tester", 100);
        let mut cfg2 = test_cfg();
        cfg2.driver_url = Some("http://127.0.0.1:1".to_string());
        let state2 = test_state(dir2, cfg2);
        let addr2 = serve(state2);
        let resp2 = post_completion(&addr2, "/v1/completions", &key2, "{}");
        assert_eq!(http_status(&resp2), 503);
        assert!(
            http_body(&resp2)["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no tier"),
            "message names the cause: {}",
            resp2
        );
        // Endpoint configured and tier serving, but the endpoint
        // refuses the connection.
        let dir3 = tmp_dir("unreach");
        let (_rec3, key3) = KeyStore::load(&dir3).create("tester", 100);
        let mut cfg3 = test_cfg();
        cfg3.driver_url = Some("http://127.0.0.1:1".to_string());
        let state3 = test_state(dir3, cfg3);
        set_plan(&state3, "qwen-0.5b", 777);
        let addr3 = serve(state3);
        let resp3 = post_completion(&addr3, "/v1/chat/completions", &key3, "{}");
        assert_eq!(http_status(&resp3), 503);
        assert!(
            http_body(&resp3)["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unreachable"),
            "message names the cause: {}",
            resp3
        );
    }

    // ---------- native runtime flagging ----------

    #[test]
    fn assignment_runtime_native_only_for_native_tier_and_capable_agent() {
        let dir = tmp_dir("flagging");
        let mut native_tier = tier("qwen-0.5b", 0.47, 24, 896, 0.3, 0.0);
        native_tier.native = true;
        native_tier.tokenizer_url = Some("http://example.invalid/tokenizer.json".into());
        let mut st = State {
            workers: HashMap::new(),
            plan: Plan {
                tier_id: Some("qwen-0.5b".into()),
                model: Some("m".into()),
                source_url: Some("u".into()),
                predicted_tok_s: 1.0,
                stages: vec![Stage {
                    worker_id: "w".into(),
                    layer_start: 0,
                    layer_end: 24,
                    slice_gb: 0.47,
                    is_first: true,
                    is_last: true,
                }],
                created_at: 1,
                reason: String::new(),
            },
            plan_changed_at: 0,
            upgrade_candidate: None,
            loss_since: None,
            pending: None,
            tiers: vec![native_tier.clone()],
            cfg: test_cfg(),
            keys: KeyStore::load(&dir),
            dir: dir.clone(),
        };
        let mut w = worker("w", 2.0, 20.0, 0);
        // Agent 0.4.0 on a native tier: native assignment.
        w.probe = serde_json::json!({"offer_gb": 2.0, "benchmark_gflops": 20.0, "agent_version": "0.4.0"});
        st.workers.insert("w".into(), w.clone());
        let a = assignment_for(&st, "w").expect("assignment");
        assert_eq!(a.runtime.as_deref(), Some("native"));
        // Agent 0.3.0 (pre-native) on the same tier: rpc assignment.
        w.probe = serde_json::json!({"offer_gb": 2.0, "benchmark_gflops": 20.0, "agent_version": "0.3.0"});
        st.workers.insert("w".into(), w.clone());
        let a = assignment_for(&st, "w").expect("assignment");
        assert_eq!(a.runtime, None);
        // Agent 0.4.0 but the tier is not native-capable: rpc.
        let mut rpc_tier = native_tier.clone();
        rpc_tier.native = false;
        st.tiers = vec![rpc_tier];
        w.probe = serde_json::json!({"offer_gb": 2.0, "benchmark_gflops": 20.0, "agent_version": "0.4.0"});
        st.workers.insert("w".into(), w);
        let a = assignment_for(&st, "w").expect("assignment");
        assert_eq!(a.runtime, None);
        // Version parsing edges.
        assert!(agent_native_capable(&serde_json::json!({"agent_version": "0.4.0"})));
        assert!(agent_native_capable(&serde_json::json!({"agent_version": "1.0.0"})));
        assert!(agent_native_capable(&serde_json::json!({"agent_version": "0.10.2"})));
        assert!(!agent_native_capable(&serde_json::json!({"agent_version": "0.3.9"})));
        assert!(!agent_native_capable(&serde_json::json!({})));
    }

    #[test]
    fn serving_ctx_requires_advertised_stage_addrs() {
        let dir = tmp_dir("srvctx");
        let mut st = State {
            workers: HashMap::new(),
            plan: Plan {
                tier_id: Some("qwen-0.5b".into()),
                model: Some("m".into()),
                source_url: Some("u".into()),
                predicted_tok_s: 1.0,
                stages: vec![Stage {
                    worker_id: "w".into(),
                    layer_start: 0,
                    layer_end: 24,
                    slice_gb: 0.47,
                    is_first: true,
                    is_last: true,
                }],
                created_at: 1,
                reason: String::new(),
            },
            plan_changed_at: 0,
            upgrade_candidate: None,
            loss_since: None,
            pending: None,
            tiers: vec![tier("qwen-0.5b", 0.47, 24, 896, 0.3, 0.0)],
            cfg: test_cfg(),
            keys: KeyStore::load(&dir),
            dir,
        };
        // Worker without an advertised stage address: driver cannot
        // serve, and the error names the worker.
        st.workers.insert("w".into(), worker("w", 2.0, 20.0, 0));
        let err = serving_ctx(&st).unwrap_err();
        assert!(err.contains("has not advertised"), "got: {}", err);
        // With the address advertised, the context resolves.
        let mut w = worker("w", 2.0, 20.0, 0);
        w.stage_addr = Some("127.0.0.1:50053".into());
        st.workers.insert("w".into(), w);
        let ctx = serving_ctx(&st).unwrap();
        assert_eq!(ctx.stage_addrs, vec!["127.0.0.1:50053".to_string()]);
        assert_eq!(ctx.tier.id, "qwen-0.5b");
    }

    // ---------- driver shaping ----------

    #[test]
    fn assignment_route_serves_the_assignment() {
        let state = test_state(tmp_dir("route"), test_cfg());
        {
            let mut st = state.lock().unwrap();
            st.tiers[0].native = true;
            st.workers.insert(
                "w".into(),
                Worker {
                    worker_id: "w".into(),
                    name: "w".into(),
                    peer_ip: "127.0.0.1".into(),
                    probe: serde_json::json!({"agent_version": "0.4.0"}),
                    runtime_status: "idle".into(),
                    registered_at: 1,
                    last_seen: 1_700_000_000,
                    stage_addr: None,
                },
            );
            st.plan = Plan {
                tier_id: Some("qwen-0.5b".into()),
                model: Some("m".into()),
                source_url: Some("u".into()),
                predicted_tok_s: 1.0,
                stages: vec![Stage {
                    worker_id: "w".into(),
                    layer_start: 0,
                    layer_end: 24,
                    slice_gb: 0.47,
                    is_first: true,
                    is_last: true,
                }],
                created_at: 1,
                reason: "test".into(),
            };
        }
        let addr = serve(state);
        let resp = http(
            &addr,
            "GET /assignment?worker_id=w HTTP/1.1\r\nHost: test\r\n\r\n",
        );
        assert_eq!(http_status(&resp), 200, "{}", resp);
        let body = http_body(&resp);
        assert_eq!(body["assignment"]["runtime"], "native");
        assert_eq!(body["assignment"]["tier_id"], "qwen-0.5b");
        let resp = http(
            &addr,
            "GET /assignment?worker_id=ghost HTTP/1.1\r\nHost: test\r\n\r\n",
        );
        assert_eq!(http_status(&resp), 404);
    }

    #[test]
    fn chatml_wraps_with_default_system_and_generation_prompt() {
        let msgs = vec![serde_json::json!({"role": "user", "content": "Hello"})];
        let p = chatml_prompt(&msgs).unwrap();
        assert_eq!(
            p,
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn chatml_respects_given_system_and_multiturn() {
        let msgs = vec![
            serde_json::json!({"role": "system", "content": "Be terse."}),
            serde_json::json!({"role": "user", "content": "Hi"}),
            serde_json::json!({"role": "assistant", "content": "Yo."}),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Again"}]}),
        ];
        let p = chatml_prompt(&msgs).unwrap();
        assert!(p.starts_with("<|im_start|>system\nBe terse.<|im_end|>\n"));
        assert!(!p.contains("Alibaba"));
        assert!(p.contains("<|im_start|>assistant\nYo.<|im_end|>\n"));
        assert!(p.contains("<|im_start|>user\nAgain<|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        assert!(chatml_prompt(&[]).is_err());
    }

    /// A fake stage server: /reset -> {}, /embed -> zero hidden rows
    /// (one per requested token), /forward -> echo, /sample -> the
    /// next scripted token (EOS when the script runs out).
    fn fake_stage(script: Vec<u32>, hidden: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let script = Arc::new(Mutex::new(std::collections::VecDeque::from(script)));
        std::thread::spawn(move || {
            for _ in 0..128 {
                let (mut s, _) = match listener.accept() {
                    Ok(v) => v,
                    Err(_) => return,
                };
                let script = Arc::clone(&script);
                std::thread::spawn(move || {
                    let req = match read_request(&mut s) {
                        Some(r) => r,
                        None => return,
                    };
                    let path = req.path.split('?').next().unwrap_or("").to_string();
                    let (ct, body): (&str, Vec<u8>) = match path.as_str() {
                        "/reset" => ("application/json", b"{}".to_vec()),
                        "/embed" => {
                            let v: serde_json::Value =
                                serde_json::from_str(&req.body).unwrap_or_default();
                            let n = v["token_ids"].as_array().map(|a| a.len()).unwrap_or(0);
                            (
                                "application/octet-stream",
                                vec![0u8; n * hidden * 4],
                            )
                        }
                        "/forward" => ("application/octet-stream", req.body.into_bytes()),
                        "/sample" => {
                            let tok = script
                                .lock()
                                .unwrap()
                                .pop_front()
                                .unwrap_or(151645);
                            (
                                "application/json",
                                serde_json::json!({"token": tok, "top5": [[tok, 1.0]]})
                                    .to_string()
                                    .into_bytes(),
                            )
                        }
                        _ => ("application/json", b"{\"error\":\"no route\"}".to_vec()),
                    };
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        ct,
                        body.len()
                    );
                    let _ = s.write_all(head.as_bytes());
                    let _ = s.write_all(&body);
                });
            }
        });
        addr
    }

    #[test]
    fn pipeline_stops_at_eos_and_respects_max_tokens() {
        // Script: two real tokens then EOS. Pipeline must stop at
        // EOS, exclude it, and report Finish::Stop.
        let s0 = fake_stage(vec![], 4);
        let s1 = fake_stage(vec![10, 11, 151645], 4);
        let stages = vec![s0, s1];
        let mut seen: Vec<u32> = Vec::new();
        let (generated, finish) = pipeline_tokens(
            &stages,
            "test-seq",
            &[1, 2, 3],
            10,
            &[151645, 151643],
            |t| seen.push(t),
        )
        .unwrap();
        assert_eq!(generated, vec![10, 11]);
        assert_eq!(seen, vec![10, 11]);
        assert_eq!(finish, Finish::Stop);
        // No EOS in the script: max_tokens caps generation.
        let s0 = fake_stage(vec![], 4);
        let s1 = fake_stage(vec![7, 7, 7, 7, 7, 7, 7, 7], 4);
        let stages = vec![s0, s1];
        let (generated, finish) =
            pipeline_tokens(&stages, "test-seq-2", &[1], 3, &[151645], |_| {}).unwrap();
        assert_eq!(generated, vec![7, 7, 7]);
        assert_eq!(finish, Finish::Length);
    }

    #[test]
    fn pipeline_errors_when_stage_unreachable() {
        let stages = vec!["127.0.0.1:1".to_string()];
        let err = pipeline_tokens(&stages, "s", &[1], 1, &[151645], |_| {}).unwrap_err();
        assert!(err.contains("connect"), "got: {}", err);
    }
}
