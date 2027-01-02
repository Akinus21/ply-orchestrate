// ply-orchestrate: registry + capacity planner + assignment messenger.
// INVARIANT: this server never holds the model. It coordinates only —
// workers are told which layers of which model to hold (assignment
// messages), and each worker fetches/holds only its own slice.
// See docs/design-build-v01.md.

use serde::{Deserialize, Serialize};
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
}

#[derive(Clone)]
pub struct Config {
    pub settle_secs: u64,
    pub lease_secs: u64,
    pub stable_secs: u64,
    pub dwell_secs: u64,
    pub grace_secs: u64,
    pub token: Option<String>,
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

fn assignment_for(state: &State, worker_id: &str) -> Option<Assignment> {
    let stage = state.plan.stages.iter().find(|s| s.worker_id == worker_id)?;
    let tier_id = state.plan.tier_id.as_ref()?;
    let tier = tier_by_id(&state.tiers, tier_id)?;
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
    })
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
        403 => "Forbidden",
        404 => "Not Found",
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
            replan(&mut st, t);
            let mut data = vec![serde_json::json!({
                "id": "ply-auto", "object": "model",
                "ply": {"tier": st.plan.tier_id, "predicted_tok_s": st.plan.predicted_tok_s}
            })];
            if let (Some(tier_id), Some(model)) = (&st.plan.tier_id, &st.plan.model) {
                data.push(serde_json::json!({
                    "id": model, "object": "model",
                    "ply": {"tier": tier_id, "predicted_tok_s": st.plan.predicted_tok_s}
                }));
            }
            respond(
                &mut stream,
                200,
                &serde_json::json!({"object": "list", "data": data}).to_string(),
            );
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--version") {
        println!("ply-orchestrate {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let port = env_u64("PLY_PORT", 7950) as u16;
    let dir = match std::env::var("PLY_STATE_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
            .join(".local/share/ply-orchestrate"),
    };
    let _ = std::fs::create_dir_all(&dir);
    let cfg = Config {
        settle_secs: env_u64("PLY_INITIAL_SETTLE_SECS", 45),
        lease_secs: env_u64("PLY_LEASE_SECS", 45),
        stable_secs: env_u64("PLY_UPGRADE_STABLE_SECS", 1800),
        dwell_secs: env_u64("PLY_MIN_TIER_DWELL_SECS", 3600),
        grace_secs: env_u64("PLY_REPLAN_GRACE_SECS", 600),
        token: std::env::var("PLY_TOKEN").ok().filter(|s| !s.is_empty()),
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
        });
    }

    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind registry port");
    // NB: read cfg into locals first — four lock() calls inside one
    // println! would self-deadlock (format-arg guards live to the end
    // of the statement; std Mutex is not reentrant).
    let (stable, dwell, grace, lease) = {
        let st = state.lock().unwrap();
        (
            st.cfg.stable_secs,
            st.cfg.dwell_secs,
            st.cfg.grace_secs,
            st.cfg.lease_secs,
        )
    };
    println!(
        "[ply-orchestrate] listening on 0.0.0.0:{} (stable {}s, dwell {}s, grace {}s, lease {}s)",
        port, stable, dwell, grace, lease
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
            },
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
            },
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
}
