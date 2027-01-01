# Ply — M1 design pass

Draft Dec 31, 2026. Answers the six open questions in `concept.md` **for Milestone 1 only**
(two machines, LAN, one small model, tokens end to end). Internet, NAT, and open-pool
trust are explicitly deferred — decisions below are chosen so they do not block those later.

## Decisions recommended for M1

### 1. Stage transport: direct agent-to-agent, Orchestrate brokers only

- Orchestrate assigns the pipeline, tells each agent its predecessor / successor,
  and stays out of the data path.
- Relay-through-Orchestrate is rejected for the data path: it adds a hop, makes
  Orchestrate a bandwidth funnel, and hides the real stage-to-stage latency we
  need to measure in M1.
- Protocol: **tonic gRPC streaming over TCP** for both control (Orchestrate <-> agent)
  and data (agent <-> agent). One stack, Rust-native, typed protobuf messages,
  streaming fits prefill (many positions) and decode (one position, many steps).
- Activation message (protobuf, data as raw bytes, no tensor framework on the wire):

  ```
  Activation {
    request_id, sequence_id,
    position_start,          // first position in this chunk
    shape: [seq_len, hidden], dtype: enum { F16, BF16, F32 },
    data: bytes,             // row-major hidden states
    is_prefill: bool, last_stage_logits: bool
  }
  ```

- Later, for NAT: agents hold an outbound persistent control connection to
  Orchestrate; a relay fallback and QUIC are M3+ questions, not M1 blockers.
  Direct-first does not foreclose relay — the Activation message is transport-agnostic.

### 2. Agent runtime: own thin forward pass on Candle, protocol runtime-agnostic

Evaluated Dec 31, 2026:

| Runtime | Verdict for Ply |
|---|---|
| **llama.cpp RPC backend** | Already splits layers across machines today, but at ggml-op granularity over raw TCP, no auth, proof-of-concept, version-locked on both ends. It is a *baseline to measure against*, not Ply's protocol: Ply's boundary is one hidden state per stage, not every tensor op. Use it for a 1-day physics spike if wanted, do not build on it. |
| **mistral.rs** | Layer mapping is single-machine (devices in one process). Multi-node modes are NCCL tensor-parallel and a ring backend — neither is pipeline-over-internet. As a library it does not expose a clean "run layers N-M, return hidden state" surface. Rejected as the M1 engine. |
| **Candle + own forward** | Rust-native, loads GGUF/safetensors, gives exact control of layer range, KV cache, and hidden-state in/out. Cost: we write the forward pass. Precedent exists: Cake (pure Rust/Candle, Llama3 blocks sharded by a topology file, workers load only their layers) and cgn-infer (Rust/Candle, layer pipeline, coordinator streams hidden states over tonic gRPC — and it had to implement its own forward because stock candle keeps a single KV cache inside the model). **Chosen.** |
| Own engine from scratch | No tensor/GPU backend, months before first token. Rejected. |

- Agent copies/forks the candle-transformers Llama forward code, parameterised by
  `layer_range`, with **external per-sequence KV caches** (the cgn-infer lesson:
  stock candle's in-model single cache forces sequential serving).
- Agent loads **only its layers** (+ embedding if stage 0, + norm/head if last stage),
  Cake-style. Whole-model-on-every-machine defeats the point and the memory test.
- Ply protocol does not name Candle anywhere. A future agent could run another
  engine behind the same Activation / control messages.

### 3. Failure semantics (M1): fail the request, cleanly

- Stage dies mid-generation -> Orchestrate aborts that request, returns an error,
  tears down KV state on the surviving stages (`DropSequence`).
- No reroute/replay in M1. Petals' answer is the M3+ design target: client/orchestrator
  caches the activations entering each stage, a replacement stage rebuilds its KV
  from that replay. That requires the activation-cache, which M1's protocol already
  makes possible (activations are discrete messages, not an op stream).

### 4. Rebalancing (M1): new pipelines only

- Layer assignment is fixed at pipeline formation. A joining machine is used for
  the *next* pipeline / model, never to reshape a live one. Live reshape = KV
  migration, deferred.

### 5. Trust model (M1): closed, LAN, trusted

- Own machines only. No auth on the LAN prototype beyond a shared registration token
  (keeps strangers on the same LAN out, nothing more claimed).
- Open volunteer pool, activation privacy, and result verification are out of scope
  until the pipeline is proven. Note plainly: activations can leak prompt content,
  so an open pool is a different product decision, not a feature flag.

### 6. Partitioning (M1): manual, then capability-proportional

- M1a: layer ranges are set by hand in a pipeline config (e.g. 16 layers, 8 + 8).
  Prove flow first.
- M1b: Orchestrate computes ranges proportional to reported VRAM + a measured
  per-layer decode time from a short agent self-benchmark at registration.
  Equal counts on unequal machines is a known-wrong default.

## System shape for M1

```
client --HTTP/OpenAI-ish--> Orchestrate --gRPC control--> Agent A (layers 0..k, +embed)
                                  |                            |  Activation (gRPC stream)
                                  |                            v
                                  +-------gRPC control--> Agent B (layers k..N, +norm/head)
                                  ^                            |
                                  +---------- logits / sampled token loop ----------+
```

- Sampling: at Orchestrate. Last stage returns logits; Orchestrate samples, then
  broadcasts the next token id to all stages (each stage needs it: stage 0 embeds it,
  every stage extends its KV). This keeps tokenizer + sampling in one place.
- Token loop is therefore: token -> A -> B -> logits -> sample -> token. One
  sequence in flight for M1a; pipelining multiple sequences is M2.

## Model for M1

- A small Llama-architecture model, GGUF, e.g. Llama 3.2 1B (16 layers, hidden 2048)
  or Qwen2.5-0.5B if Candle's Llama path does not cover it cleanly — verify against
  candle-transformers before committing. Criteria: Llama-arch, <=1-2B, fits whole
  on one machine for a correctness baseline (same prompt, split vs unsplit logits
  must match within fp tolerance — that comparison is the M1 acceptance test).

## M1 build order

1. `ply-proto` crate (shared, in orchestrate repo or workspace): protobuf for
   Register / AssignPipeline / Activation / NextToken / DropSequence / Health.
2. Agent: Candle forward with `layer_range`, per-sequence KV, gRPC server for
   Activation, registration client.
3. Orchestrate: registry, manual pipeline config, tokenizer + sampling loop,
   minimal HTTP request endpoint.
4. Acceptance: two processes (two machines if available, else two processes on LAN
   hosts) — split output matches single-machine baseline; kill stage B mid-generation
   -> clean error, no hang; measure ms/token vs hop count.

## Open, needing Gabriel's call

- A: Approve transport + runtime above (gRPC direct, Candle own-forward)?
- B: Optional llama.cpp RPC spike first (half a day, zero Ply code) just to feel
  two-machine latency on real hardware — worth it, or skip straight to Ply code?
- C: Which two machines are the M1 pair, and what GPU/RAM does each have?
  That decides the test model size.
