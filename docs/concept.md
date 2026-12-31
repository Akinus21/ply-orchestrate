# Ply — concept note

Written Dec 31, 2026, from Gabriel's original akai-net idea, renamed Ply (each machine runs one ply of the model, as in folded steel or a composite layup).

## The idea, in Gabriel's terms

- An **agent** installed on any machine processes a single set of layers for an LLM request.
- A **server** receives requests and orchestrates their completion across all registered machine agents.
- The result: one huge LLM capability broken up across a pool of machines connected through the internet, each machine responsible for a set of layers according to its capability.

## Shape of the system

```
client -> Orchestrate -> agent A (layers 0-11) -> agent B (layers 12-27) -> agent C (layers 28-47) -> Orchestrate -> client
```

- **Model manifest**: layer count, per-layer size and compute cost, tokenizer, embedding and head placement (first and last stages are special: embeddings in, logits out).
- **Agent registration**: machine reports VRAM/RAM, GPU/compute class, bandwidth, uptime history. Orchestrate assigns layer blocks proportional to capability, not equal counts.
- **Request flow**: prompt is tokenized at Orchestrate (or stage 0), activations flow stage to stage, sampling happens at the final stage or back at Orchestrate.
- **Multiple sequences in flight** at different stages keep the pipeline full; a single sequence pays full hop latency per token.

## Known physics

- Per-token traffic between stages is one hidden-state vector (hidden size x dtype bytes). For an 8192-wide model in fp16 that is 16 KB per token per boundary. Trivial bandwidth.
- Per-token latency is the sum of every stage's compute plus every hop's round trip. A 6-stage pipeline across the US adds roughly 5 x 30-60 ms of network latency per token on top of compute. Interactive chat will feel slow; batch and long-form generation are fine.
- Prefill is the bandwidth-heavy phase if the prompt is long and processed stage by stage; activations for all prompt tokens cross each boundary.

## Open design questions

1. Transport between stages: direct agent-to-agent (Orchestrate only brokers) vs everything relayed through Orchestrate (simpler NAT story, worse latency and a bandwidth funnel).
2. NAT traversal for home machines: most pool machines will sit behind NAT. Relay, hole punching, or tunnel overlay (Tailscale-style)?
3. Failure semantics: if stage 3 of 5 dies mid-request, what exactly happens to the request and its KV cache?
4. Rebalancing: when a faster machine joins, does the pipeline reshape live or only for new requests?
5. Trust model: closed pool (own machines and friends) vs open volunteer pool. Open pool raises activation-privacy and bad-actor problems that Petals had to answer.
6. Which runtime does the agent wrap: llama.cpp, a Rust-native engine (candle/mistral.rs), or its own? The agent should probably be runtime-agnostic at the protocol level.

## Prior art

- Petals (bigscience-workshop/petals, hivemind underneath) — read first, it is this idea at scale with the failure modes already mapped.
- exo (exo-explore/exo) — local-device clustering, good UX reference.
- Prima.cpp, Distributed Llama — ring and pipeline splits on commodity hardware.
- Parallax (Gradient Network) — newer, commercial-leaning.

## First milestone worth aiming at

Two machines on a LAN, one small open model split across both, tokens flowing end to end through Orchestrate. Prove the pipeline before touching the internet, NAT, or trust problems.
