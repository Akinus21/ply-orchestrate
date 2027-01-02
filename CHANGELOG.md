# Changelog

## Unreleased

- CI: TAP_DEPLOY_KEY set Jan 2, 2027; release workflow now updates the Homebrew tap automatically (proof run pending in docs/build-report-v01.md).

## 0.3.0

- OpenAI-compatible gateway: `GET /v1/models` answers from the live plan (the serving tier's id; empty list when nothing serves), and `POST /v1/chat/completions` / `POST /v1/completions` stream-proxy to the serving pipeline endpoint in `PLY_DRIVER_URL`, with OpenAI-style 503 bodies when no tier is serving, no endpoint is configured, or the endpoint is unreachable.
- API-plane auth is per-consumer API keys (OpenAI-style `Authorization: Bearer`), managed by the new `keys create|list|revoke` CLI subcommands. `keys.json` stores SHA-256 hashes only, with per-key request counts and last-used timestamps; a running server reloads it on change. The `PLY_TOKEN` registry token does not authenticate `/v1` routes, and API keys do not authenticate registry routes.
