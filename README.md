# opencode-openai

An **OpenAI- and Anthropic-compatible API** for **OpenCode's free models**. It runs on Bun, speaks both standard APIs, and needs no OpenCode login, OAuth credential, sidecar file or API key.

```text
GET  /v1/models                 free chat models (bare IDs)
POST /v1/chat/completions       OpenAI Chat Completions
POST /v1/responses              OpenAI Responses
POST /v1/messages               Anthropic Messages
GET  /v1/free-usage             the daily free allowance, as this bridge sees it
GET  /health                    liveness and configuration
```

Point Cline, Continue, LibreChat, the OpenAI SDK, Claude Code or any compatible harness at `http://127.0.0.1:8787/v1`.

## What "free" means

OpenCode publishes a small set of chat models with a zero input and output price. They are anonymous: the gateway counts them against a **daily allowance keyed by the caller's network**, shared by every free model, resetting at **00:00 UTC**. When it is spent the gateway answers `429 FreeUsageLimitError` with a `Retry-After` until the reset.

This bridge serves exactly those models:

- The free list is read live from `GET https://opencode.ai/inference/v1/models` and refreshed every five minutes.
- Only models whose `type` is `chat` and whose `cost.text.input.price` and `cost.text.output.price` are both `0` are listed. The `-free` suffix is not used as a signal (`big-pickle` is free without it).
- Paid and Go models are not served. Requesting one returns `404 model_not_found`.
- No credential is read, refreshed or written. Requests go upstream without an `Authorization` header.

The list is operated by OpenCode ("free for a limited time") and changes without notice. Some free models retain prompts or use them for training; check OpenCode's privacy notes before sending anything sensitive.

## Endpoints

| Method | Path | Upstream |
| --- | --- | --- |
| `GET` | `/v1/models`, `/v1/models/{id}` | `https://opencode.ai/inference/v1/models` |
| `POST` | `/v1/chat/completions` | `https://opencode.ai/inference/openai/v1/chat/completions` |
| `POST` | `/v1/responses` | `https://opencode.ai/inference/openai/v1/responses` |
| `POST` | `/v1/messages` | `https://opencode.ai/inference/anthropic/v1/messages` |
| `GET` | `/v1/free-usage` | local |

Alias paths without `/v1` also work: `/models`, `/chat/completions`, `/responses`, `/messages`, `/free-usage`.

Streaming responses (SSE) are passed through as they arrive. Tool calls, reasoning fields, vision input, structured output and the rest of each API's request body are forwarded unchanged; the bridge only rewrites `model` to the catalog's canonical spelling.

### Model IDs

IDs are bare (`deepseek-v4.1-flash-free`, `big-pickle`), matched case-insensitively. A harness context hint such as `[1m]` or `[512k]` is stripped before the request goes upstream. Legacy spellings from 1.x (`go/<id>`, `zen/<id>`, `opencode/<id>`) are accepted and reduced to the bare ID.

Each entry carries `context_length` and `max_output_tokens` alongside the upstream catalog fields, so clients can size their context window.

## Run

```bash
bun run opencode.ts
# > opencode-openai started ... http://127.0.0.1:8787/v1
```

```bash
curl http://127.0.0.1:8787/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-free","messages":[{"role":"user","content":"Say OK"}],"max_tokens":16}'
```

Anthropic clients use the same base URL with the Messages API:

```bash
curl http://127.0.0.1:8787/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model":"big-pickle","max_tokens":16,"messages":[{"role":"user","content":"Say OK"}]}'
```

OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local")
print(client.chat.completions.create(
    model="deepseek-v4.1-flash-free",
    messages=[{"role": "user", "content": "Say OK"}],
).choices[0].message.content)
```

Claude Code / any Anthropic harness:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=deepseek-v4.1-flash-free
```

The bridge ignores the client token: any non-empty value works, and none is forwarded upstream.

## Free quota

`GET /v1/free-usage` reports the bridge's view of today's allowance:

```json
{
  "object": "free_usage",
  "mode": "free",
  "day": "2026-12-10",
  "used": 12,
  "limit": null,
  "remaining": null,
  "exhausted": false,
  "exhaustedUntil": null,
  "source": null,
  "resetsAt": "2026-12-11T00:00:00.000Z",
  "resetInSec": 40000
}
```

- `used` counts requests this process accepted today; it is an estimate, not the gateway's counter.
- The exact allowance is dynamic and not published. The gateway's `429` is cached so later requests fail fast (`source: "upstream"`, `exhausted: true`).
- `OPENCODE_OPENAI_FREE_DAILY_LIMIT` adds an optional local hard cap (`source: "local"`).
- Every response carries `x-free-quota-*` headers with the same data.

The limit is shared by everyone behind the same egress IP. A NAT, office network or cloud instance can therefore start the day with the allowance already spent; `/v1/free-usage` shows that immediately, and switching to a different network resets the bucket.

## Configuration

All variables are optional.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENCODE_OPENAI_HOST` | `127.0.0.1` | Listen address |
| `OPENCODE_OPENAI_PORT` | `8787` | Listen port |
| `OPENCODE_OPENAI_API_KEY` | — | Client bearer key (required for non-loopback) |
| `OPENCODE_OPENAI_UPSTREAM` | `https://opencode.ai/inference` | Upstream root |
| `OPENCODE_OPENAI_FREE_DAILY_LIMIT` | `0` | Local daily cap (0 = off) |
| `OPENCODE_OPENAI_FREE_QUOTA_FILE` | `~/.local/share/opencode-openai/free-quota.json` | Quota tracker |
| `OPENCODE_OPENAI_CORS` | off | Comma-separated origins, or `*` |
| `OPENCODE_OPENAI_RATE_LIMIT` | `300` | Requests/minute per client (0 = off) |
| `OPENCODE_OPENAI_MAX_BODY_MB` | `64` | Request body limit |
| `OPENCODE_OPENAI_TIMEOUT_SEC` | `600` | Non-streaming upstream timeout |
| `OPENCODE_OPENAI_STREAM_TIMEOUT_SEC` | `3600` | Streaming upstream timeout |
| `OPENCODE_OPENAI_MODELS` | — | Comma-separated allow-list of model IDs |
| `OPENCODE_OPENAI_MODEL_MAP` | — | JSON alias map, e.g. `{"gpt-4o":"big-pickle"}` |
| `OPENCODE_OPENAI_TRUST_PROXY` | `0` | Trust `X-Forwarded-For` for rate limiting |
| `OPENCODE_OPENAI_LOG_LEVEL` | `info` | `debug` / `info` / `warn` / `error` / `silent` |

CLI flags mirror them: `--port`, `--host`, `--api-key`, `--upstream`, `--free-daily-limit`, `--free-quota-file`, `--cors`, `--rate-limit`, `--max-body-mb`, `--timeout`, `--stream-timeout`, `--models`, `--model-map`, `--trust-proxy`, `--insecure`, `--log-level`.

## Deploy as a user service

```ini
# ~/.config/systemd/user/opencode-openai.service
[Unit]
Description=OpenCode free models bridge
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=%h/.local/bin/opencode-openai
Environment=OPENCODE_OPENAI_HOST=127.0.0.1
Environment=OPENCODE_OPENAI_PORT=8787
Environment=OPENCODE_OPENAI_FREE_QUOTA_FILE=%h/.local/share/opencode-openai/free-quota.json
Restart=always
RestartSec=3
UMask=0077
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=default.target
```

```bash
bun build opencode.ts --compile --outfile ~/.local/bin/opencode-openai
systemctl --user daemon-reload
systemctl --user enable --now opencode-openai.service
```

## Security

- Binds `127.0.0.1` by default; refuses a non-loopback bind without a client key unless `--insecure`.
- CORS is off unless configured. Rate limiting, body limits and upstream timeouts are on.
- Prompts and completions are never logged; request logs contain method, path, status, duration and client IP.
- No credential files are read, so a compromised bridge exposes no OpenCode account.

## Limits

- The bridge depends on OpenCode's free tier staying anonymous. OpenCode documents free-tier chat models as intended for the OpenCode client and may refuse other callers (`403`) or change the allowance at any time.
- The daily allowance is per network, small (on the order of a couple hundred requests), and shared across free models and everyone behind the same IP.
- Free models come and go; a model that disappears from the catalog returns `404` until the next refresh.

## Migrating from 1.x

1.x routed between the Go gateway and Zen, read and refreshed the OpenCode OAuth credential, and exposed `go/<id>` / `zen/<id>` IDs. 2.0 serves the free tier only:

- Credential options are gone: `OPENCODE_DATA_DIR`, `OPENCODE_DB`, `OPENCODE_API_KEY`, `OPENCODE_GO_API_KEY`, `OPENCODE_OPENAI_ZEN_UPSTREAM`, `OPENCODE_OPENAI_FREE_MODELS`.
- `/v1/models` returns bare IDs; old prefixed IDs still resolve but lose their meaning.
- Go and paid models, `/v1/embeddings`, `/v1/decisions` and `/v1/usage` are no longer served.
- Go subscribers can point a standard harness directly at `https://opencode.ai/inference/go` with a Console API key (`oc_sk_...`) and an `x-opencode-session` header; that path does not need this bridge.
