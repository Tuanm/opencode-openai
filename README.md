# opencode-openai

An **OpenAI-compatible API** bridge for **OpenCode Go** and **OpenCode Zen** (including the free models). It runs on Bun, reads the OAuth credential stored by OpenCode, refreshes it automatically, and exposes standard OpenAI endpoints so Cline, Continue, Roo, LibreChat, Claude Code, Codex, the OpenAI SDK, or any other OpenAI-compatible harness can use it as a provider.

> Use your own credential and plan. OpenCode Go is designed for OpenCode and similar coding agents; respect its terms of service and plan limits. This bridge sends its own `User-Agent` and a stable `x-opencode-session` per conversation, as required by OpenCode.

## Features

- `GET /v1/models`, `GET /v1/models/{id}` — Go and Zen catalog with `go/<id>` / `zen/<id>` IDs
- `POST /v1/chat/completions` — streaming SSE, tools/function calling, vision, audio/video/PDF input, reasoning, structured output, logprobs, `n`, `stop`, `seed`, ...
- `POST /v1/responses` — Responses API, including streaming
- `POST /v1/embeddings`
- `POST /v1/decisions` — OpenCode Go's OpenAI Decisions format
- `GET /v1/usage` — rolling/weekly/monthly usage for the Go plan
- `GET /v1/free-usage` — local free-quota estimate (local counter + cached 429)
- Every other `/v1/*` endpoint is passed through unchanged (audio, images, files, batches, ... when upstream supports it)
- Alias paths without `/v1`: `/models`, `/chat/completions`, `/responses`, `/embeddings`, `/usage`, `/free-usage`
- Accepts model IDs such as `glm-5.4`, `go/glm-5.4`, or `zen/glm-5.4`
- **Routes by model**: Go models go to the Go gateway; Zen models go to the Zen gateway (free or paid). Force a gateway with `go/<id>` or `zen/<id>`.
- Reads auth from `~/.local/share/opencode/opencode.db` (OpenCode v2), falls back to `auth.json` (older installs), then a sidecar after refresh
- Refreshes the OAuth token before expiry and persists the rotated token safely (sidecar `0600`, conditional DB update)
- Secure defaults: bind `127.0.0.1` only, CORS off, rate limiting, body limits, timeouts, no prompt/content logging
- Zero-copy streaming: the upstream response body is streamed straight to the client
- Normalizes upstream errors to the OpenAI shape (`error.type`, `error.code`, `retry-after`)

## Requirements

- [Bun](https://bun.sh) >= 1.1 (tested with 1.4.5)
- OpenCode logged in:
  ```bash
  opencode auth login
  ```

## Run

```bash
cd opencode-openai
bun run opencode.ts
```

The server listens on:

```text
http://127.0.0.1:8787/v1
```

Quick checks:

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/models
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.4",
    "messages": [{"role": "user", "content": "Say hi in 3 words"}],
    "max_tokens": 20
  }'
```

Streaming:

```bash
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5.6-luna",
    "messages": [{"role": "user", "content": "Count 1 to 3"}],
    "max_tokens": 30,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

## Using the OpenAI SDK

JavaScript / TypeScript:

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8787/v1",
  apiKey: "local", // or OPENCODE_OPENAI_API_KEY if client auth is enabled
});

const stream = await client.chat.completions.create({
  model: "glm-5.4",
  messages: [{ role: "user", content: "Explain this repo" }],
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
```

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local")

resp = client.chat.completions.create(
    model="claude-haiku-5-5",
    messages=[{"role": "user", "content": "Say OK"}],
    max_tokens=16,
)
print(resp.choices[0].message.content)
```

## Free models and quota

The bridge loads the **entire** Zen gateway (free and paid); this section only covers the free models. OpenCode has **two kinds of free models**, and the bridge detects and routes both:

### 1. Free models on Go

Examples: `subq-savant-1.4-free`, `beam-contributor`, `iceman-contributor-free`.

- Part of the Go catalog; requests go through the Go base URL.
- Price is `$0`; responses report `usage.cost: 0` and `usage.opencode.allowance: 0`.
- **Does not consume the Go plan's dollar quota** because allowance is `0`.
- Can still be blocked if the whole Go gateway is locked due to plan limits.

### 2. Free models on Zen (shared base)

Examples: `big-pickle`, `mimo-v2.6-flash-free`, `deepseek-v4.1-flash-free`, `nemotron-3.5-*-free`, ...

Note: **not every free model has a `-free` suffix**. `big-pickle` (Zen) and `beam-contributor` (Go) are free without the suffix. The bridge detects free models by `cost.text.input.price === 0`, not by name.

- Served from `https://opencode.ai/inference/openai/v1`; the bridge routes there automatically.
- Free means the model has `cost.text.input.price === 0` (OpenCode's definition).
- **Has its own daily quota**, separate from the Go allowance and Zen balance:
  - **Quota is keyed by IP, not by account.** For free models, upstream uses the IP from `x-real-ip`; IPv6 is truncated to `/64`. That is why you can call free models without signing in to OpenCode, and why every client behind the same IP/egress IP shares the same allowance.
  - Free models **without a per-model `rateLimit`** share one daily bucket per IP — when it runs out, they all stop. Models with their own `rateLimit` use a `YYYYMMDD + modelId` bucket.
  - New IPs (not used much yet) may receive **twice** the daily limit; long-lived IPs get the standard limit.
  - Some models also have an IP-based **trial token limit**; large requests can hit it sooner than the request limit.
  - The exact daily request count is configured dynamically upstream (`Subscription.getFreeLimits().dailyRequests`) and is not fixed or published. Do not depend on a specific number.
  - Resets at **00:00 UTC** every day.
  - When exhausted, upstream returns HTTP `429` with a `retry-after` header (seconds until 00:00 UTC).
- When exhausted, upstream returns its own envelope:
  ```json
  {"type":"error","error":{"type":"FreeUsageLimitError","message":"Free usage limit reached. ..."}}
  ```
  The bridge normalizes it to the OpenAI shape:
  ```json
  {"error":{"message":"Free usage limit reached. ...","type":"rate_limit_error","code":"FreeUsageLimitError","param":null}}
  ```
  and preserves `retry-after`.

### Early quota visibility

Free quota lives upstream and there is no API to read the remaining amount, so the bridge keeps a local counter per UTC day and caches the most recent `429`:

- Every free-model response includes:
  `x-free-quota-day`, `x-free-quota-used`, `x-free-quota-ok`, `x-free-quota-failed`, `x-free-quota-limit` (`dynamic` when unset), `x-free-quota-remaining` (`unknown` when unset), `x-free-quota-reset`, `x-free-quota-reset-in`, `x-free-quota-exhausted`.
- `GET /v1/free-usage` returns the same information as JSON, so you can check before sending a request.
- After the first `429 FreeUsageLimitError`, the bridge **fails fast**: subsequent free requests return `429` immediately until `retry-after`, without calling upstream.
- You can set a **local hard cap** to avoid exceeding upstream quota:
  ```bash
  bun run opencode.ts --free-daily-limit 50
  # or OPENCODE_OPENAI_FREE_DAILY_LIMIT=50
  ```
  When the cap is reached, the bridge returns `429` with `x-free-quota-source: local`.
- The counter is stored at `~/.local/share/opencode/openai-bridge-free-quota.json` (mode `0600`); change it with `--free-quota-file` / `OPENCODE_OPENAI_FREE_QUOTA_FILE`.

Note: the counter is an **estimate based on the bridge's egress IP**, not each client's real allowance. If multiple people share the bridge, they all consume the same counter and the same upstream IP.

### Disable the Zen gateway

```bash
bun run opencode.ts --free-models off
# or
OPENCODE_OPENAI_FREE_MODELS=0 bun run opencode.ts
```

When disabled, `/v1/models` only contains Go models; the `zen/<id>` prefix returns an error and free requests are no longer routed to the Zen base URL.

### Summary

| Kind | Examples | Base | Price | Quota |
|---|---|---|---|---|
| Paid Go | `glm-5.4`, `gpt-5.6-luna` | `/inference/go` | List price | Go dollar allowance (5h/week/month) |
| Free Go | `subq-savant-1.4-free`, `beam-contributor` | `/inference/go` | $0 | Does not consume Go dollars |
| Free Zen | `big-pickle`, `*-free` | `/inference` | $0 | Per IP, shared daily bucket, resets 00:00 UTC |
| Paid Zen | `deepseek-v4.1-flash` (`zen/...`) | `/inference` | Zen list price | Zen balance |

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | Server + auth status (does not expose email/account) |
| GET | `/` | Server information |
| GET | `/v1/models` | Every gateway model as `go/<id>` or `zen/<id>`; cached for 5 minutes |
| GET | `/v1/models/{id}` | One model; supports `go/...`, `zen/...`, case-insensitive |
| POST | `/v1/chat/completions` | Chat Completions, streaming/tools/vision |
| POST | `/v1/responses` | Responses API |
| POST | `/v1/embeddings` | Embeddings |
| POST | `/v1/decisions` | Decisions API |
| GET | `/v1/usage` | Go plan usage |
| GET | `/v1/free-usage` | Free-quota estimate for the current day (local + cached 429) |
| POST | `/v1/audio/*`, `/v1/images/*`, ... | Pass-through |

## Model IDs and gateway selection

The bridge supports `go/` and `zen/` prefixes, and **model names are case-insensitive**. Prefixes are case-insensitive too, and force the route:

```text
glm-5.4                 # auto: Go first, then Zen
go/glm-5.4              # force the Go gateway
zen/deepseek-v4.1-flash # force the Zen gateway (including paid models)
ZEN/Big-Pickle          # still valid
opencode-go/glm-5.4     # legacy form, equivalent to go/glm-5.4
```

Rules:

- Unprefixed ID: if both Go and Zen expose it, **Go wins**; if only Zen exposes it, it routes to Zen.
- `/v1/models` returns every gateway model as `go/<id>` or `zen/<id>`, including IDs that exist on both gateways. Unprefixed IDs are still accepted by the API and use the automatic route.
- A Zen model that shares an ID with Go is directly reachable via `zen/<id>`.
- The Zen gateway is loaded **in full**, not just free models. Paid Zen models require a Zen balance; the Go OAuth token may not have access.
- Free quota is tracked only when the route is Zen and the model's input price is `0` — regardless of whether the ID has a `-free` suffix.
- Context hints appended by harnesses (`[1m]`, `[512k]`, ...) are ignored, so `go/deepseek-v4.1-flash[1m]` resolves to `go/deepseek-v4.1-flash`.
- `--free-models off` disables the entire Zen gateway, including `zen/<id>`.

You can map aliases before routing:

```bash
OPENCODE_OPENAI_MODEL_MAP='{"gpt-4o":"gpt-5.6-luna","sonnet":"claude-haiku-5-5"}' bun run opencode.ts
```

## Sessions and prompt cache

OpenCode Go requires `x-opencode-session` for chat/responses. The bridge derives a stable ID in this order:

1. `x-opencode-session` header
2. `x-session-affinity`, `x-session-id`, `session_id`, `x-conversation-id`, `conversation_id`, `x-client-request-id`
3. Body `prompt_cache_key`
4. Body `session_id` / `conversation_id` / `thread_id` (top-level or inside `metadata`)
5. Hash of `user` + system message + first message

For the best prompt-cache hit rate, send one of the headers above, or a stable `prompt_cache_key` per conversation.

## Auth

Credential lookup order:

1. `OPENCODE_API_KEY` / `OPENCODE_GO_API_KEY` (if you have an API key)
2. `credential` in `~/.local/share/opencode/opencode.db`
3. Legacy `auth.json` in the data dir or `~/.config/opencode/auth.json`
4. Sidecar `~/.local/share/opencode/openai-bridge-auth.json`

When the access token is near expiry, the bridge calls OpenCode's OAuth refresh endpoint (`/console/auth/device/token`) and:

- Writes the new token to the sidecar with mode `0600`
- Updates `credential.value` in `opencode.db` **only if the old refresh token still matches**, so it does not overwrite a token that OpenCode just refreshed
- Uses the newer token from the DB instead of refreshing again if present

Without a credential: the server still starts, `/health` reports `configured: false`, and API requests return `503` with instructions to run `opencode auth login`.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OPENCODE_OPENAI_PORT` / `PORT` | `8787` | Port |
| `OPENCODE_OPENAI_HOST` | `127.0.0.1` | Bind host |
| `OPENCODE_OPENAI_API_KEY` | — | Client bearer key; required for non-loopback binding |
| `OPENCODE_API_KEY` | — | Upstream API key instead of OAuth |
| `OPENCODE_DATA_DIR` | `~/.local/share/opencode` | OpenCode data directory |
| `OPENCODE_DB` | `<dataDir>/opencode.db` | Database path |
| `OPENCODE_OPENAI_UPSTREAM` | `https://opencode.ai/inference/go/openai/v1` | Go base URL |
| `OPENCODE_OPENAI_ZEN_UPSTREAM` | `https://opencode.ai/inference/openai/v1` | Zen base URL |
| `OPENCODE_OPENAI_FREE_MODELS` | `1` | `0` disables the Zen gateway |
| `OPENCODE_OPENAI_FREE_DAILY_LIMIT` | `0` | Local hard cap for free requests/day (`0` = off) |
| `OPENCODE_OPENAI_FREE_QUOTA_FILE` | `<dataDir>/openai-bridge-free-quota.json` | Free-quota counter file |
| `OPENCODE_OPENAI_CORS` | off | Comma-separated origins, or `*` |
| `OPENCODE_OPENAI_RATE_LIMIT` | `300` | Requests/minute/client; `0` = off |
| `OPENCODE_OPENAI_MAX_BODY_MB` | `64` | Body limit |
| `OPENCODE_OPENAI_TIMEOUT_SEC` | `600` | Non-streaming timeout |
| `OPENCODE_OPENAI_STREAM_TIMEOUT_SEC` | `3600` | Streaming timeout |
| `OPENCODE_OPENAI_MODELS` | all | Model allow-list, comma-separated |
| `OPENCODE_OPENAI_MODEL_MAP` | — | JSON alias → model map |
| `OPENCODE_OPENAI_TRUST_PROXY` | `0` | `1` to trust `X-Forwarded-For` |
| `OPENCODE_OPENAI_LOG_LEVEL` | `info` | `debug`, `info`, `warn`, `error`, `silent` |

Bun loads `.env` from the current directory automatically. Example:

```bash
# .env
OPENCODE_OPENAI_API_KEY=replace-with-a-long-random-string
OPENCODE_OPENAI_RATE_LIMIT=300
OPENCODE_OPENAI_FREE_MODELS=1
```

## Security

- Listens on `127.0.0.1` by default. Binding `0.0.0.0` without `OPENCODE_OPENAI_API_KEY` makes the server refuse to start (unless `--insecure`).
- Compares API keys with `timingSafeEqual`.
- CORS is off by default; enable it only for browser harnesses.
- Rate limits by IP + client-key hash.
- Body limit (default 64 MiB), timeouts, header limits.
- Never logs prompts, messages, tokens, or API keys. Logs contain only method, path, status, duration, and IP.
- Never accepts an upstream URL from the request; upstreams are fixed by config.
- The refresh endpoint is restricted to `opencode.ai/console` (allow-list) to prevent SSRF via tampered metadata.
- Sidecar tokens are mode `0600`; do not commit them.

When exposing the server beyond localhost, put it behind an HTTPS reverse proxy (Caddy/nginx) and restrict access to trusted IPs/Tailscale:

```bash
OPENCODE_OPENAI_API_KEY="$(openssl rand -hex 32)" \
  bun run opencode.ts --host 127.0.0.1 --port 8787
```

## Troubleshooting

**503 `no_credentials`**

Run `opencode auth login` and make sure the account has a Go plan, then retry.

**401 `invalid_grant`**

The refresh token was revoked/rotated. Run `opencode auth login` again. The bridge will use the new credential on the next request.

**429 `FreeUsageLimitError`**

You have used up the free models' daily quota. Quota is **per IP** (not per account), shared by free models without their own `rateLimit`, and resets at **00:00 UTC**. Use a Go model, wait for the reset, or disable the Zen gateway with `OPENCODE_OPENAI_FREE_MODELS=0`. The `retry-after` header gives the remaining seconds; `GET /v1/free-usage` shows whether the bridge has seen the quota exhausted.

**403 / 402 from upstream**

The account lacks access to that model, the plan is exhausted, or the model is not included in Go. Check `GET /v1/usage` and `GET /v1/models`.

**429 `rate_limit_exceeded`**

This is the bridge's internal rate limit. Raise `OPENCODE_OPENAI_RATE_LIMIT` or reduce concurrent requests.

**`stop`, `logprobs`, ... errors from a model**

Some models are routed upstream through the Responses API and do not support every Chat Completions field. The bridge passes requests through in standard OpenAI form; the error comes from upstream. Remove unsupported fields or choose another model.

**Streaming stops after a while**

Raise `OPENCODE_OPENAI_STREAM_TIMEOUT_SEC` (default 3600 seconds) or check proxy/idle timeouts in between.

## Notes

- This is a local bridge, not a public service. Do not share credentials or the endpoint with others.
- Only endpoints supported by upstream OpenCode work; the bridge does not fabricate models or endpoints.
- Free-model quota is keyed by IP/egress IP, uses a shared daily bucket for most models, and resets at 00:00 UTC. OpenCode may change the mechanism or numbers without notice; the bridge only keeps a local estimate and caches the latest 429.
- If OpenCode changes its API or DB schema in the future, the credential-reading code may need an update.
