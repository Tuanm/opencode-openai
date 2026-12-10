#!/usr/bin/env bun
/**
 * opencode-openai
 * ----------------
 * Expose OpenCode's free models as an OpenAI- and Anthropic-compatible API.
 *
 * Free models are the `opencode` chat models with a zero price. They need no
 * credential and no sign-in: the upstream gateway counts them against a daily
 * allowance keyed by the caller's network (see `/v1/usage`). This bridge
 * only serves those models, so it never reads OpenCode's credential store.
 *
 * Endpoints (also available without the `/v1` prefix):
 *   GET  /v1/models                  free model list (bare IDs)
 *   POST /v1/chat/completions        OpenAI Chat Completions
 *   POST /v1/responses               OpenAI Responses
 *   POST /v1/messages                Anthropic Messages
 *   GET  /v1/usage                  daily free allowance and per-minute rate limit
 *   GET  /health                     liveness and configuration
 *
 * Upstream: https://opencode.ai/inference
 *   OpenAI    -> /openai/v1/chat/completions and /openai/v1/responses
 *   Anthropic -> /anthropic/v1/messages
 *
 * A model name may carry a harness context hint (`[1m]`, `[512k]`); it is
 * stripped before the request goes upstream. IDs are matched
 * case-insensitively.
 *
 * Environment:
 *   OPENCODE_OPENAI_API_KEY       Client-side bearer key (required for non-loopback)
 *   OPENCODE_OPENAI_PORT          Listen port (default 8787)
 *   OPENCODE_OPENAI_HOST          Listen host (default 127.0.0.1)
 *   OPENCODE_OPENAI_UPSTREAM      Override the upstream root (default https://opencode.ai/inference)
 *   OPENCODE_OPENAI_FREE_DAILY_LIMIT  Local daily cap (default 200; 0 = off)
 *   OPENCODE_OPENAI_FREE_QUOTA_FILE   Local free-quota tracker file
 *   OPENCODE_OPENAI_CORS          Comma-separated origins, or "*" (default: off)
 *   OPENCODE_OPENAI_RATE_LIMIT    Requests/minute per client (0 = disabled, default 300)
 *   OPENCODE_OPENAI_MAX_BODY_MB   Request body limit in MiB (default 64)
 *   OPENCODE_OPENAI_TIMEOUT_SEC   Non-streaming upstream timeout (default 600)
 *   OPENCODE_OPENAI_STREAM_TIMEOUT_SEC  Streaming timeout (default 3600)
 *   OPENCODE_OPENAI_MODELS        Comma-separated model allow-list
 *   OPENCODE_OPENAI_MODEL_MAP     JSON map of aliases, e.g. '{"gpt-4o":"big-pickle"}'
 *   OPENCODE_OPENAI_TRUST_PROXY   "1" to trust X-Forwarded-For
 *   OPENCODE_OPENAI_LOG_LEVEL     debug | info | warn | error | silent
 */

import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

const VERSION = "2.0.0";
const DEFAULT_UPSTREAM = "https://opencode.ai/inference";
const USER_AGENT = `opencode-openai/${VERSION} (+https://github.com/Tuanm/opencode-openai)`;
const MODELS_TTL_MS = 5 * 60_000;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type LogLevel = "debug" | "info" | "warn" | "error" | "silent";

interface Config {
  hostname: string;
  port: number;
  upstream: string;
  freeDailyLimit: number;
  freeQuotaPath: string;
  clientApiKey?: string;
  cors: string[];
  rateLimit: number;
  maxBodyBytes: number;
  requestTimeoutMs: number;
  streamTimeoutMs: number;
  logLevel: LogLevel;
  modelAllowList?: Set<string>;
  modelMap: Record<string, string>;
  trustProxy: boolean;
  insecure: boolean;
  help: boolean;
}

interface ModelInfo {
  id: string;
  object?: string;
  created?: number;
  owned_by?: string;
  name?: string;
  type?: string;
  modalities?: { input?: string[]; output?: string[] };
  capabilities?: {
    tools?: { supported?: boolean };
    reasoning?: { supported?: boolean; effort?: string[] };
    structured_output?: boolean;
    temperature?: boolean;
  };
  limit?: { context?: number; input?: number; output?: number };
  cost?: {
    text?: {
      input?: { price?: number; cache?: { read?: number; write?: number | Record<string, number> } };
      output?: { price?: number };
    };
  };
  [key: string]: unknown;
}

interface ModelsResponse {
  object: "list";
  data: ModelInfo[];
}

class HttpError extends Error {
  status: number;
  type: string;
  code?: string;
  param?: string | null;

  constructor(status: number, message: string, type = "invalid_request_error", code?: string, param?: string | null) {
    super(message);
    this.status = status;
    this.type = type;
    this.code = code;
    this.param = param ?? null;
  }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

function expandHome(p: string): string {
  if (p === "~") return homedir();
  if (p.startsWith("~/")) return join(homedir(), p.slice(2));
  return p;
}

function normalizeBase(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

function isLoopback(host: string): boolean {
  return host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
}

function defaultDataDir(): string {
  if (process.env.XDG_DATA_HOME) return join(expandHome(process.env.XDG_DATA_HOME), "opencode-openai");
  return join(homedir(), ".local", "share", "opencode-openai");
}

function parseIntEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

function stripEmpty(value: string | undefined): string | undefined {
  const v = value?.trim();
  return v ? v : undefined;
}

function parseBool(value: string | undefined, fallback: boolean): boolean {
  if (value == null) return fallback;
  const v = value.trim().toLowerCase();
  if (v === "") return fallback;
  return !(v === "0" || v === "false" || v === "off" || v === "no" || v === "disabled");
}

function parseArgs(argv: string[], cfg: Config): void {
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const eq = arg.indexOf("=");
    const key = eq >= 0 ? arg.slice(0, eq) : arg;
    const inline = eq >= 0 ? arg.slice(eq + 1) : undefined;
    const next = () => {
      if (inline !== undefined) return inline;
      const v = argv[++i];
      if (v === undefined) throw new Error(`Missing value for ${key}`);
      return v;
    };

    switch (key) {
      case "--port":
        cfg.port = Number.parseInt(next(), 10);
        break;
      case "--host":
      case "--hostname":
        cfg.hostname = next();
        break;
      case "--upstream":
        cfg.upstream = normalizeBase(next());
        break;
      case "--free-daily-limit":
        cfg.freeDailyLimit = Math.max(0, Number.parseInt(next(), 10) || 0);
        break;
      case "--free-quota-file":
        cfg.freeQuotaPath = expandHome(next());
        break;
      case "--api-key":
        cfg.clientApiKey = next();
        break;
      case "--cors":
        cfg.cors = next().split(",").map((s) => s.trim()).filter(Boolean);
        break;
      case "--rate-limit":
        cfg.rateLimit = Number.parseInt(next(), 10);
        break;
      case "--max-body-mb":
        cfg.maxBodyBytes = Math.max(1, Number.parseInt(next(), 10)) * 1024 * 1024;
        break;
      case "--timeout":
        cfg.requestTimeoutMs = Math.max(1, Number.parseInt(next(), 10)) * 1000;
        break;
      case "--stream-timeout":
        cfg.streamTimeoutMs = Math.max(1, Number.parseInt(next(), 10)) * 1000;
        break;
      case "--log-level":
        cfg.logLevel = next() as LogLevel;
        break;
      case "--models":
        cfg.modelAllowList = new Set(
          next()
            .split(",")
            .map((s) => stripModelTag(s).toLowerCase())
            .filter(Boolean),
        );
        break;
      case "--model-map":
        cfg.modelMap = JSON.parse(next());
        break;
      case "--insecure":
        cfg.insecure = true;
        break;
      case "--trust-proxy":
        cfg.trustProxy = true;
        break;
      case "--help":
      case "-h":
        cfg.help = true;
        break;
      case "--version":
      case "-v":
        console.log(VERSION);
        process.exit(0);
      default:
        if (arg.startsWith("-")) throw new Error(`Unknown option: ${arg}`);
    }
  }
}

function parseConfig(argv: string[]): Config {
  const cfg: Config = {
    hostname: stripEmpty(process.env.OPENCODE_OPENAI_HOST) ?? "127.0.0.1",
    port: parseIntEnv("OPENCODE_OPENAI_PORT", parseIntEnv("PORT", 8787)),
    upstream: normalizeBase(process.env.OPENCODE_OPENAI_UPSTREAM ?? DEFAULT_UPSTREAM),
    freeDailyLimit: Math.max(0, parseIntEnv("OPENCODE_OPENAI_FREE_DAILY_LIMIT", 200)),
    freeQuotaPath: expandHome(
      stripEmpty(process.env.OPENCODE_OPENAI_FREE_QUOTA_FILE) ??
        join(defaultDataDir(), "free-quota.json"),
    ),
    clientApiKey: stripEmpty(process.env.OPENCODE_OPENAI_API_KEY),
    cors: (process.env.OPENCODE_OPENAI_CORS ?? "").split(",").map((s) => s.trim()).filter(Boolean),
    rateLimit: parseIntEnv("OPENCODE_OPENAI_RATE_LIMIT", 300),
    maxBodyBytes: parseIntEnv("OPENCODE_OPENAI_MAX_BODY_MB", 64) * 1024 * 1024,
    requestTimeoutMs: parseIntEnv("OPENCODE_OPENAI_TIMEOUT_SEC", 600) * 1000,
    streamTimeoutMs: parseIntEnv("OPENCODE_OPENAI_STREAM_TIMEOUT_SEC", 3600) * 1000,
    logLevel: (process.env.OPENCODE_OPENAI_LOG_LEVEL as LogLevel) ?? "info",
    modelMap: {},
    trustProxy: process.env.OPENCODE_OPENAI_TRUST_PROXY === "1",
    insecure: false,
    help: false,
  };

  if (process.env.OPENCODE_OPENAI_MODELS) {
    cfg.modelAllowList = new Set(
      process.env.OPENCODE_OPENAI_MODELS.split(",")
        .map((s) => stripModelTag(s).toLowerCase())
        .filter(Boolean),
    );
  }
  if (process.env.OPENCODE_OPENAI_MODEL_MAP) {
    try {
      cfg.modelMap = JSON.parse(process.env.OPENCODE_OPENAI_MODEL_MAP);
    } catch {
      throw new Error("OPENCODE_OPENAI_MODEL_MAP must be valid JSON");
    }
  }

  parseArgs(argv, cfg);

  if (!Number.isFinite(cfg.port) || cfg.port < 1 || cfg.port > 65535) {
    throw new Error(`Invalid port: ${cfg.port}`);
  }
  if (!Object.hasOwn(LOG_WEIGHT, cfg.logLevel)) cfg.logLevel = "info";
  if (!cfg.modelMap || typeof cfg.modelMap !== "object" || Array.isArray(cfg.modelMap)) {
    throw new Error("OPENCODE_OPENAI_MODEL_MAP must be a JSON object");
  }
  if (!Number.isFinite(cfg.rateLimit) || cfg.rateLimit < 0) cfg.rateLimit = 0;
  if (!Number.isFinite(cfg.maxBodyBytes) || cfg.maxBodyBytes < 1024) cfg.maxBodyBytes = 64 * 1024 * 1024;
  return cfg;
}

function printHelp(): void {
  console.error(`opencode-openai v${VERSION}

Serve OpenCode's free models as an OpenAI- and Anthropic-compatible API.
No OpenCode login, credential or API key is read or required.

Endpoints (the /v1 prefix is optional):
  GET  /v1/models                Free chat models (bare IDs)
  POST /v1/chat/completions      OpenAI Chat Completions
  POST /v1/responses             OpenAI Responses
  POST /v1/messages              Anthropic Messages
  GET  /v1/usage                 Daily free allowance and per-minute rate limit
  GET  /health                   Liveness and configuration

Usage:
  bun run opencode.ts [options]

Options:
  --port <n>              Listen port (default: 8787)
  --host <host>           Listen host (default: 127.0.0.1)
  --api-key <key>         Require this bearer token from clients
  --upstream <url>        Upstream root (default: https://opencode.ai/inference)
  --free-daily-limit <n>  Local daily cap (default 200; 0 = off)
  --free-quota-file <p>   Free-quota tracker file
  --cors <origins>        Comma-separated allowed origins, or "*"
  --rate-limit <n>        Requests/minute per client (0 disables)
  --max-body-mb <n>       Request body limit in MiB (default: 64)
  --timeout <sec>         Non-streaming upstream timeout (default: 600)
  --stream-timeout <sec>  Streaming upstream timeout (default: 3600)
  --models <ids>          Comma-separated model allow-list
  --model-map <json>      Map aliases to upstream model ids
  --trust-proxy           Trust X-Forwarded-For for rate limiting
  --insecure              Allow non-loopback binding without a client key
  --log-level <level>     debug | info | warn | error | silent
  --help, -h              Show this help
  --version, -v           Show version

Examples:
  bun run opencode.ts
  OPENCODE_OPENAI_API_KEY="$(openssl rand -hex 32)" bun run opencode.ts --host 0.0.0.0
`);
}

// ---------------------------------------------------------------------------
// Logging / utilities
// ---------------------------------------------------------------------------

const LOG_WEIGHT: Record<LogLevel, number> = {
  debug: 10,
  info: 20,
  warn: 30,
  error: 40,
  silent: 100,
};

let logLevel: LogLevel = "info";

function log(level: Exclude<LogLevel, "silent">, msg: string, fields?: Record<string, unknown>): void {
  if (LOG_WEIGHT[level] < LOG_WEIGHT[logLevel]) return;
  const line: Record<string, unknown> = {
    ts: new Date().toISOString(),
    level,
    msg,
    ...fields,
  };
  try {
    console.error(JSON.stringify(line));
  } catch {
    console.error(`[${level}] ${msg}`);
  }
}

function sha256(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function safeEqual(a: string, b: string): boolean {
  const ab = Buffer.from(a);
  const bb = Buffer.from(b);
  if (ab.length !== bb.length) return false;
  return timingSafeEqual(ab, bb);
}

function jsonError(
  status: number,
  message: string,
  type = "invalid_request_error",
  code?: string,
  param: string | null = null,
  extraHeaders?: HeadersInit,
): Response {
  const headers = new Headers({
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
  });
  if (extraHeaders) {
    const extra = new Headers(extraHeaders);
    extra.forEach((value, key) => headers.set(key, value));
  }
  return new Response(
    JSON.stringify({ error: { message, type, param, code: code ?? null } }),
    { status, headers },
  );
}

function normalizeSessionId(raw: string): string {
  const value = raw.trim();
  if (value && value.length <= 200 && /^[A-Za-z0-9._:@/-]+$/.test(value)) return value;
  return `ses_${sha256(value || randomUUID()).slice(0, 40)}`;
}

function contentToSeed(content: unknown): string {
  if (typeof content === "string") return content.slice(0, 4096);
  if (content == null) return "";
  try {
    return JSON.stringify(content).slice(0, 4096);
  } catch {
    return "";
  }
}

function deriveSessionId(req: Request, body: Record<string, unknown> | null, clientKey: string): string {
  const headerNames = [
    "x-opencode-session",
    "x-session-affinity",
    "x-session-id",
    "session_id",
    "x-conversation-id",
    "conversation_id",
    "x-client-request-id",
  ];
  for (const name of headerNames) {
    const value = req.headers.get(name);
    if (value) return normalizeSessionId(value);
  }

  if (body) {
    const promptCacheKey = body.prompt_cache_key;
    if (typeof promptCacheKey === "string" && promptCacheKey.trim()) {
      return normalizeSessionId(promptCacheKey);
    }
    for (const key of ["session_id", "conversation_id", "thread_id"]) {
      const value = body[key];
      if (typeof value === "string" && value.trim()) return normalizeSessionId(value);
    }
    const metadata = body.metadata;
    if (metadata && typeof metadata === "object") {
      const meta = metadata as Record<string, unknown>;
      for (const key of ["session_id", "conversation_id", "thread_id"]) {
        const value = meta[key];
        if (typeof value === "string" && value.trim()) return normalizeSessionId(value);
      }
    }

    const user = typeof body.user === "string" ? body.user : "";
    const messages = Array.isArray(body.messages)
      ? (body.messages as Array<Record<string, unknown>>)
      : Array.isArray(body.input)
        ? (body.input as Array<Record<string, unknown>>)
        : [];
    const first = messages[0];
    const system = messages.find((m) => m?.role === "system" || m?.role === "developer");
    const seed = [
      clientKey,
      user,
      contentToSeed(system?.content),
      contentToSeed(body.system),
      contentToSeed(first?.content),
      contentToSeed(body.input),
    ].join("\u0000");
    if (seed.replaceAll("\u0000", "").trim()) {
      return `ses_${sha256(seed).slice(0, 40)}`;
    }
  }

  return `ses_${sha256(clientKey || "anonymous").slice(0, 40)}`;
}

// ---------------------------------------------------------------------------
// Model IDs
// ---------------------------------------------------------------------------

/** Strip a harness context hint such as `[1m]` or `[512k]` from a model name. */
function stripModelTag(model: string): string {
  return model.trim().replace(/\[[^\]]+\]$/, "").trim();
}

/**
 * Accept `/`-qualified spellings from older configs (`opencode/<id>`,
 * `zen/<id>`, `go/<id>`) and reduce them to the bare model id. Routing no
 * longer exists: every model is served by the free upstream.
 */
function parseModelRef(model: string): string {
  const trimmed = stripModelTag(model);
  const match = /^(?:opencode|opencode-go|opencode-zen|go|zen)\/(.+)$/i.exec(trimmed);
  return (match ? match[1] : trimmed).trim();
}

function lookupModelMap(map: Record<string, string>, id: string): string | undefined {
  if (map[id]) return map[id];
  const key = id.toLowerCase();
  for (const name of Object.keys(map)) {
    if (name.toLowerCase() === key) return map[name];
  }
  return undefined;
}

function modelInputPrice(model: ModelInfo): number | undefined {
  const input = model.cost?.text?.input;
  if (!input || typeof input !== "object") return undefined;
  return input.price;
}

function modelOutputPrice(model: ModelInfo): number | undefined {
  const output = model.cost?.text?.output;
  if (!output || typeof output !== "object") return undefined;
  return output.price;
}

/**
 * A model is free when it is a chat model and both its input and output price
 * are zero. The `-free` suffix is not a reliable signal (`big-pickle`), so the
 * catalog's own pricing is used.
 */
function isFreeModel(model: ModelInfo): boolean {
  if (model.type && model.type !== "chat") return false;
  return modelInputPrice(model) === 0 && modelOutputPrice(model) === 0;
}

// ---------------------------------------------------------------------------
// Upstream catalog
// ---------------------------------------------------------------------------

interface ModelCatalog {
  models: ModelInfo[];
  byId: Map<string, ModelInfo>;
  lower: Map<string, string>;
}

class Upstream {
  private catalogCache: { at: number; value: ModelCatalog } | null = null;
  private catalogPromise: Promise<ModelCatalog> | null = null;

  constructor(private readonly cfg: Config) {}

  /** The free chat models this bridge serves, with OpenAI-friendly fields. */
  async getModels(force = false): Promise<ModelInfo[]> {
    const catalog = await this.getCatalog(force);
    let models = catalog.models;
    if (this.cfg.modelAllowList) {
      models = models.filter((model) => this.cfg.modelAllowList!.has(model.id.toLowerCase()));
    }
    return models.map((model) => toPublicModel(model));
  }

  async getModel(id: string): Promise<ModelInfo | undefined> {
    const catalog = await this.getCatalog();
    const canonical = catalog.lower.get(id.toLowerCase()) ?? id;
    const model = catalog.byId.get(canonical);
    if (!model) return undefined;
    if (this.cfg.modelAllowList && !this.cfg.modelAllowList.has(model.id.toLowerCase())) return undefined;
    return model;
  }

  /**
   * Resolve a client-supplied model name to a served free model. Accepts
   * context tags, legacy prefixes and configured aliases, case-insensitively.
   */
  async resolve(rawModel: string): Promise<ModelInfo> {
    const first = parseModelRef(rawModel);
    if (!first) {
      throw new HttpError(400, "`model` must not be empty.", "invalid_request_error", "invalid_model", "model");
    }
    const mapped = lookupModelMap(this.cfg.modelMap, first);
    const id = mapped ? parseModelRef(mapped) : first;
    const model = await this.getModel(id);
    if (!model) {
      throw new HttpError(
        404,
        `Model \`${id}\` is not available. This bridge serves OpenCode free models only; see GET /v1/models.`,
        "invalid_request_error",
        "model_not_found",
        "model",
      );
    }
    return model;
  }

  private getCatalog(force = false): Promise<ModelCatalog> {
    if (!force && this.catalogCache && Date.now() - this.catalogCache.at < MODELS_TTL_MS) {
      return Promise.resolve(this.catalogCache.value);
    }
    if (this.catalogPromise) return this.catalogPromise;
    this.catalogPromise = this.loadCatalog()
      .then((value) => {
        this.catalogCache = { at: Date.now(), value };
        return value;
      })
      .finally(() => {
        this.catalogPromise = null;
      });
    return this.catalogPromise;
  }

  private async loadCatalog(): Promise<ModelCatalog> {
    const res = await this.fetch("/v1/models", {
      method: "GET",
      headers: { accept: "application/json", "user-agent": USER_AGENT },
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new HttpError(
        502,
        `Could not load the OpenCode model catalog (HTTP ${res.status})${text ? `: ${text.slice(0, 300)}` : ""}`,
        "upstream_error",
        "models_unavailable",
      );
    }
    const json = (await res.json()) as ModelsResponse;
    if (!json || !Array.isArray(json.data)) {
      throw new HttpError(502, "OpenCode returned an invalid model list.", "upstream_error");
    }

    const models = json.data.filter((model) => model && typeof model.id === "string" && isFreeModel(model));
    if (models.length === 0) {
      throw new HttpError(502, "OpenCode returned no free chat models.", "upstream_error", "models_unavailable");
    }
    const byId = new Map<string, ModelInfo>();
    const lower = new Map<string, string>();
    for (const model of models) {
      byId.set(model.id, model);
      lower.set(model.id.toLowerCase(), model.id);
    }
    return { models, byId, lower };
  }

  /** A raw upstream request, without credentials. */
  fetch(pathname: string, init: RequestInit): Promise<Response> {
    const url = `${this.cfg.upstream}${pathname}`;
    const headers = new Headers(init.headers);
    headers.set("user-agent", USER_AGENT);
    return globalThis.fetch(url, { ...init, headers });
  }
}

/** The shape exposed on /v1/models: the catalog entry plus OpenAI size fields. */
function toPublicModel(model: ModelInfo): ModelInfo {
  const context = model.limit?.context;
  const output = model.limit?.output;
  return {
    ...model,
    ...(typeof context === "number" ? { context_length: context } : {}),
    ...(typeof output === "number" ? { max_output_tokens: output } : {}),
  };
}

// ---------------------------------------------------------------------------
// Free quota tracker
// ---------------------------------------------------------------------------
//
// Free models are anonymous: the upstream limiter keys them by the client IP
// (and, for authenticated traffic, by API key). The allowance resets at 00:00
// UTC. We cannot read the remaining count from upstream, so we keep a local
// estimate and cache the last upstream 429. That lets us report quota early and
// fail fast instead of burning a round trip on a request already refused.

function utcDayKey(now: number): string {
  return new Date(now).toISOString().slice(0, 10);
}

function nextUtcMidnight(now: number): number {
  const d = new Date(now);
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1, 0, 0, 0, 0);
}

function secondsUntil(timestamp: number, now = Date.now()): number {
  return Math.max(0, Math.ceil((timestamp - now) / 1000));
}

interface FreeQuotaState {
  day: string;
  used: number;
  ok: number;
  failed: number;
  exhaustedUntil: number;
  source: "upstream" | "local" | null;
  lastModel: string | null;
  updatedAt: number;
}

interface FreeQuotaSnapshot {
  day: string;
  used: number;
  ok: number;
  failed: number;
  limit: number | null;
  remaining: number | null;
  exhausted: boolean;
  exhaustedUntil: string | null;
  source: "upstream" | "local" | null;
  resetsAt: string;
  resetInSec: number;
  lastModel: string | null;
  updatedAt: string | null;
}

class FreeQuota {
  private state: FreeQuotaState;
  private lastPersistError = 0;

  constructor(private readonly cfg: Config) {
    this.state = this.freshState(Date.now());
    this.load();
  }

  private freshState(now: number): FreeQuotaState {
    return {
      day: utcDayKey(now),
      used: 0,
      ok: 0,
      failed: 0,
      exhaustedUntil: 0,
      source: null,
      lastModel: null,
      updatedAt: now,
    };
  }

  private load(): void {
    try {
      if (!existsSync(this.cfg.freeQuotaPath)) return;
      const raw = JSON.parse(readFileSync(this.cfg.freeQuotaPath, "utf8")) as Partial<FreeQuotaState>;
      if (!raw || typeof raw.day !== "string") return;
      this.state = {
        day: raw.day,
        used: Number.isFinite(raw.used) ? Math.max(0, Math.floor(raw.used as number)) : 0,
        ok: Number.isFinite(raw.ok) ? Math.max(0, Math.floor(raw.ok as number)) : 0,
        failed: Number.isFinite(raw.failed) ? Math.max(0, Math.floor(raw.failed as number)) : 0,
        exhaustedUntil: Number.isFinite(raw.exhaustedUntil)
          ? Math.max(0, Math.floor(raw.exhaustedUntil as number))
          : 0,
        source: raw.source === "upstream" || raw.source === "local" ? raw.source : null,
        lastModel: typeof raw.lastModel === "string" ? raw.lastModel : null,
        updatedAt: Number.isFinite(raw.updatedAt) ? Math.max(0, Math.floor(raw.updatedAt as number)) : Date.now(),
      };
    } catch (error) {
      log("warn", "Could not read the free-quota tracker", {
        path: this.cfg.freeQuotaPath,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  private roll(now: number): boolean {
    const day = utcDayKey(now);
    if (this.state.day === day) return false;
    this.state = this.freshState(now);
    return true;
  }

  private persist(): void {
    try {
      mkdirSync(dirname(this.cfg.freeQuotaPath), { recursive: true });
      const tmp = `${this.cfg.freeQuotaPath}.${process.pid}.tmp`;
      writeFileSync(tmp, JSON.stringify({ version: 2, ...this.state }), { mode: 0o600 });
      renameSync(tmp, this.cfg.freeQuotaPath);
      chmodSync(this.cfg.freeQuotaPath, 0o600);
    } catch (error) {
      const now = Date.now();
      if (now - this.lastPersistError > 60_000) {
        this.lastPersistError = now;
        log("warn", "Could not persist the free-quota tracker", {
          path: this.cfg.freeQuotaPath,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
  }

  begin(model: string): { allowed: boolean; snapshot: FreeQuotaSnapshot } {
    const now = Date.now();
    if (this.roll(now)) this.persist();

    if (this.state.exhaustedUntil > now) {
      return { allowed: false, snapshot: this.snapshot(now) };
    }
    if (this.state.exhaustedUntil !== 0) {
      this.state.exhaustedUntil = 0;
      this.state.source = null;
    }

    if (this.cfg.freeDailyLimit > 0 && this.state.used >= this.cfg.freeDailyLimit) {
      this.state.exhaustedUntil = nextUtcMidnight(now);
      this.state.source = "local";
      this.state.lastModel = model;
      this.state.updatedAt = now;
      this.persist();
      return { allowed: false, snapshot: this.snapshot(now) };
    }

    this.state.used += 1;
    this.state.lastModel = model;
    this.state.updatedAt = now;
    this.persist();
    return { allowed: true, snapshot: this.snapshot(now) };
  }

  finish(model: string, ok: boolean, freeLimit: boolean, retryAfterSec?: number): FreeQuotaSnapshot {
    const now = Date.now();
    if (this.roll(now)) this.persist();

    if (ok) this.state.ok += 1;
    else this.state.failed += 1;

    if (freeLimit) {
      const seconds =
        retryAfterSec && retryAfterSec > 0 ? retryAfterSec : secondsUntil(nextUtcMidnight(now), now);
      this.state.exhaustedUntil = now + seconds * 1000;
      this.state.source = "upstream";
    }

    this.state.lastModel = model;
    this.state.updatedAt = now;
    this.persist();
    return this.snapshot(now);
  }

  snapshot(now = Date.now()): FreeQuotaSnapshot {
    if (this.state.day !== utcDayKey(now)) {
      return this.snapshotOf(this.freshState(now), now);
    }
    return this.snapshotOf(this.state, now);
  }

  private snapshotOf(state: FreeQuotaState, now: number): FreeQuotaSnapshot {
    const limit = this.cfg.freeDailyLimit > 0 ? this.cfg.freeDailyLimit : null;
    const exhausted = state.exhaustedUntil > now;
    const remaining = limit === null ? null : exhausted ? 0 : Math.max(0, limit - state.used);
    const resetAt = Math.max(nextUtcMidnight(now), exhausted ? state.exhaustedUntil : 0);
    return {
      day: state.day,
      used: state.used,
      ok: state.ok,
      failed: state.failed,
      limit,
      remaining,
      exhausted,
      exhaustedUntil: exhausted ? new Date(state.exhaustedUntil).toISOString() : null,
      source: exhausted ? state.source : null,
      resetsAt: new Date(resetAt).toISOString(),
      resetInSec: secondsUntil(resetAt, now),
      lastModel: state.lastModel,
      updatedAt: state.updatedAt ? new Date(state.updatedAt).toISOString() : null,
    };
  }
}

// ---------------------------------------------------------------------------
// Rate limiting
// ---------------------------------------------------------------------------

interface Bucket {
  tokens: number;
  updated: number;
}

interface RateInfo {
  ok: boolean;
  /** Seconds to wait before retrying when the bucket is empty. */
  retryAfter: number;
  /** Requests allowed per minute (0 when rate limiting is off). */
  limit: number;
  /** Requests left in the current window. */
  remaining: number;
  /** Milliseconds until the bucket is fully replenished. */
  resetAfterMs: number;
}

class RateLimiter {
  private readonly buckets = new Map<string, Bucket>();
  private lastSweep = Date.now();

  constructor(private readonly perMinute: number) {}

  take(key: string): RateInfo {
    if (this.perMinute <= 0) {
      return { ok: true, retryAfter: 0, limit: 0, remaining: 0, resetAfterMs: 0 };
    }
    const now = Date.now();
    const capacity = this.perMinute;
    const refillPerMs = capacity / 60_000;
    let bucket = this.buckets.get(key);
    if (!bucket) {
      bucket = { tokens: capacity, updated: now };
      this.buckets.set(key, bucket);
    } else {
      bucket.tokens = Math.min(capacity, bucket.tokens + (now - bucket.updated) * refillPerMs);
      bucket.updated = now;
    }
    this.sweep(now);
    if (bucket.tokens >= 1) {
      bucket.tokens -= 1;
      return {
        ok: true,
        retryAfter: 0,
        limit: capacity,
        remaining: Math.floor(bucket.tokens),
        resetAfterMs: Math.ceil((capacity - bucket.tokens) / refillPerMs),
      };
    }
    const retryAfter = Math.max(1, Math.ceil((1 - bucket.tokens) / refillPerMs / 1000));
    return {
      ok: false,
      retryAfter,
      limit: capacity,
      remaining: 0,
      resetAfterMs: Math.ceil((capacity - bucket.tokens) / refillPerMs),
    };
  }

  private sweep(now: number): void {
    if (now - this.lastSweep < 60_000 && this.buckets.size < 2048) return;
    this.lastSweep = now;
    for (const [key, bucket] of this.buckets) {
      if (now - bucket.updated > 10 * 60_000) this.buckets.delete(key);
    }
  }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

function clientIp(req: Request, server: { requestIP: (req: Request) => { address: string } | null }, cfg: Config): string {
  if (cfg.trustProxy) {
    const forwarded = req.headers.get("x-forwarded-for");
    if (forwarded) return forwarded.split(",")[0].trim();
  }
  return server.requestIP(req)?.address ?? "unknown";
}

function allowedOrigin(req: Request, cfg: Config): string | null {
  if (cfg.cors.length === 0) return null;
  const origin = req.headers.get("origin");
  if (!origin) return null;
  if (cfg.cors.includes("*")) return "*";
  return cfg.cors.includes(origin) ? origin : null;
}

const EXPOSED_HEADERS = [
  "x-request-id",
  "openai-processing-ms",
  "retry-after",
  "x-ratelimit-limit-requests",
  "x-ratelimit-remaining-requests",
  "x-ratelimit-reset-requests",
  "x-ratelimit-limit-tokens",
  "x-ratelimit-remaining-tokens",
  "x-ratelimit-reset-tokens",
  "anthropic-ratelimit-requests-limit",
  "anthropic-ratelimit-requests-remaining",
  "anthropic-ratelimit-requests-reset",
  "anthropic-ratelimit-unified-status",
  "anthropic-ratelimit-unified-reset",
  "anthropic-ratelimit-unified-5h-utilization",
  "anthropic-ratelimit-unified-5h-reset",
  "anthropic-ratelimit-unified-5h-status",
  "x-free-quota-day",
  "x-free-quota-used",
  "x-free-quota-ok",
  "x-free-quota-failed",
  "x-free-quota-limit",
  "x-free-quota-remaining",
  "x-free-quota-reset",
  "x-free-quota-reset-in",
  "x-free-quota-exhausted",
  "x-free-quota-exhausted-until",
  "x-free-quota-source",
].join(", ");

function applyCors(headers: Headers, req: Request, cfg: Config): void {
  const origin = allowedOrigin(req, cfg);
  if (!origin) return;
  headers.set("access-control-allow-origin", origin);
  headers.set("access-control-expose-headers", EXPOSED_HEADERS);
  if (origin !== "*") headers.set("vary", "Origin");
}

function withCors(req: Request, cfg: Config, res: Response): Response {
  if (cfg.cors.length === 0) return res;
  const headers = new Headers(res.headers);
  applyCors(headers, req, cfg);
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

function baseHeaders(req: Request, cfg: Config): Headers {
  const headers = new Headers();
  headers.set("server", `opencode-openai/${VERSION}`);
  headers.set("x-content-type-options", "nosniff");
  headers.set("referrer-policy", "no-referrer");
  applyCors(headers, req, cfg);
  return headers;
}

function clientKeyFromRequest(req: Request): string | undefined {
  const auth = req.headers.get("authorization");
  if (auth) {
    const match = auth.match(/^Bearer\s+(.+)$/i);
    if (match) return match[1].trim();
  }
  const apiKey = req.headers.get("x-api-key");
  return apiKey?.trim() || undefined;
}

function checkClientAuth(req: Request, cfg: Config): { ok: true; key: string } | { ok: false; response: Response } {
  if (!cfg.clientApiKey) return { ok: true, key: "local" };
  const presented = clientKeyFromRequest(req);
  if (!presented) {
    return {
      ok: false,
      response: jsonError(401, "Missing API key. Send `Authorization: Bearer <key>` or `x-api-key`.", "authentication_error", "missing_api_key", null, {
        "www-authenticate": "Bearer",
      }),
    };
  }
  if (!safeEqual(presented, cfg.clientApiKey)) {
    return {
      ok: false,
      response: jsonError(401, "Invalid API key.", "authentication_error", "invalid_api_key", null, {
        "www-authenticate": "Bearer",
      }),
    };
  }
  return { ok: true, key: presented };
}

async function readJsonBody(req: Request, maxBytes: number): Promise<Record<string, unknown> | null> {
  const contentLength = req.headers.get("content-length");
  if (contentLength && Number(contentLength) > maxBytes) {
    throw new HttpError(413, `Request body exceeds ${Math.floor(maxBytes / 1024 / 1024)} MiB.`, "invalid_request_error", "body_too_large");
  }
  const buffer = await req.arrayBuffer();
  if (buffer.byteLength > maxBytes) {
    throw new HttpError(413, `Request body exceeds ${Math.floor(maxBytes / 1024 / 1024)} MiB.`, "invalid_request_error", "body_too_large");
  }
  if (buffer.byteLength === 0) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder().decode(buffer));
  } catch {
    throw new HttpError(400, "Request body is not valid JSON.", "invalid_request_error", "invalid_json");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new HttpError(400, "Request body must be a JSON object.", "invalid_request_error", "invalid_json");
  }
  return parsed as Record<string, unknown>;
}

function isStreamingBody(body: Record<string, unknown> | null): boolean {
  return body?.stream === true;
}

const PASSTHROUGH_RESPONSE_HEADERS = [
  "content-type",
  "openai-version",
  "openai-processing-ms",
  "openai-organization",
  "x-request-id",
  "retry-after",
  "x-ratelimit-limit-requests",
  "x-ratelimit-remaining-requests",
  "x-ratelimit-reset-requests",
  "x-ratelimit-limit-tokens",
  "x-ratelimit-remaining-tokens",
  "x-ratelimit-reset-tokens",
  "anthropic-ratelimit-requests-limit",
  "anthropic-ratelimit-requests-remaining",
  "anthropic-ratelimit-requests-reset",
  "anthropic-ratelimit-tokens-limit",
  "anthropic-ratelimit-tokens-remaining",
  "anthropic-ratelimit-tokens-reset",
  "anthropic-ratelimit-input-tokens-limit",
  "anthropic-ratelimit-input-tokens-remaining",
  "anthropic-ratelimit-input-tokens-reset",
  "anthropic-ratelimit-output-tokens-limit",
  "anthropic-ratelimit-output-tokens-remaining",
  "anthropic-ratelimit-output-tokens-reset",
];

function relayHeaders(req: Request, cfg: Config, upstream: Response, streaming: boolean): Headers {
  const headers = baseHeaders(req, cfg);
  for (const name of PASSTHROUGH_RESPONSE_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) headers.set(name, value);
  }

  if (streaming) {
    headers.set("content-type", "text/event-stream; charset=utf-8");
    headers.set("cache-control", "no-cache, no-transform");
    headers.set("connection", "keep-alive");
    headers.set("x-accel-buffering", "no");
  } else if (!headers.has("content-type")) {
    headers.set("content-type", "application/json; charset=utf-8");
  }

  if (!streaming && !headers.has("cache-control")) headers.set("cache-control", "no-store");
  return headers;
}

function upstreamBodyIsJson(res: Response): boolean {
  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  return contentType.includes("application/json") || contentType.includes("+json");
}

const STANDARD_ERROR_TYPES = new Set([
  "invalid_request_error",
  "authentication_error",
  "permission_error",
  "not_found_error",
  "rate_limit_error",
  "insufficient_quota",
  "server_error",
  "api_error",
]);

function defaultErrorType(status: number): string {
  if (status === 401) return "authentication_error";
  if (status === 403) return "permission_error";
  if (status === 404) return "not_found_error";
  if (status === 429) return "rate_limit_error";
  if (status >= 500) return "server_error";
  return "invalid_request_error";
}

function errorResponseHeaders(req: Request, cfg: Config, res: Response, requestId: string, api: ApiKind): Headers {
  const headers = baseHeaders(req, cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  headers.set("x-request-id", res.headers.get("x-request-id") ?? requestId);
  const retryAfter = res.headers.get("retry-after");
  if (retryAfter) headers.set("retry-after", retryAfter);
  if (res.status === 401 && api === "openai") headers.set("www-authenticate", "Bearer");
  return headers;
}

function parseRetryAfter(value: string | null): number | undefined {
  if (!value) return undefined;
  const seconds = Number(value.trim());
  if (Number.isFinite(seconds) && seconds >= 0) return Math.ceil(seconds);
  const date = Date.parse(value);
  if (Number.isFinite(date)) return Math.max(0, Math.ceil((date - Date.now()) / 1000));
  return undefined;
}

function freeQuotaHeaders(snapshot: FreeQuotaSnapshot): Record<string, string> {
  const headers: Record<string, string> = {
    "x-free-quota-day": snapshot.day,
    "x-free-quota-used": String(snapshot.used),
    "x-free-quota-ok": String(snapshot.ok),
    "x-free-quota-failed": String(snapshot.failed),
    "x-free-quota-limit": snapshot.limit === null ? "dynamic" : String(snapshot.limit),
    "x-free-quota-remaining": snapshot.remaining === null ? "unknown" : String(snapshot.remaining),
    "x-free-quota-reset": snapshot.resetsAt,
    "x-free-quota-reset-in": String(snapshot.resetInSec),
    "x-free-quota-exhausted": snapshot.exhausted ? "true" : "false",
  };
  if (snapshot.exhaustedUntil) headers["x-free-quota-exhausted-until"] = snapshot.exhaustedUntil;
  if (snapshot.source) headers["x-free-quota-source"] = snapshot.source;
  return headers;
}

function formatOpenAIDuration(ms: number): string {
  const total = Math.max(0, Math.ceil(ms));
  if (total < 1000) return `${total}ms`;
  const seconds = Math.ceil(total / 1000);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  let out = "";
  if (hours > 0) out += `${hours}h`;
  if (minutes > 0) out += `${minutes}m`;
  if (secs > 0 || out === "") out += `${secs}s`;
  return out;
}

/** The unified-window status Claude Code understands. */
function unifiedStatus(snapshot: FreeQuotaSnapshot): "allowed" | "allowed_warning" | "rejected" {
  if (snapshot.exhausted) return "rejected";
  if (snapshot.limit && snapshot.used / snapshot.limit >= 0.8) return "allowed_warning";
  return "allowed";
}

/**
 * Attach quota and rate-limit metadata in the shape each API documents.
 *
 * - OpenAI clients read `x-ratelimit-*` response headers (per-minute window).
 * - Anthropic clients read `anthropic-ratelimit-*` response headers.
 * - Claude Code additionally reads `anthropic-ratelimit-unified-*` for its
 *   usage bars; we map the daily free allowance onto the 5-hour window, since
 *   the free tier has no 5-hour/weekly split.
 *
 * The daily allowance itself is always reported in `x-free-quota-*` and on
 * GET /v1/usage, because neither vendor API has a header for a daily quota.
 */
function attachQuotaHeaders(
  res: Response,
  snapshot: FreeQuotaSnapshot,
  api: ApiKind,
  rate: RateInfo,
): Response {
  const headers = new Headers(res.headers);
  for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);

  const now = Date.now();
  if (rate.limit > 0) {
    if (api === "openai") {
      headers.set("x-ratelimit-limit-requests", String(rate.limit));
      headers.set("x-ratelimit-remaining-requests", String(rate.remaining));
      headers.set("x-ratelimit-reset-requests", formatOpenAIDuration(rate.resetAfterMs));
    } else {
      headers.set("anthropic-ratelimit-requests-limit", String(rate.limit));
      headers.set("anthropic-ratelimit-requests-remaining", String(rate.remaining));
      headers.set("anthropic-ratelimit-requests-reset", new Date(now + rate.resetAfterMs).toISOString());
    }
  }

  if (api === "anthropic" && snapshot.limit && snapshot.limit > 0) {
    const utilization = snapshot.used / snapshot.limit;
    const resetSec = Math.floor(new Date(snapshot.resetsAt).getTime() / 1000);
    headers.set("anthropic-ratelimit-unified-5h-utilization", utilization.toFixed(4));
    headers.set("anthropic-ratelimit-unified-5h-reset", String(resetSec));
    headers.set("anthropic-ratelimit-unified-5h-status", unifiedStatus(snapshot));
    headers.set("anthropic-ratelimit-unified-reset", String(resetSec));
    headers.set("anthropic-ratelimit-unified-status", unifiedStatus(snapshot));
  }

  if (snapshot.exhausted && !headers.has("retry-after")) {
    headers.set("retry-after", String(snapshot.resetInSec));
  }
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

function freeQuotaPublic(snapshot: FreeQuotaSnapshot): Record<string, unknown> {
  return {
    day: snapshot.day,
    used: snapshot.used,
    limit: snapshot.limit,
    remaining: snapshot.remaining,
    exhausted: snapshot.exhausted,
    exhaustedUntil: snapshot.exhaustedUntil,
    source: snapshot.source,
    resetsAt: snapshot.resetsAt,
    resetInSec: snapshot.resetInSec,
  };
}

function freeQuotaBlockedResponse(
  req: Request,
  cfg: Config,
  snapshot: FreeQuotaSnapshot,
  requestId: string,
  api: ApiKind = "openai",
  rate?: RateInfo,
): Response {
  const headers = baseHeaders(req, cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  headers.set("x-request-id", requestId);
  headers.set("retry-after", String(snapshot.resetInSec));
  for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);
  if (rate) {
    const now = Date.now();
    if (rate.limit > 0) {
      if (api === "openai") {
        headers.set("x-ratelimit-limit-requests", String(rate.limit));
        headers.set("x-ratelimit-remaining-requests", String(rate.remaining));
        headers.set("x-ratelimit-reset-requests", formatOpenAIDuration(rate.resetAfterMs));
      } else {
        headers.set("anthropic-ratelimit-requests-limit", String(rate.limit));
        headers.set("anthropic-ratelimit-requests-remaining", String(rate.remaining));
        headers.set("anthropic-ratelimit-requests-reset", new Date(now + rate.resetAfterMs).toISOString());
      }
    }
    if (api === "anthropic" && snapshot.limit && snapshot.limit > 0) {
      const utilization = snapshot.used / snapshot.limit;
      const resetSec = Math.floor(new Date(snapshot.resetsAt).getTime() / 1000);
      headers.set("anthropic-ratelimit-unified-5h-utilization", utilization.toFixed(4));
      headers.set("anthropic-ratelimit-unified-5h-reset", String(resetSec));
      headers.set("anthropic-ratelimit-unified-5h-status", unifiedStatus(snapshot));
      headers.set("anthropic-ratelimit-unified-reset", String(resetSec));
      headers.set("anthropic-ratelimit-unified-status", unifiedStatus(snapshot));
    }
  }

  const until = snapshot.exhaustedUntil ?? snapshot.resetsAt;
  const message =
    snapshot.source === "upstream"
      ? `OpenCode free usage limit reached (cached from upstream). Retry after ${until}.`
      : `OpenCode free usage limit reached (local daily budget${snapshot.limit === null ? "" : ` of ${snapshot.limit}`}). Retry after ${until}.`;

  const body =
    api === "anthropic"
      ? { type: "error", error: { type: "rate_limit_error", message } }
      : { error: { message, type: "rate_limit_error", code: "FreeUsageLimitError", param: null } };
  return new Response(JSON.stringify(body), { status: 429, headers });
}

type ApiKind = "openai" | "anthropic";

function isFreeLimitResponse(status: number, text: string): boolean {
  return status === 429 && (/free usage limit/i.test(text) || /FreeUsageLimitError/.test(text));
}

interface RelayMeta {
  freeLimit?: boolean;
  retryAfterSec?: number;
}

/** Relay an OpenAI-shaped response, normalising upstream errors to OpenAI's envelope. */
async function relayOpenAI(
  req: Request,
  cfg: Config,
  res: Response,
  streaming: boolean,
  requestId: string,
  meta?: RelayMeta,
): Promise<Response> {
  if (!res.ok) {
    // Buffer the error so we can always answer with an OpenAI-shaped body,
    // even when upstream returns HTML or its own error envelope.
    const text = await res.text().catch(() => "");
    const headers = errorResponseHeaders(req, cfg, res, requestId, "openai");

    let parsed: unknown = null;
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
    const err =
      parsed && typeof parsed === "object" && "error" in parsed
        ? (parsed as { error: unknown }).error
        : null;

    if (err && typeof err === "object") {
      const record = err as Record<string, unknown>;
      const upstreamType = typeof record.type === "string" ? record.type : "";
      const message =
        typeof record.message === "string" && record.message.trim()
          ? record.message
          : `OpenCode upstream returned HTTP ${res.status}.`;
      const upstreamCode = typeof record.code === "string" ? record.code : "";
      if (isFreeLimitResponse(res.status, text) && meta) {
        meta.freeLimit = true;
        meta.retryAfterSec =
          parseRetryAfter(res.headers.get("retry-after")) ?? secondsUntil(nextUtcMidnight(Date.now()));
      }
      const body = STANDARD_ERROR_TYPES.has(upstreamType)
        ? {
            error: {
              message,
              type: upstreamType,
              code: upstreamCode || null,
              param: record.param ?? null,
            },
          }
        : {
            error: {
              message,
              type: defaultErrorType(res.status),
              code: upstreamCode || upstreamType || `upstream_http_${res.status}`,
              param: record.param ?? null,
            },
          };
      return new Response(JSON.stringify(body), { status: res.status, headers });
    }

    const message = text.trim()
      ? text.trim().slice(0, 800)
      : `OpenCode upstream returned HTTP ${res.status}.`;
    if (isFreeLimitResponse(res.status, text) && meta) {
      meta.freeLimit = true;
      meta.retryAfterSec =
        parseRetryAfter(res.headers.get("retry-after")) ?? secondsUntil(nextUtcMidnight(Date.now()));
    }
    return new Response(
      JSON.stringify({
        error: { message, type: defaultErrorType(res.status), code: "upstream_error", param: null },
      }),
      { status: res.status, headers },
    );
  }

  const headers = relayHeaders(req, cfg, res, streaming);
  if (!headers.has("x-request-id")) headers.set("x-request-id", requestId);

  if (res.status === 204 || res.status === 304 || !res.body) {
    return new Response(null, { status: res.status, headers });
  }

  return new Response(res.body, { status: res.status, headers });
}

/**
 * Relay an Anthropic Messages response. The body is passed through so Claude
 * Code keeps its own error envelope and SSE events, but the free-limit 429 is
 * still recognised for the local quota tracker.
 */
async function relayAnthropic(
  req: Request,
  cfg: Config,
  res: Response,
  streaming: boolean,
  requestId: string,
  meta?: RelayMeta,
): Promise<Response> {
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    const headers = errorResponseHeaders(req, cfg, res, requestId, "anthropic");
    if (isFreeLimitResponse(res.status, text) && meta) {
      meta.freeLimit = true;
      meta.retryAfterSec =
        parseRetryAfter(res.headers.get("retry-after")) ?? secondsUntil(nextUtcMidnight(Date.now()));
    }
    const body = text.trim()
      ? text
      : JSON.stringify({
          type: "error",
          error: { type: defaultErrorType(res.status), message: `OpenCode upstream returned HTTP ${res.status}.` },
        });
    return new Response(body, { status: res.status, headers });
  }

  const headers = relayHeaders(req, cfg, res, streaming);
  if (!headers.has("x-request-id")) headers.set("x-request-id", requestId);

  if (res.status === 204 || res.status === 304 || !res.body) {
    return new Response(null, { status: res.status, headers });
  }
  return new Response(res.body, { status: res.status, headers });
}

// ---------------------------------------------------------------------------
// Public URL helper
// ---------------------------------------------------------------------------

function publicBase(cfg: Config): string {
  const host = cfg.hostname === "0.0.0.0" || cfg.hostname === "::" || cfg.hostname === "[::]" ? "127.0.0.1" : cfg.hostname;
  const formatted = host.includes(":") && !host.startsWith("[") ? `[${host}]` : host;
  return `http://${formatted}:${cfg.port}`;
}

// ---------------------------------------------------------------------------
// Request handling
// ---------------------------------------------------------------------------

interface ServerContext {
  cfg: Config;
  upstream: Upstream;
  limiter: RateLimiter;
  freeQuota: FreeQuota;
  startedAt: number;
}

function healthResponse(req: Request, ctx: ServerContext): Response {
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  return new Response(
    JSON.stringify({
      status: "ok",
      service: "opencode-openai",
      version: VERSION,
      mode: "free",
      uptimeSeconds: Math.floor((Date.now() - ctx.startedAt) / 1000),
      upstream: ctx.cfg.upstream,
      endpoints: ["/v1/models", "/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/usage"],
      freeQuota: freeQuotaPublic(ctx.freeQuota.snapshot()),
    }),
    { status: 200, headers },
  );
}

function infoResponse(req: Request, ctx: ServerContext): Response {
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  return new Response(
    JSON.stringify({
      name: "opencode-openai",
      version: VERSION,
      description: "OpenAI- and Anthropic-compatible API backed by OpenCode's free models.",
      mode: "free",
      upstream: ctx.cfg.upstream,
      endpoints: [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/usage",
        "/health",
      ],
      baseUrl: `${publicBase(ctx.cfg)}/v1`,
    }),
    { status: 200, headers },
  );
}

async function modelsResponse(req: Request, ctx: ServerContext): Promise<Response> {
  const data = await ctx.upstream.getModels();
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "private, max-age=300");
  return new Response(JSON.stringify({ object: "list", data }), { status: 200, headers });
}

async function modelByIdResponse(req: Request, ctx: ServerContext, rawId: string): Promise<Response> {
  let decoded = rawId;
  try {
    decoded = decodeURIComponent(rawId);
  } catch {
    /* keep the raw value */
  }
  const model = await ctx.upstream.resolve(decoded);
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "private, max-age=300");
  return new Response(JSON.stringify(toPublicModel(model)), { status: 200, headers });
}

const UPSTREAM_PATHS: Record<string, { api: ApiKind; path: string }> = {
  "/v1/chat/completions": { api: "openai", path: "/openai/v1/chat/completions" },
  "/v1/responses": { api: "openai", path: "/openai/v1/responses" },
  "/v1/messages": { api: "anthropic", path: "/anthropic/v1/messages" },
};

async function proxyRequest(
  req: Request,
  url: URL,
  ctx: ServerContext,
  requestId: string,
  rate: RateInfo,
): Promise<Response> {
  const method = req.method.toUpperCase();
  const pathname = url.pathname;
  const target = UPSTREAM_PATHS[pathname];
  if (!target) {
    throw new HttpError(404, `Unknown endpoint: ${pathname}`, "invalid_request_error", "not_found");
  }

  if (method !== "POST") {
    throw new HttpError(405, "Method not allowed.", "invalid_request_error", "method_not_allowed", null, {
      allow: "POST",
    });
  }

  const body = await readJsonBody(req, ctx.cfg.maxBodyBytes);
  if (!body) {
    throw new HttpError(400, "Request body is required.", "invalid_request_error", "missing_body");
  }
  const rawModel = body.model;
  if (typeof rawModel !== "string" || !rawModel.trim()) {
    throw new HttpError(400, "Missing required field: `model`.", "invalid_request_error", "missing_model", "model");
  }

  const model = await ctx.upstream.resolve(rawModel);
  body.model = model.id;

  const gate = ctx.freeQuota.begin(model.id);
  if (!gate.allowed) {
    log("warn", "Blocked free request by local quota", { requestId, model: model.id });
    return freeQuotaBlockedResponse(req, ctx.cfg, gate.snapshot, requestId, target.api, rate);
  }

  const clientKey = clientKeyFromRequest(req) ?? "local";
  const sessionId = deriveSessionId(req, body, clientKey);
  const streaming = isStreamingBody(body) || (req.headers.get("accept") ?? "").includes("text/event-stream");
  const timeout = streaming ? ctx.cfg.streamTimeoutMs : ctx.cfg.requestTimeoutMs;

  const headers = new Headers();
  headers.set("content-type", "application/json");
  headers.set("accept", streaming ? "text/event-stream" : "application/json");
  headers.set("x-opencode-session", sessionId);
  headers.set("x-request-id", requestId);
  const passthroughHeaders = ["openai-beta", "idempotency-key", "accept-language", "anthropic-version", "anthropic-beta"];
  for (const name of passthroughHeaders) {
    const value = req.headers.get(name);
    if (value) headers.set(name, value);
  }
  if (target.api === "anthropic" && !headers.has("anthropic-version")) {
    headers.set("anthropic-version", "2023-06-01");
  }

  const signals: AbortSignal[] = [];
  if (timeout > 0) signals.push(AbortSignal.timeout(timeout));
  if (req.signal) signals.push(req.signal);
  const signal = signals.length > 1 ? AbortSignal.any(signals) : signals[0];

  const search = url.search || "";
  let upstream: Response;
  try {
    upstream = await ctx.upstream.fetch(`${target.path}${search}`, {
      method,
      headers,
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    ctx.freeQuota.finish(model.id, false, false);
    if (error instanceof HttpError) throw error;
    const name = error instanceof Error ? error.name : "";
    if (name === "AbortError" || name === "TimeoutError") {
      throw new HttpError(504, "OpenCode upstream request timed out.", "upstream_error", "timeout");
    }
    throw new HttpError(
      502,
      `Could not reach OpenCode upstream: ${error instanceof Error ? error.message : String(error)}`,
      "upstream_error",
      "upstream_unreachable",
    );
  }

  const sse =
    upstream.ok &&
    ((upstream.headers.get("content-type") ?? "").toLowerCase().includes("text/event-stream") ||
      (streaming && !upstreamBodyIsJson(upstream)));
  const relayMeta: RelayMeta = {};
  const relay = target.api === "anthropic" ? relayAnthropic : relayOpenAI;
  const relayed = await relay(req, ctx.cfg, upstream, sse, requestId, relayMeta);
  const snapshot = ctx.freeQuota.finish(
    model.id,
    upstream.ok,
    Boolean(relayMeta.freeLimit),
    relayMeta.retryAfterSec,
  );
  return attachQuotaHeaders(relayed, snapshot, target.api, rate);
}

async function handleRequest(
  req: Request,
  server: { requestIP: (req: Request) => { address: string } | null },
  ctx: ServerContext,
): Promise<Response> {
  const started = performance.now();
  const requestId = (req.headers.get("x-request-id") || `req_${randomUUID().replaceAll("-", "")}`)
    .replace(/[^\x20-\x7E]/g, "")
    .slice(0, 200);
  const url = new URL(req.url);

  if (req.method === "OPTIONS") {
    const headers = baseHeaders(req, ctx.cfg);
    const origin = allowedOrigin(req, ctx.cfg);
    if (origin) {
      headers.set("access-control-allow-methods", "GET, POST, OPTIONS");
      headers.set(
        "access-control-allow-headers",
        "authorization, content-type, accept, x-api-key, x-opencode-session, x-session-affinity, x-session-id, x-conversation-id, openai-beta, anthropic-version, anthropic-beta, idempotency-key, x-request-id",
      );
      headers.set("access-control-max-age", "86400");
    }
    return new Response(null, { status: 204, headers });
  }

  const pathname = url.pathname;

  if (pathname === "/" || pathname === "/health" || pathname === "/healthz" || pathname === "/ready") {
    if (req.method !== "GET" && req.method !== "HEAD") {
      return jsonError(405, "Method not allowed.", "invalid_request_error", "method_not_allowed", null, {
        allow: "GET, HEAD",
      });
    }
    return pathname === "/" ? infoResponse(req, ctx) : healthResponse(req, ctx);
  }

  const isV1 = pathname === "/v1" || pathname.startsWith("/v1/");
  const isAlias = ["/models", "/chat/completions", "/responses", "/messages", "/free-usage", "/usage"].includes(pathname);

  if (!isV1 && !isAlias) {
    return jsonError(404, `Unknown endpoint: ${pathname}`, "invalid_request_error", "not_found");
  }

  // Normalize aliases to /v1/*.
  const normalized = isV1 ? pathname : `/v1${pathname}`;

  const auth = checkClientAuth(req, ctx.cfg);
  if (!auth.ok) {
    log("warn", "Rejected client request", {
      requestId,
      path: pathname,
      ip: clientIp(req, server, ctx.cfg),
      reason: "invalid_api_key",
    });
    return auth.response;
  }

  const rate = ctx.limiter.take(`${clientIp(req, server, ctx.cfg)}|${sha256(auth.key).slice(0, 12)}`);
  if (!rate.ok) {
    const res = jsonError(429, "Rate limit exceeded. Retry later.", "rate_limit_error", "rate_limit_exceeded", null, {
      "retry-after": String(rate.retryAfter),
    });
    log("warn", "Rate limited client", { requestId, path: pathname, retryAfter: rate.retryAfter });
    return res;
  }

  if (req.method === "GET" && (normalized === "/v1/models" || normalized === "/v1/models/")) {
    return modelsResponse(req, ctx);
  }
  if (
    (req.method === "GET" || req.method === "HEAD") &&
    (normalized === "/v1/usage" ||
      normalized === "/v1/usage/" ||
      normalized === "/v1/free-usage" ||
      normalized === "/v1/free-usage/")
  ) {
    const snapshot = ctx.freeQuota.snapshot();
    const headers = baseHeaders(req, ctx.cfg);
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", "no-store");
    for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);
    if (rate.limit > 0) {
      headers.set("x-ratelimit-limit-requests", String(rate.limit));
      headers.set("x-ratelimit-remaining-requests", String(rate.remaining));
      headers.set("x-ratelimit-reset-requests", formatOpenAIDuration(rate.resetAfterMs));
    }
    return new Response(
      JSON.stringify({
        object: "usage",
        mode: "free",
        daily: freeQuotaPublic(snapshot),
        rateLimit: rate.limit > 0
          ? {
              requestsPerMinute: rate.limit,
              remaining: rate.remaining,
              resetInSec: Math.ceil(rate.resetAfterMs / 1000),
            }
          : null,
      }),
      { status: 200, headers },
    );
  }
  if (req.method === "GET" && normalized.startsWith("/v1/models/")) {
    return modelByIdResponse(req, ctx, normalized.slice("/v1/models/".length));
  }
  if (normalized === "/v1" && (req.method === "GET" || req.method === "HEAD")) {
    return infoResponse(req, ctx);
  }

  const allowedMethods = new Set(["GET", "POST", "PUT", "PATCH", "DELETE"]);
  if (!allowedMethods.has(req.method)) {
    return jsonError(405, "Method not allowed.", "invalid_request_error", "method_not_allowed", null, {
      allow: "GET, POST, PUT, PATCH, DELETE",
    });
  }

  try {
    const res = await proxyRequest(req, new URL(`${url.origin}${normalized}${url.search}`), ctx, requestId, rate);
    log("info", "Request completed", {
      requestId,
      method: req.method,
      path: pathname,
      status: res.status,
      durationMs: Math.round(performance.now() - started),
      ip: clientIp(req, server, ctx.cfg),
    });
    return res;
  } catch (error) {
    const status = error instanceof HttpError ? error.status : 500;
    log(status >= 500 ? "error" : "warn", "Request failed", {
      requestId,
      method: req.method,
      path: pathname,
      status,
      durationMs: Math.round(performance.now() - started),
      error: error instanceof Error ? error.message : String(error),
    });
    throw error;
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const cfg = parseConfig(Bun.argv.slice(2));
  logLevel = cfg.logLevel;

  if (cfg.help) {
    printHelp();
    return;
  }

  if (!isLoopback(cfg.hostname) && !cfg.clientApiKey && !cfg.insecure) {
    console.error(
      `Refusing to listen on ${cfg.hostname} without client authentication.\n` +
        `Set OPENCODE_OPENAI_API_KEY (recommended), pass --api-key, or use --insecure.`,
    );
    process.exit(1);
  }
  if (cfg.insecure && !isLoopback(cfg.hostname) && !cfg.clientApiKey) {
    log("warn", "Listening on a non-loopback address without client authentication", { host: cfg.hostname });
  }

  const ctx: ServerContext = {
    cfg,
    upstream: new Upstream(cfg),
    limiter: new RateLimiter(cfg.rateLimit),
    freeQuota: new FreeQuota(cfg),
    startedAt: Date.now(),
  };

  const server = Bun.serve({
    hostname: cfg.hostname,
    port: cfg.port,
    idleTimeout: 255,
    maxRequestBodySize: cfg.maxBodyBytes,
    development: false,
    async fetch(req, srv) {
      try {
        return withCors(req, ctx.cfg, await handleRequest(req, srv, ctx));
      } catch (error) {
        if (error instanceof HttpError) {
          return withCors(
            req,
            ctx.cfg,
            jsonError(error.status, error.message, error.type, error.code, error.param),
          );
        }
        const name = error instanceof Error ? error.name : "";
        if (name === "AbortError" || name === "TimeoutError") {
          return withCors(req, ctx.cfg, jsonError(504, "Request timed out.", "upstream_error", "timeout"));
        }
        log("error", "Unhandled request error", {
          error: error instanceof Error ? error.stack ?? error.message : String(error),
        });
        return withCors(
          req,
          ctx.cfg,
          jsonError(500, "Internal server error.", "server_error", "internal_error"),
        );
      }
    },
    error(error) {
      log("error", "Bun server error", {
        error: error instanceof Error ? error.stack ?? error.message : String(error),
      });
      return jsonError(500, "Internal server error.", "server_error", "internal_error");
    },
  });

  log("info", "opencode-openai started", {
    version: VERSION,
    mode: "free",
    url: `http://${cfg.hostname}:${server.port}/v1`,
    upstream: cfg.upstream,
    clientAuth: cfg.clientApiKey ? "bearer" : "disabled (loopback)",
    cors: cfg.cors.length ? cfg.cors.join(",") : "off",
    rateLimit: cfg.rateLimit || "off",
  });

  const shutdown = (signal: string) => {
    log("info", "Shutting down", { signal });
    server.stop(true);
    process.exit(0);
  };
  process.on("SIGINT", () => shutdown("SIGINT"));
  process.on("SIGTERM", () => shutdown("SIGTERM"));
}

await main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(1);
});
