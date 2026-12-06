#!/usr/bin/env bun
/**
 * opencode-openai
 * ----------------
 * Expose OpenCode Go and OpenCode Zen as an OpenAI-compatible API.
 *
 * Highlights:
 *  - Reads the OAuth credential that OpenCode stores in its own data directory
 *    (`opencode.db` on v2, `auth.json` on older installs).
 *  - Refreshes the OAuth token automatically and persists the rotated token
 *    back to a private sidecar file (and, conditionally, to OpenCode's DB).
 *  - Loads both gateways and routes each model by ID, or explicitly with the
 *    `go/<model>` / `zen/<model>` prefix (case-insensitive provider and model):
 *      * Go models   -> https://opencode.ai/inference/go/openai/v1
 *      * Zen models  -> https://opencode.ai/inference/openai/v1
 *    Unprefixed IDs keep the automatic route (Go first when both expose the
 *    same ID). Free models are the ones with a zero input price; not every
 *    free model has a `-free` suffix (`big-pickle`, `beam-contributor`).
 *    Free Zen models have their own daily request cap, measured per IP.
 *  - Proxies every `/v1/*` endpoint (chat, responses, embeddings, decisions,
 *    streaming, tools, vision). Unknown future OpenAI endpoints pass through.
 *  - Adds the `x-opencode-session` header the Go gateway requires, deriving a
 *    stable conversation id from common harness headers / prompt cache keys.
 *  - Localhost-first security: client bearer auth when exposed remotely,
 *    CORS off by default, rate limiting, body limits, timeouts, no prompt logs.
 *
 * Usage:
 *   bun run opencode.ts
 *   bun run opencode.ts --port 8787 --api-key "sk-local-..."
 *
 * Environment:
 *   OPENCODE_OPENAI_API_KEY       Client-side bearer key (required for non-loopback)
 *   OPENCODE_API_KEY              Optional upstream API key (otherwise uses OAuth)
 *   OPENCODE_DATA_DIR             Override OpenCode data dir
 *   OPENCODE_DB                   Override path to opencode.db
 *   OPENCODE_OPENAI_PORT          Listen port (default 8787)
 *   OPENCODE_OPENAI_HOST          Listen host (default 127.0.0.1)
 *   OPENCODE_OPENAI_UPSTREAM      Override Go OpenAI base URL
 *   OPENCODE_OPENAI_ZEN_UPSTREAM  Override Zen OpenAI base URL
 *   OPENCODE_OPENAI_FREE_MODELS   "0" to disable the Zen gateway (default: on)
 *   OPENCODE_OPENAI_FREE_DAILY_LIMIT  Optional local hard cap for free requests/day (0 = off)
 *   OPENCODE_OPENAI_FREE_QUOTA_FILE   Local free-quota tracker file
 *   OPENCODE_OPENAI_CORS          Comma-separated origins, or "*" (default: off)
 *   OPENCODE_OPENAI_RATE_LIMIT    Requests/minute per client (0 = disabled, default 300)
 *   OPENCODE_OPENAI_MAX_BODY_MB   Request body limit in MiB (default 64)
 *   OPENCODE_OPENAI_TIMEOUT_SEC   Non-streaming upstream timeout (default 600)
 *   OPENCODE_OPENAI_STREAM_TIMEOUT_SEC  Streaming timeout (default 3600)
 *   OPENCODE_OPENAI_MODELS        Comma-separated model allow-list
 *   OPENCODE_OPENAI_MODEL_MAP     JSON map of aliases, e.g. '{"gpt-4o":"glm-5.4"}'
 *   OPENCODE_OPENAI_TRUST_PROXY   "1" to trust X-Forwarded-For
 *   OPENCODE_OPENAI_LOG_LEVEL     debug | info | warn | error | silent
 */

import { Database } from "bun:sqlite";
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

const VERSION = "1.3.2";
const DEFAULT_UPSTREAM_GO = "https://opencode.ai/inference/go/openai/v1";
const DEFAULT_UPSTREAM_ZEN = "https://opencode.ai/inference/openai/v1";
const DEFAULT_CONSOLE = "https://opencode.ai/console";
const OAUTH_CLIENT_ID = "opencode-cli";
const USER_AGENT = `opencode-openai/${VERSION} (+https://github.com/Tuanm/opencode-openai)`;
const MODELS_TTL_MS = 5 * 60_000;
const TOKEN_SKEW_MS = 60_000;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type LogLevel = "debug" | "info" | "warn" | "error" | "silent";

interface Config {
  hostname: string;
  port: number;
  upstreamOpenAI: string;
  upstreamGo: string;
  upstreamZen: string;
  upstreamZenRoot: string;
  freeModels: boolean;
  freeDailyLimit: number;
  freeQuotaPath: string;
  dataDir: string;
  dbPath: string;
  sidecarPath: string;
  clientApiKey?: string;
  upstreamApiKey?: string;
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

interface OAuthCredential {
  type: "oauth";
  methodID?: string;
  access: string;
  refresh?: string;
  expires?: number;
  metadata?: Record<string, unknown>;
}

interface KeyCredential {
  type: "key";
  key: string;
}

type Credential = OAuthCredential | KeyCredential;

interface AuthState {
  credential: Credential;
  source: "env" | "db" | "auth.json" | "sidecar";
  rowId?: string;
  loadedAt: number;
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

class AuthError extends HttpError {
  constructor(message: string, status = 503, code = "auth_unavailable") {
    super(status, message, "authentication_error", code);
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
  if (process.env.OPENCODE_DATA_DIR) return expandHome(process.env.OPENCODE_DATA_DIR);
  if (process.env.XDG_DATA_HOME) return join(expandHome(process.env.XDG_DATA_HOME), "opencode");
  return join(homedir(), ".local", "share", "opencode");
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
  if (v === "" ) return fallback;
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
        cfg.upstreamOpenAI = normalizeBase(next());
        break;
      case "--zen-upstream":
        cfg.upstreamZen = normalizeBase(next());
        break;
      case "--free-models":
        cfg.freeModels = parseBool(next(), true);
        break;
      case "--free-daily-limit":
        cfg.freeDailyLimit = Math.max(0, Number.parseInt(next(), 10) || 0);
        break;
      case "--free-quota-file":
        cfg.freeQuotaPath = expandHome(next());
        break;
      case "--data-dir":
        cfg.dataDir = expandHome(next());
        break;
      case "--db":
        cfg.dbPath = expandHome(next());
        break;
      case "--api-key":
        cfg.clientApiKey = next();
        break;
      case "--upstream-key":
        cfg.upstreamApiKey = next();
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
            .map((s) => parseModelRef(s).id.toLowerCase())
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
  const dataDir = defaultDataDir();
  const cfg: Config = {
    hostname: stripEmpty(process.env.OPENCODE_OPENAI_HOST) ?? "127.0.0.1",
    port: parseIntEnv("OPENCODE_OPENAI_PORT", parseIntEnv("PORT", 8787)),
    upstreamOpenAI: normalizeBase(process.env.OPENCODE_OPENAI_UPSTREAM ?? DEFAULT_UPSTREAM_GO),
    upstreamGo: "",
    upstreamZen: normalizeBase(process.env.OPENCODE_OPENAI_ZEN_UPSTREAM ?? DEFAULT_UPSTREAM_ZEN),
    upstreamZenRoot: "",
    freeModels: parseBool(process.env.OPENCODE_OPENAI_FREE_MODELS, true),
    freeDailyLimit: Math.max(0, parseIntEnv("OPENCODE_OPENAI_FREE_DAILY_LIMIT", 0)),
    freeQuotaPath: expandHome(
      stripEmpty(process.env.OPENCODE_OPENAI_FREE_QUOTA_FILE) ?? join(dataDir, "openai-bridge-free-quota.json"),
    ),
    dataDir,
    dbPath: expandHome(process.env.OPENCODE_DB ?? join(dataDir, "opencode.db")),
    sidecarPath: join(dataDir, "openai-bridge-auth.json"),
    clientApiKey: stripEmpty(process.env.OPENCODE_OPENAI_API_KEY),
    upstreamApiKey: stripEmpty(process.env.OPENCODE_API_KEY ?? process.env.OPENCODE_GO_API_KEY),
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
        .map((s) => parseModelRef(s).id.toLowerCase())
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

  // Derive the roots used for /v1/models and /v1/usage.
  const goMatch = cfg.upstreamOpenAI.match(/^(.*)\/openai\/v1$/);
  cfg.upstreamGo = goMatch ? goMatch[1] : "https://opencode.ai/inference/go";
  const zenMatch = cfg.upstreamZen.match(/^(.*)\/openai\/v1$/);
  cfg.upstreamZenRoot = zenMatch ? zenMatch[1] : "https://opencode.ai/inference";
  return cfg;
}

function printHelp(): void {
  console.error(`opencode-openai v${VERSION}

Expose OpenCode Go and Zen as an OpenAI-compatible API.

Model IDs (case-insensitive):
  <id>                    Automatic route (Go first, then Zen)
  go/<id>                 Force the Go gateway
  zen/<id>                Force the Zen gateway (free or paid)
                          /v1/models lists models in go/<id> and zen/<id> form

Usage:
  bun run opencode.ts [options]

Options:
  --port <n>              Listen port (default: 8787)
  --host <host>           Listen host (default: 127.0.0.1)
  --api-key <key>         Require this bearer token from clients
  --upstream-key <key>    Use this OpenCode API key instead of stored OAuth
  --data-dir <path>       OpenCode data directory
  --db <path>             Path to opencode.db
  --upstream <url>        Go OpenAI base URL
  --zen-upstream <url>    Zen OpenAI base URL
  --free-models <on|off>  Enable the Zen gateway (default: on)
  --free-daily-limit <n>  Local hard cap for free requests/day (0 = off)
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
  bun run opencode.ts --free-models off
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
      contentToSeed(first?.content),
      contentToSeed(body.input),
    ].join("\u0000");
    if (seed.replaceAll("\u0000", "").trim()) {
      return `ses_${sha256(seed).slice(0, 40)}`;
    }
  }

  return `ses_${sha256(clientKey || "anonymous").slice(0, 40)}`;
}

interface ModelRef {
  id: string;
  route?: UpstreamRoute;
}

/**
 * Accept `go/<id>`, `zen/<id>` (case-insensitive) and the legacy
 * `opencode-go/<id>` spelling. Without a prefix the route is inferred from the
 * model catalog. IDs are canonicalized case-insensitively later, against the
 * catalog, before the request goes upstream.
 */
function parseModelRef(model: string): ModelRef {
  const trimmed = model.trim();
  const match = /^(?:(?:opencode-)?(go|zen))\/(.+)$/i.exec(trimmed);
  const rawId = match ? match[2].trim() : trimmed;
  // Tuan and some other harnesses append a context hint such as [1m] or
  // [512k] to the model name. It is not part of the upstream model ID.
  const id = rawId.replace(/\[[^\]]+\]$/, "").trim();
  return { id, route: match ? (match[1].toLowerCase() as UpstreamRoute) : undefined };
}

function lookupModelMap(map: Record<string, string>, id: string): string | undefined {
  if (map[id]) return map[id];
  const key = id.toLowerCase();
  for (const name of Object.keys(map)) {
    if (name.toLowerCase() === key) return map[name];
  }
  return undefined;
}

function resolveModelRef(model: string, cfg: Config): ModelRef {
  const first = parseModelRef(model);
  const mapped = lookupModelMap(cfg.modelMap, first.id);
  if (!mapped) return first;
  const next = parseModelRef(mapped);
  return { id: next.id, route: next.route ?? first.route };
}

// ---------------------------------------------------------------------------
// Credentials
// ---------------------------------------------------------------------------

function normalizeExpires(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value < 1e12 ? value * 1000 : value;
  }
  if (typeof value === "string") {
    const n = Number(value);
    if (Number.isFinite(n)) return n < 1e12 ? n * 1000 : n;
    const parsed = Date.parse(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function normalizeCredential(raw: unknown): Credential | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  const access = typeof obj.access === "string" ? obj.access.trim() : "";
  const refresh = typeof obj.refresh === "string" ? obj.refresh.trim() : "";
  if (access) {
    return {
      type: "oauth",
      methodID: typeof obj.methodID === "string" ? obj.methodID : undefined,
      access,
      refresh: refresh || undefined,
      expires: normalizeExpires(obj.expires),
      metadata:
        obj.metadata && typeof obj.metadata === "object"
          ? (obj.metadata as Record<string, unknown>)
          : {},
    };
  }
  for (const keyName of ["key", "apiKey", "token"]) {
    const key = obj[keyName];
    if (typeof key === "string" && key.trim()) return { type: "key", key: key.trim() };
  }
  return null;
}

function readDbCredential(dbPath: string): AuthState | null {
  if (!existsSync(dbPath)) return null;
  let db: Database | null = null;
  try {
    db = new Database(dbPath, { readonly: true });
    db.exec("PRAGMA busy_timeout = 1500");
    const row = db
      .query(
        `SELECT id, value FROM credential
         WHERE integration_id IN ('opencode', 'opencode-go', 'opencode-zen')
         ORDER BY (active = 1) DESC, time_updated DESC
         LIMIT 1`,
      )
      .get() as { id?: string; value?: string } | null;
    if (!row?.value) return null;
    let parsed: unknown;
    try {
      parsed = JSON.parse(row.value);
    } catch {
      return null;
    }
    const credential = normalizeCredential(parsed);
    if (!credential) return null;
    return { credential, source: "db", rowId: row.id, loadedAt: Date.now() };
  } catch {
    return null;
  } finally {
    try {
      db?.close();
    } catch {
      /* ignore */
    }
  }
}

function legacyAuthPaths(dataDir: string): string[] {
  const paths = [
    join(dataDir, "auth.json"),
    join(homedir(), ".config", "opencode", "auth.json"),
  ];
  if (process.env.XDG_CONFIG_HOME) {
    paths.push(join(expandHome(process.env.XDG_CONFIG_HOME), "opencode", "auth.json"));
  }
  return [...new Set(paths)];
}

function readAuthJson(paths: string[], source: AuthState["source"] = "auth.json"): AuthState | null {
  for (const path of paths) {
    if (!existsSync(path)) continue;
    try {
      const raw = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
      const candidates = ["opencode", "opencode-go", "opencode-zen"];
      for (const key of candidates) {
        const credential = normalizeCredential(raw[key]);
        if (credential) return { credential, source, loadedAt: Date.now() };
      }
      const direct = normalizeCredential(raw);
      if (direct) return { credential: direct, source, loadedAt: Date.now() };
    } catch {
      /* ignore malformed auth file */
    }
  }
  return null;
}

function readSidecar(path: string): AuthState | null {
  if (!existsSync(path)) return null;
  try {
    const stat = statSync(path);
    if ((stat.mode & 0o077) !== 0) {
      log("warn", "Auth sidecar has loose permissions", { path, mode: (stat.mode & 0o777).toString(8) });
    }
    const raw = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
    const credential = normalizeCredential(raw.credential);
    if (!credential) return null;
    return { credential, source: "sidecar", loadedAt: Date.now() };
  } catch {
    return null;
  }
}

function scoreAuth(state: AuthState): number {
  const cred = state.credential;
  if (cred.type === "key") return Number.MAX_SAFE_INTEGER;
  return cred.expires ?? 0;
}

function consoleBase(metadata?: Record<string, unknown>): string {
  const raw = typeof metadata?.server === "string" ? metadata.server.replace(/\/+$/, "") : "";
  if (raw === "https://opencode.ai/console" || raw === DEFAULT_CONSOLE) return DEFAULT_CONSOLE;
  if (raw === "https://console.opencode.ai") return DEFAULT_CONSOLE;
  return DEFAULT_CONSOLE;
}

class AuthManager {
  private state: AuthState | null = null;
  private refreshPromise: Promise<AuthState> | null = null;
  private lastLoad = 0;

  constructor(private readonly cfg: Config) {}

  async init(): Promise<AuthState | null> {
    this.state = this.loadBest();
    this.lastLoad = Date.now();
    return this.state;
  }

  info(): Record<string, unknown> {
    const state = this.state;
    if (!state) return { configured: false };
    const cred = state.credential;
    const metadata = cred.type === "oauth" ? cred.metadata : undefined;
    return {
      configured: true,
      kind: cred.type,
      source: state.source,
      expiresAt: cred.type === "oauth" && cred.expires ? new Date(cred.expires).toISOString() : null,
      email: metadata?.email ?? null,
      accountID: metadata?.accountID ?? null,
      hasRefresh: cred.type === "oauth" ? Boolean(cred.refresh) : false,
    };
  }

  private loadBest(): AuthState | null {
    const candidates: AuthState[] = [];
    if (this.cfg.upstreamApiKey) {
      return {
        credential: { type: "key", key: this.cfg.upstreamApiKey },
        source: "env",
        loadedAt: Date.now(),
      };
    }

    const db = readDbCredential(this.cfg.dbPath);
    if (db) candidates.push(db);

    const legacy = readAuthJson(legacyAuthPaths(this.cfg.dataDir));
    if (legacy) candidates.push(legacy);

    const sidecar = readSidecar(this.cfg.sidecarPath);
    if (sidecar) candidates.push(sidecar);

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => scoreAuth(b) - scoreAuth(a));
    return candidates[0];
  }

  private async reloadIfNewer(now: number): Promise<AuthState | null> {
    if (Date.now() - this.lastLoad < 1000) return null;
    this.lastLoad = Date.now();
    const best = this.loadBest();
    if (!best) return null;
    const current = this.state;
    if (!current) return best;
    const currentExpiry = current.credential.type === "oauth" ? (current.credential.expires ?? 0) : Number.MAX_SAFE_INTEGER;
    const bestExpiry = best.credential.type === "oauth" ? (best.credential.expires ?? 0) : Number.MAX_SAFE_INTEGER;
    if (bestExpiry > currentExpiry || (best.credential.type === "oauth" && current.credential.type === "oauth" && best.credential.access !== current.credential.access && bestExpiry > now)) {
      return best;
    }
    return null;
  }

  async getToken(forceRefresh = false): Promise<string> {
    let state = this.state ?? (this.state = this.loadBest());
    if (!state) {
      throw new AuthError(
        "No OpenCode credentials found. Run `opencode auth login`, or set OPENCODE_API_KEY.",
        503,
        "no_credentials",
      );
    }
    if (state.credential.type === "key") return state.credential.key;

    const now = Date.now();
    if (!forceRefresh && state.credential.access && (state.credential.expires ?? 0) > now + TOKEN_SKEW_MS) {
      return state.credential.access;
    }

    // OpenCode may have refreshed the credential while we were running.
    const newer = await this.reloadIfNewer(now);
    if (newer) {
      this.state = newer;
      state = newer;
      if (state.credential.type === "oauth" && state.credential.access && (state.credential.expires ?? 0) > now + TOKEN_SKEW_MS) {
        return state.credential.access;
      }
    }

    const refreshed = await this.refresh(state);
    if (refreshed.credential.type !== "oauth") throw new AuthError("Invalid credential state");
    return refreshed.credential.access;
  }

  private refresh(state: AuthState): Promise<AuthState> {
    if (this.refreshPromise) return this.refreshPromise;
    this.refreshPromise = this.doRefresh(state).finally(() => {
      this.refreshPromise = null;
    });
    return this.refreshPromise;
  }

  private async doRefresh(state: AuthState): Promise<AuthState> {
    const cred = state.credential;
    if (cred.type !== "oauth") return state;

    const beforeAccess = cred.access;
    const now = Date.now();
    const observed = this.loadBest();
    if (
      observed &&
      observed.credential.type === "oauth" &&
      observed.credential.access !== beforeAccess &&
      (observed.credential.expires ?? 0) > now + TOKEN_SKEW_MS
    ) {
      this.state = observed;
      return observed;
    }

    if (!cred.refresh) {
      throw new AuthError(
        "OpenCode access token has expired and no refresh token is available. Run `opencode auth login` again.",
        401,
        "token_expired",
      );
    }

    const url = `${consoleBase(cred.metadata)}/auth/device/token`;
    let response: Response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          accept: "application/json",
          "user-agent": USER_AGENT,
        },
        body: JSON.stringify({
          grant_type: "refresh_token",
          refresh_token: cred.refresh,
          client_id: OAUTH_CLIENT_ID,
        }),
        signal: AbortSignal.timeout(20_000),
      });
    } catch (error) {
      throw new AuthError(
        `Could not reach the OpenCode token service: ${error instanceof Error ? error.message : String(error)}`,
        502,
        "refresh_failed",
      );
    }

    const text = await response.text();
    let data: Record<string, unknown> | null = null;
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      data = null;
    }

    if (!response.ok) {
      if (response.status === 400 && data?.error === "invalid_grant") {
        const newer = this.loadBest();
        if (
          newer &&
          newer.credential.type === "oauth" &&
          newer.credential.access !== beforeAccess &&
          (newer.credential.expires ?? 0) > Date.now()
        ) {
          this.state = newer;
          return newer;
        }
        throw new AuthError(
          "OpenCode refresh token is no longer valid. Run `opencode auth login` again.",
          401,
          "invalid_grant",
        );
      }
      throw new AuthError(
        `OpenCode token refresh failed (HTTP ${response.status}).`,
        502,
        "refresh_failed",
      );
    }

    const accessToken = typeof data?.access_token === "string" ? data.access_token : "";
    if (!accessToken) {
      throw new AuthError("OpenCode token refresh returned no access token.", 502, "refresh_failed");
    }

    const expiresIn = Number(data?.expires_in);
    const next: OAuthCredential = {
      ...cred,
      type: "oauth",
      access: accessToken,
      refresh:
        typeof data?.refresh_token === "string" && data.refresh_token
          ? data.refresh_token
          : cred.refresh,
      expires: Date.now() + (Number.isFinite(expiresIn) && expiresIn > 0 ? expiresIn : 3600) * 1000,
      metadata: {
        ...(cred.metadata ?? {}),
        ...(typeof data?.org_id === "string" ? { orgID: data.org_id } : {}),
      },
    };

    const nextState: AuthState = { ...state, credential: next, loadedAt: Date.now() };
    this.state = nextState;
    await this.persist(state, next);
    log("info", "Refreshed OpenCode OAuth token", {
      expiresAt: new Date(next.expires ?? 0).toISOString(),
      source: state.source,
    });
    return nextState;
  }

  private async persist(previous: AuthState, next: OAuthCredential): Promise<void> {
    // Private sidecar is the primary durable copy. It is safe even if OpenCode's
    // database is locked or being written concurrently.
    try {
      mkdirSync(this.cfg.dataDir, { recursive: true });
      const tmp = `${this.cfg.sidecarPath}.tmp.${process.pid}.${randomUUID()}`;
      writeFileSync(
        tmp,
        JSON.stringify(
          {
            version: 1,
            savedAt: new Date().toISOString(),
            credential: next,
          },
          null,
          2,
        ),
        { mode: 0o600 },
      );
      renameSync(tmp, this.cfg.sidecarPath);
      chmodSync(this.cfg.sidecarPath, 0o600);
    } catch (error) {
      log("warn", "Could not persist auth sidecar", {
        path: this.cfg.sidecarPath,
        error: error instanceof Error ? error.message : String(error),
      });
    }

    const rowId = previous.rowId;
    const previousRefresh = previous.credential.type === "oauth" ? previous.credential.refresh : undefined;
    if (!rowId || !previousRefresh) return;

    let db: Database | null = null;
    try {
      db = new Database(this.cfg.dbPath);
      db.exec("PRAGMA busy_timeout = 2000");
      const statement = db.prepare(
        `UPDATE credential
         SET value = ?, time_updated = ?
         WHERE id = ? AND json_extract(value, '$.refresh') = ?`,
      );
      const result = statement.run(JSON.stringify(next), Date.now(), rowId, previousRefresh);
      if (result.changes === 0) {
        log("debug", "OpenCode DB already has a newer credential; left it untouched");
      }
    } catch (error) {
      log("warn", "Could not write refreshed token back to OpenCode DB", {
        error: error instanceof Error ? error.message : String(error),
      });
    } finally {
      try {
        db?.close();
      } catch {
        /* ignore */
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Upstream client
// ---------------------------------------------------------------------------

type UpstreamRoute = "go" | "zen";

interface ModelCatalog {
  models: ModelInfo[];
  routes: Map<string, UpstreamRoute>;
  byRoute: Record<UpstreamRoute, Map<string, ModelInfo>>;
  lower: Record<UpstreamRoute, Map<string, string>>;
  autoLower: Map<string, string>;
}

function modelInputPrice(model: ModelInfo): number | undefined {
  const input = model.cost?.text?.input;
  if (!input || typeof input !== "object") return undefined;
  return input.price;
}

function isFreeModel(model: ModelInfo): boolean {
  return modelInputPrice(model) === 0;
}

class Upstream {
  private catalogCache: { at: number; value: ModelCatalog } | null = null;
  private catalogPromise: Promise<ModelCatalog> | null = null;

  constructor(
    private readonly cfg: Config,
    private readonly auth: AuthManager,
  ) {}

  async getModels(force = false): Promise<ModelsResponse> {
    const catalog = await this.getCatalog(force);
    const data: ModelInfo[] = [];
    for (const route of ["go", "zen"] as const) {
      for (const model of catalog.byRoute[route].values()) {
        data.push({ ...model, id: `${route}/${model.id}` });
      }
    }
    return { object: "list", data };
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
    const goListPromise = this.fetchModels(`${this.cfg.upstreamGo}/v1/models`);
    const zenListPromise = this.cfg.freeModels
      ? this.fetchModels(`${this.cfg.upstreamZenRoot}/v1/models`).catch((error) => {
          log("warn", "Could not load the Zen model catalog", {
            error: error instanceof Error ? error.message : String(error),
          });
          return [] as ModelInfo[];
        })
      : Promise.resolve([] as ModelInfo[]);

    const [goList, zenList] = await Promise.all([goListPromise, zenListPromise]);

    const routes = new Map<string, UpstreamRoute>();
    const models: ModelInfo[] = [];
    const byRoute: Record<UpstreamRoute, Map<string, ModelInfo>> = {
      go: new Map(),
      zen: new Map(),
    };
    const lower: Record<UpstreamRoute, Map<string, string>> = {
      go: new Map(),
      zen: new Map(),
    };
    const autoLower = new Map<string, string>();

    for (const model of goList) {
      if (!model || typeof model.id !== "string") continue;
      const key = model.id.toLowerCase();
      routes.set(model.id, "go");
      byRoute.go.set(model.id, model);
      lower.go.set(key, model.id);
      autoLower.set(key, model.id);
      models.push(model);
    }
    for (const model of zenList) {
      if (!model || typeof model.id !== "string") continue;
      const key = model.id.toLowerCase();
      byRoute.zen.set(model.id, model);
      lower.zen.set(key, model.id);
      // Unprefixed IDs keep routing to Go when both gateways expose them.
      if (routes.has(model.id)) continue;
      routes.set(model.id, "zen");
      models.push(model);
      if (!autoLower.has(key)) autoLower.set(key, model.id);
    }

    return { models, routes, byRoute, lower, autoLower };
  }

  private async fetchModels(url: string): Promise<ModelInfo[]> {
    const res = await this.fetchAbsolute(url, {
      method: "GET",
      headers: { accept: "application/json", "user-agent": USER_AGENT },
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new HttpError(
        res.status === 401 ? 503 : 502,
        `Could not load OpenCode models (HTTP ${res.status})${text ? `: ${text.slice(0, 300)}` : ""}`,
        "upstream_error",
        "models_unavailable",
      );
    }
    const json = (await res.json()) as ModelsResponse;
    if (!json || !Array.isArray(json.data)) {
      throw new HttpError(502, "OpenCode returned an invalid model list.", "upstream_error");
    }
    return json.data;
  }

  /** Resolve a model ID case-insensitively to the catalog's canonical spelling. */
  async canonicalModel(id: string, route?: UpstreamRoute): Promise<string> {
    try {
      const catalog = await this.getCatalog();
      const key = id.toLowerCase();
      if (route) return catalog.lower[route].get(key) ?? id;
      return catalog.autoLower.get(key) ?? id;
    } catch {
      return id;
    }
  }

  private async routeFor(model: string, forced?: UpstreamRoute): Promise<UpstreamRoute> {
    if (forced) {
      if (forced === "zen" && !this.cfg.freeModels) {
        throw new HttpError(
          404,
          "Zen models are disabled by --free-models off.",
          "invalid_request_error",
          "model_not_found",
          "model",
        );
      }
      return forced;
    }
    if (!this.cfg.freeModels) return "go";
    try {
      const catalog = await this.getCatalog();
      const canonical = catalog.autoLower.get(model.toLowerCase()) ?? model;
      return catalog.routes.get(canonical) ?? "go";
    } catch {
      return "go";
    }
  }

  async getModel(id: string, route?: UpstreamRoute): Promise<ModelInfo | undefined> {
    const catalog = await this.getCatalog();
    const key = id.toLowerCase();
    if (route) {
      const canonical = catalog.lower[route].get(key) ?? id;
      return catalog.byRoute[route].get(canonical);
    }
    const canonical = catalog.autoLower.get(key) ?? id;
    return catalog.models.find((model) => model.id === canonical);
  }

  async fetchAbsolute(url: string, init: RequestInit, retryAuth = true): Promise<Response> {
    const token = await this.auth.getToken(false);
    const make = (accessToken: string) => {
      const headers = new Headers(init.headers);
      headers.set("authorization", `Bearer ${accessToken}`);
      headers.set("user-agent", USER_AGENT);
      return fetch(url, { ...init, headers });
    };

    let res = await make(token);
    if (res.status === 401 && retryAuth) {
      await res.body?.cancel().catch(() => undefined);
      const fresh = await this.auth.getToken(true);
      res = await make(fresh);
    }
    return res;
  }

  async proxy(
    pathname: string,
    search: string,
    init: RequestInit,
    model?: string,
    retryAuth = true,
    forcedRoute?: UpstreamRoute,
  ): Promise<Response> {
    const suffix = pathname.replace(/^\/v1/, "") || "/";
    const route = model ? await this.routeFor(model, forcedRoute) : (forcedRoute ?? "go");
    const base = route === "zen" ? this.cfg.upstreamZen : this.cfg.upstreamOpenAI;
    return this.fetchAbsolute(`${base}${suffix}${search}`, init, retryAuth);
  }

  async usage(): Promise<Response> {
    return this.fetchAbsolute(`${this.cfg.upstreamGo}/v1/usage`, {
      method: "GET",
      headers: { accept: "application/json", "user-agent": USER_AGENT },
      signal: AbortSignal.timeout(30_000),
    });
  }

  /** True when this model is a free public model on the Zen gateway. */
  async isFreeZen(model: string, forcedRoute?: UpstreamRoute): Promise<boolean> {
    if (!this.cfg.freeModels) return false;
    if (forcedRoute === "go") return false;
    try {
      const catalog = await this.getCatalog();
      const key = model.toLowerCase();
      const canonical = catalog.autoLower.get(key) ?? model;
      const route = forcedRoute ?? catalog.routes.get(canonical);
      if (route !== "zen") return false;
      const zenId = catalog.lower.zen.get(key) ?? canonical;
      const info = catalog.byRoute.zen.get(zenId);
      return !!info && isFreeModel(info);
    } catch {
      return false;
    }
  }
}

// ---------------------------------------------------------------------------
// Free quota tracker
// ---------------------------------------------------------------------------
//
// OpenCode's free models are anonymous: the upstream limiter keys them by the
// client IP (and, for authenticated traffic, by API key). The limit is dynamic
// and resets at 00:00 UTC. We cannot read the remaining allowance from
// upstream, so we keep a local estimate and cache the last upstream 429. That
// lets us report quota early and fail fast instead of burning a round trip on
// a request we already know will be refused.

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
      writeFileSync(tmp, JSON.stringify({ version: 1, ...this.state }), { mode: 0o600 });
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
    const resetAt = Math.max(nextUtcMidnight(now), exhausted ? state.exhaustedUntil : 0);
    return {
      day: state.day,
      used: state.used,
      ok: state.ok,
      failed: state.failed,
      limit,
      remaining: limit === null ? null : Math.max(0, limit - state.used),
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

class RateLimiter {
  private readonly buckets = new Map<string, Bucket>();
  private lastSweep = Date.now();

  constructor(private readonly perMinute: number) {}

  take(key: string): { ok: boolean; retryAfter: number } {
    if (this.perMinute <= 0) return { ok: true, retryAfter: 0 };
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
    if (bucket.tokens >= 1) {
      bucket.tokens -= 1;
      this.sweep(now);
      return { ok: true, retryAfter: 0 };
    }
    this.sweep(now);
    return { ok: false, retryAfter: Math.max(1, Math.ceil((1 - bucket.tokens) / refillPerMs / 1000)) };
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

function applyCors(headers: Headers, req: Request, cfg: Config): void {
  const origin = allowedOrigin(req, cfg);
  if (!origin) return;
  headers.set("access-control-allow-origin", origin);
  headers.set(
    "access-control-expose-headers",
    "x-request-id, openai-processing-ms, retry-after, x-ratelimit-limit-requests, x-ratelimit-remaining-requests, x-ratelimit-reset-requests, x-ratelimit-limit-tokens, x-ratelimit-remaining-tokens, x-ratelimit-reset-tokens, x-free-quota-day, x-free-quota-used, x-free-quota-ok, x-free-quota-failed, x-free-quota-limit, x-free-quota-remaining, x-free-quota-reset, x-free-quota-reset-in, x-free-quota-exhausted, x-free-quota-exhausted-until, x-free-quota-source",
  );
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

function shouldTreatAsJson(req: Request, method: string): boolean {
  if (method === "GET" || method === "HEAD" || method === "DELETE") return false;
  const contentType = (req.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType) return true;
  return contentType.includes("application/json") || contentType.includes("+json");
}

function isStreamingBody(body: Record<string, unknown> | null): boolean {
  return body?.stream === true;
}

function relayHeaders(req: Request, cfg: Config, upstream: Response, streaming: boolean): Headers {
  const headers = baseHeaders(req, cfg);

  const passthrough = [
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
  ];
  for (const name of passthrough) {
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

function errorResponseHeaders(req: Request, cfg: Config, res: Response, requestId: string): Headers {
  const headers = baseHeaders(req, cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  headers.set("x-request-id", res.headers.get("x-request-id") ?? requestId);
  const retryAfter = res.headers.get("retry-after");
  if (retryAfter) headers.set("retry-after", retryAfter);
  if (res.status === 401) headers.set("www-authenticate", "Bearer");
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

function attachFreeQuotaHeaders(res: Response, snapshot: FreeQuotaSnapshot): Response {
  const headers = new Headers(res.headers);
  for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);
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
): Response {
  const headers = baseHeaders(req, cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  headers.set("x-request-id", requestId);
  headers.set("retry-after", String(snapshot.resetInSec));
  for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);

  const until = snapshot.exhaustedUntil ?? snapshot.resetsAt;
  const message =
    snapshot.source === "upstream"
      ? `OpenCode free usage limit reached (cached from upstream). Retry after ${until}.`
      : `OpenCode free usage limit reached (local daily budget${snapshot.limit === null ? "" : ` of ${snapshot.limit}`}). Retry after ${until}.`;

  return new Response(
    JSON.stringify({
      error: { message, type: "rate_limit_error", code: "FreeUsageLimitError", param: null },
    }),
    { status: 429, headers },
  );
}

interface RelayMeta {
  freeLimit?: boolean;
  retryAfterSec?: number;
}

async function relayUpstream(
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
    const headers = errorResponseHeaders(req, cfg, res, requestId);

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
      const isFreeLimit =
        res.status === 429 &&
        (upstreamType === "FreeUsageLimitError" ||
          upstreamCode === "FreeUsageLimitError" ||
          /free usage limit/i.test(message));
      if (isFreeLimit && meta) {
        meta.freeLimit = true;
        meta.retryAfterSec =
          parseRetryAfter(res.headers.get("retry-after")) ?? secondsUntil(nextUtcMidnight(Date.now()));
      }
      // Upstream free-tier errors use a non-OpenAI envelope, e.g.
      //   {"type":"error","error":{"type":"FreeUsageLimitError",...}}
      // Map those to the closest standard OpenAI error type and keep the
      // original identifier in `code` so clients can still detect it.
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
    if (res.status === 429 && /free usage limit/i.test(message) && meta) {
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
  auth: AuthManager;
  upstream: Upstream;
  limiter: RateLimiter;
  freeQuota: FreeQuota;
  startedAt: number;
}

function healthResponse(req: Request, ctx: ServerContext): Response {
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "no-store");
  const info = ctx.auth.info();
  // /health is intentionally public. Do not expose email / account ids here.
  const auth = info.configured
    ? {
        configured: true,
        kind: info.kind,
        source: info.source,
        expiresAt: info.expiresAt,
        hasRefresh: info.hasRefresh,
      }
    : { configured: false };
  return new Response(
    JSON.stringify({
      status: "ok",
      service: "opencode-openai",
      version: VERSION,
      uptimeSeconds: Math.floor((Date.now() - ctx.startedAt) / 1000),
      upstream: ctx.cfg.upstreamOpenAI,
      upstreamFree: ctx.cfg.freeModels ? ctx.cfg.upstreamZen : null,
      freeModels: ctx.cfg.freeModels,
      freeQuota: freeQuotaPublic(ctx.freeQuota.snapshot()),
      auth,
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
      description: "OpenAI-compatible API backed by OpenCode Go and Zen.",
      upstreams: {
        go: ctx.cfg.upstreamOpenAI,
        free: ctx.cfg.freeModels ? ctx.cfg.upstreamZen : null,
      },
      endpoints: [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/embeddings",
        "/v1/decisions",
        "/v1/usage",
        "/v1/free-usage",
        "/health",
      ],
      baseUrl: `${publicBase(ctx.cfg)}/v1`,
    }),
    { status: 200, headers },
  );
}

async function modelsResponse(req: Request, ctx: ServerContext): Promise<Response> {
  const models = await ctx.upstream.getModels();
  let data = models.data;
  if (ctx.cfg.modelAllowList) {
    data = data.filter((m) => {
      const slash = m.id.indexOf("/");
      const base = slash >= 0 ? m.id.slice(slash + 1) : m.id;
      return ctx.cfg.modelAllowList!.has(base.toLowerCase());
    });
  }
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
  const ref = resolveModelRef(decoded, ctx.cfg);
  const id = ref.id;
  const model = await ctx.upstream.getModel(id, ref.route);
  if (!model) {
    return jsonError(404, `Model \`${id}\` not found.`, "invalid_request_error", "model_not_found", "model");
  }
  const outbound = ref.route ? { ...model, id: `${ref.route}/${model.id}` } : model;
  const headers = baseHeaders(req, ctx.cfg);
  headers.set("content-type", "application/json; charset=utf-8");
  headers.set("cache-control", "private, max-age=300");
  return new Response(JSON.stringify(outbound), { status: 200, headers });
}

async function proxyRequest(req: Request, url: URL, ctx: ServerContext, requestId: string): Promise<Response> {
  const method = req.method.toUpperCase();
  const pathname = url.pathname;
  const suffix = pathname.replace(/^\/v1/, "");

  if (suffix.includes("..") || pathname.includes("\u0000")) {
    throw new HttpError(400, "Invalid path.", "invalid_request_error", "invalid_path");
  }

  if (pathname === "/v1/usage" || pathname === "/usage") {
    const res = await ctx.upstream.usage();
    return relayUpstream(req, ctx.cfg, res, false, requestId);
  }

  const jsonRequest = shouldTreatAsJson(req, method);
  let body: Record<string, unknown> | null = null;
  let outgoingBody: BodyInit | null = null;
  let contentType = req.headers.get("content-type") ?? undefined;
  let forcedRoute: UpstreamRoute | undefined;

  if (jsonRequest && method !== "GET" && method !== "HEAD") {
    body = await readJsonBody(req, ctx.cfg.maxBodyBytes);
    if (body) {
      const rawModel = body.model;
      if (typeof rawModel === "string") {
        const ref = resolveModelRef(rawModel, ctx.cfg);
        forcedRoute = ref.route;
        let model = ref.id;
        if (!model) {
          throw new HttpError(400, "`model` must not be empty.", "invalid_request_error", "invalid_model", "model");
        }
        model = await ctx.upstream.canonicalModel(model, ref.route);
        if (ctx.cfg.modelAllowList && !ctx.cfg.modelAllowList.has(model.toLowerCase())) {
          throw new HttpError(404, `Model \`${model}\` is not allowed by this bridge.`, "invalid_request_error", "model_not_found", "model");
        }
        body.model = model;
      } else if (
        ["/v1/chat/completions", "/v1/responses", "/v1/embeddings", "/v1/completions", "/v1/decisions"].includes(pathname) &&
        rawModel == null
      ) {
        throw new HttpError(400, "Missing required field: `model`.", "invalid_request_error", "missing_model", "model");
      }
      outgoingBody = JSON.stringify(body);
      contentType = "application/json";
    }
  } else if (method !== "GET" && method !== "HEAD") {
    // Multipart, form data, binary uploads, ... forward untouched.
    outgoingBody = req.body;
  }

  const clientKey = clientKeyFromRequest(req) ?? "local";
  const sessionId = deriveSessionId(req, body, clientKey);
  const streaming = isStreamingBody(body) || (req.headers.get("accept") ?? "").includes("text/event-stream");
  const timeout = streaming ? ctx.cfg.streamTimeoutMs : ctx.cfg.requestTimeoutMs;
  const requestedModel = body && typeof body.model === "string" ? body.model : undefined;
  const freeZen = requestedModel ? await ctx.upstream.isFreeZen(requestedModel, forcedRoute) : false;

  let freeQuotaSnapshot: FreeQuotaSnapshot | null = null;
  if (freeZen && requestedModel) {
    const gate = ctx.freeQuota.begin(requestedModel);
    if (!gate.allowed) {
      log("warn", "Blocked free request by local quota", { requestId, model: requestedModel });
      return freeQuotaBlockedResponse(req, ctx.cfg, gate.snapshot, requestId);
    }
    freeQuotaSnapshot = gate.snapshot;
  }

  const headers = new Headers();
  if (contentType) headers.set("content-type", contentType);
  headers.set("accept", streaming ? "text/event-stream" : "application/json");
  headers.set("user-agent", USER_AGENT);
  headers.set("x-opencode-session", sessionId);
  headers.set("x-request-id", requestId);

  const passthroughHeaders = ["openai-beta", "idempotency-key", "accept-language"];
  for (const name of passthroughHeaders) {
    const value = req.headers.get(name);
    if (value) headers.set(name, value);
  }

  const signals: AbortSignal[] = [];
  if (timeout > 0) signals.push(AbortSignal.timeout(timeout));
  if (req.signal) signals.push(req.signal);
  const signal = signals.length > 1 ? AbortSignal.any(signals) : signals[0];

  let upstream: Response;
  try {
    upstream = await ctx.upstream.proxy(
      pathname,
      url.search,
      {
        method,
        headers,
        body: outgoingBody,
        signal,
      },
      body && typeof body.model === "string" ? body.model : undefined,
      true,
      forcedRoute,
    );
  } catch (error) {
    if (freeZen && requestedModel) {
      ctx.freeQuota.finish(requestedModel, false, false);
    }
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
  const relayed = await relayUpstream(req, ctx.cfg, upstream, sse, requestId, relayMeta);
  if (freeZen && requestedModel) {
    const snapshot = ctx.freeQuota.finish(
      requestedModel,
      upstream.ok,
      Boolean(relayMeta.freeLimit),
      relayMeta.retryAfterSec,
    );
    return attachFreeQuotaHeaders(relayed, snapshot);
  }
  return relayed;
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
      headers.set("access-control-allow-methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS");
      headers.set(
        "access-control-allow-headers",
        "authorization, content-type, accept, x-api-key, x-opencode-session, x-session-affinity, x-session-id, x-conversation-id, openai-beta, idempotency-key, x-request-id",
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
  const isAlias = ["/models", "/chat/completions", "/responses", "/embeddings", "/completions", "/usage", "/free-usage"].includes(pathname);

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
    (normalized === "/v1/free-usage" || normalized === "/v1/free-usage/")
  ) {
    const snapshot = ctx.freeQuota.snapshot();
    const headers = baseHeaders(req, ctx.cfg);
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", "no-store");
    for (const [name, value] of Object.entries(freeQuotaHeaders(snapshot))) headers.set(name, value);
    return new Response(
      JSON.stringify({
        object: "free_usage",
        freeModels: ctx.cfg.freeModels,
        ...freeQuotaPublic(snapshot),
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
    const res = await proxyRequest(req, new URL(`${url.origin}${normalized}${url.search}`), ctx, requestId);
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

  const auth = new AuthManager(cfg);
  const state = await auth.init();
  if (!state) {
    log("warn", "No OpenCode credentials found yet; API calls will fail until `opencode auth login` is run");
  }

  const upstream = new Upstream(cfg, auth);

  const ctx: ServerContext = {
    cfg,
    auth,
    upstream,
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

  const info = auth.info();
  log("info", "opencode-openai started", {
    version: VERSION,
    url: `http://${cfg.hostname}:${server.port}/v1`,
    upstream: cfg.upstreamOpenAI,
    upstreamFree: cfg.freeModels ? cfg.upstreamZen : null,
    freeModels: cfg.freeModels,
    authSource: info.source ?? null,
    authKind: info.kind ?? null,
    authExpiresAt: info.expiresAt ?? null,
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
