import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as piAi from "@mariozechner/pi-ai";
import type { Api, Model, OpenAICompletionsCompat } from "@mariozechner/pi-ai";
import type { StreamFn, ThinkingLevel } from "@mariozechner/pi-agent-core";
import { compact as compactSdk, getAgentDir } from "@mariozechner/pi-coding-agent";
import type {
  CompactionResult,
  ExtensionAPI,
  ExtensionContext,
  SessionBeforeCompactEvent,
} from "@mariozechner/pi-coding-agent";

interface ModelOptions {
  maxTokens?: number;
  contextWindow?: number;
  reasoning?: boolean;
  input?: Array<"text" | "image">;
  compat?: OpenAICompletionsCompat;
  /** Keep the session thinking level for compaction summaries (default: false, thinking is turned off). */
  compactionThinking?: boolean;
  /** Cap output tokens of compaction summaries; self-hosted servers otherwise generate up to the whole window. */
  compactionMaxTokens?: number;
}

/**
 * Pi's `compact()` as the running Pi declares it. The pinned peer types end the signature at
 * `thinkingLevel` (no `streamFn`, `env`, `retry`, `callbacks`, `sessionId`) and Pi does not export
 * `CompactionPreparation`, so `preparation` stays opaque and the entry point is cast once in `deps`.
 */
type CompactFn = (
  preparation: unknown,
  model: Model<Api>,
  apiKey: string | undefined,
  headers?: Record<string, string>,
  customInstructions?: string,
  signal?: AbortSignal,
  thinkingLevel?: ThinkingLevel,
  streamFn?: StreamFn,
  env?: Record<string, string>,
  retry?: unknown,
  callbacks?: unknown,
  sessionId?: string,
) => Promise<CompactionResult>;

/** `thinkingLevel` was added to the context after the pinned peer types. */
type CompactContext = ExtensionContext & { thinkingLevel?: ThinkingLevel };

/**
 * Pi entry points used by the compaction hook; replaceable in tests. Pi aliases these package
 * specifiers to its own running modules, so the calls execute Pi's compaction and streaming code.
 */
export const deps = {
  compact: compactSdk as unknown as CompactFn,
  streamSimple: (piAi as unknown as { streamSimple?: StreamFn }).streamSimple,
};

interface FetchTimeoutOptions {
  timeoutMs: number;
}

type ModelOptionsMap = {
  [pattern: string]: ModelOptions;
};

interface ServerConfig {
  url: string;
  optional?: boolean;
  disabled?: boolean;
  modelOptions?: ModelOptionsMap;
  fetchTimeout?: FetchTimeoutOptions;
}

interface Settings {
  "remote-providers"?: {
    providers: {
      [name: string]: ServerConfig;
    };
    modelOptions?: ModelOptionsMap;
  };
}

interface VLLMModelInfo {
  id: string;
  max_model_len?: number;
}

function parseSettings(): Settings | null {
  try {
    const content = readFileSync(join(getAgentDir(), "settings.json"), "utf-8");
    return JSON.parse(content) as Settings;
  } catch {
    return null;
  }
}

/**
 * API keys live outside version-controlled settings.json, in `<agent-dir>/model-fetcher-secrets.json`:
 * a JSON object mapping provider name to key. The file is read fresh on every load, so rotated keys
 * are picked up by `/reload-remote-providers` without a restart. A missing file means every provider
 * is unauthenticated; a malformed file is an error rather than a silent drop of credentials.
 */
const SECRETS_FILENAME = "model-fetcher-secrets.json";

function secretsPath(): string {
  return join(getAgentDir(), SECRETS_FILENAME);
}

function readSecrets(): Record<string, string> {
  let content: string;
  try {
    content = readFileSync(secretsPath(), "utf-8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return {};
    throw new Error(`Cannot read ${secretsPath()}: ${error instanceof Error ? error.message : String(error)}`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(content);
  } catch (error) {
    throw new Error(`Invalid JSON in ${secretsPath()}: ${error instanceof Error ? error.message : String(error)}`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`${SECRETS_FILENAME} must contain a JSON object of provider name to API key`);
  }
  const secrets: Record<string, string> = {};
  for (const [name, value] of Object.entries(parsed as Record<string, unknown>)) {
    if (typeof value !== "string" || value.length === 0) {
      throw new Error(`${SECRETS_FILENAME}: value for "${name}" must be a non-empty string`);
    }
    secrets[name] = value;
  }
  return secrets;
}

async function fetchVLLMModels(
  baseUrl: string,
  timeoutMs: number,
  apiKey?: string,
  signal?: AbortSignal,
): Promise<VLLMModelInfo[]> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };

  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }

  const response = await fetch(`${baseUrl}/models`, {
    headers,
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to fetch models: ${response.status} ${response.statusText}`,
    );
  }
  const body: unknown = await response.json();
  if (
    !body ||
    typeof body !== "object" ||
    !("data" in body) ||
    !Array.isArray(body.data) ||
    !body.data.every(
      (model: unknown) =>
        model !== null &&
        typeof model === "object" &&
        "id" in model &&
        typeof model.id === "string" &&
        model.id.length > 0,
    )
  ) {
    throw new Error("Invalid vLLM models response");
  }
  return body.data as VLLMModelInfo[];
}

function matchPatterns(
  modelId: string,
  patterns: ModelOptionsMap,
): ModelOptions[] {
  return Object.entries(patterns)
    .filter(([pattern]) => {
      if (pattern === modelId) {
        return true;
      }

      if (pattern.endsWith("*")) {
        const prefix = pattern.slice(0, -1);
        return modelId.startsWith(`${prefix}`);
      }

      return false;
    })
    .map(([, options]) => options);
}

function mergeOptions(
  base: ModelOptions,
  override: ModelOptions,
): ModelOptions {
  return {
    ...base,
    ...override,
    compat: { ...base.compat, ...override.compat },
  };
}

function normalizeBaseUrl(url: string): string {
  const parsed = new URL(url);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Provider URL must use HTTP or HTTPS");
  }
  const pathname = parsed.pathname.replace(/\/+$/, "");
  parsed.pathname = pathname.endsWith("/v1") ? pathname : `${pathname}/v1`;
  if (parsed.search || parsed.hash) {
    throw new Error("Provider URL must not contain a query or fragment");
  }
  return parsed.toString().replace(/\/$/, "");
}

export default async function (pi: ExtensionAPI) {
  const startupErrors: string[] = [];
  const registered = new Set<string>();
  // Per-provider registration state the compaction hook needs: the request key and the pattern
  // matched options of every discovered model.
  const providerState = new Map<string, { apiKey?: string; options: Map<string, ModelOptions> }>();
  let loadId = 0;

  async function loadProviders(
    settings: Settings | null,
    notifyError: (msg: string) => void,
  ): Promise<void> {
    const currentLoad = ++loadId;
    let secrets: Record<string, string>;
    try {
      secrets = readSecrets();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      for (const [, config] of Object.entries(settings?.["remote-providers"]?.providers ?? {})) {
        if (config && config.optional !== true && !config.disabled) {
          notifyError(message);
          break;
        }
      }
      return;
    }
    const providersConfig = settings?.["remote-providers"];
    if (!providersConfig?.providers || typeof providersConfig.providers !== "object") {
      for (const name of registered) {
        pi.unregisterProvider(name);
        providerState.delete(name);
      }
      registered.clear();
      notifyError("No providers configured in settings.json.");
      return;
    }

    const configured = providersConfig;
    const active = Object.entries(configured.providers).filter(
      ([, config]) => config && !config.disabled,
    );
    const names = new Set(active.map(([name]) => name));
    for (const name of registered) {
      if (!names.has(name)) {
        pi.unregisterProvider(name);
        providerState.delete(name);
        registered.delete(name);
      }
    }

    async function register(
      serverName: string,
      config: ServerConfig,
      optional: boolean,
    ): Promise<void> {
      try {
        if (!config.url) {
          throw new Error("URL not set");
        }
        const baseUrl = normalizeBaseUrl(config.url);
        const timeoutMs = config.fetchTimeout?.timeoutMs ?? (optional ? 500 : 1000);
        if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
          throw new Error("fetchTimeout.timeoutMs must be a positive number");
        }
        const apiKey = secrets[serverName];
        let modelData: VLLMModelInfo[];
        try {
          modelData = await fetchVLLMModels(baseUrl, timeoutMs, apiKey);
        } catch (error) {
          const status = error instanceof Error && /\b401\b|\b403\b/.test(error.message);
          if (status && !(serverName in secrets)) {
            throw new Error(`${error.message} and provider "${serverName}" is not in ${secretsPath()}`);
          }
          throw error;
        }
        if (currentLoad !== loadId) return;
        if (modelData.length === 0) {
          if (registered.delete(serverName)) {
            pi.unregisterProvider(serverName);
            providerState.delete(serverName);
          }
          return;
        }

        // Kept across refreshModels calls so the compaction hook sees options of late-discovered models.
        const resolvedOptions = providerState.get(serverName)?.options ?? new Map<string, ModelOptions>();
        resolvedOptions.clear();
        const toModels = (items: VLLMModelInfo[]): Model<Api>[] => items.map((m) => {
          const globalOptions = matchPatterns(
            m.id,
            configured.modelOptions ?? {},
          ).reduce(mergeOptions, {});
          const providerOptions = matchPatterns(
            m.id,
            config.modelOptions ?? {},
          ).reduce(mergeOptions, {});
          const finalOptions = mergeOptions(globalOptions, providerOptions);
          resolvedOptions.set(m.id, finalOptions);
          return {
            id: m.id,
            name: m.id,
            api: "openai-completions",
            provider: serverName,
            baseUrl,
            reasoning: finalOptions.reasoning ?? false,
            contextWindow: finalOptions.contextWindow ?? m.max_model_len ?? 128000,
            maxTokens: finalOptions.maxTokens ?? 16384,
            input: finalOptions.input ?? ["text"],
            compat: finalOptions.compat,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          };
        });

        // The currently installed Pi supports refreshModels; older peer types omit it.
        const provider = {
          baseUrl,
          apiKey: apiKey ?? "placeholder",
          api: "openai-completions" as const,
          models: toModels(modelData),
          refreshModels: async ({ signal }: { signal: AbortSignal }) =>
            toModels(await fetchVLLMModels(baseUrl, timeoutMs, apiKey, signal)),
        };
        pi.registerProvider(serverName, provider);
        providerState.set(serverName, { apiKey, options: resolvedOptions });
        registered.add(serverName);
      } catch (error) {
        if (currentLoad !== loadId) return;
        if (registered.delete(serverName)) {
          pi.unregisterProvider(serverName);
        }
        providerState.delete(serverName);
        if (!optional) {
          notifyError(
            `${serverName}: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      }
    }

    const required: Promise<void>[] = [];
    for (const [name, config] of active) {
      const task = register(name, config, config.optional === true);
      if (config.optional !== true) required.push(task);
    }
    await Promise.all(required);
  }

  await loadProviders(parseSettings(), (msg) => startupErrors.push(msg));

  pi.on("session_start", async (_event, ctx) => {
    if (startupErrors.length > 0) {
      ctx.ui.notify(
        `Remote model loading errors:\n${startupErrors.join("\n")}`,
        "error",
      );
      startupErrors.length = 0;
    }
  });

  // Self-hosted servers are slow enough that a thinking summary can run for ten minutes: Pi sends
  // the whole history with the session thinking level and no output cap. Summarize with Pi's own
  // compact(), but with thinking off and an optional output cap. Non-vLLM models keep Pi's path.
  pi.on("session_before_compact", async (event: SessionBeforeCompactEvent, ctx: ExtensionContext) => {
    const model = ctx.model;
    if (!model) return;
    const state = providerState.get(model.provider);
    if (!state) return;

    const options = state.options.get(model.id);
    const { thinkingLevel } = ctx as CompactContext;
    const thinkingIsOn =
      !!model.reasoning && thinkingLevel !== undefined && thinkingLevel !== "off";
    const maxTokens = options?.compactionMaxTokens;
    if (!thinkingIsOn && maxTokens === undefined) return; // Nothing to override.

    const summaryThinkingLevel: ThinkingLevel =
      options?.compactionThinking === true && thinkingLevel !== undefined ? thinkingLevel : "off";
    const streamFn: StreamFn | undefined = deps.streamSimple
      ? (streamModel, context, requestOptions) =>
          deps.streamSimple!(
            streamModel,
            context,
            maxTokens === undefined ? requestOptions : { ...requestOptions, maxTokens },
          )
      : undefined;

    try {
      const result = await deps.compact(
        event.preparation,
        model,
        state.apiKey,
        undefined,
        event.customInstructions,
        event.signal,
        summaryThinkingLevel,
        streamFn,
      );
      return { compaction: result };
    } catch (error) {
      if (!event.signal?.aborted) {
        ctx.ui.notify(
          `Compaction failed for ${model.provider}/${model.id}: ${error instanceof Error ? error.message : String(error)}`,
          "error",
        );
      }
      throw error;
    }
  });

  pi.registerCommand("reload-remote-providers", {
    description: "Reload remote vLLM providers without restart",
    handler: async (_args, ctx: ExtensionContext) => {
      await loadProviders(parseSettings(), (msg) => ctx.ui.notify(msg, "error"));
    },
  });
}
