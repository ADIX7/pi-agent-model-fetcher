import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Api, Model, OpenAICompletionsCompat } from "@mariozechner/pi-ai";
import { getAgentDir } from "@mariozechner/pi-coding-agent";
import type {
  ExtensionAPI,
  ExtensionContext,
} from "@mariozechner/pi-coding-agent";

interface ModelOptions {
  maxTokens?: number;
  contextWindow?: number;
  reasoning?: boolean;
  input?: Array<"text" | "image">;
  compat?: OpenAICompletionsCompat;
}

interface FetchTimeoutOptions {
  timeoutMs: number;
}

type ModelOptionsMap = {
  [pattern: string]: ModelOptions;
};

interface ServerConfig {
  url: string;
  apiKey?: string;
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

function resolveApiKey(key?: string): string | undefined {
  return key ? process.env[key] || key : undefined;
}

export default async function (pi: ExtensionAPI) {
  const startupErrors: string[] = [];
  const registered = new Set<string>();
  let loadId = 0;

  async function loadProviders(
    settings: Settings | null,
    notifyError: (msg: string) => void,
  ): Promise<void> {
    const currentLoad = ++loadId;
    const providersConfig = settings?.["remote-providers"];
    if (!providersConfig?.providers || typeof providersConfig.providers !== "object") {
      for (const name of registered) {
        pi.unregisterProvider(name);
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
        const apiKey = resolveApiKey(config.apiKey);
        const modelData = await fetchVLLMModels(baseUrl, timeoutMs, apiKey);
        if (currentLoad !== loadId) return;
        if (modelData.length === 0) {
          if (registered.delete(serverName)) {
            pi.unregisterProvider(serverName);
          }
          return;
        }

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
        registered.add(serverName);
      } catch (error) {
        if (currentLoad !== loadId) return;
        if (registered.delete(serverName)) {
          pi.unregisterProvider(serverName);
        }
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

  pi.registerCommand("reload-remote-providers", {
    description: "Reload remote vLLM providers without restart",
    handler: async (_args, ctx: ExtensionContext) => {
      await loadProviders(parseSettings(), (msg) => ctx.ui.notify(msg, "error"));
    },
  });
}
