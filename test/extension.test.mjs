import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import extension, { deps } from "../src/index.ts";

const model = (id = "Qwen/model", max_model_len = 4096) => ({ id, max_model_len });
// Valid for both parsers, so one fake body can answer either endpoint with the same window.
const bothModel = (id, max_model_len) => ({
  id,
  max_model_len,
  model_name: id,
  model_info: { id: `info-${id}`, db_model: true, max_model_len },
});
// One /model/info row, as LiteLLM serves it: the callable name plus its configured window.
const litellmRow = (model_name, max_model_len) => ({
  model_name,
  litellm_params: { api_base: "http://backend:8000/v1", model: `hosted_vllm/${model_name}` },
  model_info: {
    id: `info-${model_name}`,
    db_model: true,
    ...(max_model_len === undefined ? {} : { max_model_len }),
  },
});
const response = (data) => new Response(JSON.stringify({ data }), { status: 200 });

/** Reply for a request that must stall until its timeout/abort signal fires, as a hung server does. */
const HANGS = Symbol("hangs");

/**
 * Fake server replying per endpoint suffix ("/model/info", "/models"), recording every call.
 * A reply is a Response (re-served per call, since a body can only be read once), `HANGS`, or a
 * factory called with the request's url and options.
 */
function fakeServer(routes) {
  const calls = [];
  const fetcher = async (url, options) => {
    calls.push({ url, options });
    for (const [suffix, reply] of Object.entries(routes)) {
      if (!url.endsWith(suffix)) continue;
      const served = typeof reply === "function" ? reply(url, options) : reply;
      if (served === HANGS) {
        const { signal } = options;
        return new Promise((_, reject) =>
          signal.addEventListener("abort", () => reject(signal.reason), { once: true }),
        );
      }
      return served instanceof Response ? served.clone() : served;
    }
    throw new Error(`unexpected request: ${url}`);
  };
  return Object.assign(fetcher, { calls, urls: () => calls.map((call) => call.url) });
}

/** Let background (optional) provider registration, which does not block startup, finish. */
const tick = () => new Promise((resolve) => setImmediate(resolve));

async function setup(config, fetcher, secrets = {}) {
  const dir = mkdtempSync(join(tmpdir(), "pi-vllm-test-"));
  const previousDir = process.env.PI_CODING_AGENT_DIR;
  const previousFetch = globalThis.fetch;
  process.env.PI_CODING_AGENT_DIR = dir;
  globalThis.fetch = fetcher;
  const providers = new Map();
  const notifications = [];
  const warnings = [];
  const commands = new Map();
  const handlers = new Map();
  const pi = {
    registerProvider: (name, value) => providers.set(name, value),
    unregisterProvider: (name) => providers.delete(name),
    registerCommand: (name, value) => commands.set(name, value),
    on: (name, fn) => handlers.set(name, fn),
  };
  const ctx = { ui: { notify: (message, severity) => { notifications.push(message); if (severity === "warning") warnings.push(message); } } };
  const writeSettings = (settings) => writeFileSync(join(dir, "settings.json"), JSON.stringify({ "remote-providers": settings }));
  const writeSecrets = (value) => writeFileSync(join(dir, "model-fetcher-secrets.json"), typeof value === "string" ? value : JSON.stringify(value));
  writeSettings(config);
  writeSecrets(secrets);
  await extension(pi);
  return {
    providers, notifications, warnings, writeSettings, writeSecrets,
    startup: () => handlers.get("session_start")({}, ctx),
    reload: () => commands.get("reload-remote-providers").handler("", ctx),
    compact: (event, hookCtx) => handlers.get("session_before_compact")?.(event, hookCtx),
    hasCompactHook: () => handlers.has("session_before_compact"),
    cleanup: () => {
      globalThis.fetch = previousFetch;
      if (previousDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = previousDir;
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("normalizes URL, authenticates discovery from the secrets file, and uses configured context window", async () => {
  let requested;
  const t = await setup({
    modelOptions: { "Qwen/*": { contextWindow: 8192 } },
    providers: { local: { url: "http://localhost:8000/", modelOptions: { "Qwen/model": { contextWindow: 16384 } } } },
  }, async (url, options) => {
    requested = { url, options };
    return response([model()]);
  }, { local: "secret" });
  try {
    assert.equal(requested.url, "http://localhost:8000/v1/models");
    assert.equal(requested.options.headers.Authorization, "Bearer secret");
    assert.equal(t.providers.get("local").baseUrl, "http://localhost:8000/v1");
    assert.equal(t.providers.get("local").models[0].contextWindow, 16384);
    assert.equal(t.providers.get("local").apiKey, "secret");
    assert.equal(t.providers.get("local").streamSimple, undefined); // use Pi's per-provider auth, not a global API override
  } finally { t.cleanup(); }
});

test("server context window used without override; providers absent from the secrets file fetch unauthenticated", async () => {
  let auth;
  const t = await setup({ providers: { local: { url: "http://localhost:8000/v1/" } } }, async (_, options) => {
    auth = options.headers.Authorization;
    return response([model()]);
  });
  try {
    assert.equal(auth, undefined);
    assert.equal(t.providers.get("local").baseUrl, "http://localhost:8000/v1");
    assert.equal(t.providers.get("local").models[0].contextWindow, 4096);
    assert.equal(t.providers.get("local").apiKey, "placeholder");
  } finally { t.cleanup(); }
});

test("a 401 for a provider missing from the secrets file names the secrets file", async () => {
  const t = await setup({ providers: { local: { url: "http://localhost:8000" } } }, async () => new Response("", { status: 401 }));
  try {
    await t.startup();
    assert.match(t.notifications.at(-1), /401.*model-fetcher-secrets\.json/);
  } finally { t.cleanup(); }
});

test("malformed secrets file fails loudly instead of dropping credentials", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pi-vllm-test-"));
  const previousDir = process.env.PI_CODING_AGENT_DIR;
  const previousFetch = globalThis.fetch;
  process.env.PI_CODING_AGENT_DIR = dir;
  globalThis.fetch = async () => response([model()]);
  try {
    writeFileSync(join(dir, "settings.json"), JSON.stringify({ "remote-providers": { providers: { local: { url: "http://localhost:8000" } } } }));
    writeFileSync(join(dir, "model-fetcher-secrets.json"), "{not json");
    const providers = new Map();
    const notifications = [];
    const pi = { registerProvider: (n, v) => providers.set(n, v), unregisterProvider: (n) => providers.delete(n), registerCommand: () => {}, on: (name, fn) => handlers.set(name, fn) };
    const handlers = new Map();
    await extension(pi);
    await handlers.get("session_start")({}, { ui: { notify: (m) => notifications.push(m) } });
    assert.equal(providers.size, 0);
    assert.match(notifications.at(-1), /Invalid JSON in .*model-fetcher-secrets\.json/);
  } finally {
    globalThis.fetch = previousFetch;
    if (previousDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previousDir;
    rmSync(dir, { recursive: true, force: true });
  }
});

test("reload picks up a rotated key from the secrets file", async () => {
  const t = await setup({ providers: { local: { url: "http://localhost:8000" } } }, async () => response([model()]), { local: "old-key" });
  try {
    assert.equal(t.providers.get("local").apiKey, "old-key");
    t.writeSecrets({ local: "new-key" });
    await t.reload();
    assert.equal(t.providers.get("local").apiKey, "new-key");
  } finally { t.cleanup(); }
});

test("optional servers do not block startup or emit errors", async () => {
  const pendingRejects = [];
  const t = await setup({ providers: {
    local: { url: "http://localhost:8000" },
    backup: { url: "http://backup:8000", optional: true },
  } }, async (url) => url.includes("backup") ? new Promise((_, reject) => { pendingRejects.push(reject); }) : response([model()]));
  try {
    assert.deepEqual([...t.providers.keys()], ["local"]);
    const failure = new Error("unreachable");
    for (const reject of pendingRejects) reject(failure);
    await new Promise((resolve) => setImmediate(resolve));
    await t.startup();
    assert.deepEqual(t.notifications, []);
  } finally { t.cleanup(); }
});

test("optional discovery registers later, but stale results cannot undo a reload", async () => {
  const pending = [];
  const t = await setup({ providers: { backup: { url: "http://backup:8000", optional: true } } },
    async () => new Promise((resolve) => pending.push(resolve)));
  try {
    assert.equal(t.providers.size, 0);
    pending.shift()(response([bothModel("Qwen/first", 4096)]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(t.providers.size, 1);
    t.writeSettings({ providers: { backup: { url: "http://backup:8000", optional: true, disabled: true } } });
    await t.reload();
    assert.equal(t.providers.size, 0);
    t.writeSettings({ providers: { backup: { url: "http://backup:8000", optional: true } } });
    await t.reload();
    t.writeSettings({ providers: {} });
    await t.reload();
    pending.shift()(response([bothModel("Qwen/first", 4096)]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(t.providers.size, 0);
  } finally { t.cleanup(); }
});

test("reload updates and removes providers, including empty and failed servers", async () => {
  let data = [model()];
  const t = await setup({ providers: { local: { url: "http://localhost:8000" }, old: { url: "http://old:8000" } } }, async (url) => {
    if (url.includes("localhost") && data === null) throw new Error("offline");
    return response(url.includes("localhost") ? data : [model("old-model")]);
  });
  try {
    assert.equal(t.providers.size, 2);
    t.writeSettings({ providers: { local: { url: "http://localhost:8000" } } });
    await t.reload();
    assert.deepEqual([...t.providers.keys()], ["local"]);
    data = [];
    await t.reload();
    assert.equal(t.providers.size, 0);
    data = [model()];
    await t.reload();
    assert.equal(t.providers.size, 1);
    data = null;
    await t.reload();
    assert.equal(t.providers.size, 0);
    assert.match(t.notifications.at(-1), /local: offline/);
    t.writeSettings({ providers: { local: { url: "http://localhost:8000", disabled: true } } });
    await t.reload();
    assert.equal(t.providers.size, 0);
  } finally { t.cleanup(); }
});

test("rejects malformed responses and enforces timeout while reading body", async () => {
  // AbortSignal.timeout uses an unref'd timer; keep the test process alive.
  const keepAlive = setTimeout(() => {}, 100);
  const t = await setup({ providers: { local: { url: "http://localhost:8000", fetchTimeout: { timeoutMs: 20 } } } }, async (_, { signal }) => {
    return new Response(new ReadableStream({ start(controller) {
      signal.addEventListener("abort", () => controller.error(signal.reason), { once: true });
    } }), { status: 200 });
  });
  try {
    assert.equal(t.providers.size, 0);
    await t.startup();
    assert.match(t.notifications.at(-1), /local:/);
    globalThis.fetch = async () => response({ id: "invalid" });
    await t.reload();
    assert.match(t.notifications.at(-1), /Invalid models response/);
  } finally { clearTimeout(keepAlive); t.cleanup(); }
});

test("litellm server: the window comes from /model/info and /v1/models is never requested", async () => {
  const fetcher = fakeServer({
    "/model/info": response([litellmRow("nvidia/Qwen3.8-Flash-Next-FP4-Local", 262144)]),
    "/models": () => { throw new Error("/models must not be fetched when /model/info answers"); },
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher, { grace: "sk-grace" });
  try {
    const provider = t.providers.get("grace");
    assert.deepEqual(provider.models.map((m) => m.id), ["nvidia/Qwen3.8-Flash-Next-FP4-Local"]);
    assert.equal(provider.models[0].contextWindow, 262144);
    assert.equal(provider.baseUrl, "http://grace:4000/v1");
    assert.deepEqual(fetcher.urls(), ["http://grace:4000/v1/model/info"]);
    assert.equal(fetcher.calls[0].options.headers.Authorization, "Bearer sk-grace");
  } finally { t.cleanup(); }
});

test("vLLM server: /model/info 404s and discovery falls back to /v1/models", async () => {
  const fetcher = fakeServer({
    "/model/info": new Response("Not Found", { status: 404 }),
    "/models": response([model("Qwen/grace2", 32768)]),
  });
  const t = await setup({ providers: { grace2: { url: "http://grace2:8000" } } }, fetcher);
  try {
    assert.equal(t.providers.get("grace2").models[0].contextWindow, 32768);
    assert.deepEqual(fetcher.urls(), ["http://grace2:8000/v1/model/info", "http://grace2:8000/v1/models"]);
    assert.deepEqual(t.notifications, []);
  } finally { t.cleanup(); }
});

test("a LiteLLM key refused on /model/info falls back without blaming the secrets file", async () => {
  const fetcher = fakeServer({
    "/model/info": new Response('{"detail":"Virtual key is not allowed to call this route"}', { status: 403, statusText: "Forbidden" }),
    "/models": response([model("Qwen/grace")]),
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher);
  try {
    assert.equal(t.providers.get("grace").models[0].id, "Qwen/grace");
    assert.deepEqual(t.notifications, []);
  } finally { t.cleanup(); }
});

test("an empty /model/info listing is not taken as the model list", async () => {
  const fetcher = fakeServer({
    "/model/info": response([]),
    "/models": response([model("Qwen/grace", 8192)]),
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher);
  try {
    assert.deepEqual(t.providers.get("grace").models.map((m) => m.id), ["Qwen/grace"]);
    assert.equal(t.providers.get("grace").models[0].contextWindow, 8192);
    assert.equal(fetcher.urls().length, 2);
  } finally { t.cleanup(); }
});

test("the last deployment of a model_name wins the context window", async () => {
  const build = (first, second) => response([
    litellmRow("nvidia/Qwen", first),
    litellmRow("nvidia/Qwen", second),
  ]);
  for (const [first, second] of [[8192, 262144], [262144, 8192]]) {
    const fetcher = fakeServer({ "/model/info": build(first, second) });
    const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher);
    try {
      const models = t.providers.get("grace").models;
      assert.deepEqual(models.map((m) => m.id), ["nvidia/Qwen"]); // one model, not one per deployment
      assert.equal(models[0].contextWindow, second);
    } finally { t.cleanup(); }
  }
});

test("models with no window anywhere are reported once, unless modelOptions sets it", async () => {
  const fetcher = fakeServer({
    "/model/info": response([litellmRow("Qwen/sized", 4096), litellmRow("Qwen/unsized"), litellmRow("Qwen/also-unsized")]),
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher);
  try {
    await t.startup();
    assert.equal(t.warnings.length, 1);
    assert.match(t.warnings[0], /grace: 2 model\(s\) without max_model_len, using 128000: Qwen\/unsized, Qwen\/also-unsized/);
    assert.equal(t.providers.get("grace").models[1].contextWindow, 128000);

    t.writeSettings({ providers: { grace: { url: "http://grace:4000", modelOptions: { "Qwen/*": { contextWindow: 65536 } } } } });
    await t.reload();
    assert.equal(t.providers.get("grace").models[1].contextWindow, 65536);
    assert.equal(t.warnings.length, 1); // nothing fell back to the default, so nothing to say
  } finally { t.cleanup(); }
});

test("an optional server stays silent about missing windows", async () => {
  const fetcher = fakeServer({ "/model/info": response([litellmRow("Qwen/unsized")]) });
  const t = await setup({ providers: { grace: { url: "http://grace:4000", optional: true } } }, fetcher);
  try {
    await tick();
    await t.startup();
    assert.equal(t.providers.size, 1);
    assert.deepEqual(t.warnings, []);
  } finally { t.cleanup(); }
});

test("a stalled probe is hedged at 300ms and still awaited before returning", async () => {
  let probeHangs = false;
  const fallbackRequests = [];
  const fetcher = fakeServer({
    "/model/info": () => probeHangs ? HANGS : response([litellmRow("Qwen/grace", 262144)]),
    "/models": () => { fallbackRequests.push(Date.now()); return response([model("Qwen/grace", 16384)]); },
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000", fetchTimeout: { timeoutMs: 400 } } } }, fetcher);
  try {
    assert.equal(t.providers.get("grace").models[0].contextWindow, 262144);
    assert.deepEqual(fallbackRequests, []); // a probe that answers needs no fallback, and no waiting

    probeHangs = true;
    const from = Date.now();
    const updated = await t.providers.get("grace").refreshModels({ signal: new AbortController().signal });
    const elapsed = Date.now() - from;
    assert.equal(fallbackRequests.length, 1);
    assert.ok(fallbackRequests[0] - from >= 300, `fallback requested after ${fallbackRequests[0] - from}ms, expected the 300ms hedge`);
    assert.ok(elapsed >= 390, `discovery returned after ${elapsed}ms, expected to await the stalled probe`);
    assert.equal(updated[0].contextWindow, 16384);
  } finally { t.cleanup(); }
});

test("a probe that answers after the hedge still wins the model list", async () => {
  const fetcher = fakeServer({
    "/model/info": () => new Promise((resolve) => setTimeout(() => resolve(response([litellmRow("Qwen/grace", 262144)])), 350)),
    "/models": response([model("Qwen/grace", 1024)]),
  });
  const t = await setup({ providers: { grace: { url: "http://grace:4000" } } }, fetcher);
  try {
    assert.equal(t.providers.get("grace").models[0].contextWindow, 262144);
    assert.equal(fetcher.urls().length, 2); // both were in flight
  } finally { t.cleanup(); }
});

test("path selects the endpoint prefix, with no doubled /v1 and no traversal", async () => {
  const serve = () => fakeServer({
    "/model/info": response([litellmRow("Qwen/x", 4096)]),
    "/models": response([model("Qwen/x", 4096)]),
  });

  const root = serve();
  const tRoot = await setup({ providers: { gw: { url: "http://host:4000/", path: "" } } }, root);
  try {
    assert.deepEqual(root.urls(), ["http://host:4000/model/info"]);
    assert.equal(tRoot.providers.get("gw").baseUrl, "http://host:4000");
  } finally { tRoot.cleanup(); }

  const already = serve();
  const tAlready = await setup({ providers: { gw: { url: "http://host:8000/v1" } } }, already);
  try {
    assert.deepEqual(already.urls(), ["http://host:8000/v1/model/info"]); // not /v1/v1
    assert.equal(tAlready.providers.get("gw").baseUrl, "http://host:8000/v1");
  } finally { tAlready.cleanup(); }

  const custom = serve();
  const tCustom = await setup({ providers: { gw: { url: "https://host/gateway", path: "api/openai" } } }, custom);
  try {
    assert.deepEqual(custom.urls(), ["https://host/gateway/api/openai/model/info"]);
    assert.equal(tCustom.providers.get("gw").baseUrl, "https://host/gateway/api/openai");
  } finally { tCustom.cleanup(); }

  const bad = serve();
  const tBad = await setup({ providers: { gw: { url: "http://host:4000", path: "../admin" } } }, bad);
  try {
    await tBad.startup();
    assert.equal(tBad.providers.size, 0);
    assert.match(tBad.notifications.at(-1), /gw: Provider path must be a plain path/);
  } finally { tBad.cleanup(); }
});


test("refreshModels discovers replaced models without re-registering the provider", async () => {
  let data = [bothModel("Qwen/first", 4096)];
  const t = await setup({ providers: { grace: { url: "http://localhost:8000" } } }, async () => response(data));
  try {
    const provider = t.providers.get("grace");
    const signal = new AbortController().signal;
    assert.deepEqual(provider.models.map((item) => item.id), ["Qwen/first"]);
    data = [bothModel("Qwen/second", 8192)];
    const updated = await provider.refreshModels({ signal });
    assert.deepEqual(updated.map((item) => item.id), ["Qwen/second"]);
    assert.equal(updated[0].contextWindow, 8192);
    data = [];
    assert.deepEqual(await provider.refreshModels({ signal }), []);
  } finally { t.cleanup(); }
});

function stubSdk(stubs) {
  const previous = { compact: deps.compact, streamSimple: deps.streamSimple };
  Object.assign(deps, stubs);
  return () => Object.assign(deps, previous);
}

const compactEvent = () => ({
  preparation: { firstKeptEntryId: "entry-1" },
  customInstructions: "focus on tests",
  signal: new AbortController().signal,
});
const compactCtx = (provider, id = "Qwen/model", thinkingLevel = "medium", notify = () => {}) => ({
  model: { provider, id, reasoning: true },
  thinkingLevel,
  ui: { notify },
});

test("compaction of fetched models summarizes without thinking, using the provider key", async () => {
  let args;
  const restore = stubSdk({
    compact: async (...callArgs) => { args = callArgs; return { summary: "s", firstKeptEntryId: "entry-1", tokensBefore: 10 }; },
    streamSimple: (model, context, options) => ({ model, context, options }),
  });
  const t = await setup({ providers: { local: { url: "http://localhost:8000" } } }, async () => response([model()]), { local: "secret" });
  try {
    const event = compactEvent();
    const result = await t.compact(event, compactCtx("local"));
    assert.equal(args[0], event.preparation);
    assert.equal(args[1].id, "Qwen/model");
    assert.equal(args[2], "secret"); // provider API key from the secrets file
    assert.equal(args[4], "focus on tests");
    assert.equal(args[5], event.signal);
    assert.equal(args[6], "off"); // thinking is forced off for summaries
    assert.equal(typeof args[7], "function"); // streaming summarization keeps the request alive
    assert.deepEqual(result, { compaction: { summary: "s", firstKeptEntryId: "entry-1", tokensBefore: 10 } });
  } finally { restore(); t.cleanup(); }
});

test("compactionMaxTokens caps the summary request, compactionThinking keeps the level", async () => {
  const calls = [];
  const restore = stubSdk({
    compact: async (preparation, model, apiKey, headers, ci, signal, thinkingLevel, streamFn) => {
      calls.push(thinkingLevel);
      if (streamFn) streamFn(model, { messages: [] }, { temperature: 1 });
      return { summary: "s", firstKeptEntryId: "entry-1", tokensBefore: 1 };
    },
    streamSimple: (model, context, options) => calls.push(options),
  });
  const t = await setup({
    providers: { local: { url: "http://localhost:8000", modelOptions: { "Qwen/model": { compactionMaxTokens: 4096 } } } },
  }, async () => response([model()]));
  try {
    await t.compact(compactEvent(), compactCtx("local"));
    assert.deepEqual(calls, ["off", { temperature: 1, maxTokens: 4096 }]);

    t.writeSettings({ providers: { local: { url: "http://localhost:8000", modelOptions: { "Qwen/*": { compactionThinking: true } } } } });
    await t.reload();
    calls.length = 0;
    await t.compact(compactEvent(), compactCtx("local"));
    // Thinking kept, no cap configured; the stream wrapper still forwards the request options.
    assert.deepEqual(calls, ["medium", { temperature: 1 }]);
  } finally { restore(); t.cleanup(); }
});

test("compaction hook leaves Pi alone for other providers and already-thinking-free runs", async () => {
  let called = 0;
  const restore = stubSdk({ compact: async () => { called += 1; return {}; }, streamSimple: () => ({}) });
  const t = await setup({ providers: { local: { url: "http://localhost:8000" } } }, async () => response([model()]));
  try {
    assert.equal(t.hasCompactHook(), true);
    assert.equal(await t.compact(compactEvent(), compactCtx("github-copilot", "gpt-6.2-sol")), undefined);
    assert.equal(called, 0);
    // Thinking is already off and no output cap is set: Pi's own summarization stays in charge.
    assert.equal(await t.compact(compactEvent(), compactCtx("local", "Qwen/model", "off")), undefined);
    assert.equal(called, 0);
  } finally { restore(); t.cleanup(); }
});

test("compaction failures are reported and rethrown, aborts stay silent", async () => {
  const restore = stubSdk({ compact: async () => { throw new Error("Summarization hit the token cap"); }, streamSimple: () => ({}) });
  const notifications = [];
  const notify = (message) => notifications.push(message);
  const t = await setup({ providers: { local: { url: "http://localhost:8000" } } }, async () => response([model()]));
  try {
    await assert.rejects(() => t.compact(compactEvent(), compactCtx("local", "Qwen/model", "medium", notify)), /token cap/);
    assert.match(notifications.at(-1), /local\/Qwen\/model: Summarization hit the token cap/);

    const aborted = new AbortController();
    aborted.abort();
    await assert.rejects(() => t.compact({ ...compactEvent(), signal: aborted.signal }, compactCtx("local", "Qwen/model", "medium", notify)), /token cap/);
    assert.equal(notifications.length, 1); // aborts are Pi's normal cancel path, not an error
  } finally { restore(); t.cleanup(); }
});
