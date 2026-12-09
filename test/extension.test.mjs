import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import extension, { deps } from "../src/index.ts";

const model = (id = "Qwen/model", max_model_len = 4096) => ({ id, max_model_len });
const response = (data) => new Response(JSON.stringify({ data }), { status: 200 });

async function setup(config, fetcher, secrets = {}) {
  const dir = mkdtempSync(join(tmpdir(), "pi-vllm-test-"));
  const previousDir = process.env.PI_CODING_AGENT_DIR;
  const previousFetch = globalThis.fetch;
  process.env.PI_CODING_AGENT_DIR = dir;
  globalThis.fetch = fetcher;
  const providers = new Map();
  const notifications = [];
  const commands = new Map();
  const handlers = new Map();
  const pi = {
    registerProvider: (name, value) => providers.set(name, value),
    unregisterProvider: (name) => providers.delete(name),
    registerCommand: (name, value) => commands.set(name, value),
    on: (name, fn) => handlers.set(name, fn),
  };
  const ctx = { ui: { notify: (message) => notifications.push(message) } };
  const writeSettings = (settings) => writeFileSync(join(dir, "settings.json"), JSON.stringify({ "remote-providers": settings }));
  const writeSecrets = (value) => writeFileSync(join(dir, "model-fetcher-secrets.json"), typeof value === "string" ? value : JSON.stringify(value));
  writeSettings(config);
  writeSecrets(secrets);
  await extension(pi);
  return {
    providers, notifications, writeSettings, writeSecrets,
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
  let rejectOptional;
  const t = await setup({ providers: {
    local: { url: "http://localhost:8000" },
    backup: { url: "http://backup:8000", optional: true },
  } }, async (url) => url.includes("backup") ? new Promise((_, reject) => { rejectOptional = reject; }) : response([model()]));
  try {
    assert.deepEqual([...t.providers.keys()], ["local"]);
    rejectOptional(new Error("unreachable"));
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
    pending.shift()(response([model()]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(t.providers.size, 1);
    t.writeSettings({ providers: { backup: { url: "http://backup:8000", optional: true, disabled: true } } });
    await t.reload();
    assert.equal(t.providers.size, 0);
    t.writeSettings({ providers: { backup: { url: "http://backup:8000", optional: true } } });
    await t.reload();
    t.writeSettings({ providers: {} });
    await t.reload();
    pending.shift()(response([model()]));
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
    assert.match(t.notifications.at(-1), /Invalid vLLM models response/);
  } finally { clearTimeout(keepAlive); t.cleanup(); }
});


test("refreshModels discovers replaced models without re-registering the provider", async () => {
  let data = [model("Qwen/first", 4096)];
  const t = await setup({ providers: { grace: { url: "http://localhost:8000" } } }, async () => response(data));
  try {
    const provider = t.providers.get("grace");
    const signal = new AbortController().signal;
    assert.deepEqual(provider.models.map((item) => item.id), ["Qwen/first"]);
    data = [model("Qwen/second", 8192)];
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
