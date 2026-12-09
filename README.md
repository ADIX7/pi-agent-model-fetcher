# Remote Model Provider Plugin

A pi agent plugin that connects to multiple self-hosted model servers — vLLM and LiteLLM proxies — queries the models each one serves, and dynamically registers them as providers using the OpenAI-compatible streaming API.

## Install

Requires Pi 0.73.1 or later:

```bash
pi install npm:@adix7/pi-vllm-model-fetcher
```

## Configuration

Add the following to your `~/.pi/agent/settings.json`:

```json
{
  "remote-providers": {
    "providers": {
      "local": {
        "url": "http://localhost:8000"
      },
      "remote-cluster": {
        "url": "https://vllm.company.com"
      },
      "grace": {
        "url": "http://192.168.0.100:4000"
      }
    }
  }
}
```

Servers that need a bearer token get their key from `~/.pi/agent/model-fetcher-secrets.json` (see [API Keys](#api-keys)); keys never go into `settings.json`.

### API Keys

API keys live in `~/.pi/agent/model-fetcher-secrets.json`, a JSON object mapping provider name to key:

```json
{
  "local": "your-api-key",
  "remote-cluster": "another-key"
}
```

- Keep the file out of version control and protect it (`chmod 600`).
- A provider absent from the file is fetched unauthenticated (fine for open vLLM servers).
- A malformed file is reported as an error instead of silently dropping credentials.
- The file is re-read on startup and on `/reload-remote-providers`, so rotated keys apply without a Pi restart.

### Supported Server Types

Both kinds of server are auto-detected per provider — there is no type to configure, and both are registered through the same OpenAI-compatible completions API:

| Server | Model list | Context window (`max_model_len`) |
| --- | --- | --- |
| **vLLM** | `GET {url}{path}/models` → `data[].id` | `data[].max_model_len` on the same row |
| **LiteLLM** | `GET {url}{path}/model/info` → `data[].model_name` | `data[].model_info.max_model_len` |

Discovery asks the richer endpoint first (`/model/info`), then the OpenAI-standard one (`/models`) if the probe 404s, is refused, times out, returns a malformed body, or lists nothing. So:

- A vLLM server costs one wasted request that 404s immediately.
- A LiteLLM proxy never gets its `/models` requested.
- `/models` stays the authority on which models exist: an empty or unusable `/model/info` listing falls back instead of silently registering nothing.
- Failures of the probe are never reported — they are the expected way to tell the two server types apart. Only the endpoint actually relied on can fail the provider.

Two LiteLLM details worth knowing:

- When the proxy serves one `model_name` from several deployments, `/model/info` lists it once per deployment and **the last row's `max_model_len` is used**, i.e. the deployment configured last.
- `/model/info` is a metadata route, so a key restricted to `llm_api_routes` (the "AI API" key type) can be refused with 403 and discovery falls back to `/models`, which usually advertises no window. If the plugin then warns about models without `max_model_len`, either use a Default key type or set `contextWindow` in `modelOptions`.

### Fields

- `remote-providers` (required): Object containing `providers` map and optional `modelOptions`
  - `providers` (required): Object with server names as keys
    - Each server config contains:
      - `url` (required): server URL; `path` is appended unless the URL already ends with it (trailing slashes are accepted)
      - `path` (optional): path the server's OpenAI-compatible endpoints live under, default `"/v1"` (so `http://host:8000` means `http://host:8000/v1`). Use `""` for a server mounted at the root. It applies to both discovery endpoints and to the chat requests Pi sends
      - `optional` (optional): If true, server errors won't block registration. Useful for non-critical providers.
      - `disabled` (optional): If true, the provider is completely skipped. Useful for temporarily disabling a provider without removing its configuration.
      - `modelOptions` (optional): Pattern-matched model options for this provider
      - `fetchTimeout.timeoutMs` (optional): Positive model-discovery timeout in milliseconds per request (default: 1000 required, 500 optional). Discovery takes at most this long when one endpoint answers; a stalled first request adds the 300 ms hedge before the second one starts, so the worst case is about `timeoutMs + 300`
  - `modelOptions` (optional): Global pattern-matched model options
- Server names become provider prefixes (e.g., `local/model-name`, `remote-cluster/model-name`)

### Model Options

Model options define model behavior. Available options:

- `maxTokens` (optional): Maximum tokens per generation (default: 16384)
- `contextWindow` (optional): Context window size in tokens (default: 128000)
- `reasoning` (optional): Whether model has reasoning capabilities (default: false)
- `input` (optional): Input modalities (default: `["text"]`)
- `compactionThinking` (optional): Keep the session thinking level when Pi summarizes the context for compaction (default: false, i.e. thinking is turned off for compaction only)
- `compactionMaxTokens` (optional): Cap the output tokens of a compaction summary (default: unset, server decides)

Options use pattern matching under `remote-providers.modelOptions` (global) or `remote-providers.providers.[name].modelOptions` (provider-specific):

- **Exact match**: `"meta-llama/Meta-Llama-3.1-8B-Instruct": { ... }`
- **Wildcard pattern**: `"Qwen/*": { ... }` matches any model starting with `Qwen/`
- Wildcard `*` must be at the end only

**Context Window Priority (lowest → highest):**
1. Hardcoded fallback (`128,000`) — reported in a startup warning naming the models that landed on it
2. `max_model_len` from the server (`data[].max_model_len` on vLLM, `data[].model_info.max_model_len` on LiteLLM)
3. Global `modelOptions` patterns
4. Provider `modelOptions` patterns

**Other options** (`maxTokens`, `reasoning`, `input`, `compactionThinking`, `compactionMaxTokens`) use pattern priority:
1. Hardcoded defaults
2. Global `modelOptions` patterns
3. Provider `modelOptions` patterns

Patterns match against model IDs reported by the server (no provider prefix).

### Compaction

Pi compacts automatically once the context exceeds `contextWindow - reserveTokens` (default
`reserveTokens` 16384). Because `contextWindow` comes from `max_model_len` unless you override it,
a server started with `--max-model-len 262144` only compacts above roughly 246,000 tokens, and the
summary request then carries about 225,000 tokens of conversation.

Self-hosted servers are slow enough that summarizing that with the session thinking level can take
ten minutes or more: Pi sends the summary request with the session thinking level and **no**
`max_tokens`, so a reasoning model can keep generating until the window is full. This plugin
therefore registers a `session_before_compact` handler for its own providers that calls Pi's own
`compact()` with `thinkingLevel: "off"`:

- Thinking stays available for normal turns; only summaries are generated without thinking.
- `compactionThinking: true` restores the session thinking level for summaries.
- `compactionMaxTokens` caps summary output, which bounds how long a compaction can take.
- Models from other providers, and compactions where nothing would change, are left to Pi untouched.

To compact earlier instead of summarizing a huge history, either lower the effective window
(`modelOptions`, which also caps outbound requests) or move only the trigger point with Pi's own
per-model override in `settings.json`:

```json
{
  "compaction": {
    "modelOverrides": {
      "grace/nvidia/Qwen3.8-Flash-Next-FP4-Local": { "reserveTokens": 131072 }
    }
  }
}
```

Recommended for thinking models:

```json
{
  "remote-providers": {
    "modelOptions": {
      "Qwen/*": { "compactionMaxTokens": 4096 }
    }
  }
}
```

### Global modelOptions Example

```json
{
  "remote-providers": {
    "modelOptions": {
      "meta-llama/Meta-Llama-3.1-8B-Instruct": {
        "reasoning": true,
        "contextWindow": 131072
      },
      "Qwen/*": {
        "maxTokens": 65536
      }
    }
  }
}
```

### Provider-Specific modelOptions Example

```json
{
  "remote-providers": {
    "providers": {
      "grace": {
        "url": "http://192.168.0.100:8000/v1",
        "modelOptions": {
          "meta-llama/Meta-Llama-3.1-8B-Instruct": {
            "reasoning": true,
            "contextWindow": 131072
          },
          "Qwen/*": {
            "reasoning": true,
            "compat": {
                "supportsDeveloperRole": false,
                "thinkingFormat": "qwen"
            }
          }
        }
      }
    }
  }
}
```

## Usage

1. Start your model servers (vLLM or a LiteLLM proxy in front of them)
2. Configure `settings.json` with all server endpoints
3. Restart pi agent or run `/reload-remote-providers`
4. Use `/model` to select from available providers

The plugin will:
- Fetch available models from each server (see [Supported Server Types](#supported-server-types))
- Register each server as a distinct provider
- On Pi 1.5+, support on-demand model discovery through `ctx.modelRegistry.refresh({ providers: ["grace"], force: true, allowNetwork: true, signal })`; useful when a server loads a new model while Pi is running
- Skip servers with no models
- Report errors for unreachable required servers; optional servers fail silently
- Warn about models that ended up on the hardcoded 128000 context window

## Example

```bash
# Start local vLLM
vllm serve meta-llama/Meta-Llama-3.1-8B-Instruct --port 8000

# In pi agent:
/model
# Select from: local/meta-llama/Meta-Llama-3.1-8B-Instruct
#              remote-cluster/other-model
```

### Optional Providers

Set `optional: true` for providers that shouldn't block startup if unavailable:

```json
{
  "remote-providers": {
    "providers": {
      "local": {
        "url": "http://localhost:8000"
      },
      "backup": {
        "url": "https://backup-vllm.example.com",
        "optional": true
      }
    }
  }
}
```

With `optional: true`, the backup provider will be skipped silently if unreachable, without showing error notifications.

### Disabled Providers

Set `disabled: true` to completely skip a provider without removing its configuration:

```json
{
  "remote-providers": {
    "providers": {
      "local": {
        "url": "http://localhost:8000"
      },
      "maintenance": {
        "url": "https://vllm.maintenance.example.com",
        "disabled": true
      }
    }
  }
}
```

Disabled providers are completely ignored during startup and reload. They do not appear in the UI and never generate errors.

## Reload Providers

You can reload remote providers without restarting the pi agent:

```bash
/reload-remote-providers
```

This command:
- Re-reads `settings.json`
- Re-fetches models from all configured servers
- Re-registers providers with updated models and removes deleted, disabled, empty, or failed providers
- Shows notifications for required-provider errors

Use this after:
- Adding/removing servers from `settings.json`
- Loading/unloading models on remote servers
- Updating API keys
- Changing modelOptions configurations

## Troubleshooting

- **Error: "No providers configured in settings.json."**: Add `remote-providers.providers` to `~/.pi/agent/settings.json`
- **Error: "Failed to register N server(s)"**: Check that unreachable servers are running and URLs are correct
- **No models listed**: Check that the server has loaded models and its URL is correct
- **Warning: "N model(s) without max_model_len, using 128000"**: Neither endpoint reported a context window, so compaction will trigger on the hardcoded default. Check the server actually advertises it — `curl -H "Authorization: Bearer $KEY" http://server:4000/model/info | grep -o 'max_model_len[^,]*'` (LiteLLM) or the same on `/v1/models` (vLLM). On LiteLLM this usually means the key is refused on the metadata route (see [Supported Server Types](#supported-server-types)); otherwise set `contextWindow` in `modelOptions`
- **Reload not working**: Ensure you're using Pi 0.73.1 or later
- **Stuck on "Auto-compacting..." / "Compacting context..." for minutes**: The summary request is being generated by the server, not hung. Confirm with `curl -s http://server:8000/metrics | grep generation_tokens_total` — if it climbs, the model is writing the summary. Thinking is turned off for compaction by this plugin; add `compactionMaxTokens` and/or compact earlier (see [Compaction](#compaction)). Pressing Esc cancels the summary and leaves the context untouched, so it retriggers on the next turn

## How It Works

1. During extension loading, reads `~/.pi/agent/settings.json`
2. Discovers required servers before startup (`/model/info`, falling back to `/models`); optional servers load in the background
3. Registers each server as a provider using Pi's OpenAI-compatible streaming API
4. Removes stale providers when reloading or when a server returns no models
5. Shows startup notifications for required-provider failures
6. Intercepts `session_before_compact` for its own providers to generate Pi's compaction summary without thinking and with an optional output cap

## License

MIT
