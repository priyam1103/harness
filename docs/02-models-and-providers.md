# 02 — Models and providers

**Code:** [`src/harness/models.py`](../src/harness/models.py), [`src/harness/main.py`](../src/harness/main.py)

## Context

Started on local Ollama models. To compare the harness across models, it needed hosted models too — without coupling the runtime to any one provider.

## Decisions

### Ollama first, chosen model by tool support
- `llama3:latest` was the first default, but it has **no tool support** in Ollama (`ollama show` lists only "completion"), so the default moved to `gemma4:12b` (tools + thinking). `llama3.2:1b` also supports tools but is far less reliable.
- **Ollama's default context window is 4,096 tokens** regardless of the model's real limit (262,144 for gemma4). Discovered via the context meter; `num_ctx` is now set explicitly (`HARNESS_NUM_CTX`, default 32,768).

### One setting, `provider:model`, via `init_chat_model`
`HARNESS_MODEL=ollama:gemma4:12b` or `openrouter:<id>`; no prefix means Ollama. LangChain's `init_chat_model` builds the right class (`ChatOllama`, `ChatOpenRouter` from the official `langchain-openrouter` package).

- **Why OpenRouter:** one key, hundreds of models, including free ones (`:free` ids). Free accounts get ~50 requests/day.
- **Startup only:** switching mid-chat (`/model`) was discussed and deferred.

### Provider knowledge lives in one file (ports and adapters)
The runtime uses only `bind_tools`, `ainvoke`, `with_structured_output` and standard message fields (`tool_calls`, `usage_metadata`). `models.py` is the only place that knows about providers.

- **Rejected — our own model interface instead of LangChain's `BaseChatModel`:** LangChain *is* the adapter layer for dozens of providers; replacing it would mean rebuilding tool-call formats and streaming for every provider.

### Local fallback
`FallbackModel` wraps an OpenRouter model with `HARNESS_FALLBACK` (default `ollama:gemma4:12b`):
- Can't start (no key, unknown id, offline) → runs on the fallback with a message.
- A single call fails (429, auth, outage) → that call is answered by the fallback; the next call tries OpenRouter again.
- Also wraps `bind_tools` and `with_structured_output`, so the rest of Harness can't tell.
- **The fallback must be an `ollama:` model** — an OpenRouter fallback would build its own fallback recursively.

### Context window from the provider
For OpenRouter, the window comes from OpenRouter's public model list (`context_length`); for Ollama, from `num_ctx`.

## Optimisations done

- Runtime fully provider-agnostic; adding a provider touches only `models.py`.
- Automatic local fallback keeps sessions working through rate limits and outages (seen live: busy free models returned 429 and Ollama answered).
- Correct context window per model for the meter.

## Known limitations (coupling that still leaks)

- **Cost** reads OpenRouter's `response_metadata["cost"]`; direct Anthropic/OpenAI would show `$0`.
- `usage_line` reads Ollama's `prompt_eval_duration`.
- Model quirks patched inside tools: `ask_user` accepts a dict for `options` because gemma sends that shape.
- Capabilities (tool calling, structured output) aren't checked up front; failures show up as fallbacks.
- When the fallback answers, the meter still shows the primary model's window, and the log doesn't mark which model answered (the `[request: model …]` line does).
- `HARNESS_FALLBACK` accepts only one model.

## Future work

- A `ModelInfo` beside each model: `context_window`, `supports_tools`, `supports_structured_output`, and `cost_of(message)` — so the runtime asks the model's info instead of reading provider fields.
- Capability checks at startup ("this model can't call tools").
- A comma-separated fallback chain with a rule that fallbacks never get fallbacks.
- `/model` switching mid-session.
- Direct providers (Anthropic, OpenAI) as new prefixes.
- Validate `HARNESS_MODE` and other settings at startup (a typo like `signle` silently ran single mode).
