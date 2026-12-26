import os

import httpx
from langchain.chat_models import init_chat_model

PROVIDERS = ("ollama", "openrouter")
NUM_CTX = int(os.environ.get("HARNESS_NUM_CTX", 32768))  # Ollama context window, in tokens
FALLBACK = os.environ.get("HARNESS_FALLBACK", "ollama:gemma4:12b")


class FallbackModel:
    """Try the primary model; if a call fails, answer with the local fallback instead."""

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback

    def bind_tools(self, tools):
        return FallbackModel(self.primary.bind_tools(tools), self.fallback.bind_tools(tools))

    def with_structured_output(self, schema, **kwargs):
        return FallbackModel(
            self.primary.with_structured_output(schema, **kwargs),
            self.fallback.with_structured_output(schema, **kwargs),
        )

    async def ainvoke(self, messages):
        try:
            return await self.primary.ainvoke(messages)
        except Exception as e:
            print(f"\n(primary model failed: {type(e).__name__}; answering with {FALLBACK})", flush=True)
            return await self.fallback.ainvoke(messages)


def load_model(spec: str):
    """"provider:model" -> (model, context window, name in use). No known prefix means Ollama."""
    provider, _, name = spec.partition(":")
    if provider not in PROVIDERS:
        provider, name = "ollama", spec
    if provider == "ollama":
        return init_chat_model(name, model_provider="ollama", num_ctx=NUM_CTX), NUM_CTX, spec

    fallback = load_model(FALLBACK)
    try:
        window = openrouter_context(name)
        if not window:
            raise ValueError(f"{name} is not in OpenRouter's model list")
        primary = init_chat_model(name, model_provider="openrouter")
    except Exception as e:  # no key, unknown model, offline
        print(f"Can't use {spec} ({e}); falling back to {FALLBACK}.")
        return fallback
    return FallbackModel(primary, fallback[0]), window, spec


def openrouter_context(name: str) -> int:
    """Context window from OpenRouter's public model list; 0 if unknown."""
    models = httpx.get("https://openrouter.ai/api/v1/models", timeout=15).json()["data"]
    return next((m["context_length"] for m in models if m["id"] == name), 0)
