"""OpenAI-compatible LLM clients for local Ollama and optional APIs."""

from __future__ import annotations

import abc
import os
import time
from typing import Optional

import openai


class LLMClient(abc.ABC):
    """Abstract base class for text completions."""

    model: str

    @abc.abstractmethod
    def complete(self, prompt: str) -> str:
        """Send a prompt to the model and return stripped response text."""


_MAX_RETRIES = 3
_BACKOFF_SECONDS = [10, 20, 40]


def _call_with_retry(
    client: openai.OpenAI,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Call a chat-completions endpoint with light retry support."""
    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content
            return (content or "").strip()
        except openai.RateLimitError as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                wait = _BACKOFF_SECONDS[attempt]
                print(f"  [rate-limit] retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise last_exc  # pragma: no cover


class GroqClient(LLMClient):
    """Groq OpenAI-compatible client, kept for optional experiments."""

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = openai.OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ["GROQ_API_KEY"],
            timeout=300,
        )

    def complete(self, prompt: str) -> str:
        result = _call_with_retry(
            self._client, self.model, prompt, self.temperature, self.max_tokens
        )
        time.sleep(2)
        return result


class OllamaClient(LLMClient):
    """Local Ollama client using Ollama's OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = openai.OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            timeout=300,
        )

    def complete(self, prompt: str) -> str:
        return _call_with_retry(
            self._client, self.model, prompt, self.temperature, self.max_tokens
        )


class CerebrasClient(LLMClient):
    """Cerebras OpenAI-compatible client, kept for optional experiments."""

    def __init__(
        self,
        model: str = "qwen-3-235b-a22b-instruct-2507",
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = openai.OpenAI(
            base_url="https://api.cerebras.ai/v1",
            api_key=os.environ["CEREBRAS_API_KEY"],
            timeout=300,
        )

    def complete(self, prompt: str) -> str:
        return _call_with_retry(
            self._client, self.model, prompt, self.temperature, self.max_tokens
        )
