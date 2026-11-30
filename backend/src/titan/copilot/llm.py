"""Talking to a language model, and nothing else.

The scientific backend does not depend on a provider. This module is the whole
of what a provider has to be: something that takes a system prompt, a
conversation and a set of tool declarations, and returns text and/or tool
calls. Two adapters cover almost everything a user is likely to plug in:

    OpenAICompatible   `POST {base_url}/chat/completions`. OpenAI, OpenRouter,
                       Groq, Together, and local servers — Ollama, LM Studio,
                       llama.cpp, vLLM — which speak the same dialect. This is
                       also the route for running fully offline.
    Anthropic          `POST {base_url}/v1/messages`.

Standard library only (`urllib`): no SDK, so there is no dependency to pin and
no vendor client that decides what is logged. The API key is held in memory by
the adapter, sent in a header, and never written to the audit log, never
included in an error message, and never returned by `status()`.

Conversations are kept in one neutral shape and translated at the edge:

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [ToolCall-as-dict, ...]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """The provider could not be reached or refused the request."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)


class Provider(Protocol):
    name: str
    model: str

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> Reply: ...


#: Marker for tool arguments the model sent that were not valid JSON. The agent
#: turns it into an error the model can read and correct; it is never executed.
INVALID_JSON = "__invalid_json__"


def _post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float, secret: str):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        if secret:
            detail = detail.replace(secret, "***")
        raise LLMError(f"the provider answered HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise LLMError(f"could not reach {url}: {exc.reason}") from None
    except (TimeoutError, OSError) as exc:
        raise LLMError(f"request to {url} failed: {exc}") from None
    except json.JSONDecodeError:
        raise LLMError(f"{url} did not return JSON") from None


class OpenAICompatible:
    name = "openai-compatible"

    def __init__(
        self, *, model: str, api_key: str = "", base_url: str = "https://api.openai.com/v1",
        timeout: float = 120.0, max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens

    def complete(self, system, messages, tools) -> Reply:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            role = message["role"]
            if role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": message.get("content") or None}
                if message.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": call["id"], "type": "function",
                            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                        }
                        for call in message["tool_calls"]
                    ]
                wire.append(entry)
            elif role == "tool":
                wire.append({
                    "role": "tool", "tool_call_id": message["tool_call_id"],
                    "content": message["content"],
                })
            else:
                wire.append({"role": "user", "content": message["content"]})

        body: dict[str, Any] = {"model": self.model, "messages": wire, "max_tokens": self.max_tokens}
        if tools:
            body["tools"] = [
                {"type": "function", "function": {
                    "name": t["name"], "description": t["description"], "parameters": t["input_schema"],
                }}
                for t in tools
            ]
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        data = _post(f"{self.base_url}/chat/completions", headers, body, self.timeout, self._key)

        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("the provider's reply had no choices[0].message") from None
        calls = []
        for call in message.get("tool_calls") or []:
            raw = call.get("function", {}).get("arguments", "") or "{}"
            try:
                arguments = json.loads(raw)
                if not isinstance(arguments, dict):
                    raise ValueError
            except ValueError:
                arguments = {INVALID_JSON: raw[:500]}
            calls.append(ToolCall(call.get("id", ""), call["function"]["name"], arguments))
        usage = data.get("usage") or {}
        return Reply(
            text=message.get("content") or "", tool_calls=calls,
            stop_reason=choice.get("finish_reason") or "",
            usage={"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0)},
        )


class Anthropic:
    name = "anthropic"

    def __init__(
        self, *, model: str, api_key: str, base_url: str = "https://api.anthropic.com",
        timeout: float = 120.0, max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens

    def complete(self, system, messages, tools) -> Reply:
        wire: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if message.get("content"):
                    blocks.append({"type": "text", "text": message["content"]})
                for call in message.get("tool_calls") or []:
                    blocks.append({
                        "type": "tool_use", "id": call["id"], "name": call["name"],
                        "input": call["arguments"],
                    })
                wire.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "…"}]})
            elif role == "tool":
                block = {"type": "tool_result", "tool_use_id": message["tool_call_id"],
                         "content": message["content"]}
                # Consecutive tool results must share one user turn.
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list) \
                        and wire[-1]["content"] and wire[-1]["content"][0].get("type") == "tool_result":
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            else:
                wire.append({"role": "user", "content": message["content"]})

        body: dict[str, Any] = {
            "model": self.model, "system": system, "messages": wire, "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                for t in tools
            ]
        headers = {"x-api-key": self._key, "anthropic-version": "2023-06-01"}
        data = _post(f"{self.base_url}/v1/messages", headers, body, self.timeout, self._key)

        text, calls = [], []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                arguments = block.get("input")
                calls.append(ToolCall(
                    block.get("id", ""), block["name"],
                    arguments if isinstance(arguments, dict) else {INVALID_JSON: str(arguments)[:500]},
                ))
        usage = data.get("usage") or {}
        return Reply(
            text="".join(text), tool_calls=calls, stop_reason=data.get("stop_reason") or "",
            usage={"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)},
        )


PROVIDERS = {
    "openai": OpenAICompatible, "openai-compatible": OpenAICompatible,
    "openrouter": OpenAICompatible, "anthropic": Anthropic,
}


def make_provider(
    kind: str, *, model: str, api_key: str = "", base_url: str = "", timeout: float = 120.0,
) -> Provider:
    kind = kind.lower()
    if kind not in PROVIDERS:
        raise ValueError(f"unknown provider {kind!r}; choose one of {sorted(PROVIDERS)}")
    if not model:
        raise ValueError("a model name is required")
    if kind == "anthropic":
        if not api_key:
            raise ValueError("the Anthropic API needs an API key")
        return Anthropic(model=model, api_key=api_key, base_url=base_url or "https://api.anthropic.com",
                         timeout=timeout)
    if kind == "openrouter":
        if not api_key:
            raise ValueError("OpenRouter needs a key; sign in with OpenRouter or paste one")
        return OpenAICompatible(model=model, api_key=api_key, timeout=timeout,
                                base_url=base_url or "https://openrouter.ai/api/v1")
    if not api_key and not base_url:
        raise ValueError("give an API key, or a base URL for a local server that needs none")
    return OpenAICompatible(model=model, api_key=api_key,
                            base_url=base_url or "https://api.openai.com/v1", timeout=timeout)
