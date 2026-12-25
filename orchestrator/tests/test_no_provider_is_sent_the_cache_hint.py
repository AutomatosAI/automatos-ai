"""The assembler's ``cache_prefix`` hint on the system message is for the Anthropic client only.

The OpenAI, Azure, Grok and Hugging Face clients passed the message on as it was, hint and all: the
prompt went out twice, and a server that checks its input refuses a message with a key it does not
know. The Anthropic client still reads the hint (``tests/test_context/test_prompt_caching.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import httpx
import pytest

from core.llm.clients import azure_client, grok_client, huggingface_client, openai_client, openai_compatible_client
from core.llm.clients.base import LLMConfig, LLMProvider

MESSAGES = [{"role": "system", "content": "You are Auto. It is Tuesday.", "cache_prefix": "You are Auto."},
            {"role": "user", "content": "What is open?"}]
AS_SENT = [{"role": "system", "content": "You are Auto. It is Tuesday."}, {"role": "user", "content": "What is open?"}]


class _Completions:
    def __init__(self):
        self.sent = []

    def create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        message = NS(content="ok", tool_calls=None, model_dump=lambda: {"content": "ok"})
        return NS(choices=[NS(message=message, finish_reason="stop")], model="m", id="r-1",
                  usage=NS(prompt_tokens=1, completion_tokens=1, total_tokens=2))


@pytest.mark.parametrize("module, provider_class, provider", [
    (openai_client, "OpenAIProvider", LLMProvider.OPENAI),
    (azure_client, "AzureProvider", LLMProvider.AZURE),
    (grok_client, "GrokProvider", LLMProvider.GROK),
    (openai_compatible_client, "OpenAICompatibleProvider", LLMProvider.DEEPSEEK),
])
def test_the_openai_shaped_clients_send_no_hint(monkeypatch, module, provider_class, provider):
    completions = _Completions()
    monkeypatch.setattr(module, "OpenAI", lambda **_kw: NS(chat=NS(completions=completions)))
    base_url = "https://contoso.openai.azure.com" if provider is LLMProvider.AZURE else None
    client = getattr(module, provider_class)(LLMConfig(provider=provider, model="acme-1", api_key="k", base_url=base_url))

    asyncio.run(client.generate_response(MESSAGES))
    client.generate_response_sync(MESSAGES)

    assert completions.sent == [AS_SENT, AS_SENT]
    assert "cache_prefix" in MESSAGES[0]


def test_hugging_face_is_sent_no_hint(monkeypatch):
    sent = []
    answer = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    async def post(_self, _url, *, headers, json):
        sent.append(json["messages"])
        return httpx.Response(200, json=answer, request=httpx.Request("POST", "https://router.example"))

    def post_sync(_url, *, headers, json, timeout):
        sent.append(json["messages"])
        return NS(raise_for_status=lambda: None, json=lambda: answer)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(huggingface_client.requests, "post", post_sync)
    client = huggingface_client.HuggingFaceProvider(
        LLMConfig(provider=LLMProvider.HUGGINGFACE, model="acme-1", api_key="k"))

    asyncio.run(client.generate_response(MESSAGES))
    client.generate_response_sync(MESSAGES)

    assert sent == [AS_SENT, AS_SENT]
