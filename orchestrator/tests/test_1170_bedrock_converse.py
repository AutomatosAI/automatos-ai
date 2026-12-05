"""#1170: the Bedrock provider speaks Converse, one request shape for every model.

Before, ``invoke_model`` got a hand-written body per family. A model the client didn't
know (Amazon Nova, the Titan models it listed itself) was sent a Claude body and failed;
a tool loop never sent its tool calls or results back; and a Bedrock API key went out
in a header AWS doesn't read, and only when it started ``bedrock-api-``.

These tests run botocore's real request pipeline and stop it just before it sends
(``before-send``), so each one sees the serialised Converse request and how it was
signed: SigV4 or bearer, with which key, to which region.
"""
from __future__ import annotations

import asyncio
import base64
import json

import pytest
from botocore.awsrequest import AWSResponse

from core.llm.clients.base import LLMConfig, LLMProvider, accepts_sampling_params
from core.llm.clients.bedrock_client import BedrockProvider
from core.llm.clients.bedrock_converse import answer

NOVA = "amazon.nova-pro-v1:0"
NOVA_2_LITE_EU = "eu.amazon.nova-2-lite-v1:0"
ERGO_GLOBAL = "global.amazon.ergo-1.0"
OPUS = "anthropic.claude-opus-5-5"
API_KEY = "ABSK-fake-long-term"   # a fake long-term Bedrock API key (real ones start ABSK)


class _Raw:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


def _reply(text: str = "Paris", stop: str = "end_turn", **extra) -> dict:
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": stop,
            "usage": {"inputTokens": 12, "outputTokens": 1, "totalTokens": 13}, **extra}


@pytest.fixture(autouse=True)
def _no_ambient_aws(monkeypatch, tmp_path):
    """No credentials, profile or bearer token from the machine running the tests."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                 "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))


def _bedrock(model: str = NOVA, *, api_key: str = API_KEY, secret: str = None, region: str = "eu-west-1",
             reply: dict = None, status: int = 200, error_type: str = None, **config):
    """A provider whose requests are caught before they leave. Returns it and the requests seen."""
    provider = BedrockProvider(LLMConfig(provider=LLMProvider.AWS_BEDROCK, model=model, api_key=api_key,
                                         secret_key=secret, base_url=region, **config))
    seen = []

    def send(request, **_kwargs):
        seen.append(request)
        headers = {"content-type": "application/json", **({"x-amzn-ErrorType": error_type} if error_type else {})}
        body = reply if reply is not None else _reply()
        return AWSResponse(request.url, status, headers, _Raw(json.dumps(body).encode()))

    provider.client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    return provider, seen


def _body(request) -> dict:
    return json.loads(request.body)


def test_a_model_the_old_client_didnt_know_gets_a_converse_request_and_its_answer(monkeypatch):
    provider, seen = _bedrock(NOVA, temperature=0.3, max_tokens=256)
    response = asyncio.run(provider.generate_response([
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "Capital of France?"},
    ]))
    assert seen[0].url == f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{NOVA.replace(':', '%3A')}/converse"
    body = _body(seen[0])
    assert body["system"] == [{"text": "Answer in one word."}]
    assert body["messages"] == [{"role": "user", "content": [{"text": "Capital of France?"}]}]
    assert body["inferenceConfig"] == {"maxTokens": 256, "temperature": 0.3}
    assert (response.content, response.finish_reason, response.provider) == ("Paris", "stop", "aws_bedrock")
    assert response.usage == {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}


def test_a_tool_loop_sends_its_calls_and_results_and_reads_the_next_call():
    reply = {"output": {"message": {"role": "assistant", "content": [
        {"reasoningContent": {"reasoningText": {"text": "Need the weather."}}},
        {"toolUse": {"toolUseId": "t2", "name": "weather", "input": {"city": "Madrid"}}}]}},
        "stopReason": "tool_use", "usage": {"inputTokens": 30, "outputTokens": 9, "totalTokens": 39}}
    provider, seen = _bedrock(OPUS, reply=reply)
    tools = [{"type": "function", "function": {"name": "weather", "description": "Weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                                               "strict": True}}]
    response = asyncio.run(provider.generate_response([
        {"role": "user", "content": "Weather in Paris, then Madrid?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "18C, sunny"},
    ], tools=tools))
    body = _body(seen[0])
    assert body["messages"][1:] == [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "Paris"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "18C, sunny"}]}}]},
    ]
    assert body["toolConfig"]["tools"] == [{"toolSpec": {
        "name": "weather", "description": "Weather for a city",
        "inputSchema": {"json": {"type": "object", "properties": {"city": {"type": "string"}}}}}}]
    assert response.tool_calls == [{"id": "t2", "type": "function",
                                    "function": {"name": "weather", "arguments": "{\"city\": \"Madrid\"}"}}]
    assert (response.finish_reason, response.reasoning) == ("tool_calls", "Need the weather.")


def test_a_closing_call_without_tools_still_declares_the_tools_its_history_used():
    provider, seen = _bedrock(OPUS)
    provider.generate_response_sync([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": {"temp": 18}},
        {"role": "user", "content": "Now summarise."},
    ])
    body = _body(seen[0])
    assert [spec["toolSpec"]["name"] for spec in body["toolConfig"]["tools"]] == ["weather"]
    assert body["messages"][2] == {"role": "user", "content": [
        {"toolResult": {"toolUseId": "t1", "content": [{"text": "{\"temp\": 18}"}]}}, {"text": "Now summarise."}]}


def test_turns_alternate_a_later_system_message_is_a_user_turn_and_images_go_as_bytes():
    provider, seen = _bedrock(NOVA)
    png = base64.b64encode(b"\x89PNG fake").decode()
    provider.generate_response_sync([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                     {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{png}"}}]},
        {"role": "system", "content": "Answer now."},
    ])
    body = _body(seen[0])
    assert body["system"] == [{"text": "Be brief."}]
    [turn] = body["messages"]
    assert turn["role"] == "user"
    assert turn["content"] == [
        {"text": "What is this?"},
        {"image": {"format": "png", "source": {"bytes": png}}},
        {"image": {"format": "jpeg", "source": {"bytes": png}}},
        {"text": "Answer now."},
    ]


def test_tool_results_lead_their_user_turn_even_when_the_user_spoke_first():
    provider, seen = _bedrock(OPUS)
    provider.generate_response_sync([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": "not json"}}]},
        {"role": "user", "content": "Also, be quick."},
        {"role": "tool", "tool_call_id": "t1", "content": "18C"},
    ])
    messages = _body(seen[0])["messages"]
    assert messages[1]["content"] == [{"toolUse": {"toolUseId": "t1", "name": "weather", "input": {}}}]
    assert messages[2]["content"] == [
        {"toolResult": {"toolUseId": "t1", "content": [{"text": "18C"}]}}, {"text": "Also, be quick."}]


def test_an_image_that_isnt_base64_fails_plainly_before_any_request():
    provider, seen = _bedrock(NOVA)
    bad = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!!"}}
    with pytest.raises(ValueError, match="isn't valid base64"):
        provider.generate_response_sync([{"role": "user", "content": [bad]}])
    assert seen == []


def test_a_newer_claude_gets_no_temperature_and_a_cut_off_answer_is_length():
    provider, seen = _bedrock(OPUS, reply=_reply(stop="max_tokens"), temperature=0.7)
    assert provider.generate_response_sync([{"role": "user", "content": "Go on"}]).finish_reason == "length"
    assert "temperature" not in _body(seen[0])["inferenceConfig"]


@pytest.mark.parametrize("model", [
    "amazon.ergo-1.0",
    "global.amazon.ergo-1.0",
    "us.amazon.ergo-1.0",
    "eu.amazon.ergo-1.0",
    "amazon.ergo-2.0",
    "amazon/ergo-1.0",
])
def test_amazon_ergo_rejects_sampling_params(model):
    assert accepts_sampling_params(model) is False


@pytest.mark.parametrize("model", [
    NOVA_2_LITE_EU,
    "amazon.nova-2-lite-v1:0",
    NOVA,
    "myamazon.ergo-1.0",
    "amazon.ergonomic-1.0",
])
def test_non_ergo_amazon_and_unrelated_models_accept_sampling_params(model):
    assert accepts_sampling_params(model) is True


def test_amazon_ergo_converse_request_omits_temperature_and_parses_redacted_reasoning():
    redacted = base64.b64encode(b"opaque-reasoning-bytes").decode()
    ergo_reply = {
        "output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"redactedContent": redacted}},
            {"text": "OK"},
        ]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12},
    }
    provider, seen = _bedrock(ERGO_GLOBAL, region="eu-north-1", reply=ergo_reply, temperature=0.7, max_tokens=512)
    response = provider.generate_response_sync([{"role": "user", "content": "Reply OK"}])
    body = _body(seen[0])
    assert body["inferenceConfig"] == {"maxTokens": 512}
    assert "temperature" not in body["inferenceConfig"]
    assert response.content == "OK"
    assert response.reasoning is None
    assert response.finish_reason == "stop"


def test_nova_2_lite_eu_converse_request_keeps_temperature():
    provider, seen = _bedrock(NOVA_2_LITE_EU, region="eu-north-1", temperature=0.4, max_tokens=256)
    provider.generate_response_sync([{"role": "user", "content": "Hi"}])
    assert _body(seen[0])["inferenceConfig"] == {"maxTokens": 256, "temperature": 0.4}


def test_answer_parses_redacted_and_mixed_reasoning_content_cleanly():
    parsed = answer({
        "output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"redactedContent": "YWJj"}},
            {"text": "OK"},
        ]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
    })
    assert parsed["content"] == "OK"
    assert parsed["reasoning"] is None

    mixed = answer({
        "output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"reasoningText": {"text": "Step 1"}}},
            {"reasoningContent": {"redactedContent": "YWJj"}},
            {"reasoningContent": None},
            {"reasoningContent": {"reasoningText": {"text": None}}},
            {"reasoningContent": {"reasoningText": {"text": "Step 2"}}},
            {"text": "Done"},
        ]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 8, "outputTokens": 3, "totalTokens": 11},
    })
    assert mixed["content"] == "Done"
    assert mixed["reasoning"] == "Step 1\n\nStep 2"
    assert mixed["reasoning_blocks"] == [
        {"reasoningContent": {"reasoningText": {"text": "Step 1"}}},
        {"reasoningContent": {"redactedContent": "YWJj"}},
        {"reasoningContent": {"reasoningText": {"text": None}}},
        {"reasoningContent": {"reasoningText": {"text": "Step 2"}}},
        {"text": "Done"},
    ]


def test_ergo_tool_loop_replays_reasoning_content_blocks_unmodified_across_turns():
    from core.llm.clients.openai_chat_request import chat_kwargs
    from modules.tools.execution.tool_loop import _build_assistant_tool_message

    redacted = base64.b64encode(b"opaque-ergo-thought").decode()
    first_reply = {
        "output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"redactedContent": redacted}},
            {"reasoningContent": {"reasoningText": {"text": "Check Paris weather.", "signature": "sig-ergo-1"}}},
            {"text": "Checking Paris."},
            {"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "Paris"}}},
        ]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 20, "outputTokens": 12, "totalTokens": 32},
    }
    second_reply = _reply("18C and sunny.")
    replies = iter([first_reply, second_reply])

    provider = BedrockProvider(LLMConfig(
        provider=LLMProvider.AWS_BEDROCK, model=ERGO_GLOBAL, api_key=API_KEY, base_url="eu-north-1",
    ))
    seen = []

    def send(request, **_kwargs):
        seen.append(request)
        body = next(replies)
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, _Raw(json.dumps(body).encode()))

    provider.client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    tools = [{"type": "function", "function": {
        "name": "weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }}]

    messages = [{"role": "user", "content": "Weather in Paris?"}]
    turn1 = asyncio.run(provider.generate_response(messages, tools=tools))
    assert [list(block) for block in turn1.reasoning_blocks] == [
        ["reasoningContent"], ["reasoningContent"], ["text"], ["toolUse"]]

    assistant_msg = _build_assistant_tool_message(turn1.tool_calls, turn1.content, turn1.reasoning_blocks)
    assert assistant_msg["reasoning_blocks"] == turn1.reasoning_blocks

    # OpenAI-compatible request builders strip opaque provider reasoning_blocks safely.
    openai_sent = chat_kwargs(
        LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
        [assistant_msg],
        sampling=True,
        completion_tokens=False,
    )
    assert "reasoning_blocks" not in openai_sent["messages"][0]

    messages.extend([
        assistant_msg,
        {"role": "tool", "tool_call_id": "t1", "name": "weather", "content": "18C, sunny"},
    ])
    turn2 = asyncio.run(provider.generate_response(messages, tools=tools))
    assert turn2.content == "18C and sunny."

    assistant_blocks = _body(seen[1])["messages"][1]["content"]
    assert assistant_blocks == [
        {"reasoningContent": {"redactedContent": redacted}},
        {"reasoningContent": {"reasoningText": {"text": "Check Paris weather.", "signature": "sig-ergo-1"}}},
        {"text": "Checking Paris."},
        {"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "Paris"}}},
    ]


def test_a_bedrock_api_key_is_a_bearer_token_of_this_provider_alone():
    first, seen_first = _bedrock(api_key=API_KEY)
    second, seen_second = _bedrock(api_key="bedrock-api-key-fake")
    first.generate_response_sync([{"role": "user", "content": "hi"}])
    second.generate_response_sync([{"role": "user", "content": "hi"}])
    first.generate_response_sync([{"role": "user", "content": "hi"}])
    assert [r.headers["Authorization"].decode() for r in seen_first + seen_second] == [
        f"Bearer {API_KEY}", f"Bearer {API_KEY}", "Bearer bedrock-api-key-fake"]
    assert "X-Amz-Date" not in seen_first[0].headers   # not SigV4


def test_a_bedrock_api_key_stays_a_bearer_token_with_a_secret_beside_it_and_the_env_token_is_never_read(
        monkeypatch):
    # The agent factory gives every Bedrock config the server's AWS secret, whatever its key.
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-token-of-another-workspace")
    provider, seen = _bedrock(api_key="bedrock-api-key-fake", secret="server-aws-secret")
    provider.generate_response_sync([{"role": "user", "content": "hi"}])
    assert seen[0].headers["Authorization"].decode() == "Bearer bedrock-api-key-fake"


def test_an_access_key_and_secret_are_signed_with_sigv4_for_the_saved_region():
    provider, seen = _bedrock(api_key="AKIAIOSFODNN7EXAMPLE", secret="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                              region="ap-southeast-2")
    provider.generate_response_sync([{"role": "user", "content": "hi"}])
    authorization = seen[0].headers["Authorization"].decode()
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/")
    assert "/ap-southeast-2/bedrock/aws4_request" in authorization


def test_a_model_served_only_by_an_inference_profile_says_which_ids_to_use():
    message = ("Invocation of model ID anthropic.claude-sonnet-4-5-20250929-v1:0 with on-demand throughput isn't "
               "supported. Retry your request with the ID or ARN of an inference profile that contains this model.")
    provider, _ = _bedrock("anthropic.claude-sonnet-4-5-20250929-v1:0", reply={"message": message}, status=400,
                           error_type="ValidationException")
    with pytest.raises(ValueError, match=r"us\.anthropic\.claude-sonnet-4-5-20250929-v1:0.*global\..*Bedrock said"):
        provider.generate_response_sync([{"role": "user", "content": "hi"}])


def test_a_model_that_already_names_a_profile_is_never_offered_another():
    from botocore.exceptions import ClientError

    message = "Invocation of model ID us.anthropic.claude-x with on-demand throughput isn't supported."
    provider, _ = _bedrock("us.anthropic.claude-x", reply={"message": message}, status=400,
                           error_type="ValidationException")
    with pytest.raises(ClientError, match="on-demand"):
        provider.generate_response_sync([{"role": "user", "content": "hi"}])


def test_any_other_bedrock_error_is_raised_as_it_came():
    from botocore.exceptions import ClientError

    provider, _ = _bedrock(reply={"message": "You don't have access to the model"}, status=403,
                           error_type="AccessDeniedException")
    with pytest.raises(ClientError, match="access to the model"):
        asyncio.run(provider.generate_response([{"role": "user", "content": "hi"}]))


def test_with_workload_identity_a_keyless_bedrock_model_resolves_and_signs_with_the_pods_role(monkeypatch):
    """PRD-278 US-103, the role path: no key in config, the credential store or the operator workspace.
    The model resolves, and the client is built on its default-chain branch: the SDK's chain (here its
    environment provider, standing in for the pod's role) signs the request, for the region asked."""
    import sys
    import types

    from config import config
    from core.llm.key_resolver import is_workload_identity, resolve_provider_key

    monkeypatch.setattr("core.llm.install_credentials.install_credential_data", lambda _name: {})
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)
    monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", None)
    monkeypatch.setattr(config, "AWS_SECRET_ACCESS_KEY", None)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
    import boto3

    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)  # a fresh chain: no credentials cached by another test

    resolved = resolve_provider_key(None, "bedrock", agent_name="agent")
    provider, seen = _bedrock(api_key=resolved.api_key, secret=config.AWS_SECRET_ACCESS_KEY, region="eu-central-1",
                              workload_identity=is_workload_identity(resolved))
    provider.generate_response_sync([{"role": "user", "content": "hi"}])

    authorization = seen[0].headers["Authorization"].decode()
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/")
    assert "/eu-central-1/bedrock/aws4_request" in authorization
