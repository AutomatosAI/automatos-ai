"""PRD-319 US-203: a refused key says what to do, the same in chat, on a ticket and on a run.

Tickets and Playbook runs said "The AI provider refused the request (HTTP 401) … The details are in the server
log" where chat said what was wrong. Both take the reason from one place now (``core.llm.provider_reasons``);
only the ending differs: chat says "ask again", a run "run it again".
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from consumers.chatbot.turn_errors import UNFINISHED, describe_turn_error
from core.llm.credit import is_out_of_credit, plain_failure

SECRET = "provider-own-words-9931"


def _refusal(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    message = f"Error code: {status} - {{'error': {{'message': '{SECRET}'}}}}"
    return openai.APIStatusError(message, response=httpx.Response(status, request=request), body=None)


def _wrapped(status: int) -> str:
    """The string a ticket or a run is handed: the retries' wrapper around the SDK's text."""
    return f"Task execution failed after 2 attempts: {_refusal(status)}"


REASONS = [
    (401, "rejected its API key"),
    (403, "rejected its API key"),
    (429, "is limiting how many requests it takes right now"),
    (500, "had a problem on its side"),
    (503, "had a problem on its side"),
    (504, "took too long to answer"),
    (400, "refused the request"),
]


def _clean(sentence: str) -> bool:
    return not any(word in sentence.lower() for word in (SECRET, "server log", " log", "{", "error code"))


@pytest.mark.parametrize("status, reason", REASONS)
def test_chat_a_ticket_and_a_run_give_the_same_reason(status, reason):
    said = describe_turn_error(_refusal(status), agent_name="Auto").message
    assert f"the AI provider {reason}" in said and "ask again" in said.lower() and _clean(said), said

    for run in (plain_failure(_refusal(status)), plain_failure(_refusal(status), scheduled=True)):
        assert run.startswith(f"The AI provider {reason} (HTTP {status}), so this stopped."), run
        assert "run it again" in run.lower() and "ask again" not in run.lower() and _clean(run), run



def test_a_credit_refusal_says_the_credit_ran_out_on_both_and_still_counts_as_one():
    said = describe_turn_error(_refusal(402), agent_name="Auto").message
    run = plain_failure(_wrapped(402))
    for sentence in (said, run):
        assert "AI credit ran out" in sentence and "AI provider account that pays for" in sentence and _clean(sentence)
    assert is_out_of_credit(run)
    assert not is_out_of_credit(plain_failure(_wrapped(401)))


@pytest.mark.parametrize("provider", ["openrouter", NS(value="openrouter")])
def test_the_provider_is_named_when_it_is_known(provider):
    said = describe_turn_error(_refusal(401), agent_name="Auto", provider=provider).message
    assert said == ("Auto could not finish this reply: OpenRouter rejected its API key. "
                    "Check the provider's key in Settings, then ask again.")
    assert plain_failure(_refusal(401), provider=provider) == (
        "OpenRouter rejected its API key (HTTP 401), so this stopped. "
        "Check the provider's key in Settings, then run it again.")


def test_a_runtime_without_a_known_provider_names_none():
    from core.llm.provider_reasons import runtime_provider

    assert runtime_provider(None) is None
    assert runtime_provider(NS(llm_manager=NS(config=NS(provider="openai")))) == "openai"


def test_no_sentence_about_a_failed_turn_or_run_names_a_log():
    from api.recipe_executor import INTERNAL_ERROR_TEXT

    for sentence in (str(UNFINISHED.message), INTERNAL_ERROR_TEXT, plain_failure(_refusal(418))):
        assert "log" not in sentence.lower(), sentence


# ── another service's refusal is not the model key's ────────────────────────


def _shop_refusal(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://shop.example/admin/orders.json")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f"Client error '{status}' for url '{request.url}'", request=request,
                                 response=response)


@pytest.mark.parametrize("status", [401, 403])
def test_another_services_refusal_never_sends_the_person_to_the_model_key(status):
    shop = _shop_refusal(status)
    assert plain_failure(shop, provider="openrouter") == str(shop)

    said = describe_turn_error(shop, agent_name="Auto", provider="openrouter").message
    assert said == (f"Auto could not finish this reply: another service it called answered with an error "
                    f"(HTTP {status}). Ask again.")


@pytest.mark.parametrize("status", [401, 403])
def test_a_status_nothing_ties_to_the_provider_names_no_key(status):
    for run in (plain_failure(_wrapped(status)), plain_failure(RuntimeError(_wrapped(status)), provider="openrouter")):
        assert run == (f"The AI provider refused the request (HTTP {status}), so this stopped. "
                       "Run it again; if it keeps happening, check the agent's model in Settings."), run
    said = describe_turn_error(RuntimeError(_wrapped(status)), agent_name="Auto").message
    assert "key" not in said.lower() and "refused the request" in said and _clean(said), said


def test_a_wrapper_raised_from_the_providers_error_still_names_the_key():
    wrapper = RuntimeError(_wrapped(401))
    wrapper.__cause__ = _refusal(401)

    assert "rejected its API key" in plain_failure(wrapper)
    assert "rejected its API key" in describe_turn_error(wrapper, agent_name="Auto").message


def test_the_rate_limit_the_openrouter_client_raises_reads_the_same_on_a_ticket():
    from core.llm import providers
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider, ProviderRateLimitError

    client = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    client.spec, client.config = providers.get_spec("openrouter"), NS(model="some/model", base_url=None)
    raised = client._classified(_refusal(429))
    assert type(raised) is ProviderRateLimitError

    said = describe_turn_error(raised, agent_name="Auto").message
    run = plain_failure(raised, provider="openrouter")
    assert str(raised) in said and run == f"{str(raised).rstrip('.')}. Run it again in a minute.", run
    assert _clean(run)
