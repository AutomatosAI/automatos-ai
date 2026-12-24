"""A failed call reads "unavailable or has been removed" only when the provider says so.

The manager looked for the digits "404" anywhere in the error's text, so a credit refusal or a
context-length refusal whose numbers held them told the owner to change model. The error's status
decides now, beside the phrases that say the model is gone. Pure: the errors are made here.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.llm.clients.openai_compatible_client import ProviderModelUnavailableError, ProviderRateLimitError
from core.llm.manager import LLMManager


class _Refused(Exception):
    """An SDK error: its text and the status it carries."""

    def __init__(self, text, **carried):
        super().__init__(text)
        self.__dict__.update(carried)


def _manager() -> LLMManager:
    manager = object.__new__(LLMManager)
    manager.config = SimpleNamespace(model="vendor/model")
    return manager


@pytest.mark.parametrize("error", [
    _Refused("Error code: 402 - {'error': {'message': 'This request requires more credits. You requested up to "
             "8000 tokens, but can only afford 4043'}}", status_code=402),
    _Refused("Error code: 400 - {'error': {'message': 'This request has 240404 tokens, over the limit'}}",
             status_code=400),
    _Refused("Error code: 500 - {'request_id': 'req_404abc'}", status_code=500),
    _Refused("Connection to 10.0.0.5:4040 refused"),
    ProviderRateLimitError("Rate limited, request 404"),
])
def test_the_digits_alone_leave_the_error_as_it_is(error):
    _manager()._raise_unavailable(error)  # raises nothing: the caller raises the error itself


def test_a_typed_refusal_keeps_its_class_which_the_chat_reads():
    said = ProviderModelUnavailableError("The provider does not offer the model 'x': it does not exist")

    _manager()._raise_unavailable(said)


@pytest.mark.parametrize("error", [
    _Refused("Not found", status_code=404),
    _Refused("NOT_FOUND. The model is gone", code=404),
    ValueError("Task failed: Error code: 404 - {'type': 'not_found_error'}"),
    ValueError("No endpoints found for vendor/model."),
    ValueError("HuggingFace API error: 404 Client Error: Not Found for url: https://example.com/models/x"),
])
def test_a_missing_model_still_says_so(error):
    with pytest.raises(ValueError, match="'vendor/model' is unavailable or has been removed"):
        _manager()._raise_unavailable(error)
