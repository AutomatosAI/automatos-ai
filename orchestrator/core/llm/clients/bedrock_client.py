"""
AWS Bedrock Provider Implementation
====================================

Every Bedrock model that takes messages, through the Converse API (#1170): Claude (the
5.x models included), Amazon Nova, Meta Llama, Mistral, DeepSeek, OpenAI's gpt-oss.
The request and the answer are translated in :mod:`.bedrock_converse`.

The region is ``config.base_url`` (the manager stores it there). Credentials, per
provider and never process-wide:

- a Bedrock API key (``ABSK…`` long-term, ``bedrock-api-key-…`` short-term): sent as
  a bearer token, the way AWS documents it, through this client's own token provider,
  whatever secret came with it (the agent factory adds the server's AWS secret to every
  Bedrock config);
- an access key ID with its secret (``config.secret_key``): IAM, signed with SigV4;
- otherwise the default AWS credential chain (environment, profile, instance role).

PRD-278 US-103: with ``AWS_USE_WORKLOAD_IDENTITY`` on, the default chain is the install's
own role, and a client uses it only when ``config.workload_identity`` says the key resolver
answered with that role. A key ID without its secret, or no key at all, is then refused:
it never falls through to the install's credentials.

PRD-287 R7 (D22): with the role off, a CHAT client (``chat=True``) falls through to the default
chain only while ``BEDROCK_USES_ENVIRONMENT_CREDENTIALS`` is on (``providers.env_key_counts_for_chat``):
off, the environment's AWS credentials (the default compose file's file store user) never sign a
chat call. The embedding client keeps the default chain whatever that setting says.

PRD-287 US-203: Bedrock's own model list is read with a ``bedrock`` (control plane) client,
``list_client``, on the install's own credentials only, by the rule a chat client applies to the
install: the pod's role with ``AWS_USE_WORKLOAD_IDENTITY`` on, else the default chain only while the
environment's credentials count for chat; otherwise it is refused. It takes no key: a workspace's
Bedrock key never reads the list. Each call has connect and read timeouts and capped retries.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from config import config as app_config
from core.llm.model_policy_install import BEDROCK_PROFILE_PREFIXES as _PROFILE_PREFIXES
from core.llm.reasoning_bedrock import converse_with_thinking

from .base import BaseLLMProvider, LLMResponse, accepts_sampling_params, request_max_tokens, run_blocking
from .bedrock_converse import answer, converse_messages, converse_tools, history_tools
from .openai_compatible_client import DEFAULT_TIMEOUT_SECONDS

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
except ImportError:
    boto3 = None

logger = logging.getLogger(__name__)

DEFAULT_REGION = "us-east-1"
# Inference-profile prefixes come from core.llm.model_policy_install.BEDROCK_PROFILE_PREFIXES.
# An AWS access key ID (AKIA… long-term, ASIA… temporary): IAM, never a Bedrock API key.
_ACCESS_KEY_ID = re.compile(r"^(AKIA|ASIA)[A-Z0-9]{16}$")
_NOT_CONFIGURED = (
    "AWS Bedrock credentials not configured. Cannot generate response. "
    "Please configure 'development_aws' credential or set AWS env vars."
)
_KEY_WITHOUT_SECRET = (
    "AWS Bedrock credentials not configured: an access key ID was given without its secret "
    "access key. Save the key with its secret, or use a Bedrock API key."
)
_ENVIRONMENT_NOT_FOR_CHAT = (
    "AWS Bedrock credentials not configured: this install does not let chat use the server's own AWS "
    "credentials. Save a Bedrock key, or have the administrator turn on "
    "BEDROCK_USES_ENVIRONMENT_CREDENTIALS or AWS_USE_WORKLOAD_IDENTITY."
)
# The registry slug whose env-key switch decides whether a chat call may use the environment's chain.
_BEDROCK_SLUG = "bedrock"
# PRD-287 US-203: the control-plane client (``bedrock``) that reads Bedrock's model list.
LIST_CONNECT_TIMEOUT_SECONDS = 10
LIST_READ_TIMEOUT_SECONDS = 30
LIST_TOTAL_ATTEMPTS = 3  # the first attempt and two retries
_NO_SDK = "boto3 package not installed. Run: pip install boto3"
_INSTALL_CANNOT_LIST = (
    "Bedrock's model list is read with the install's own AWS credentials, and this install has none it may "
    "use: have the administrator turn on AWS_USE_WORKLOAD_IDENTITY or BEDROCK_USES_ENVIRONMENT_CREDENTIALS."
)


class _StaticToken:
    """A botocore token provider that answers with one Bedrock API key: this client's own."""

    def __init__(self, token: str) -> None:
        self._token = token

    def load_token(self, **_kwargs: Any) -> Any:
        from botocore.tokens import FrozenAuthToken

        return FrozenAuthToken(self._token)


def runtime_client(api_key: Optional[str], secret_key: Optional[str], region: Optional[str],
                   use_role: bool = False, extra: Optional[Any] = None, chat: bool = False) -> Any:
    """A ``bedrock-runtime`` client for these credentials (see the module docstring).

    ``use_role``: the key resolver answered with the install's own role (PRD-278), the only
    case in which, with ``AWS_USE_WORKLOAD_IDENTITY`` on, the default chain is used.
    ``extra``: a botocore ``Config`` merged over this one's: the chat client's read time limit,
    the embedding provider's time limits and retries (PRD-278 US-501).
    ``chat``: a chat client, which reaches the default chain without the role only while
    ``BEDROCK_USES_ENVIRONMENT_CREDENTIALS`` is on (PRD-287 R7). The embedding client leaves it off.
    """
    import botocore.session

    config = Config(region_name=region or DEFAULT_REGION, retries={"max_attempts": 3, "mode": "adaptive"})
    if extra is not None:
        config = config.merge(extra)
    if api_key and not _ACCESS_KEY_ID.match(api_key):
        session = botocore.session.Session()
        session.register_component("token_provider", _StaticToken(api_key))
        return boto3.Session(botocore_session=session).client(
            "bedrock-runtime", config=config.merge(Config(signature_version="bearer")))
    if api_key and secret_key:
        return boto3.client("bedrock-runtime", aws_access_key_id=api_key, aws_secret_access_key=secret_key,
                            config=config)
    on_role = use_role and not api_key
    if not app_config.AWS_USE_WORKLOAD_IDENTITY or on_role:
        if chat and not on_role:
            _refuse_environment_chain_for_chat()
        return boto3.client("bedrock-runtime", config=config)
    raise ValueError(_KEY_WITHOUT_SECRET if api_key else _NOT_CONFIGURED)


def _refuse_environment_chain_for_chat() -> None:
    """Raise unless the environment's AWS credentials count for a chat call (PRD-287 R7, D22)."""
    from core.llm.providers import env_key_counts_for_chat  # imported here: providers imports this package

    if not env_key_counts_for_chat(_BEDROCK_SLUG):
        raise ValueError(_ENVIRONMENT_NOT_FOR_CHAT)


def install_reads_list() -> bool:
    """Can the install read Bedrock's model list on credentials of its own (PRD-287 US-203)? With
    ``AWS_USE_WORKLOAD_IDENTITY`` on (the pod's role), or while the environment's AWS credentials count
    for chat (``BEDROCK_USES_ENVIRONMENT_CREDENTIALS``): the rule ``runtime_client`` applies to a chat
    call on the install's own credentials."""
    from core.llm.providers import env_key_counts_for_chat  # imported here: providers imports this package

    return bool(app_config.AWS_USE_WORKLOAD_IDENTITY) or env_key_counts_for_chat(_BEDROCK_SLUG)


def list_client(region: Optional[str]) -> Any:
    """A ``bedrock`` control-plane client on the install's own credentials, for its model list
    (PRD-287 US-203): the default chain (the pod's role, or the environment's credentials), refused
    unless ``install_reads_list``. Bounded: connect and read timeouts, ``LIST_TOTAL_ATTEMPTS`` in all."""
    if boto3 is None:
        raise ValueError(_NO_SDK)
    if not install_reads_list():
        raise ValueError(_INSTALL_CANNOT_LIST)
    config = Config(region_name=region or DEFAULT_REGION, connect_timeout=LIST_CONNECT_TIMEOUT_SECONDS,
                    read_timeout=LIST_READ_TIMEOUT_SECONDS,
                    retries={"total_max_attempts": LIST_TOTAL_ATTEMPTS, "mode": "standard"})
    # The service is named as a literal: the API image keeps botocore's models for the services the
    # code names only (orchestrator/Dockerfile's prune), and tests/test_prd262_botocore_services.py reads
    # each client's service from the source to hold the two together.
    return boto3.client("bedrock", config=config)


def model_not_served(text: str) -> bool:
    """True when Bedrock's error text says it will not serve the model ID at all: retired,
    misspelt or not offered in this region. The chat client words that case for the operator
    (``_plain_error``); the embedding provider treats it as a refusal that will not get better."""
    return "model identifier is invalid" in text or "end of its life" in text or "marked by provider as Legacy" in text


def _plain_error(error: Exception, model_id: str) -> Optional[str]:
    """What to do about a model ID Bedrock won't serve, in plain words, with what Bedrock
    said; None for any other error."""
    text = str(error)
    if "with on-demand throughput isn" in text and not model_id.startswith(_PROFILE_PREFIXES):
        return (f"AWS Bedrock serves {model_id} only through an inference profile. Set the model to the "
                f"profile for where your data may go: us.{model_id}, eu.{model_id}, apac.{model_id} "
                f"or global.{model_id}. (Bedrock said: {text})")
    if model_not_served(text):
        return (f"AWS Bedrock won't serve {model_id}: it is retired, misspelt or not offered in this region. "
                f"Pick a current model ID from the Bedrock console's model catalog. (Bedrock said: {text})")
    return None


class BedrockProvider(BaseLLMProvider):
    """AWS Bedrock provider: one Converse request shape for every model family."""

    def _initialize_client(self):
        if boto3 is None:
            raise ImportError("boto3 package not installed. Run: pip install boto3")
        self.model_id = self.config.model
        self.client = runtime_client(self.config.api_key, self.config.secret_key, self.config.base_url,
                                     use_role=self.config.workload_identity, chat=True,
                                     extra=Config(read_timeout=self._read_timeout()))
        logger.info(f"Initialized AWS Bedrock (Converse) client with model: {self.model_id}")

    def _read_timeout(self) -> float:
        """How long a call waits for its answer: the config's ``timeout``, else the model-call default
        the OpenAI-compatible clients use. Not botocore's 60s, which a call with a thinking budget
        can outlast (PRD-293)."""
        return float(self.config.timeout) if self.config.timeout else DEFAULT_TIMEOUT_SECONDS

    def _request(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict]],
                 with_level: bool = False) -> Dict[str, Any]:
        """The Converse request: messages, the system prompt, limits and tools. ``with_level``: the
        request carries Auto's thinking level, and asks for the budget its level enlarged."""
        system, turns = converse_messages(messages)
        inference: Dict[str, Any] = {"maxTokens": request_max_tokens(self.config, with_level=with_level)}
        if accepts_sampling_params(self.model_id):
            inference["temperature"] = self.config.temperature
        request: Dict[str, Any] = {"modelId": self.model_id, "messages": turns, "inferenceConfig": inference}
        if system:
            request["system"] = system
        tool_config = converse_tools(self._sanitize_tools(tools)) if tools else history_tools(turns)
        if tool_config:
            request["toolConfig"] = tool_config
        return request

    def _converse(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict]] = None) -> LLMResponse:
        """One Converse call at Auto's thinking level (PRD-293 US-206, ``converse_with_thinking``:
        it reads the catalogue, so it stays here). Runs in the caller's thread, or the executor's
        (run_blocking)."""
        try:
            response = converse_with_thinking(
                self.client.converse, lambda with_level: self._request(messages, tools, with_level), self.config)
        except ClientError as error:
            plain = _plain_error(error, self.model_id)
            if plain:
                raise ValueError(plain) from error
            raise
        return LLMResponse(model=self.model_id, provider="aws_bedrock", **answer(response))

    async def generate_response(self, messages: List[Dict[str, str]], tools: List[Dict] = None) -> LLMResponse:
        """Generate response using AWS Bedrock without blocking the event loop"""
        if self.client is None:
            raise ValueError(_NOT_CONFIGURED)
        try:
            return await run_blocking(self._converse, messages, tools)
        except Exception as e:
            logger.error(f"AWS Bedrock API error: {e}")
            raise

    def generate_response_sync(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """Generate response using AWS Bedrock (synchronous)"""
        if self.client is None:
            raise ValueError(_NOT_CONFIGURED)
        try:
            return self._converse(messages)
        except Exception as e:
            logger.error(f"AWS Bedrock API error: {e}")
            raise
