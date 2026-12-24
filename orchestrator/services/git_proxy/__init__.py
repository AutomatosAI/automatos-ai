"""Zero-Token Host-Side Smart-HTTP Git Branch-Guard Proxy (PRD-296 Wave 1)."""

from .grants import (
    GitGrantAuthError,
    GitGrantError,
    IssuedGitGrant,
    hash_grant_token,
    issue_git_grant,
    revoke_git_grant,
    revoke_session_grants,
    validate_branch_prefix,
    validate_proxy_base_url,
    validate_repo_slug,
    verify_git_grant,
)
from .pktline import (
    InspectedReceivePack,
    PktLineError,
    RefUpdate,
    RefUpdateViolation,
    decompress_body_capped,
    filter_receive_pack_refs,
    parse_and_validate_receive_pack,
)
from .proxy import (
    GitProxyError,
    UpstreamResult,
    UpstreamStream,
    handle_info_refs,
    handle_receive_pack,
    stream_upload_pack,
)

__all__ = [
    "GitGrantAuthError",
    "GitGrantError",
    "GitProxyError",
    "InspectedReceivePack",
    "IssuedGitGrant",
    "PktLineError",
    "RefUpdate",
    "RefUpdateViolation",
    "UpstreamResult",
    "UpstreamStream",
    "decompress_body_capped",
    "filter_receive_pack_refs",
    "handle_info_refs",
    "handle_receive_pack",
    "hash_grant_token",
    "issue_git_grant",
    "parse_and_validate_receive_pack",
    "revoke_git_grant",
    "revoke_session_grants",
    "stream_upload_pack",
    "validate_branch_prefix",
    "validate_proxy_base_url",
    "validate_repo_slug",
    "verify_git_grant",
]
