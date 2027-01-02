# Import all models from core.py
# This allows imports like: from models import Agent, Skill, Workflow, Base
from .core import *  # noqa: includes LLMModel, WorkspaceModel, UserApiKey, LLMUsage

# PRD-37: Workspace model (required for FK resolution)
from .workspaces import *

# Also import specialized models from submodules
# Note: Import order matters - tools.py extends ToolUsageLog from core.py
from .credentials import *
from .system_settings import *
from .database_knowledge import *
from .context_policy import *
from .tools import *  # Import last - may extend models from core.py
from .tool_assignments import *  # PRD-35: Tool catalog and assignments
from .composio_cache import *  # Redesign: Composio metadata cache
from .tool_routing import *  # PRD-139: Tool Routing Graph (edges, affinities, intent clusters)
from .approval_grants import ApprovalGrant, GrantStatus  # noqa: F401  # PRD-181 S2 (F060)
from .cli_hosts import CliHost, CliHostStatus  # noqa: F401  # PRD-234 S1a (session mode)
from .mobile_devices import MobileDevice, MobileDeviceKind, MobileDeviceStatus  # noqa: F401  # PRD-266 §4.2
from .mobile_push import PUSH_TYPES, MobileDigestPost, MobilePushTicket  # noqa: F401  # PRD-266 §4.4, §4.5
from .routing import *  # PRD-50: Universal Orchestrator Router
from .channels import *  # PRD-55: Channel Connections (US-019)
from .marketplace_plugins import *  # PRD-42: Plugin Marketplace
from .marketplace_packages import *  # PRD-230: Marketplace Packages
from .themes import (  # noqa: F401  # PRD-261: installable themes (packages, installs, choices, looks, revocations)
    THEME_INSTALL_ROLE_DEFAULT,
    THEME_OWNER_TYPES,
    THEME_PACKAGE_STATUS_DEFAULT,
    THEME_PACKAGE_STATUSES,
    THEME_PRIVATE_UPLOAD_VALUES,
    THEME_REVIEW_EVENTS,
    THEME_REVOCATION_LEVELS,
    THEME_REVOCATION_ORIGIN_FEED,
    THEME_REVOCATION_ORIGIN_LOCAL,
    THEME_REVOCATION_ORIGINS,
    THEME_REVOCATION_SYNC_ROW_ID,
    THEME_SCAN_VERDICT_DEFAULT,
    THEME_SCAN_VERDICTS,
    THEME_SOURCE_CLOUD,
    ThemeChoice,
    ThemeInstallation,
    ThemeLook,
    ThemeOptIn,
    ThemePackage,
    ThemePublisher,
    ThemeReviewEvent,
    ThemeRevocation,
    ThemeRevocationSync,
    ThemeWorkspaceSettings,
)
from .personas import *  # PRD-42: Agent Personas
from .system_prompts import *  # PRD-58: System Prompt Management
from .voice_profiles import *  # PRD-74: Voice Profiles
from .voice_turns import VoiceTurn  # noqa: F401  # PRD-203 V·S6: Voice turn telemetry
from .voice_calls import VoiceCall  # noqa: F401  # PRD-207 S3: Voice call lifecycle + metering
from .business_profiles import BusinessProfile  # noqa: F401  # PRD-130: Business Intake Wizard
from .blueprints import *  # Governance: Agent Blueprints

# PRD-82A: Orchestration (Sequential Mission Coordinator)
from .orchestration import (  # noqa: F401
    OrchestrationRun,
    OrchestrationTask,
    OrchestrationTaskDependency,
    OrchestrationEvent,
)
from .orchestration_enums import (  # noqa: F401
    StateType,
    RunState,
    TaskState,
    EventType,
    ActorType,
    TaskType,
    TriggerRule,
    FailureReasonCode,
    ALLOWED_TASK_TRANSITIONS,
    ALLOWED_RUN_TRANSITIONS,
    TERMINAL_RUN_STATES,
    TERMINAL_TASK_STATES,
    DONE_TASK_STATES,
    BOARD_STATUS_MAP,
)

# PRD-204: Auto Watcher -- watch registry
from .watches import Watch, WatchEvent  # noqa: F401
from .watch_enums import (  # noqa: F401
    WatchStatus,
    WatchType,
    WatchTargetType,
    WatchPolicy,
    WatchEventType,
    ALLOWED_WATCH_TRANSITIONS,
    TERMINAL_WATCH_STATUSES,
    LIVE_WATCH_STATUSES,
    CLAIMABLE_WATCH_STATUSES,
    WATCH_STATUS_FOR_TERMINAL_TARGET,
)

# PRD-72: Board Tasks — explicit import so `from core.models import BoardTask` works
from .core import BoardTask  # noqa: F811
from .core import BlogPost  # noqa: F811

# PRD-251 S0.2: Socials — posts and their per-channel targets; Wave 2 (S2.4) — campaigns
from .socials import (  # noqa: F401
    SocialCampaign,
    SocialPost,
    SocialPostStat,
    SocialPostTarget,
    SocialTopic,
    SocialVoiceExample,
)
from .harness import HarnessRun, HarnessTaskLedger  # noqa: F401  # F156 ledger; PRD-263 run table
from .content_provenance import ContentProvenance  # noqa: F401  # PRD-264 EUAI-10: marked files, by hash
from .ticket_numbers import WorkspaceTicketCounter  # noqa: F401  # PRD-252 R4: numbers tickets on insert
from . import review_entries  # noqa: F401  # PRD-266 US-012a: a ticket entering Review is announced after its commit
from . import kept_runtime_keys  # noqa: F401  # Ticket PR fields: runtime_ref.pull_request survives whole-document writes
from .clerk_user_relinks import ClerkUserRelink  # noqa: F401  # Clerk production cutover: one relink per users row
from .credits import CreditBalance, CreditLedgerEntry  # noqa: F401  # PRD-265: the credit ledger + balances
from .billing import BillingAccount, BillingEvent  # noqa: F401  # PRD-265 W2: subscriptions + provider events
from .proactive import ProactiveCalibration, ProactivePersonSettings, ProactiveRun, ProactiveSuggestion  # noqa: F401  # PRD-268 W1: suggestions, runs, person settings; W3: calibrations
from .marketplace_cloud import CLOUD_ITEM_TYPES, MARKETPLACE_CLOUD_SYNC_ROW_ID, MarketplaceCloudItem, MarketplaceCloudSync  # noqa: F401  # PRD-270: the Sync's status row (W1), the rows it wrote (W2)
from .workspace_move import WorkspaceImportSource, WorkspaceMoveJob  # noqa: F401  # PRD-273: export/import jobs & source map
from .memory_profiles import MemoryProfile  # noqa: F401  # what distillation keeps, by domain (Wave 4)
from .run_callbacks import RunCallback, WorkspaceSigningSecret  # noqa: F401  # PRD-274 W1: signed completion callbacks
from .end_users import EndUser  # noqa: F401  # PRD-274 W3: a product's end users and their consent
from .chat_turn_keys import ChatTurnKey  # noqa: F401  # PRD-274 W1: a key's chat turn under an Idempotency-Key
from .jobs import Job, JobSchedule  # noqa: F401  # PRD-276: the durable job queue, its schedules' cursors
from .products import Product, ProductWorkspaceSpend  # noqa: F401  # PRD-274 W5: a product, and the workspaces it runs for its customers
from .user_identities import UserIdentity  # noqa: F401  # PRD-277 W2: a person's (issuer, subject) sign-in link
from .person_groups import PersonGroups  # noqa: F401  # PRD-320 W3: the groups a person's last sign-in had them in
from .auth_sessions import AuthSession  # noqa: F401  # PRD-277 W3: the sessions Automatos issues after sign-in
from .oidc_pending_sign_ins import OidcPendingSignIn  # noqa: F401  # PRD-277 W4: sign-ins started, not finished
from .rooms import ChatMember, WorkspaceRoomKindCrew  # noqa: F401  # PRD-289 W1: room members; PRD-297 W3: room kind crews
from .agent_asks import AgentAsk  # noqa: F401  # PRD-289 W2: an agent's ask of another, in a room
from .module_host import ModulePackage, WorkspaceModule  # noqa: F401  # PRD-288 W1: modules the install knows, per workspace
from .module_host import ModuleRecord, PageDocument  # noqa: F401  # PRD-288 W3: module records, page versions
from .dashboards import Dashboard, DashboardFeedValue, TelemetryCredentialServer, TelemetryDatasource  # noqa: F401  # PRD-300/308: dashboards, feed values, telemetry datasources
from .budgets import BudgetAlertEvent, BudgetReservation, WorkspaceBudget, WorkspaceBudgetSpend  # noqa: F401  # PRD-307 W1: spending limits
from .change_proposals import ApproverKey, ChangeExecutor, ChangeProposal  # noqa: F401  # PRD-316: signed changes
from .workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion, WorkflowWebhookDelivery  # noqa: F401  # PRD-320/324: workflows
from .workflow_events import WorkflowEventOutbox, WorkflowSignalBuffer, WorkflowSignalEndpoint, WorkflowSignalWaiter  # noqa: F401  # PRD-324 W3
from .pdlc_apps import PdlcApp  # noqa: F401  # PRD-321: PDLC apps
from .pdlc_approvals import PdlcApprovalSetting, UserGithubLink  # noqa: F401  # PRD-321 W1B: PDLC approval policy & GitHub links
from .pdlc_releases import PdlcIncidentLink, PdlcRelease  # noqa: F401  # PRD-321 W3: PDLC releases & incident links
from .pdlc_compound import PdlcCompoundLearning  # noqa: F401  # PRD-325 W3: governed compound learnings
from .pdlc_environments import PdlcAppEnvironment, PdlcEnvironmentPromotion  # noqa: F401  # PRD-326 W1: 3-stage envs & GitOps promotions
from .pdlc_blueprints import PdlcAutomationBlueprint  # noqa: F401  # PRD-326 W2A: cross-island automation blueprints
from .pdlc_clusters import PdlcClusterAgent, PdlcClusterJob  # noqa: F401  # PRD-326 W2B: outbound Cluster Agents & signed jobs
from .workspace_prompts import WorkspacePromptTestCase, WorkspacePromptTestRun, WorkspacePromptVersion  # noqa: F401  # PRD-307 W3: a workspace's own prompts

# PRD-38.4: SDK API Keys (safe — standalone table, no FK deps on workspaces)
try:
    from .sdk_api_keys import *
except ImportError:
    pass

try:
    from .connector_webhooks import ConnectorWebhookEvent  # noqa: F401  # PRD-295 S2.4: Durable connector webhook events
except ImportError:
    pass

try:
    from .sandbox_git_grants import SandboxGitGrant  # noqa: F401  # PRD-296 S1.1: Zero-token Git Branch-Guard Proxy grants
    from .sandbox_sessions import SandboxSession  # noqa: F401  # PRD-296 S2.1: Ephemeral coding sandbox sessions
except ImportError:
    pass

try:
    from .channels import *  # PRD-55: Channel Connections
except ImportError:
    pass

# Optional model packs (may not exist in all deployments/branches)
try:
    from .composio import *  # PRD-36: Composio integration
except ImportError:
    pass

try:
    from .cloud_sync import *  # PRD-42: Cloud Document Sync
except ImportError:
    pass

try:
    from core.workspaces.models import *  # PRD-37: Workspaces
    from core.workspaces import *  # Import all workspace module components
except ImportError:
    pass

try:
    from .trajectories import TrajectoryRecord  # noqa: F401  # PRD-328: ATIF v2.0 trajectory index
except ImportError:
    pass
