
/**
 * API Client — one transport (Clerk auth + workspace header + error handling)
 * over the backend API. Real failures surface honestly: PRD-168 S3 removed the
 * mock fallback/data system; dev uses the real PRD-153 local stack.
 * Base URL: NEXT_PUBLIC_API_URL; relative in enterprise (lib/api-base-url.ts).
 */

import type {
  BrandReferenceChange,
  BrandReferenceStance,
  BrandStyleResponse,
  SocialAiOption,
  SocialAiOptionsState,
  SocialMediaToolsInput,
  SocialMediaToolsResponse,
} from './brand-style-types'
import type {
  SocialMusicResponse,
  SocialPlan,
  SocialPlanAutoDraft,
  SocialPlanAutoRequest,
  SocialPlanInput,
  SocialPlansResponse,
  SocialPlanSlotsResponse,
  SocialPostMusic,
  SocialTopic,
  SocialTopicInput,
  SocialTopicsResponse,
} from './socials-plan-types'
import type {
  SocialPlanHealthItem,
  SocialPlanProposal,
  SocialPostedFilters,
  SocialPostedResponse,
  SocialVoiceExample,
} from './socials-results-types'
import type {
  ModuleInstallRequestResult,
  ModulePackageBody,
  ModulePackageResult,
  ModuleReplaceDefaultResult,
  ModuleRevokePreviousKeyResult,
  ModuleRotateKeyResult,
  ModuleRow,
  ModuleSwitchOffResult,
  ModuleSwitchOnResult,
} from './modules/types'
import { moduleOf, modulesCatalogOf, modulesOf, type ModulesCatalog } from './modules/rows'
import type {
  FieldValue,
  ModulePageAnswer,
  ModuleRecord as ModuleRecordData,
  PageComparison,
  RecordsAnswer,
  RecordsExportPage,
  RecordsPage,
  RecordsQuery,
  Where,
} from './described-pages/types'
import {
  parseComparison,
  parseCount,
  parseDeleted,
  parseExportPage,
  parsePageAnswer,
  parseRecord,
  parseRecordsAnswer,
  parseRecordsPage,
} from './described-pages/parse'
import {
  DOCUMENT_REFUSED,
  UNREADABLE_COMPARISON,
  UNREADABLE_COUNT,
  UNREADABLE_DELETED,
  UNREADABLE_EXPORT,
  UNREADABLE_RECORD,
  UNREADABLE_RECORD_PAGE,
  UNREADABLE_RECORDS,
} from './described-pages/labels'
import { withoutLock } from './described-pages/record-parts'
import { pathSegment, readAnswer, recordsSearch, whereSearch } from './described-pages/requests'
import * as dashboardAnswers from './dashboards/parse'
import * as dashboardWords from './dashboards/labels'
import type {
  CatalogueAnswer,
  DashboardAnswer,
  DashboardChange,
  DashboardComparison,
  DashboardData,
  DashboardListItem,
  DashboardSettings,
  DeletedAnswer,
  DraftAnswer,
  FeedTrial,
  NewDashboard,
  PageMessage,
  RefreshAnswer,
  SourcesAnswer,
  Starter,
  VersionDetail,
  VersionRow,
  WorkspaceAlertsAnswer,
} from './dashboards/types'
import { apiBaseUrl } from './api-base-url'
import { reportUnauthorized } from './api-unauthorized'
import { CLOUD_REVIEW_TOKEN_HEADER, cloudInstallGate } from './marketplace/cloud-install-gate'
// PRD-277 US-302: the enterprise session's cookie and cross-site header, added here and nowhere else.
import { sessionHeadersForAnyMethod, withSession } from './enterprise/session-transport'
import type { AuthEdition } from './edition-name'
import type { PutMyStudioLook, PutWorkspaceStudioLook, ResolvedStudioLook, StudioLookState } from './studio-look/contract'

interface ApiResponse<T = any> {
  data: T
  success: boolean
  message?: string
  error?: string
}

interface ApiError {
  message: string
  status: number
  code?: string
}

export interface RAGConfig {
  id?: number
  name: string
  embedding_model: string
  chunk_size: number
  chunk_overlap: number
  retrieval_strategy: string
  top_k: number
  similarity_threshold: number
  configuration?: any
  is_active?: boolean
}

// PRD-142 Wave 0 — "Is it working?" dashboard tiles. Shapes mirror the
// analytics_real.py endpoints exactly; the request() helper returns the
// parsed JSON body directly (no ApiResponse envelope on these routes).
export interface ActivationMetric {
  activated: number
  total_workspaces: number
  rate: number
  generated_at: string
}

export interface MissionSuccessRateMetric {
  value: number
  trend: number
  total_executions: number
  successful_executions: number
  sources?: { workflows: number; missions: number }
}

export interface ErrorsBySubsystemMetric {
  window: string
  total: number
  by_subsystem: Array<{ subsystem: string; count: number; rate: number }>
  generated_at: string
}

export interface WidgetEngagementMetric {
  window: string
  by_event_type: Array<{ event_type: string; count: number }>
  sessions: number
  generated_at: string
}

export interface PrimitiveHealthMetric {
  primitives: Array<{
    name: string
    status: 'green' | 'degraded' | 'down' | 'unknown'
    last_checked: string | null
  }>
  generated_at: string
}

// PRD-197 S4 — per-seam retrieval substrate health (workspace-admin reachable).
export interface SubstrateSeamHealth {
  seam: string
  searches: number
  error_rate: number
  empty_rate: number
  avg_latency_ms: number | null
  p95_latency_ms: number | null
  status: 'green' | 'degraded' | 'down' | 'unknown'
}

export interface SubstrateHealthMetric {
  generated_at: string
  window_seconds: number
  seams: SubstrateSeamHealth[]
}

// PRD-185 S12 — own-workspace cockpit tiles (workspace-admin reachable).
export interface SloItem {
  sli: string
  description: string
  value: number | null
  unit: string
  target: number
  target_comparator: string
  window_seconds: number
  sample_size: number
  meets_target: boolean | null
}

export interface SlosMetric {
  generated_at: string
  window_seconds: number
  slos: SloItem[]
}

export interface WorkspaceActivationMetric {
  activated: boolean
  completed_missions: number
  generated_at: string
}

export interface DeliverableFreshnessMetric {
  last_produced_at: string | null
  age_seconds: number | null
  total: number
  generated_at: string
}

// PRD-189 S2 — cross-sell persistence integrity (the Commerce tile).
export interface CommerceIntegrityMetric {
  synced: boolean
  reported_fbt_edges: number | null
  present_fbt_edges: number | null
  drift: number | null
  ok: boolean | null
  last_orders_sync_at: number | null
  last_catalog_sync_at: number | null
  generated_at: string
}

// ─── Admin workspace override ────────────────────────────────────────
// Module-level override that takes priority over localStorage.
// Set by AdminWorkspaceSwitcher; reset on unmount.
let _adminWorkspaceOverride: string | null = null

export function setAdminWorkspaceOverride(wsId: string | null) {
  _adminWorkspaceOverride = wsId
}

export function getAdminWorkspaceOverride(): string | null {
  return _adminWorkspaceOverride
}

// ─── PRD-196 governance surface types ────────────────────────────────
export interface ApprovalGrantOversight {
  risk_class: string
  tier: 'monitor' | 'human_on_the_loop' | 'human_in_the_loop' | string
  rationale: string
  requires_approval: boolean
}

// PRD-225: the cascade of downstream work parked behind a question.
export interface QuestionCascadeTask {
  id: number
  title: string
  status: string
}
export interface QuestionCascade {
  total: number
  tasks: QuestionCascadeTask[]
}

// F091-E1: whose job a card belongs to — the agent and the ticket.
export interface GrantOwner {
  agent?: { id: number; name?: string | null } | null
  /** PRD-252 R4: `number` is the ticket's number, #0042 */
  ticket?: { id: number; title?: string | null; number?: string | null } | null
}

export interface ApprovalGrant {
  id: number
  workspace_id: string | null
  subject_type: string
  subject_id: string
  tool_name: string | null
  risk_tier: string | null
  agent_id: number | null
  status: string
  reason: string | null
  estimated_cost_usd: string | null
  requested_at: string | null
  expires_at: string | null
  granted_at: string | null
  granted_by: string | null
  revoked_at: string | null
  revoked_by: string | null
  oversight?: ApprovalGrantOversight
  /** PRD-193 S4: params snapshot + executed_result land here on resume. */
  details?: Record<string, unknown>
  // PRD-225: a grant is a question when its decision is words, not a boolean.
  kind?: 'approval' | 'question' | string
  question_md?: string | null
  options?: string[] | null
  answer_text?: string | null
  answered_by?: string | null
  answered_at?: string | null
  asked_by_agent_id?: number | null
  /** F091-E1: the agent and the ticket this card belongs to (list rows). */
  owner?: GrantOwner | null
  channel_refs?: Record<string, unknown>
  /** Downstream tasks blocked behind a question (question rows only). */
  cascade?: QuestionCascade
  /** PRD-292: a question card answered as an approval: owner, admin or editor only (question rows only). */
  answered_by_approvers?: boolean
}

export interface ApprovalGrantsResponse {
  grants: ApprovalGrant[]
}

export interface GovernanceStatus {
  policy_plane: { enforcing: boolean }
  grants: { by_status: Record<string, number>; total: number }
  audit: {
    policy_verdicts: { total: number; by_action: Record<string, number> }
    window_days: number
  }
  retention: { retention_days: number | null; floor_days: number | null; configured: boolean }
}

export interface AuditLogRow {
  id: number
  created_at: string | null
  actor_type: string
  user_id: number | null
  /** The names as they are now (PRD-313 US-301); null when it was nobody, or somebody who is gone. */
  person?: string | null
  agent?: string | null
  /** Somebody who is not one of the workspace's people. */
  outsider?: boolean
  action: string
  resource_type: string | null
  resource_id: string | null
  resource_name: string | null
  details: Record<string, any>
  /** An erasure emptied who did it, or what the row said (PRD-313 §4.7). */
  actor_erased?: boolean
  content_erased?: boolean
}

export interface AuditNamed {
  id: number
  name: string
}

/** Who the audit log can be filtered by. */
export interface AuditWho {
  people: AuditNamed[]
  agents: AuditNamed[]
}

export interface AuditLogResponse {
  rows: AuditLogRow[]
  total: number
  limit: number
  offset: number
  /** With one thing's history: rows about the same kind of thing that an erasure left without saying which one. */
  erased_beside?: number
}

export interface AuditLogFilters {
  action_prefix?: string
  actor_type?: string
  person?: number
  agent?: number
  resource_type?: string
  resource_id?: string
  since?: string
  until?: string
  limit?: number
  offset?: number
}

export interface PolicyDocument {
  posture: 'balanced' | 'strict' | 'permissive' | string
  agents_inherit_admin: boolean
  route_overrides: Record<string, 'auto' | 'ask'>
}

export interface BudgetConfig {
  window?: 'day' | 'month' | 'all' | string
  max_cost_usd?: number
  max_total_tokens?: number
}

export interface GdprErasureGap {
  store: string
  reason: string
}

export interface GdprUntaggedHistory {
  stores: string[]
  reason: string
}

export interface GdprSubjectErasureResult {
  workspace_id: string
  subject_id: string
  erased_at?: string
  sql: { deleted: number }
  derived: { field_memory_deleted: number; durable_memory_deleted: number }
  gaps: GdprErasureGap[]
  untagged_history?: GdprUntaggedHistory
  /** A legal hold keeps them: nothing was erased, and it is done once the hold is lifted (PRD-313 US-303). */
  held?: boolean
  reference?: string
}

export interface GdprWorkspaceErasureResult {
  workspace_id: string
  complete?: boolean
  /** A legal hold keeps the workspace: it is closed, and erased once the hold is lifted (PRD-313 US-303). */
  held?: boolean
  derived?: { field_memory_deleted: number; durable_memory_deleted: number }
  [key: string]: any
}

// ===== PRD-204 Auto Watcher: watchlist types =====
export interface WatchRow {
  id: string
  title: string
  watch_type: string
  target_type: string
  target_id: string
  /** The Playbook a watched run is of (PRD-315 2.25); null when the run is gone. Only the list sends it. */
  playbook_id?: number | null
  status: string
  policy: string
  success_criteria: string | null
  quality_threshold: number
  final_score: number | null
  /** x10 display convention from the backend, e.g. "8.3/10" or "unscored". */
  final_score_display: string
  final_verdict: string | null
  actions_taken: number
  action_budget: number
  last_checked_at: string | null
  next_check_at: string | null
  deadline_at: string | null
  created_at: string | null
  closed_at: string | null
  lineage?: Array<Record<string, string>>
}

export interface WatchEventRow {
  event_type: string
  summary: string | null
  score: number | null
  action_taken: string | null
  requires_attention: boolean
  created_at: string | null
}

export interface WatchesResponse {
  watches: WatchRow[]
  total: number
}

// ===== PRD-228 Fleet State: live floor read-model =====
export interface FleetCurrentWork {
  kind: 'board_task' | 'mission_task'
  id: number | string
  title: string
  since: string | null
}

export interface FleetAgentRow {
  agent_id: number
  name: string
  current: FleetCurrentWork | null
  queue_depth: number
  blocked: { count: number; open_asks: Array<number | string> }
  watches: { active: number; needs_attention: number }
  last_activity_at: string | null
  // Omitted when the cost source is unavailable (fail-soft).
  cost_24h?: { tokens: number; usd: number }
  // PRD-234 S3: which lane runs the agent, and the live facts of its current
  // Claude Code session (null for API work).
  runtime?: 'api' | 'cli'
  session?: FleetSession | null
}

export interface FleetSession {
  task_id?: number
  session_id?: string
  host_id?: string
  provider?: string
  model?: string
  live_tool?: string
  last_event?: string
  last_event_at?: string
  exit_reason?: string
  cwd?: string
  recent_tools?: Array<{ at?: string; tool?: string; subject?: string; decision?: string; reason?: string; answer?: string }>
}

export interface FleetHost {
  id: string
  name: string
  status: string
  online: boolean
  last_seen_at?: string | null
  capabilities?: { claude?: { version?: string | null } | null } | null
}

export interface FleetStateResponse {
  version: number
  generated_at: string | null
  window_hours: number
  cost_available: boolean
  cost_source: string | null
  // Source-availability flags (mirror cost_available): false means the source
  // failed and its fields carry fail-soft defaults, not real values — so a
  // degraded source is distinguishable from a genuine zero (P228-RVW-6).
  watches_available: boolean
  asks_available: boolean
  agents: FleetAgentRow[]
  // PRD-234 S3: present only when session mode is on (local edition).
  hosts?: FleetHost[]
}

export interface WatchDetailResponse {
  watch: WatchRow
  recent_events: WatchEventRow[]
}

// ===== PRD-233 S6 Local profile: who Auto is talking to =====
export interface ProfileResponse {
  edition: AuthEdition
  editable: boolean // true only in the local edition: elsewhere the sign-in provider manages the profile
  id: number | null
  email: string | null
  name: string | null
  username: string | null
  avatar_url: string | null
  system_role: string
  // Why email is read-only (the operator lookup key / the identity provider)
  email_note: string
}

export interface ProfileUpdateRequest {
  name?: string
  username?: string
  avatar_url?: string
}

// ===== PRD-251 Socials: posts and their approval lifecycle =====
export type SocialPostStatus =
  | 'draft'
  | 'rendering'
  | 'needs_approval'
  | 'changes_requested'
  | 'approved'
  | 'scheduled'
  | 'publishing'
  | 'published'
  | 'partially_published'
  | 'failed'
  | 'missed'
  | 'archived'

/** `{"base": text, "channels": {toolkit: text}}`: the base text plus per-channel overrides. */
export interface SocialPostCopy {
  base?: string
  channels?: Record<string, string>
}

/** D7: where a claim's figure comes from (`sources[claim]`). */
export interface SocialClaimSource {
  kind: 'deliverable' | 'report' | 'document' | 'url' | 'metric'
  ref: string
  as_of?: string | null
}

export interface SocialReviewEntry {
  at: string
  by: string
  action: string
  comment: string | null
  /** F378: a `retake` entry keeps the take it replaced; a `retake_undone` one names the retake it undid. */
  previous?: Record<string, unknown>
  undid?: string
  /** P256-FIX-SOC-2: a `needs_input` entry names the fields to fill in (their labels) and the composer's questions. */
  fields?: string[]
  questions?: string[]
  /** P256-FIX-SOC-5: a `render` entry says when that render gives up (UTC ISO). */
  gives_up_at?: string
}

/**
 * P256-FIX-SOC-5 (F437): where a post's render stands, derived by the server from its history
 * (orchestrator/core/social_render_state.py); `null` before any render.
 */
export interface SocialPostRender {
  state: 'rendering' | 'done' | 'failed' | 'waiting'
  started_at: string | null
  gives_up_at: string | null
  finished_at: string | null
  why: string | null
}

/**
 * D11 (S1.5): the voice a post is spoken with; `null` on the post is Kokoro with the template's
 * own voice. PRD-251B US-B306: `{ toolkit: 'kokoro', voice_id }` is one of Kokoro's voices.
 */
export interface SocialPostVoice {
  toolkit: string
  voice_id: string
  name?: string
}

/**
 * D12 (S1.8): footage or a still a post asks one of its template's slots to be
 * filled with. A client writes `prompt`; a render records the rest once the
 * file is in our storage (`status: 'done'`), and reuses it while the prompt stands.
 */
export interface SocialPostFootage {
  prompt: string
  status?: 'done'
  toolkit?: string
  model?: string
  deliverable_id?: string
  name?: string
  sha256?: string
  bytes?: number
  content_type?: string
  estimate_usd?: number
  cost_usd?: number
  generated_at?: string
  /** PRD-251B US-B305: the AI options made for an image slot, until one is picked. */
  options?: SocialAiOption[]
  options_state?: SocialAiOptionsState
  options_error?: string
}

export interface SocialPost {
  id: string
  workspace_id: string
  created_by: string
  title: string
  brief: string | null
  copy: SocialPostCopy
  format: string | null
  template_id: string | null
  variables: Record<string, unknown>
  sources: Record<string, unknown>
  media: Record<string, unknown>
  voice?: SocialPostVoice | null
  /** Slot name → the footage it asks for; `null` plays the template's own motion graphics. */
  footage?: Record<string, SocialPostFootage> | null
  status: SocialPostStatus
  /** P256-FIX-SOC-5: where its render stands (when it started, when it gives up, why it waits or failed). */
  render?: SocialPostRender | null
  /** PRD-251D US-D108: false when its file was made before its last change to what a render reads, so
   * Approve waits for a render. The server always sends it; a post read without it counts as current. */
  file_current?: boolean
  content_hash: string
  approved_hash: string | null
  approved_by: string | null
  approved_at: string | null
  override_unsourced: boolean
  review_log: SocialReviewEntry[]
  scheduled_for: string | null
  timezone: string | null
  /** PRD-251B (B11): the slot the post is planned for, UTC; moving it never voids an approval. */
  planned_for: string | null
  /** PRD-251B (B5): the chosen video length in seconds, one the template declares. */
  length_seconds: number | null
  /** US-210: the campaign (a plan, B6) the post belongs to, if any. */
  campaign_id?: string | null
  /** Where the post publishes (US-204): approved content, so changing them resets an approval. */
  targets?: SocialPostTarget[]
  /** US-208: the composer's last preview render (half resolution), outside the hash and `media`. */
  preview?: SocialPostPreview | null
  /** PRD-251B Wave 2: the plan slot the post was made for, and its music (null: the template's). */
  slot_key?: string | null
  /** PRD-251C: the batch a weekly or monthly plan made it in ("2026-W43", "2026-11"). */
  batch_key?: string | null
  music?: SocialPostMusic
  /** PRD-251D US-D301: the post's own look on its template, each key optional (absent: the kit's own); a render setting. */
  look?: { mode?: 'light' | 'dark'; accent?: 'bold' | 'sparing'; logo?: boolean } | null
  /** F378: on a retake's answer, what the composer had to say (its warnings, its questions for the owner). */
  take?: { warnings: string[]; questions: string[] }
  created_at: string
  updated_at: string
}

/** A target's options: the values of its post kind's `$option.<name>` (LinkedIn's author, TikTok's privacy level...). */
export type SocialPostTargetOptions = Record<string, string | number | boolean | string[]>

/** One channel and post kind a post publishes to, as PUT /api/socials/posts/{id}/targets takes it. */
export interface SocialPostTargetInput {
  toolkit: string
  post_kind: SocialPostKind
  options?: SocialPostTargetOptions
}

/** A post's target as the post answers it: its options, and the receipt the publisher fills (Wave 3). */
export interface SocialPostTarget {
  id: string
  toolkit: string
  post_kind: SocialPostKind
  options: SocialPostTargetOptions
  status: 'pending' | 'uploading' | 'published' | 'failed'
  attempts: number
  remote_id: string | null
  permalink: string | null
  error: string | null
  published_at: string | null
  /** What the receipt says beside the id and link: an optional step skipped, and why (Wave 3). */
  notes?: string[]
}

export interface SocialPostsResponse {
  posts: SocialPost[]
  total: number
}

/** One file of a post's preview: `url` is the post's media route (fetched with auth). */
export interface SocialPreviewFile {
  name: string
  url: string
  aspect?: string
  content_type?: string
  duration?: number
  width?: number
  height?: number
}

/** US-208: a post's preview render, for the version `content_hash` names. */
export interface SocialPostPreview {
  status: 'rendering' | 'done' | 'failed'
  content_hash: string
  files: SocialPreviewFile[]
  error: string | null
  at: string
}

/** A social template's variable (core/social_templates.py variables_schema). */
export interface SocialTemplateVariable {
  type: 'text' | 'number' | 'boolean'
  label?: string
  description?: string
  default?: string | number | boolean
  claim?: boolean
  max_chars?: number
  min?: number
  max?: number
}

/** The composer's template: what its fields and preview sizes come from. */
export interface SocialComposeTemplate {
  id: string
  name: string
  format: 'social_image' | 'social_video'
  sizes: string[]
  variables_schema: Record<string, SocialTemplateVariable>
}

/** GET /api/socials/sources: a candidate a claim may be bound to (D7). */
export interface SocialSourceCandidate {
  kind: SocialClaimSource['kind']
  ref: string
  title: string
  detail?: string | null
  as_of?: string | null
  value?: unknown
}

/** A variable of the post's template, as the post stores it: its value, and whether it is a claim (D7). */
export interface SocialPostVariable {
  value: string | number | boolean
  claim?: boolean
}

export interface CreateSocialPostInput {
  title: string
  brief?: string | null
  copy?: SocialPostCopy
  /** US-207: what the composer's proposal fills in. */
  format?: string | null
  template_id?: string | null
  variables?: Record<string, SocialPostVariable>
  sources?: Record<string, SocialClaimSource>
  /** PRD-251B (B5): the chosen video length, one the template declares. */
  length_seconds?: number | null
  /** Slot name → `{ prompt }`; `null` asks for no footage. */
  footage?: Record<string, { prompt: string }> | null
  /** PRD-251D US-D301: the post's look (light or dark, the accent, the logo); `null` is the kit's own. */
  look?: SocialPost['look']
}

/** POST /api/socials/compose (US-207): what the composer asks for. */
export interface SocialComposeInput {
  brief: string
  /** The channels (toolkits) to write for; every connected one when omitted. */
  channels?: string[]
  format?: string | null
  /** PRD-251B (US-B103): the editor's chosen template and length, honoured by the proposal. */
  template_id?: string | null
  length_seconds?: number | null
  /** The template fields the person filled in (name → value): kept as written; Auto writes the rest. */
  given_variables?: Record<string, string | number | boolean>
}

/** The composer's draft proposal: checked by the server, never saved until "Save draft". */
export interface SocialComposeProposal {
  title: string
  copy: { base: string; channels: Record<string, string> }
  format: string | null
  template_id: string | null
  /** US-208: the chosen template's variables and sizes; null when none fits. */
  template: SocialComposeTemplate | null
  variables: Record<string, SocialPostVariable>
  sources: Record<string, SocialClaimSource>
  channels: string[]
  warnings: string[]
  /** F378: what Auto needs from the owner before the post can be made, in plain words. */
  questions?: string[]
}

export interface UpdateSocialPostInput {
  title?: string
  brief?: string | null
  copy?: SocialPostCopy
  /** `null` (or `{ toolkit: 'kokoro' }`) speaks with Kokoro. */
  voice?: SocialPostVoice | { toolkit: 'kokoro' } | null
  /** Slot name → `{ prompt }`; `null` asks for no footage. */
  footage?: Record<string, { prompt: string }> | null
  /** US-208: what the composer saves again after a first save. */
  format?: string | null
  template_id?: string | null
  variables?: Record<string, SocialPostVariable>
  sources?: Record<string, SocialClaimSource>
  /** PRD-251B (B5): the chosen video length; null for none. */
  length_seconds?: number | null
  /** The post's files, `{aspect: [Deliverable ids]}`: the editor's Library picks one (US-B109). */
  media?: Record<string, string[]>
  /** PRD-251B: the music (a render setting): null the template's track, {track: null} none. */
  music?: SocialPostMusic
  /** PRD-251D US-D301: the post's look (a render setting); `null` is the kit's own. */
  look?: SocialPost['look']
}

/** GET /api/socials/voices: what a post can be spoken with (D11, D15). */
export type SocialVoiceSourceStatus = 'available' | 'connect' | 'unavailable'

export interface SocialVoiceSource {
  toolkit: string
  label: string
  /** available: choose it; connect: connect it in Composio first; unavailable: connected, but `reason`. */
  status: SocialVoiceSourceStatus
  builtin: boolean
  /** Whether the toolkit lists its voices here (otherwise a voice id is typed in). */
  lists_voices: boolean
  reason?: string | null
}

export interface SocialVoiceSourcesResponse {
  sources: SocialVoiceSource[]
  problem: string | null
}

/** GET /api/socials/voices/{toolkit}: a connected voice toolkit's own voices. */
export interface SocialToolkitVoice {
  id: string
  name: string
  description?: string | null
}

export interface SocialToolkitVoicesResponse {
  toolkit: string
  voices: SocialToolkitVoice[]
}

/** The `socials` block of GET /api/workspaces/current (D1): the platform master switch and this workspace's. */
export interface WorkspaceSocialsState {
  available: boolean
  enabled: boolean
  /** D6 (S2.4): whether a campaign in series mode can be approved as one series. */
  series_approval?: boolean
}

/**
 * The `voice_live` block of GET /api/workspaces/current (mirrors `WorkspaceSocialsState`):
 * `available` is the SaaS plan gate for Auto Live (D34; always true in the local edition),
 * `enabled` is this workspace's own switch (Settings → Voice → Auto Live). The platform
 * switch and the Retell credentials live under System Settings → Voice instead.
 */
export interface WorkspaceVoiceLiveState {
  available: boolean
  enabled: boolean
}

/** This month's render minutes (PRD-251 S1.1c): `quota_minutes` is null when the plan has no quota. */
export interface SocialRenderMinutes {
  used_minutes: number
  used_seconds: number
  quota_minutes: number | null
  remaining_minutes: number | null
  exhausted: boolean
  period_start: string
  period_end: string
}

export interface SocialsUsageResponse {
  render_minutes: SocialRenderMinutes
}

/**
 * GET /api/socials/posts/{id}/media (D9, S3.4): one file of a post's media, with
 * a presigned link served inline (it expires; fetch the list again for a fresh one).
 * `url` is null when the file has no stored object, and `error` says why.
 */
/** One of the workspace's social templates, for the editor's Look gallery (PRD-251B US-B102). */
export interface SocialTemplateSummary {
  id: string
  name: string
  description: string | null
  /** The template format: social_image | social_video. */
  format: string
  kind: 'image' | 'video'
  sizes: string[]
  /** The lengths a video template offers, in seconds (US-B104); an image offers none. */
  durations: number[]
  /** A presigned inline link to the rendered thumbnail, or null until the backfill made one. */
  thumbnail_url: string | null
  is_starter: boolean
  updated_at: string | null
  /** The slots a generation toolkit may fill (S1.8): the hook and b-roll the AI footage switch asks for, and the stills. */
  footage_slots: string[]
  /** PRD-251B US-B305: those of them that take a still: the Look card's AI-made images. */
  image_slots?: string[]
  /** Each of image_slots with its label ("Photo", "Before photo"): the Look's photo spots. */
  image_slot_labels?: Record<string, string>
  /** The template's fields, some of them claims (D7): the editor's Text on the image card. */
  variables_schema: Record<string, SocialTemplateVariable>
  /** F377: each shorter cut's length (seconds, as text) with the fields it never shows: a post at that length needs none of them. */
  fields_cut_out?: Record<string, string[]>
  /** F377: 'software' for a video told on a software product's own screens; null for any business. */
  made_for?: string | null
  /** PRD-251D US-D301: the look choices it takes: 'mode' (light or dark) only when built on paper, 'accent' and 'logo' always. */
  looks?: Array<'mode' | 'accent' | 'logo'>
  /** The sample text of those fields (what the thumbnail shows): greyed in as each empty field's example. */
  sample_data?: Record<string, string | number | boolean>
}

/** POST /api/socials/templates/{id}/preview-page (PRD-251D US-D201): what the editor has on screen. */
export interface SocialPreviewPageInput {
  /** Each filled field's value; a field left out is empty. */
  values: Record<string, string | number | boolean>
  /** One of the template's sizes ("1080x1350"); null for its first. */
  size: string | null
  /** A ticked channel posts it as a story: a 9:16 keeps the story's safe zone. */
  story: boolean
  /** The photo spots the post holds a picture for: each shows a marker where the picture goes. */
  photos: string[]
  /** PRD-251D US-D301: the look on screen, sent only when the post has one. */
  look?: SocialPost['look']
}

/** The template as one self-contained page, and the version of the kit's font faces it expects. */
export interface SocialPreviewPage {
  html: string
  fonts_version: string
}

/** GET /api/socials/brand-kit/preview-fonts: the kit's @font-face rules, each file a data: URI. */
export interface SocialPreviewFonts {
  css: string
}

/** GET /api/socials/footage (D12, D15): the generation toolkit a render would use per kind, or why none. */
export interface SocialFootageKind {
  available: boolean
  toolkit?: string
  label?: string
  model?: string
  reason?: string
}

export interface SocialFootageSources {
  kinds: { video?: SocialFootageKind; image?: SocialFootageKind }
  problem?: string | null
}

/** GET /api/deliverables: the fields the editor's Library shows (PRD-251B US-B109). */
export interface DeliverableSummary {
  id: string
  title: string
  artifact_type: string
  file_name: string | null
  preview_url: string | null
  created_at: string
}

export interface DeliverableSummaryList {
  deliverables: DeliverableSummary[]
  total: number
}

export interface SocialPostMediaLink {
  aspect: string
  deliverable_id: string
  name: string | null
  url: string | null
  content_type: string | null
  bytes: number | null
  error: string | null
}

/** A post kind a channel publishes (social_post_targets.post_kind). */
export type SocialPostKind = 'text' | 'image' | 'carousel' | 'video' | 'reel' | 'short' | 'story'

/**
 * One post kind of a connected channel (D8, S3.2). `reason` says why it is not
 * available (a missing or blocked action, public storage); `needs_public_storage`
 * marks a step that takes only a link, skipped or blocking without public storage.
 */
export interface SocialChannelPostKind {
  kind: SocialPostKind
  available: boolean
  reason: string | null
  needs_public_storage: boolean
}

/**
 * GET /api/socials/channels: a social channel connected in the workspace. `verified`
 * is false for a generic channel until one of its targets has published (its label
 * says "unverified channel"); `setup_note` is what connecting it takes beyond Composio.
 */
export interface SocialChannel {
  toolkit: string
  label: string
  post_kinds: SocialChannelPostKind[]
  verified: boolean
  setup_note: string | null
  /** US-207: the channel's copy limits (`text`; `title`, `hashtags` where it has them); null when none is known. */
  copy_limits?: SocialCopyLimits | null
}

export interface SocialCopyLimits {
  text: number
  title?: number
  hashtags?: number
}

/** PRD-251 S2.4 (D6): a campaign approves its posts one by one, or as one series. */
export type SocialCampaignApprovalMode = 'per_post' | 'series'

/** A named set of posts. `approved_hash_set` holds the content hashes a series approval approved. */
export interface SocialCampaign {
  id: string
  workspace_id: string
  name: string
  approval_mode: SocialCampaignApprovalMode
  approved_hash_set: string[]
  approved_by: string | null
  approved_at: string | null
  created_by: string
  created_at: string
  updated_at: string
  /** GET /api/socials/campaigns: how many posts the campaign holds. */
  post_count?: number
  /** PRD-251B (B6): a plan is a campaign of kind "plan"; PRD-251C: its rhythm and batch day. */
  kind?: 'campaign' | 'plan'
  make?: { rhythm?: 'daily' | 'weekly' | 'monthly'; batch_day?: string }
}

/** GET /api/socials/campaigns/{id}: the campaign with its posts, oldest first. */
export interface SocialCampaignWithPosts extends SocialCampaign {
  posts: SocialPost[]
}

export interface SocialCampaignsResponse {
  campaigns: SocialCampaign[]
  total: number
}

/** A post the approver was shown: the content_hash of the version on screen (D6). */
export interface SocialSeriesShownPost {
  post_id: string
  content_hash: string
  /** D7's second confirmation, for this post's unsourced claims. */
  override_unsourced?: boolean
}

/** Why a series approval left a post unapproved. */
export type SocialSeriesLeftReason = 'changed' | 'unsourced' | 'not_waiting' | 'not_in_campaign' | 'not_shown' | 'not_in_batch' | 'render_again'

export interface SocialSeriesLeftPost {
  post_id: string
  title: string | null
  status: SocialPostStatus | null
  reason: SocialSeriesLeftReason
  message: string
  /** `changed`: the post's current hash. */
  content_hash?: string
  /** `unsourced`: the claims to confirm by name. */
  claims?: string[]
  unresolved?: Record<string, string>
}

/** POST /api/socials/campaigns/{id}/approve: the posts approved, and each post left, with why. */
export interface SocialSeriesApproval {
  campaign: SocialCampaign
  approved: SocialPost[]
  left: SocialSeriesLeftPost[]
}

// ===== PRD-261 themes: the answers of orchestrator/api/themes_*.py (plan §2.2) =====
/** PUT /api/themes/choice: 'classic' | 'studio' | an install id (the server checks it). */
export type ThemeChoiceValue = string

/** services/themes/optin.py opt_in_state: required until the member opts in to this package. */
export interface ThemeOptInState { required: boolean; wording: string; packageId: string }

/** services/themes/revocations.py revocation_body: a live revocation's effective level. */
export interface ThemeRevocationState { level: 'warn' | 'disable'; reason: string }

/** One row of GET /api/themes/installed (services/themes/updates.py install_row). */
export interface InstalledTheme {
  installId: string; themeId: string; name: string | null; packageId: string; version: string
  ownerType: string; reviewed: boolean; private: boolean; isDefault: boolean
  pinnedVersion: string | null; previousPackageId: string | null
  pendingPackageId: string | null; pendingVersion: string | null; installedAt: string | null
  optIn: ThemeOptInState; revoked: ThemeRevocationState | null
  /** A cloned core page changed in this release (the clonedFrom drift check). */
  needsUpdate: boolean
  /**
   * The package's signature check (signed_upload.py signature_view, C-05d): `invalid` when the keys
   * file does not load, or when the hosted feed revoked the key that verifies it (local edition).
   */
  signature: ThemeSignatureVerdict
}

/** POST /api/themes/import: the package, its scan and the install (api/themes_import.py upload_item). */
export interface ThemeUpload {
  package: {
    id: string; themeId: string; version: string; name: string | null; digest: string
    ownerType: string; reviewed: boolean; scanVerdict: string | null; scanReport: Record<string, unknown> | null
  }
  install: { id: string; themeId: string; packageId: string; pendingPackageId: string | null; isDefault: boolean } | null
  status: 'installed' | 'update_available' | 'stored'
  /** The same bytes were uploaded before (200 instead of 201). */
  duplicate: boolean
}

/** GET /api/themes/installs/{id}/compare/{packageId} (services/themes/updates.py compare). */
export interface ThemeUpdateComparison {
  installId: string
  from: { packageId: string; version: string; reviewed: boolean }
  to: { packageId: string; version: string; reviewed: boolean }
  files: { added: string[]; removed: string[]; changed: string[] }
  scan: {
    verdict: { from: string | null; to: string | null }
    changed: Record<string, { from: unknown; to: unknown }>
  }
}

/** One install's pin in GET /api/themes/settings. */
export interface ThemePinState {
  installId: string; themeId: string; version: string | null; pinnedVersion: string | null; pinnableVersions: string[]
}

/** GET/PUT /api/themes/settings (services/themes/settings.py read_settings). */
export interface ThemeSettings {
  privateUploads: {
    setting: 'on' | 'off' | null; source: 'workspace' | 'default'; default: 'on' | 'off'
    platform: 'on' | 'off' | 'admins' | 'auto'; effective: 'on' | 'off' | 'admins'
  }
  membersMayChoose: boolean
  installRole: string
  installRoles: string[]
  /** This caller may install (the gate of POST /api/themes/import). */
  canInstall: boolean
  /** The platform switch THEMES_MARKETPLACE (services/themes/listings.py marketplace_switch). */
  marketplace: 'on' | 'off'
  defaultInstallId: string | null
  pins: ThemePinState[]
  updatedAt: string | null
}

/** PUT /api/themes/settings: only the keys sent change; null means the default. */
export interface ThemeSettingsChange {
  privateUploads?: 'on' | 'off' | null
  membersMayChoose?: boolean | null
  installRole?: string | null
  pins?: { installId: string; version: string | null }[]
}

/** GET/PUT /api/themes/looks/{themeId} (services/themes/looks.py looks_response). */
export interface ThemeLooks {
  themeId: string
  looks: Record<string, unknown>[]
  active: Record<string, unknown> | null
  defaultLook: Record<string, unknown> | null
  /** Saved looks the theme's current schema no longer accepts. */
  dropped: number
}

/**
 * PRD-261 M-04: GET /api/themes/mobile/{installId} (services/themes/mobile.py mobile_theme), the
 * member's theme as data for the phone; the phone app copies these types. Token keys keep their
 * leading `--` (Studio's names); each value is `H S% L%` or `#rrggbb`, as the theme wrote it (`fromLooks`:
 * `H S% L%` only, the one form the web paints a Studio token in).
 */
export type MobileThemeScheme = 'light' | 'dark'
export type MobileThemeTokens = Record<string, string>

/** One mascot state: its `.mp4` clip (clips mode only) and its `.png` still, as files-route URLs. */
export interface MobileThemeMascotState { name: string; clip: string | null; still: string | null }

export interface MobileThemeBlock {
  source: 'tokens' | 'fromLooks'
  /** The look's tone for `fromLooks` (its scheme is the one filled); null for `tokens`: follow the device. */
  tone: MobileThemeScheme | null
  tokens: Record<MobileThemeScheme, MobileThemeTokens | null>
  /** Only the roles the theme declares; each URL is relative to the API base. */
  fonts: Partial<Record<'sans' | 'serif' | 'mono', string>>
  mascot: { mode: 'clips' | 'stills' | 'none'; states: MobileThemeMascotState[] }
}

export interface MobileTheme {
  schema: 1
  installId: string
  themeId: string
  version: string
  /** Null when the theme has no mobile block, may not run for this member, or is revoked. */
  mobile: MobileThemeBlock | null
}

// ===== PRD-261 W-C2: the answers of api/marketplace_themes*.py and api/admin_themes.py (plan §2.2) =====
/**
 * services/themes/listings.py _publisher: the id's publisher. `official` only for a reserved publisher
 * whose shown version carries a signature an active Automatos key verifies (QB-21, C-05b); a reserved
 * name alone is never Official.
 */
export interface ThemeListingPublisher { name: string; official: boolean }

/**
 * signature_verify.py Verdict states: `verified` (an active Automatos signing key verifies it),
 * `invalid` (no active key does: no key at all, or only a retired or revoked one; or the version's
 * files don't add up to its digest; on a listing, also when the keys file did not load) and
 * `unsigned` (no signature stored).
 */
export type ThemeSignatureState = 'verified' | 'invalid' | 'unsigned'

/** signature_verify.py Verdict.view: a version's signature check, as the listings carry it (C-05b). */
export interface ThemeSignatureVerdict {
  state: ThemeSignatureState
  /** The active key that verified it; for `invalid`, the retired or revoked key that does, else null; null when unsigned. */
  keyId: string | null
}

/** listings.py installed_state: this workspace's active install of the listed theme. */
export interface ThemeListingInstall {
  installId: string; packageId: string; version: string
  /** The install references the Marketplace package (false: the workspace's own upload of the theme). */
  fromListing: boolean
  /** A newer listed version this install can move to through A-07b's update route, else null. */
  updatePackageId: string | null
}

/** One card of the Themes tab: GET /api/marketplace/themes (listings.py listing_summary). */
export interface ThemeListing {
  /** The theme id with its `/` written as `.` (`acme/ink` is `acme.ink`). */
  listingId: string; themeId: string; name: string | null; description: string | null
  publisher: ThemeListingPublisher; version: string; packageId: string
  /** The shown version's signature check (listings.py listing_summary). */
  signature: ThemeSignatureVerdict
  /** This host can run the version shown (the newest compatible one, else the newest). */
  compatible: boolean
  uses: string[]; pricing: string; cover: string | null; source?: 'cloud' | null
  revoked: ThemeRevocationState | null; installed: ThemeListingInstall | null
  /**
   * The first of theme.json's `phonePreviews` (an Automatos Go screenshot), as a files-route URL; null
   * or absent for a package without phone screenshots (storefront contract, 30 Oct 2026).
   */
  phoneCover?: string | null
}

/** One screenshot of a preset: its screen (null for the preset's own) and its files-route URL. */
export interface ThemePreviewShot { screen: string | null; url: string }

/** listings.py previews_by_preset: one preset and its previews (screen null for the preset's own). */
export interface ThemePresetPreviews {
  id: string; default: boolean; previews: ThemePreviewShot[]
  /** Its Automatos Go screenshots, matched to the preset by the same rule as `previews`; absent or empty without. */
  phonePreviews?: ThemePreviewShot[]
}

/** listings.py _version_entry: one approved version in the detail's versions map. */
export interface ThemeListingVersion {
  packageId: string; engines: Record<string, string> | null; compatible: boolean
  revoked: ThemeRevocationState | null
  /** This version's signature check. */
  signature: ThemeSignatureVerdict
  createdAt: string | null
}

/** GET /api/marketplace/themes/{listingId} (listings.py listing_detail). */
export interface ThemeListingDetail extends ThemeListing {
  presets: ThemePresetPreviews[]; otherPreviews: string[]
  /** The phone screenshots no preset claims (the meaning of `otherPreviews`); absent or empty without. */
  otherPhonePreviews?: string[]
  readme: string | null; changelog: string | null
  base: string | null; tone: string | null; minWidth: number | null
  pages: string[]; routes: string[]
  /** The newest version this host runs, or null when none does. */
  latest: string | null
  /** Version → its entry, newest first. */
  versions: Record<string, ThemeListingVersion>
}

/** POST /api/marketplace/themes/{listingId}/install: 201 created, or 200 with the install it has. */
export interface ThemeListingInstallResult { created: boolean; install: InstalledTheme }

/** POST /api/marketplace/themes/submit (api/marketplace_themes_submit.py submission_item). */
export interface ThemeSubmission {
  package: {
    id: string; themeId: string; version: string; name: string | null; digest: string
    ownerType: string; status: string; reviewed: boolean
    /** The verdict and the non-LLM checks only (review_stage.member_view). */
    scanVerdict: string | null; scanReport: Record<string, unknown> | null
  }
  /** These exact bytes were submitted before (200 instead of 201). */
  duplicate: boolean
}

/** services/themes/review.py package_summary: a Marketplace version in the review queue. */
export interface ThemeReviewPackage {
  id: string; themeId: string; version: string; name: string | null; publisher: string; digest: string
  status: string; reviewed: boolean; scanVerdict: string | null
  submittedBy: number | null; signed: boolean; createdAt: string | null
}

export type ThemeReportNoteOutcome = 'pass' | 'fail'

/** review.py note_view: the isolated review job's summary the reviewer pasted (C-02b). */
export interface ThemeReportNote {
  summary: string; outcome: ThemeReportNoteOutcome; by: number | null
  /** Absent in the answer of POST …/report-note itself. */
  at?: string | null
}

/** review.py _approval: whether approve would pass now, and why not. */
export interface ThemeApprovalState { allowed: boolean; reason: string | null }

/** One row of GET /api/admin/themes/pending. */
export interface ThemePendingVersion extends ThemeReviewPackage {
  reportNote: ThemeReportNote | null; approval: ThemeApprovalState
}

/** review.py _history: one review event, newest first. */
export interface ThemeReviewEvent {
  event: string; from: string | null; to: string | null; by: number | null; reason: string | null; at: string | null
}

/** services/themes/signing.py request_signature / request_view: what a person hands the kit's sign workflow. */
export interface ThemeSignatureRequest {
  requestId: string
  payload: { id: string; version: string; digest: string; files: Record<string, string> }
  payloadSha256: string; algorithm: string; form: string
  /** The exact text the kit signs. */
  canonical: string | null
}

/** GET /api/admin/themes/{packageId}/report (review.py report). */
export interface ThemeReviewReport extends ThemeReviewPackage {
  manifest: Record<string, unknown> | null; scanReport: Record<string, unknown> | null
  reportNote: ThemeReportNote | null; approval: ThemeApprovalState
  history: ThemeReviewEvent[]; signatureRequest: ThemeSignatureRequest | null
  /** An active Automatos signing key verifies the stored signature (signature_verify.package_verdict, C-05b). */
  signatureVerified: boolean
  /** The key that check names: the active one that verifies, or a retired or revoked one that does; else null. */
  keyId: string | null
}

/** POST …/report-note: the version with the note just stored. */
export interface ThemeReportNoteResult extends ThemeReviewPackage { reportNote: ThemeReportNote }

/**
 * POST …/approve: the approved version, its signature request, how many installs were offered it and
 * how many of those (the unpinned ones the server could move) now run it (services/themes/auto_update.py).
 */
export interface ThemeApprovalResult extends ThemeReviewPackage {
  signatureRequest: ThemeSignatureRequest; updatesOffered: number; updatesApplied: number
}

/** POST …/reject: the rejected version and the reason as stored. */
export interface ThemeRejectionResult extends ThemeReviewPackage { reason: string }

/**
 * POST …/deactivate: the version taken down; its digest has a `disable` revocation, and
 * `installsRolledBack` installs on it went back to the previous listed version.
 */
export interface ThemeDeactivationResult extends ThemeReviewPackage {
  reason: string; revocation: 'disable'; installsRolledBack: number
}

/**
 * POST …/signature (signing.py store_signature): stored only once an active Automatos signing key
 * verifies it (C-05b); a signature no active key verifies is a 400 and nothing is stored.
 */
export interface ThemeSignatureResult extends ThemeReviewPackage {
  signature: {
    requestId: string; signature: string; algorithm: string
    /** Always true in a stored answer (the 400 above otherwise). */
    verified: boolean
    /** The active key that verified it, as the `signed` review event names it. */
    keyId: string
  }
}

// ===== PRD-261 W-C4: the answers of the W-C3 routes (admin_theme_revocations*.py, admin_themes.py) =====
/** theme_revocations.level: `warn` keeps the theme running with a notice; `disable` shows its base. */
export type ThemeRevocationLevel = 'warn' | 'disable'

/** theme_revocations.origin: written in this install, or pulled from the hosted revocation feed (C-05h). */
export type ThemeRevocationOrigin = 'local' | 'feed'

/** services/themes/revocation_admin.py revocation_view: one row of the admin's revocations. */
export interface ThemeRevocationRow {
  id: string
  /** A package digest, or null when the row names a theme id. */
  digest: string | null
  themeId: string | null
  /** With a theme id: an exact version or a caret range; null for every version. */
  versionRange: string | null
  level: ThemeRevocationLevel; reason: string; origin: ThemeRevocationOrigin
  createdAt: string | null
  /** Null while the revocation is live. */
  liftedAt: string | null
}

interface ThemeRevocationTerms { level: ThemeRevocationLevel; reason: string }

/**
 * POST /api/admin/themes/revocations (api/admin_theme_revocations.py RevocationBody): a digest, or
 * a theme id with an optional version range, never both. The server refuses any other field.
 */
export type ThemeRevocationCreate =
  | (ThemeRevocationTerms & { digest: string })
  | (ThemeRevocationTerms & { themeId: string; versionRange?: string })

/** POST …/revocations: 201 with the new row, or 200 with the live row that already says the same. */
export interface ThemeRevocationCreateResult { revocation: ThemeRevocationRow; created: boolean }

/** POST …/revocations/{revocationId}/lift: the row with its `liftedAt`. */
export interface ThemeRevocationLiftResult { revocation: ThemeRevocationRow }

/**
 * services/themes/revocation_pull.py sync_status: the local edition's pull of the hosted revocation
 * feed. GET /api/admin/themes/revocations/sync and its Check now (POST …/sync/pull) answer it;
 * both are 404 in the hosted edition, which serves the feed and pulls nothing.
 */
export interface ThemeRevocationSyncStatus {
  /** The local edition with a feed URL set (THEME_REVOCATIONS_URL). */
  enabled: boolean
  lastAttemptAt: string | null; lastSuccessAt: string | null
  /** The last failed pull's plain error, or null. */
  lastError: string | null
  /** The `generatedAt` of the last feed applied. */
  feedGeneratedAt: string | null
  /** How many revocations pulled from the feed are held here. */
  rows: number
  /** The signing key ids the feed revoked. */
  revokedKeys: string[]
  /** No pull succeeded in the last 7 days (revocation_pull.STALE_AFTER), or none ever did. */
  stale: boolean
}

/**
 * GET /api/admin/themes/{packageId}/review-package (services/themes/review_package.py review_link,
 * C-03c): the kit's Theme review job inputs, `package_url` and `expected_digest`.
 */
export interface ThemeReviewPackageLink {
  /** A 15-minute presigned GET of the version's package, rebuilt from its stored files. */
  url: string
  digest: string
  expiresAt: string
}

/** A theme id as path segments: `acme/hello` stays two segments, each one encoded. */
function themeIdPath(themeId: string): string {
  return themeId.split('/').map(encodeURIComponent).join('/')
}

/** The error `request` throws for a non-2xx response. */
export interface ApiHttpError extends Error {
  /** The HTTP status code returned by the API. */
  status?: number
  /** PRD-261 §2.2: the parsed JSON body, when the response had one (step-up's top-level `clerk_error`). */
  body?: unknown
  /** The response's headers, such as a 429's `Retry-After`. */
  headers?: Headers
  /** True when the failure is a transient client-side auth error that may be retried. */
  retryable?: boolean
  /** Machine-readable error code for client-side auth errors. */
  code?: string
}

export const SESSION_EXPIRED_MESSAGE = 'Your session has expired. Sign in again to continue.'
export const CLERK_TOKEN_TIMEOUT_MS = 8_000
const TOKEN_TIMEOUT = Symbol('clerk-token-timeout')

/**
 * The error for a non-2xx response: the message is the body's `detail` (a string, or the JSON of a structured
 * one), else the status text. The status (a conflict, 409, told from a failure), the parsed body as `body` (PRD-261:
 * a structured refusal such as step-up's, lib/theme-host/api.ts) and the response's `headers` ride it.
 */
async function httpErrorOf(response: Response): Promise<ApiHttpError> {
  let detail = response.statusText
  let errorBody: unknown
  try {
    errorBody = await response.json()
    const bodyDetail = (errorBody as { detail?: unknown } | null)?.detail
    if (bodyDetail) {
      detail = typeof bodyDetail === 'string' ? bodyDetail : JSON.stringify(bodyDetail)
    }
  } catch {
    // Response body not JSON, use statusText
  }
  const errorCode = (errorBody as { code?: unknown } | null)?.code
  const expectedQuiet404 = response.status === 404 && errorCode === 'brief_off'
  if (!expectedQuiet404) {
    console.error('❌ API Error:', response.status, response.statusText)
  }
  const attached = { headers: response.headers, ...(errorBody === undefined ? {} : { body: errorBody }) }
  if (response.status === 401) {
    reportUnauthorized(errorBody)
    return Object.assign(new Error(SESSION_EXPIRED_MESSAGE), { status: 401, ...attached })
  }
  return Object.assign(new Error(detail || `HTTP ${response.status}`), { status: response.status, ...attached })
}

class ApiClient {
  private baseUrl: string
  private defaultHeaders: Record<string, string>
  private getClerkToken: (() => Promise<string | null>) | null = null

  constructor() {
    // CRITICAL: Point directly to production backend since Next.js proxy is disabled
    // Frontend runs locally on Mac, backend on remote server

    // Try multiple ways to get the API URL (build-time and runtime); relative in enterprise (PRD-277 US-505)
    this.baseUrl = apiBaseUrl()

    // Default headers - NO API KEY, will use Clerk JWT
    this.defaultHeaders = {
      'Content-Type': 'application/json',
    }

  }

  /**
   * Set the Clerk token getter function
   * Call this from a React component that has access to useAuth()
   */
  public setClerkTokenGetter(getter: () => Promise<string | null>) {
    const firstInstall = !this.getClerkToken
    this.getClerkToken = getter
    if (firstInstall && process.env.NODE_ENV !== 'production') {
      console.log('✅ Clerk token getter configured')
    }
  }

  // PRD-168 S3: the mock config/control system is removed — dev uses the real
  // PRD-153 local stack. request() no longer falls back to mock data.

  // PRD-168 S3: mock control removed. setCurrentPage kept as a no-op so existing
  // usePageAPI() callers don't break; it drives no behaviour now.
  public setCurrentPage(_pageName: string) {}

  /** Public base URL for building backend requests (e.g. skills API that uses raw fetch). */
  getBaseUrl(): string {
    return (this.baseUrl || '').replace(/\/$/, '')
  }

  /** Auth headers (Clerk JWT + workspace) for use with raw fetch. */
  async getAuthHeaders(): Promise<Record<string, string>> {
    const headers: Record<string, string> = { ...sessionHeadersForAnyMethod() }
    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride || localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (workspaceId) headers['X-Workspace-ID'] = workspaceId
    }
    if (this.getClerkToken) {
      try {
        const token = await this.getClerkToken()
        if (token) headers['Authorization'] = `Bearer ${token}`
      } catch (_) { }
    }
    return headers
  }

  /**
   * The Clerk token, or null when there is no getter or it returns null (e.g. local/enterprise or
   * signed-out public routes). If the getter exceeds `CLERK_TOKEN_TIMEOUT_MS`, abort with a
   * retryable auth error rather than sending an unauthenticated request.
   */
  private async clerkTokenOrNull(): Promise<string | null> {
    if (!this.getClerkToken) return null
    let timerId: ReturnType<typeof setTimeout> | undefined
    try {
      const tokenPromise = this.getClerkToken()
      const timeoutPromise = new Promise<typeof TOKEN_TIMEOUT>((resolve) => {
        timerId = setTimeout(() => resolve(TOKEN_TIMEOUT), CLERK_TOKEN_TIMEOUT_MS)
      })
      const result = await Promise.race([tokenPromise, timeoutPromise])
      if (result === TOKEN_TIMEOUT) {
        console.warn(`⚠️ Clerk token fetch timed out after ${CLERK_TOKEN_TIMEOUT_MS}ms — aborting request`)
        throw Object.assign(new Error('Authentication timed out. Please try again.'), {
          retryable: true,
          code: 'auth_token_timeout',
        })
      }
      return result
    } catch (error) {
      if ((error as ApiHttpError | null)?.code === 'auth_token_timeout') throw error
      console.warn('⚠️ Failed to get Clerk token:', error)
      return null
    } finally {
      if (timerId !== undefined) clearTimeout(timerId)
    }
  }

  /** Default + caller headers, the workspace and the bearer; no Content-Type for FormData. */
  private requestHeaders(options: RequestInit, body: RequestInit['body'], token: string | null): Record<string, string> {
    const headers: Record<string, string> = {
      ...this.defaultHeaders,
      ...(options.headers as Record<string, string>),
    }

    // FormData needs browser-set Content-Type with multipart boundary
    if (body instanceof FormData) {
      delete headers['Content-Type']
    }

    // Inject Workspace ID: admin override takes priority over localStorage
    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride
        || localStorage.getItem('last_active_workspace')
        || localStorage.getItem('last_active_org')
      if (workspaceId) {
        headers['X-Workspace-ID'] = workspaceId
      }
    }

    // Add Clerk JWT token if available
    if (token) {
      headers['Authorization'] = `Bearer ${token}`
    }
    return headers
  }

  async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`

    const reviewToken = await cloudInstallGate(endpoint, options, this)
    const token = await this.clerkTokenOrNull()

    let body = options.body
    if (body && typeof body === 'object' && !(body instanceof FormData)) {
      body = JSON.stringify(body)
    }

    const headers = this.requestHeaders(options, body, token)
    if (reviewToken) {
      headers[CLOUD_REVIEW_TOKEN_HEADER] = reviewToken
    }

    const config: RequestInit = {
      ...options,
      body,
      headers,
    }

    try {
      const response = await fetch(url, withSession({
        ...config,
        redirect: 'follow' // Follow redirects automatically
      }))

      if (!response.ok) throw await httpErrorOf(response)

      // Handle empty bodies (204 No Content, or any successful response with no body)
      // without throwing a JSON parse error.
      const text = await response.text()
      const data = text ? JSON.parse(text) : null
      if (process.env.NODE_ENV !== 'production') console.log('✅ API Success:', endpoint, 'Data type:', Array.isArray(data) ? `array[${data.length}]` : typeof data)

      return data
    } catch (error: any) {
      // PRD-168 S3: no mock fallback. Real failures surface honestly instead of
      // being masked with hardcoded data (the dev local stack covers dev).
      if (process.env.NODE_ENV !== 'production') console.error('API request failed:', endpoint, error.message)
      throw error
    }
  }

  /**
   * PRD-265 W2: a binary answer (an invoice PDF) as a Blob, with the same base URL, auth
   * headers and ApiHttpError on a non-2xx answer as `request`.
   */
  async requestBlob(endpoint: string, options: RequestInit = {}): Promise<Blob> {
    const token = await this.clerkTokenOrNull()
    const response = await fetch(`${this.baseUrl}${endpoint}`, withSession({
      ...options,
      headers: this.requestHeaders(options, options.body, token),
    }))
    if (!response.ok) throw await httpErrorOf(response)
    return response.blob()
  }

  // ===== SYSTEM ENDPOINTS =====

  // Generic HTTP methods
  async get<T = any>(endpoint: string, options?: RequestInit) {
    return this.request<T>(endpoint, { ...options, method: 'GET' })
  }

  async post<T = any>(endpoint: string, body?: any, options?: RequestInit) {
    return this.request<T>(endpoint, { ...options, method: 'POST', body })
  }

  async put<T = any>(endpoint: string, body?: any, options?: RequestInit) {
    return this.request<T>(endpoint, { ...options, method: 'PUT', body })
  }

  async patch<T = any>(endpoint: string, body?: any, options?: RequestInit) {
    return this.request<T>(endpoint, { ...options, method: 'PATCH', body })
  }

  async delete<T = any>(endpoint: string, options?: RequestInit) {
    return this.request<T>(endpoint, { ...options, method: 'DELETE' })
  }

  async getSystemHealth() {
    return this.request('/api/system/health')
  }

  async getSystemMetrics() {
    return this.request('/api/system/metrics')
  }

  async getApiHealth() {
    return this.request('/api/health/endpoints')
  }

  // ===== PRD-233 S6 Local profile (GET both editions, PUT local only) =====
  async getProfile(): Promise<ProfileResponse> {
    return this.request<ProfileResponse>('/api/profile')
  }

  async updateProfile(data: ProfileUpdateRequest): Promise<ProfileResponse> {
    return this.request<ProfileResponse>('/api/profile', {
      method: 'PUT',
      body: JSON.stringify(data),
    })
  }

  async getSystemConfig() {
    return this.request('/api/system/config')
  }

  async updateSystemConfig(data: any) {
    return this.request('/api/system/config', {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async getSystemConfigKey(key: string) {
    return this.request(`/api/system/config/${key}`)
  }

  async updateSystemConfigKey(key: string, value: any) {
    return this.request(`/api/system/config/${key}`, {
      method: 'PUT',
      body: JSON.stringify({
        config_key: key,
        config_value: value,
        description: 'Updated via system configs interface'
      })
    })
  }

  async getSystemRAG() {
    return this.request('/api/system/rag')
  }

  async updateSystemRAG(data: any) {
    return this.request('/api/system/rag', {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async getSystemRAGConfig(id: string) {
    return this.request(`/api/system/rag/${id}`)
  }

  async testSystemRAG(id: string) {
    return this.request(`/api/system/rag/${id}/test`, {
      method: 'POST'
    })
  }

  async testSystemRoute() {
    return this.request('/api/system/test-route')
  }

  async getSystemAgentTypes() {
    return this.request('/api/system/agent-types')
  }

  async getSystemAgentStatistics() {
    return this.request('/api/system/agent-statistics')
  }

  async getSystemPerformanceBaseline() {
    return this.request('/api/system/performance-baseline')
  }

  async updateSystemLearningState(data: any) {
    return this.request('/api/system/learning-state/update', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async runSystemPerformanceTest(data: any) {
    return this.request('/api/system/performance-test', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async getSystemPerformanceComparison(data: any) {
    return this.request('/api/system/performance-comparison', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  // ===== AGENT ENDPOINTS =====
  async getAgents(
    skip = 0,
    limit = 100,
    options: { includeWorkspaceSystem?: boolean } = {},
  ) {
    const params = new URLSearchParams({ skip: String(skip), limit: String(limit) })
    if (options.includeWorkspaceSystem) params.set('include_workspace_system', 'true')
    return this.request(`/api/agents/?${params.toString()}`)
  }

  async getAgent(id: string) {
    return this.request(`/api/agents/${id}`)
  }

  async createAgent(data: any) {
    return this.request('/api/agents/', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async updateAgent(id: string, data: any) {
    return this.request(`/api/agents/${id}`, {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async deleteAgent(id: string) {
    return this.request(`/api/agents/${id}`, {
      method: 'DELETE'
    })
  }

  async getAvailableAgents() {
    return this.request('/api/agents/available')
  }

  async getAgentSkills(agentId: string) {
    return this.request(`/api/agents/${agentId}/skills`)
  }

  async updateAgentSkills(agentId: string, skills: any[]) {
    return this.request(`/api/agents/${agentId}/skills`, {
      method: 'PUT',
      body: JSON.stringify(skills)
    })
  }

  async getAgentPatterns(agentId: string) {
    return this.request(`/api/agents/${agentId}/patterns`)
  }

  async updateAgentPatterns(agentId: string, patterns: any[]) {
    return this.request(`/api/agents/${agentId}/patterns`, {
      method: 'PUT',
      body: JSON.stringify(patterns)
    })
  }

  async getAgentPerformance(agentId: string) {
    return this.request(`/api/agents/${agentId}/performance`)
  }

  // ===== MARKETPLACE ENDPOINTS =====
  async getMarketplaceItems(filters?: {
    type?: string
    category?: string
    search?: string
    featured?: boolean
    limit?: number
    offset?: number
  }) {
    const params = new URLSearchParams()
    if (filters?.type) params.append('type', filters.type)
    if (filters?.category) params.append('category', filters.category)
    if (filters?.search) params.append('search', filters.search)
    if (filters?.featured !== undefined) params.append('featured', String(filters.featured))
    if (filters?.limit) params.append('limit', String(filters.limit))
    if (filters?.offset) params.append('offset', String(filters.offset))

    const queryString = params.toString()
    return this.request(`/api/marketplace/items${queryString ? `?${queryString}` : ''}`)
  }

  async getFeaturedMarketplaceItems(limit: number = 8) {
    return this.request(`/api/marketplace/featured?limit=${limit}`)
  }

  async installMarketplaceItem(itemId: number) {
    return this.request(`/api/marketplace/items/${itemId}/install`, {
      method: 'POST'
    })
  }

  async submitToMarketplace(data: {
    item_type: string
    name?: string
    description?: string
    category?: string
    tags?: string[]
    metadata: any
  }) {
    return this.request('/api/marketplace/submit', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async checkMarketplaceUpdates() {
    return this.request('/api/marketplace/updates')
  }

  async toggleMarketplaceFeatured(itemId: number, itemType: string) {
    return this.request(`/api/marketplace/items/${itemId}/toggle-featured?type=${encodeURIComponent(itemType)}`, {
      method: 'POST'
    })
  }

  // ===== WORKFLOW ENDPOINTS =====
  async getWorkflows() {
    return this.request('/api/workflows')
  }

  async getWorkflow(workflowId: string) {
    return this.request(`/api/workflows/${workflowId}`)
  }

  async createWorkflow(data: any) {
    return this.request('/api/workflows', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async getActiveWorkflows() {
    return this.request<{
      active_workflows: any[];
      recipe_runs: any[];
      total_active: number;
      total_recipe_runs: number;
      system_load: number;
      last_updated: string;
    }>('/api/workflows/active')
  }

  async getWorkflowStatsDashboard() {
    return this.request('/api/workflows/stats/dashboard')
  }

  async getWorkflowLiveProgress(workflowId: string) {
    return this.request(`/api/workflows/${workflowId}/live-progress`)
  }

  async executeWorkflowAdvanced(workflowId: string, data: any) {
    return this.request(`/api/workflows/${workflowId}/execute-advanced`, {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async executeWorkflow(workflowId: string, data: any) {
    return this.request(`/api/workflows/${workflowId}/execute`, {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async executeWorkflowDirect(data: any) {
    return this.request('/api/workflows/execute', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async deleteWorkflow(workflowId: number) {
    return this.request(`/api/workflows/${workflowId}`, {
      method: 'DELETE'
    })
  }

  async duplicateWorkflow(workflowId: number, data?: any) {
    return this.request(`/api/workflows/${workflowId}/duplicate`, {
      method: 'POST',
      body: data ? JSON.stringify(data) : undefined
    })
  }

  async cleanupOldWorkflows(days: number = 30) {
    return this.request(`/api/workflows/cleanup/old?days=${days}`, {
      method: 'DELETE'
    })
  }

  async getWorkflowExecutions(workflowId?: string) {
    const url = workflowId
      ? `/api/workflows/executions/?workflow_id=${workflowId}`
      : '/api/workflows/executions/'
    return this.request(url)
  }

  async getWorkflowExecution(executionId: string) {
    return this.request(`/api/workflows/executions/${executionId}`)
  }

  async cancelWorkflowExecution(executionId: string) {
    return this.request(`/api/workflows/executions/${executionId}/cancel`, {
      method: 'POST'
    })
  }

  async getRecommendedWorkflowTemplates() {
    return this.request('/api/workflows/templates/recommended')
  }

  // Workflow Templates CRUD endpoints
  async listWorkflowTemplates(params?: {
    category?: string
    difficulty?: string
    is_featured?: boolean
    is_public?: boolean
    search?: string
    skip?: number
    limit?: number
    sort_by?: string
  }) {
    const queryParams = new URLSearchParams()
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          queryParams.append(key, String(value))
        }
      })
    }
    const query = queryParams.toString()
    return this.request(`/api/workflow-templates${query ? '?' + query : ''}`)
  }

  async getWorkflowTemplateById(templateId: string) {
    return this.request(`/api/workflow-templates/${templateId}`)
  }

  async createWorkflowTemplate(templateData: any) {
    return this.request('/api/workflow-templates', {
      method: 'POST',
      body: JSON.stringify(templateData)
    })
  }

  async updateWorkflowTemplate(templateId: string, templateData: any) {
    return this.request(`/api/workflow-templates/${templateId}`, {
      method: 'PUT',
      body: JSON.stringify(templateData)
    })
  }

  async deleteWorkflowTemplate(templateId: string) {
    return this.request(`/api/workflow-templates/${templateId}`, {
      method: 'DELETE'
    })
  }

  async recordTemplateUsage(templateId: string) {
    return this.request(`/api/workflow-templates/${templateId}/use`, {
      method: 'POST'
    })
  }

  async getFeaturedTemplates(limit?: number) {
    return this.request(`/api/workflow-templates/featured/list${limit ? '?limit=' + limit : ''}`)
  }

  async getTemplateCategories() {
    return this.request('/api/workflow-templates/categories/list')
  }

  // ===== WORKFLOW RECIPES ENDPOINTS =====

  async listWorkflowRecipes(params?: {
    category?: string
    difficulty?: string
    is_featured?: boolean
    is_public?: boolean
    search?: string
    skip?: number
    limit?: number
    sort_by?: string
  }) {
    const queryParams = new URLSearchParams()
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          queryParams.append(key, value.toString())
        }
      })
    }
    const query = queryParams.toString()
    return this.request(`/api/workflow-recipes${query ? '?' + query : ''}`)
  }

  async getWorkflowRecipeById(recipeId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}`)
  }

  async createWorkflowRecipe(recipeData: any) {
    return this.request('/api/workflow-recipes', {
      method: 'POST',
      body: JSON.stringify(recipeData)
    })
  }

  async updateWorkflowRecipe(recipeId: string, recipeData: any) {
    return this.request(`/api/workflow-recipes/${recipeId}`, {
      method: 'PUT',
      body: JSON.stringify(recipeData)
    })
  }

  async deleteWorkflowRecipe(recipeId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}`, {
      method: 'DELETE'
    })
  }

  async recordRecipeUsage(recipeId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}/use`, {
      method: 'POST'
    })
  }

  async getFeaturedRecipes(limit?: number) {
    return this.request(`/api/workflow-recipes/featured/list${limit ? '?limit=' + limit : ''}`)
  }

  async getRecipeCategories() {
    return this.request('/api/workflow-recipes/categories/list')
  }

  // Marketplace recipe endpoints
  async submitRecipeToMarketplace(params: { recipe_id: string; category?: string; icon?: string }) {
    return this.request('/api/workflow-recipes/submit', {
      method: 'POST',
      body: JSON.stringify(params)
    })
  }

  async installRecipeFromMarketplace(recipeId: number) {
    return this.request(`/api/workflow-recipes/install/${recipeId}`, {
      method: 'POST'
    })
  }

  async executeRecipe(recipeId: string, inputData?: Record<string, any>, waitForMe?: boolean) {
    return this.request(`/api/workflow-recipes/${recipeId}/execute`, {
      method: 'POST',
      body: JSON.stringify({ input_data: inputData || {}, ...(waitForMe === undefined ? {} : { wait_for_me: waitForMe }) })
    })
  }

  async getRecipeSuggestions(recipeId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}/suggestions`)
  }

  async getRecipeExecutions(recipeId: string, params?: { status?: string; skip?: number; limit?: number }) {
    const queryParams = new URLSearchParams()
    if (params?.status) queryParams.append('status', params.status)
    if (params?.skip !== undefined) queryParams.append('skip', params.skip.toString())
    if (params?.limit !== undefined) queryParams.append('limit', params.limit.toString())
    const query = queryParams.toString()
    return this.request(`/api/workflow-recipes/${recipeId}/executions${query ? '?' + query : ''}`)
  }

  async getRecipeExecution(recipeId: string, executionId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}/executions/${executionId}`)
  }

  async cancelRecipeExecution(recipeId: string, executionId: string) {
    return this.request(`/api/workflow-recipes/${recipeId}/executions/${executionId}/cancel`, {
      method: 'POST'
    })
  }

  async getRecipeStepFullLogs(recipeId: string, executionId: string, stepOrder: number) {
    return this.request(`/api/workflow-recipes/${recipeId}/executions/${executionId}/steps/${stepOrder}/logs`)
  }

  // ===== CODEGRAPH ENDPOINTS (PRD-11) =====

  /** Index a GitHub repository */
  async codegraphIndexGithub(data: {
    project_name: string
    github_url: string
    branch?: string
    auth_token?: string
    exclude_patterns?: string[]
  }) {
    return this.request('/api/code-graph/index/github', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  /** Search symbols by name (fuzzy matching) */
  async codegraphSearchSymbols(params: {
    project: string
    q: string
    symbol_type?: string
    limit?: number
  }) {
    const searchParams = new URLSearchParams({
      project: params.project,
      q: params.q,
      ...(params.symbol_type && { symbol_type: params.symbol_type }),
      ...(params.limit && { limit: params.limit.toString() })
    })
    return this.request(`/api/code-graph/search/symbols?${searchParams}`)
  }

  /** Semantic search using vector similarity */
  async codegraphSearchSemantic(params: {
    project: string
    q: string
    limit?: number
  }) {
    const searchParams = new URLSearchParams({
      project: params.project,
      q: params.q,
      ...(params.limit && { limit: params.limit.toString() })
    })
    return this.request(`/api/code-graph/search/semantic?${searchParams}`)
  }

  /** List all indexed projects */
  async codegraphListProjects() {
    return this.request('/api/code-graph/projects')
  }

  /** Get project details */
  async codegraphGetProject(projectId: number) {
    return this.request(`/api/code-graph/projects/${projectId}`)
  }

  /** Delete a project */
  async codegraphDeleteProject(projectId: number) {
    return this.request(`/api/code-graph/projects/${projectId}`, {
      method: 'DELETE'
    })
  }

  /** Re-index a project */
  async codegraphReindexProject(projectId: number) {
    return this.request(`/api/code-graph/projects/${projectId}/reindex`, {
      method: 'POST'
    })
  }

  /** Ask a natural language question about code */
  async codegraphAskQuestion(projectId: number, question: string) {
    return this.request(`/api/code-graph/projects/${projectId}/ask`, {
      method: 'POST',
      body: JSON.stringify({ question }),
    })
  }

  /** Get call graph for a symbol */
  async codegraphGetCallGraph(params: { project: string; symbol: string; depth?: number; direction?: string }) {
    const searchParams = new URLSearchParams({
      project: params.project,
      symbol: params.symbol,
      ...(params.depth && { depth: params.depth.toString() }),
      ...(params.direction && { direction: params.direction }),
    })
    return this.request(`/api/code-graph/call-graph?${searchParams}`)
  }

  /** Get architecture analysis for a project */
  async codegraphGetArchitecture(projectId: number) {
    return this.request(`/api/code-graph/projects/${projectId}/architecture`)
  }

  /** Health check */
  async codegraphHealth() {
    return this.request('/api/code-graph/health')
  }

  // ===== KNOWLEDGE GRAPH ENDPOINTS =====

  // PRD-165 S2 — cluster-first drill-in. Server-side subgraph queries so big
  // graphs never ship the full graph.json to the browser (Q28).

  /** Community overview — the cluster-first entry point (id, size, title?). */
  async graphCommunitiesOverview() {
    return this.request('/api/knowledge/graph/communities')
  }

  /** Induced subgraph for one community's members ({nodes, links}, capped). */
  async graphCommunitySubgraph(communityId: number, maxNodes = 300) {
    return this.request(`/api/knowledge/graph/community/${communityId}?max_nodes=${maxNodes}`)
  }

  /** A node + its 1-hop neighbourhood ('expand from here'). */
  async graphExpandNode(nodeId: string, maxNodes = 150) {
    return this.request(`/api/knowledge/graph/node/${encodeURIComponent(nodeId)}/neighbors?max_nodes=${maxNodes}`)
  }

  /** Shortest path between two node ids ({found, path, nodes, links}). */
  async graphPath(source: string, target: string) {
    return this.request(`/api/knowledge/graph/path?source=${encodeURIComponent(source)}&target=${encodeURIComponent(target)}`)
  }

  /** Label search for search-to-focus ({matches: [{id,label,...}]}). */
  async graphSearchNodes(query: string, limit = 25) {
    return this.request(`/api/knowledge/graph/search?q=${encodeURIComponent(query)}&limit=${limit}`)
  }

  /** Rename a community / edit its summary (PRD-165 S3 — editable labels). */
  async graphSetCommunityLabel(communityId: number, title: string, summary?: string) {
    return this.request(`/api/knowledge/graph/community/${communityId}/label`, {
      method: 'PATCH',
      body: JSON.stringify(summary !== undefined ? { title, summary } : { title }),
      headers: { 'Content-Type': 'application/json' },
    })
  }

  async importBusinessGraph(file: File, merge: boolean = false) {
    const formData = new FormData()
    formData.append('file', file)
    formData.append('merge', String(merge))

    // Use raw fetch (same pattern as uploadDocument) — this.request() has
    // Content-Type issues with FormData and may route through Next.js proxy.
    const headers: any = { ...this.defaultHeaders }
    delete headers['Content-Type'] // Let browser set multipart/form-data with boundary

    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride || localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (workspaceId) headers['X-Workspace-ID'] = workspaceId
    }

    if (this.getClerkToken) {
      try {
        const token = await this.getClerkToken()
        if (token) headers['Authorization'] = `Bearer ${token}`
      } catch (error) {
        console.warn('[GraphImport] Failed to get Clerk token:', error)
      }
    }

    const BACKEND_URL = process.env.NEXT_PUBLIC_API_URL || ''
    const url = `${BACKEND_URL}/api/knowledge/graph/import`
    console.log('[GraphImport] Uploading to:', url, 'file:', file.name, file.size, 'bytes')

    const response = await fetch(url, withSession({
      method: 'POST',
      headers,
      body: formData,
    }))

    console.log('[GraphImport] Response:', response.status, response.statusText)

    if (!response.ok) {
      const errorText = await response.text()
      console.error('[GraphImport] Error:', errorText)
      throw new Error(errorText || `HTTP ${response.status}`)
    }

    return response.json()
  }

  async buildBusinessGraph() {
    const BACKEND_URL = process.env.NEXT_PUBLIC_API_URL || ''
    const url = `${BACKEND_URL}/api/knowledge/graph/build`

    const headers: any = { ...this.defaultHeaders }
    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride || localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (workspaceId) headers['X-Workspace-ID'] = workspaceId
    }
    if (this.getClerkToken) {
      try {
        const token = await this.getClerkToken()
        if (token) headers['Authorization'] = `Bearer ${token}`
      } catch (_) {}
    }

    const response = await fetch(url, withSession({ method: 'POST', headers }))
    if (!response.ok) {
      const errorText = await response.text()
      throw new Error(errorText || `HTTP ${response.status}`)
    }
    return response.json()
  }

  // ===== ATTACHMENT ENDPOINTS (PRD-127: Ephemeral Attachments) =====

  /**
   * Upload an ephemeral attachment for chat, missions, tasks, or channels.
   * Files are stored with a 7-day TTL — use uploadDocument for persistent storage.
   */
  async uploadAttachment(file: File): Promise<{
    attachment_id: string
    filename: string
    mime: string
    media_type: 'image' | 'document'
    size_bytes: number
  }> {
    const formData = new FormData()
    formData.append('file', file)

    // Use fetch directly for file upload (don't use this.request which sets Content-Type)
    const headers: Record<string, string> = { ...this.defaultHeaders }
    delete headers['Content-Type'] // Let browser set multipart/form-data with boundary

    // Inject Workspace ID from LocalStorage
    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride || localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (workspaceId) {
        headers['X-Workspace-ID'] = workspaceId
      }
    }

    // Add Clerk JWT token if available
    if (this.getClerkToken) {
      try {
        const token = await this.getClerkToken()
        if (token) {
          headers['Authorization'] = `Bearer ${token}`
        }
      } catch {
        // Token retrieval failed — continue without auth
      }
    }

    // Upload directly to backend, bypassing Next.js proxy
    const BACKEND_URL = process.env.NEXT_PUBLIC_API_URL || ''
    const url = `${BACKEND_URL}/api/attachments`

    const response = await fetch(url, withSession({
      method: 'POST',
      headers,
      body: formData,
    }))

    if (!response.ok) {
      const errorText = await response.text()
      throw new Error(`Attachment upload failed (${response.status}): ${errorText || response.statusText}`)
    }

    return response.json()
  }

  async getAttachment(attachmentId: string) {
    return this.request(`/api/attachments/${attachmentId}`)
  }

  async deleteAttachment(attachmentId: string) {
    return this.request(`/api/attachments/${attachmentId}`, { method: 'DELETE' })
  }

  // ===== DOCUMENT ENDPOINTS =====
  async uploadDocument(file: File, metadata?: any) {
    console.log('[Upload] Starting document upload:', {
      filename: file.name,
      size: file.size,
      type: file.type,
      metadata: metadata
    })

    const formData = new FormData()
    formData.append('file', file)

    // Add metadata as separate form fields (backend expects description and tags separately)
    if (metadata?.description) {
      formData.append('description', metadata.description)
    }
    if (metadata?.tags) {
      const tags = Array.isArray(metadata.tags) ? metadata.tags.join(',') : metadata.tags
      formData.append('tags', tags)
    }
    if (metadata?.team_access) {
      const teamAccess = Array.isArray(metadata.team_access) ? metadata.team_access.join(',') : metadata.team_access
      if (teamAccess) {
        formData.append('team_access', teamAccess)
      }
    }

    // Use fetch directly for file upload (don't use this.request which sets Content-Type)
    const headers: any = { ...this.defaultHeaders }
    delete headers['Content-Type'] // Let browser set multipart/form-data with boundary

    // Inject Workspace ID from LocalStorage (same as request method)
    if (typeof window !== 'undefined') {
      const workspaceId = _adminWorkspaceOverride || localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (workspaceId) {
        headers['X-Workspace-ID'] = workspaceId
        console.log('[Upload] 🏢 Injected workspace context:', workspaceId)
      }
    }

    // Add Clerk JWT token if available
    if (this.getClerkToken) {
      try {
        const token = await this.getClerkToken()
        if (token) {
          headers['Authorization'] = `Bearer ${token}`
          console.log('[Upload] 🔐 Added Clerk JWT to upload request')
        }
      } catch (error) {
        console.warn('[Upload] ⚠️ Failed to get Clerk token:', error)
      }
    }

    // CRITICAL: Upload must go DIRECTLY to backend, bypassing Next.js proxy
    const BACKEND_URL = process.env.NEXT_PUBLIC_API_URL || ''
    const url = `${BACKEND_URL}/api/documents/upload`
    console.log('[Upload] Uploading DIRECTLY to backend:', url)
    console.log('[Upload] FormData entries:', Array.from(formData.entries()).map(([k, v]) => [k, typeof v === 'string' ? v : 'File']))

    const response = await fetch(url, {
      method: 'POST',
      headers: headers,
      body: formData
    })

    console.log('[Upload] Response status:', response.status, response.statusText)

    if (!response.ok) {
      const errorText = await response.text()
      console.error('[Upload] Error response:', errorText)
      throw new Error(`Upload failed (${response.status}): ${errorText || response.statusText}`)
    }

    const data = await response.json()
    console.log('[Upload] Success! Response data:', data)
    return data
  }

  async preprocessDocument(documentId: string) {
    // Backend expects GET, not POST
    return this.request(`/api/documents/${documentId}/preprocess`, {
      method: 'GET'
    })
  }

  async getDocuments(team?: string) {
    // PRD-158 S3: optional server-side team filter.
    const qs = team ? `?team=${encodeURIComponent(team)}` : ''
    return this.request(`/api/documents/${qs}`)
  }

  // PRD-157 S6: real processing-queue status (replaces the FALLBACK_DATA placebo).
  async getProcessingQueue() {
    return this.request('/api/documents/queue/status')
  }

  // PRD-158: Teams entity.
  async getTeams(): Promise<Array<{ id: number; name: string; normalized_name: string }>> {
    return this.request('/api/teams')
  }

  async createTeam(name: string): Promise<{ id: number; name: string; normalized_name: string }> {
    return this.request('/api/teams', {
      method: 'POST',
      body: JSON.stringify({ name }),
    })
  }

  // PRD-158 S3: per-team document counts (server-side aggregate).
  async getDocumentTeamCounts(): Promise<{ counts: Record<string, number>; untagged: number; total: number }> {
    return this.request('/api/documents/team-counts')
  }

  // PRD-158 S4: team-access edits (backend PATCH/bulk endpoints already exist).
  async updateDocumentTeamAccess(documentId: number, teamAccess: string[]) {
    return this.request(`/api/documents/${documentId}/team-access`, {
      method: 'PATCH',
      body: JSON.stringify({ team_access: teamAccess }),
    })
  }

  async bulkUpdateTeamAccess(documentIds: number[], teamAccess: string[]) {
    return this.request('/api/documents/bulk-team-access', {
      method: 'POST',
      body: JSON.stringify({ document_ids: documentIds, team_access: teamAccess }),
    })
  }

  async getDocument(id: string) {
    return this.request(`/api/documents/${id}`)
  }

  async updateDocument(id: string, data: any) {
    return this.request(`/api/documents/${id}`, {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async deleteDocument(id: string) {
    return this.request(`/api/documents/${id}`, {
      method: 'DELETE'
    })
  }

  async reprocessDocument(id: string) {
    return this.request(`/api/documents/${id}/reprocess`, {
      method: 'POST'
    })
  }

  async getDocumentContent(id: string) {
    return this.request(`/api/documents/${id}/content`)
  }

  async semanticSearch(query: string, options: { limit?: number; min_similarity?: number } = {}) {
    const params = new URLSearchParams({
      query,
      limit: String(options.limit ?? 10),
      min_similarity: String(options.min_similarity ?? 0.7)
    })
    return this.request(`/api/documents/search?${params}`, {
      method: 'POST'
    })
  }

  async ragRetrieve(params: { query: string; max_chunks?: number; max_tokens?: number; diversity?: number }) {
    const searchParams = new URLSearchParams({ query: params.query })
    if (params.max_chunks != null) searchParams.set('max_chunks', String(params.max_chunks))
    if (params.max_tokens != null) searchParams.set('max_tokens', String(params.max_tokens))
    if (params.diversity != null) searchParams.set('diversity', String(params.diversity))
    return this.request(`/api/documents/rag/retrieve?${searchParams}`, { method: 'POST' })
  }

  // ===== SKILLS ENDPOINTS =====
  async getSkills() {
    const skills = await this.request('/api/v1/skills') as any[]
    // Add default difficulty field if missing
    return skills.map((skill: any) => ({
      ...skill,
      difficulty: skill.difficulty || 'intermediate' // Default difficulty
    }))
  }

  async createSkill(data: any) {
    return this.request('/api/skills/single', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async getSkill(id: string) {
    return this.request(`/api/skills/${id}`)
  }

  async updateSkill(id: string, data: any) {
    return this.request(`/api/skills/${id}`, {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async deleteSkill(id: string) {
    return this.request(`/api/skills/${id}`, {
      method: 'DELETE'
    })
  }

  async getSkillCategories() {
    return this.request('/api/skills/categories')
  }

  async createSkillsBulk(skillsData: any[]) {
    return this.request('/api/skills/bulk', {
      method: 'POST',
      body: JSON.stringify(skillsData)
    })
  }

  async getAgentSkillsFromSkillsAPI(agentId: string) {
    return this.request(`/api/v1/skills/agents/${agentId}/skills`)
  }

  async addSkillToAgent(agentId: string, skillId: string) {
    return this.request(`/api/v1/skills/agents/${agentId}/skills`, {
      method: 'POST',
      body: JSON.stringify([parseInt(skillId)])
    })
  }

  async removeSkillFromAgent(agentId: string, skillId: string) {
    return this.request(`/api/v1/skills/agents/${agentId}/skills?skill_ids=${skillId}`, {
      method: 'DELETE'
    })
  }

  // ===== CONTEXT ENGINEERING ENDPOINTS =====
  async getContextStats() {
    return this.request('/api/context/stats')
  }

  async getContextSources() {
    return this.request('/api/context/sources')
  }

  async getContextPatterns() {
    return this.request('/api/context/patterns')
  }

  async getContextPerformance(timeRange: string = '24h') {
    return this.request(`/api/context/performance?time_range=${timeRange}`)
  }

  async getRecentContextQueries() {
    return this.request('/api/context/queries/recent')
  }

  async getOptimizationRecommendations() {
    return this.request('/api/context/optimize')
  }

  // ===== ANALYTICS ENDPOINTS =====
  async getPerformanceEnhancements() {
    return this.request('/api/analytics/performance/all-enhancements')
  }

  async getAnalyticsMetrics() {
    return this.request('/api/analytics/metrics')
  }

  // ===== TOOLS / INTEGRATIONS ENDPOINTS =====
  async getToolCategories() {
    const stats = (await this.request('/api/tools/stats')) as any
    const categories = stats?.categories || {}
    // Return top 15 categories by app count (sorted descending)
    // This keeps the category filter dropdown manageable (734 categories is unusable)
    // Note: All apps remain fully searchable - this only limits the category filter options
    const allCategories = Object.entries(categories)
      .map(([name, count]) => ({ id: name, name, count: count as number }))
      .sort((a, b) => b.count - a.count) // Sort by count descending (most popular first)
      .slice(0, 15) // Take top 15 most popular categories
    return allCategories
  }

  async getToolsStats() {
    const stats = (await this.request('/api/tools/stats')) as any
    return {
      total_tools: stats?.total_apps ?? 0,
      tools_available: stats?.total_actions ?? 0,
      connected_apps: stats?.connected_apps ?? 0,
      categories: stats?.categories ? Object.keys(stats.categories).length : 0,
      last_synced: stats?.last_synced ?? null,
    }
  }

  async syncToolsCache(syncType: 'full' | 'incremental' = 'full') {
    // The finished job, or the one already running (a second Sync never starts another).
    return this.request<{
      job_id: number | null
      status: 'running' | 'completed' | 'failed' | string
      already_running?: boolean
      error?: string | null
    }>(`/api/tools/sync?sync_type=${syncType}`, { method: 'POST' })
  }

  async getIntegrationsStatus() {
    // PRD-233 S2: honest integrations state, from the predicate the tool router uses.
    return this.request<{
      available: boolean
      reason: string | null
      key_configured: boolean
      apps_cached: number
      last_sync: string | null
      sync_status: 'running' | 'completed' | 'failed' | string | null
      sync_error: string | null
      edition_disabled?: boolean
      partner_tools_enabled?: boolean
    }>('/api/tools/integrations/status')
  }

  // ===== LEGACY METHODS (for backward compatibility) =====
  // These methods now properly throw errors so mock fallback system handles them
  async getSystemActivities(limit = 10) {
    // Will use mock fallback automatically if endpoint fails
    return this.request(`/api/system/activities?limit=${limit}`)
  }

  async getAgentStats(id: string) {
    // Will use mock fallback automatically if endpoint fails
    return this.request(`/api/agents/${id}/stats`)
  }

  async startAgent(id: string) {
    // Agent "start/stop" is a status toggle on the record — no dedicated
    // route exists (and never did). Reuse the canonical PUT /api/agents/{id}.
    return this.updateAgent(id, { status: 'active' })
  }

  async stopAgent(id: string) {
    return this.updateAgent(id, { status: 'inactive' })
  }

  async getDocumentAnalytics() {
    // Will use mock fallback automatically if endpoint fails
    return this.request('/api/documents/analytics')
  }

  async runWorkflow(id: string, inputs?: any) {
    return this.executeWorkflow(id, inputs || {})
  }

  async getWorkflowTemplates() {
    return this.getRecommendedWorkflowTemplates()
  }

  async getPerformanceAnalytics(timeRange: string) {
    // Use existing /api/system/metrics with timeRange parameter
    return this.request(`/api/system/metrics?timeRange=${timeRange}`)
  }

  async getUsageAnalytics(timeRange: string) {
    // Will use mock fallback automatically if endpoint fails
    return this.request(`/api/usage/analytics?timeRange=${timeRange}`)
  }

  async getAllMetrics() {
    return this.request('/api/metrics/all')
  }

  // ===== PRD-142 Wave 0 "Is it working?" tiles =====
  async getActivationMetrics(): Promise<ActivationMetric> {
    return this.request<ActivationMetric>('/api/analytics/activation')
  }

  async getMissionSuccessRate(): Promise<MissionSuccessRateMetric> {
    return this.request<MissionSuccessRateMetric>('/api/analytics/dashboard/success-rate')
  }

  async getErrorsBySubsystem(window: string = '24h'): Promise<ErrorsBySubsystemMetric> {
    return this.request<ErrorsBySubsystemMetric>(`/api/analytics/errors/by-subsystem?window=${encodeURIComponent(window)}`)
  }

  async getWidgetEngagement(window: string = '7d'): Promise<WidgetEngagementMetric> {
    return this.request<WidgetEngagementMetric>(`/api/analytics/widget-engagement?window=${encodeURIComponent(window)}`)
  }

  async getPrimitiveHealth(): Promise<PrimitiveHealthMetric> {
    return this.request<PrimitiveHealthMetric>('/api/analytics/primitive-health')
  }

  // ===== PRD-185 S12 own-workspace cockpit tiles =====
  async getSLOs(window: string = '24h'): Promise<SlosMetric> {
    return this.request<SlosMetric>(`/api/analytics/slos?window=${encodeURIComponent(window)}`)
  }

  // PRD-197 S4 — per-seam retrieval substrate health
  async getSubstrateHealth(window: string = '24h'): Promise<SubstrateHealthMetric> {
    return this.request<SubstrateHealthMetric>(`/api/analytics/substrate-health?window=${encodeURIComponent(window)}`)
  }

  async getWorkspaceActivation(): Promise<WorkspaceActivationMetric> {
    return this.request<WorkspaceActivationMetric>('/api/analytics/activation/workspace')
  }

  async getDeliverableFreshness(): Promise<DeliverableFreshnessMetric> {
    return this.request<DeliverableFreshnessMetric>('/api/analytics/deliverable-freshness')
  }

  async getCommerceIntegrity(): Promise<CommerceIntegrityMetric> {
    return this.request<CommerceIntegrityMetric>('/api/analytics/commerce-integrity')
  }

  async getAgentAnalytics(timeRange: string) {
    // Will use mock fallback automatically if endpoint fails
    return this.request(`/api/agents/analytics?timeRange=${timeRange}`)
  }

  async getSettings() {
    return this.getSystemConfig()
  }

  async updateSettings(data: any) {
    return this.updateSystemConfig(data)
  }

  async testChat() {
    return this.testSystemRoute()
  }

  async processDocument(documentId: string) {
    return this.reprocessDocument(documentId)
  }

  // Analytics methods that return null if not implemented
  async getAnalyticsOverview() {
    // /api/documents/analytics — total_documents, total_storage_mb, status and
    // type distributions (the old '/overview' path never existed: 404 on every load)
    try {
      return await this.request('/api/documents/analytics')
    } catch {
      return null
    }
  }

  async getSearchPatterns() {
    try {
      return await this.request('/api/documents/analytics/search-patterns')
    } catch {
      return null
    }
  }

  async getProcessingPipeline() {
    try {
      return await this.request('/api/documents/processing/pipeline')
    } catch {
      return null
    }
  }

  async getLiveProcessingJobs() {
    try {
      return await this.request('/api/documents/processing/live')
    } catch {
      return null
    }
  }

  async reprocessAllDocuments() {
    try {
      return await this.request('/api/documents/reprocess-all', {
        method: 'POST'
      })
    } catch {
      return null
    }
  }

  async getDocumentChunks(documentId: string) {
    try {
      return await this.request(`/api/documents/${documentId}/chunks`)
    } catch {
      return null
    }
  }

  async searchDocument(documentId: string, query: string) {
    try {
      return await this.request(`/api/documents/${documentId}/search`, {
        method: 'POST',
        body: JSON.stringify({ query })
      })
    } catch {
      return null
    }
  }

  // ===== MARKETPLACE PLUGINS ENDPOINTS =====

  async listPlugins(params?: {
    category?: string
    search?: string
    tags?: string[]
    sort?: string
    page?: number
    limit?: number
  }) {
    const q = new URLSearchParams()
    if (params?.category) q.append('category', params.category)
    if (params?.search) q.append('search', params.search)
    if (params?.tags) params.tags.forEach(t => q.append('tags', t))
    if (params?.sort) q.append('sort', params.sort)
    if (params?.page) q.append('page', String(params.page))
    if (params?.limit) q.append('limit', String(params.limit))
    const qs = q.toString()
    return this.request(`/api/marketplace/plugins${qs ? `?${qs}` : ''}`)
  }

  async getPluginDetail(pluginId: string) {
    return this.request(`/api/marketplace/plugins/${pluginId}`)
  }

  async getPluginContent(pluginId: string) {
    return this.request(`/api/marketplace/plugins/${pluginId}/content`)
  }

  async listPluginCategories() {
    return this.request('/api/marketplace/plugins/categories')
  }

  async getWorkspacePlugins(workspaceId: string) {
    return this.request(`/api/workspaces/${workspaceId}/plugins`)
  }

  async enablePlugin(workspaceId: string, pluginId: string) {
    return this.request(`/api/workspaces/${workspaceId}/plugins`, {
      method: 'POST',
      body: JSON.stringify({ plugin_id: pluginId })
    })
  }

  async disablePlugin(workspaceId: string, pluginId: string) {
    return this.request(`/api/workspaces/${workspaceId}/plugins/${pluginId}`, {
      method: 'DELETE'
    })
  }

  async getAgentPlugins(agentId: string) {
    return this.request(`/api/agents/${agentId}/plugins`)
  }

  async updateAgentPlugins(agentId: string, pluginIds: string[]) {
    return this.request(`/api/agents/${agentId}/plugins`, {
      method: 'PUT',
      body: JSON.stringify({ plugin_ids: pluginIds })
    })
  }

  // ===== ADMIN PLUGIN MANAGEMENT ENDPOINTS =====

  async uploadPlugin(formData: FormData) {
    // Use raw fetch for multipart upload — don't set Content-Type header
    const headers = await this.getAuthHeaders()
    const url = `${this.baseUrl}/api/admin/plugins/upload`
    const response = await fetch(url, withSession({
      method: 'POST',
      headers,
      body: formData
    }))
    if (!response.ok) {
      let detail = response.statusText
      try {
        const errorBody = await response.json()
        if (errorBody?.detail) {
          detail = typeof errorBody.detail === 'string' ? errorBody.detail : JSON.stringify(errorBody.detail)
        }
      } catch { /* not JSON */ }
      throw new Error(detail || `HTTP ${response.status}`)
    }
    return response.json()
  }

  async approvePlugin(pluginId: string) {
    return this.request(`/api/admin/plugins/${pluginId}/approve`, {
      method: 'POST'
    })
  }

  async rejectPlugin(pluginId: string, reason: string) {
    return this.request(`/api/admin/plugins/${pluginId}/reject`, {
      method: 'POST',
      body: JSON.stringify({ reason })
    })
  }

  async getScanResults(pluginId: string) {
    return this.request(`/api/admin/plugins/${pluginId}/scan`)
  }

  async getPendingPlugins(page: number = 1, limit: number = 20) {
    return this.request(`/api/admin/plugins/pending?page=${page}&limit=${limit}`)
  }

  // ===== PERSONA ENDPOINTS =====

  async listPersonas(params?: { category?: string; scope?: string }) {
    const q = new URLSearchParams()
    if (params?.category) q.append('category', params.category)
    if (params?.scope) q.append('scope', params.scope)
    const qs = q.toString()
    return this.request(`/api/personas${qs ? '?' + qs : ''}`)
  }

  async getPersona(personaId: string) {
    return this.request(`/api/personas/${personaId}`)
  }

  async createWorkspacePersona(workspaceId: string, data: {
    name: string
    description?: string
    system_prompt: string
    voice_description?: string
    category?: string
    suggested_temperature?: number
  }) {
    return this.request(`/api/workspaces/${workspaceId}/personas`, {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async updateWorkspacePersona(workspaceId: string, personaId: string, data: {
    name?: string
    description?: string
    system_prompt?: string
    voice_description?: string
    category?: string
    suggested_temperature?: number
  }) {
    return this.request(`/api/workspaces/${workspaceId}/personas/${personaId}`, {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  async deleteWorkspacePersona(workspaceId: string, personaId: string) {
    return this.request(`/api/workspaces/${workspaceId}/personas/${personaId}`, {
      method: 'DELETE'
    })
  }

  async getAgentPersona(agentId: number) {
    return this.request(`/api/agents/${agentId}/persona`)
  }

  async setAgentPersona(agentId: number, data: {
    persona_id?: string | null
    custom_prompt?: string | null
    use_custom?: boolean
  }) {
    return this.request(`/api/agents/${agentId}/persona`, {
      method: 'PUT',
      body: JSON.stringify(data)
    })
  }

  // ===== MULTI-AGENT ENDPOINTS (Working ✅) =====
  async getMultiAgentHealth() {
    return this.request('/api/multi-agent/health')
  }

  async coordinateAgents(data: { agents: string[], task: any, strategy?: string }) {
    return this.request('/api/multi-agent/coordination/coordinate', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async collaborativeReasoning(data: { problem: string, agents: string[], strategy?: string }) {
    return this.request('/api/multi-agent/reasoning/collaborative', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async getOptimizationStatistics() {
    return this.request('/api/multi-agent/optimization/statistics')
  }

  // ===== MEMORY ENDPOINTS =====
  async getMemoryStats() {
    return this.request('/api/v1/memory/stats/real')  // REAL data from database!
  }

  // ===== CONTEXT ENDPOINTS (All Working ✅) =====
  async getContextSystemHealth() {
    return this.request('/api/context/system/health')
  }

  async initializeContext(data?: any) {
    return this.request('/api/context/initialize', {
      method: 'POST',
      body: JSON.stringify(data || {})
    })
  }

  // PRD-192 S6: the PRD-56 workspace-task client methods (submit/list/get/
  // cancel against the deleted tasks router) were removed with the backend —
  // zero component/hook callers existed (grep-proven).

  async getWorkspaceFiles(workspaceId: string, path?: string) {
    const qs = path ? `?path=${encodeURIComponent(path)}` : ''
    return this.request(`/api/workspaces/${workspaceId}/files${qs}`)
  }

  async getWorkspaceFileContent(workspaceId: string, path: string) {
    return this.request(`/api/workspaces/${workspaceId}/files/content?path=${encodeURIComponent(path)}`)
  }

  async saveWorkspaceFile(workspaceId: string, path: string, content: string) {
    return this.request(`/api/workspaces/${workspaceId}/files/content`, {
      method: 'PUT',
      body: JSON.stringify({ path, content }),
    })
  }

  /**
   * Build a raw-bytes URL for a workspace file. Used by FilePreview for
   * binary types (PDF/DOCX/XLSX/image/video/audio) which fetch as arrayBuffer.
   * Returns a relative path; FilePreview will prepend baseUrl and add auth headers.
   */
  getWorkspaceFileRawUrl(workspaceId: string, path: string): string {
    return `/api/workspaces/${workspaceId}/files/raw?path=${encodeURIComponent(path)}`
  }

  async listGithubRepos(workspaceId: string, page = 1, perPage = 30) {
    return this.request(`/api/workspaces/${workspaceId}/github/repos?page=${page}&per_page=${perPage}`)
  }

  async cloneGithubRepo(workspaceId: string, repoUrl: string, branch?: string) {
    return this.request(`/api/workspaces/${workspaceId}/github/clone`, {
      method: 'POST',
      body: JSON.stringify({ repo_url: repoUrl, ...(branch ? { branch } : {}) }),
    })
  }

  // ===== ORCHESTRATOR ENDPOINTS (Working ✅) =====
  async submitTask(data: { task_description: string, priority?: string, context?: any }) {
    return this.request('/api/orchestrator/task/submit', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  async executePhase(data: { phase: string, agents: string[], execution_type?: string }) {
    return this.request('/api/orchestrator/execute-phase', {
      method: 'POST',
      body: JSON.stringify(data)
    })
  }

  // ===== EVALUATION ENDPOINTS (Working ✅) =====
  async getPerformanceMetrics() {
    return this.request('/api/evaluation/performance-metrics')
  }

  // ===== ASSIGNMENTS ENDPOINTS =====

  async getRecommendedAssignments(limit: number = 8) {
    return this.request(`/api/assignments/recommended?limit=${limit}`)
  }

  // ===== RAG CONFIGURATION ENDPOINTS =====
  async createRAGConfig(config: Omit<RAGConfig, 'id'>): Promise<RAGConfig> {
    return this.request('/api/context/rag/config', {
      method: 'POST',
      body: JSON.stringify(config)
    })
  }

  async updateRAGConfig(id: number, config: Partial<RAGConfig>): Promise<RAGConfig> {
    return this.request(`/api/context/rag/config/${id}`, {
      method: 'PUT',
      body: JSON.stringify(config)
    })
  }

  async deleteRAGConfig(id: number): Promise<void> {
    return this.request(`/api/context/rag/config/${id}`, {
      method: 'DELETE'
    })
  }

  async testRAGConfig(id: number, query: string): Promise<any> {
    console.log('[API] testRAGConfig called:', { id, query })
    const result = await this.request(`/api/context/rag/${id}/test?query=${encodeURIComponent(query)}`, {
      method: 'POST'
    })
    console.log('[API] testRAGConfig result:', result)
    return result
  }

  // ===== PRD-196 S1/S2 governance: approval grants (ws-admin gated) =====
  async listApprovalGrants(status?: string, kind?: string, roomId?: string): Promise<ApprovalGrantsResponse> {
    // PRD-225: the Questions tab reuses this route with kind=question.
    // Issue #1805: Rooms pass room_id to hydrate pending room approval cards across reloads.
    const params = new URLSearchParams()
    if (status) params.set('status', status)
    if (kind) params.set('kind', kind)
    if (roomId) params.set('room_id', roomId)
    const qs = params.toString()
    return this.request<ApprovalGrantsResponse>(
      `/api/v1/approval-grants${qs ? `?${qs}` : ''}`,
    )
  }

  async grantApproval(grantId: number): Promise<{ grant: ApprovalGrant }> {
    return this.request(`/api/v1/approval-grants/${grantId}/grant`, { method: 'POST' })
  }

  async denyApproval(grantId: number): Promise<{ grant: ApprovalGrant }> {
    return this.request(`/api/v1/approval-grants/${grantId}/deny`, { method: 'POST' })
  }

  async revokeApproval(grantId: number): Promise<{ grant: ApprovalGrant }> {
    return this.request(`/api/v1/approval-grants/${grantId}/revoke`, { method: 'POST' })
  }

  // PRD-225: answer a pending question — records the answer and resumes the
  // parked subject through the grant resume machinery.
  async answerQuestion(
    grantId: number,
    body: { answer_text?: string; option?: string }
  ): Promise<{ grant: ApprovalGrant }> {
    return this.request(`/api/v1/approval-grants/${grantId}/answer`, {
      method: 'POST',
      body: JSON.stringify(body),
    })
  }

  // ===== PRD-196 S3 governance: status + audit log (ws-admin gated) =====
  async getGovernanceStatus(): Promise<GovernanceStatus> {
    return this.request<GovernanceStatus>('/api/v1/governance/status')
  }

  async getGovernanceAuditLog(filters: AuditLogFilters = {}): Promise<AuditLogResponse> {
    const params = new URLSearchParams()
    if (filters.action_prefix) params.set('action_prefix', filters.action_prefix)
    if (filters.actor_type) params.set('actor_type', filters.actor_type)
    if (filters.person != null) params.set('person', String(filters.person))
    if (filters.agent != null) params.set('agent', String(filters.agent))
    if (filters.resource_type) params.set('resource_type', filters.resource_type)
    if (filters.resource_id) params.set('resource_id', filters.resource_id)
    if (filters.since) params.set('since', filters.since)
    if (filters.until) params.set('until', filters.until)
    if (filters.limit != null) params.set('limit', String(filters.limit))
    if (filters.offset != null) params.set('offset', String(filters.offset))
    const qs = params.toString()
    return this.request<AuditLogResponse>(`/api/v1/governance/audit-log${qs ? `?${qs}` : ''}`)
  }

  async getAuditWho(): Promise<AuditWho> {
    return this.request<AuditWho>('/api/v1/governance/audit-log/who')
  }

  /** PRD-313 US-302: evidence to hand over, a zip file with the rows of these dates, their seals and a check. */
  async exportAuditLog(dates: { since?: string; until?: string }): Promise<Blob> {
    return this.requestBlob('/api/v1/governance/audit/export', { method: 'POST', body: JSON.stringify(dates) })
  }

  // ===== PRD-196 S4 governance: policy posture + budget editors =====
  async getGovernancePolicy(): Promise<PolicyDocument> {
    return this.request<PolicyDocument>('/api/v1/governance/policy')
  }

  async putGovernancePolicy(body: Partial<PolicyDocument>): Promise<PolicyDocument> {
    return this.request<PolicyDocument>('/api/v1/governance/policy', {
      method: 'PUT',
      body: JSON.stringify(body),
    })
  }

  async getGovernanceBudget(): Promise<BudgetConfig> {
    return this.request<BudgetConfig>('/api/v1/governance/budget')
  }

  async putGovernanceBudget(body: BudgetConfig): Promise<BudgetConfig> {
    return this.request<BudgetConfig>('/api/v1/governance/budget', {
      method: 'PUT',
      body: JSON.stringify(body),
    })
  }

  // ===== PRD-196 S7 GDPR self-service (ws-admin gated) =====
  async getGdprExport(): Promise<any> {
    return this.request('/api/v1/gdpr/export')
  }

  async eraseGdprSubject(subjectId: string): Promise<GdprSubjectErasureResult> {
    return this.request<GdprSubjectErasureResult>('/api/v1/gdpr/erase-subject', {
      method: 'POST',
      body: JSON.stringify({ subject_id: subjectId }),
    })
  }

  async eraseGdprWorkspace(confirmWorkspaceId: string): Promise<GdprWorkspaceErasureResult> {
    return this.request<GdprWorkspaceErasureResult>('/api/v1/gdpr/erase', {
      method: 'POST',
      body: JSON.stringify({ confirm_workspace_id: confirmWorkspaceId }),
    })
  }

  // ===== PRD-204 S11 Auto Watcher: watchlist =====
  async listWatches(includeClosed: boolean = false): Promise<WatchesResponse> {
    const qs = includeClosed ? '?include_closed=true' : ''
    return this.request<WatchesResponse>(`/api/v1/watches${qs}`)
  }

  async getWatch(watchId: string): Promise<WatchDetailResponse> {
    return this.request<WatchDetailResponse>(`/api/v1/watches/${watchId}`)
  }

  async cancelWatch(watchId: string): Promise<{ watch: WatchRow }> {
    return this.request(`/api/v1/watches/${watchId}/cancel`, { method: 'POST' })
  }

  // ===== PRD-228 Fleet State: live floor read-model =====
  async getFleetState(): Promise<FleetStateResponse> {
    return this.request<FleetStateResponse>('/api/v1/fleet')
  }

  // ===== PRD-251 Socials: the workspace switch and the post lifecycle =====
  /** PRD-251B US-B111: Auto makes another take of a post (the reviewer's guidance, if any); F378: `take` says what it needs. */
  async retakeSocialPost(postId: string, guidance?: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/retake`, { method: 'POST', body: JSON.stringify(guidance ? { guidance } : {}) })
  }

  /** F378: the take before Auto's last one, restored (and rendered again, as a retake is). */
  async undoSocialPostRetake(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/retake/undo`, { method: 'POST' })
  }

  /** PRD-251B US-B109: the post's visual becomes an uploaded file (PNG, JPEG, WebP or MP4; the server sniffs it). */
  async uploadSocialPostMedia(postId: string, file: File, slot?: string): Promise<SocialPost> {
    const form = new FormData()
    form.append('file', file)
    // PRD-251B: with a slot, the picture fills that photo spot of the template instead of the whole post.
    if (slot) form.append('slot', slot)
    return this.request<SocialPost>(`/api/socials/posts/${postId}/media`, { method: 'POST', body: form })
  }

  /** PRD-251B: a Library picture (an image Deliverable) fills the template's photo spot `slot`. */
  async setSocialPostPhoto(postId: string, slot: string, deliverableId: string): Promise<SocialPost> {
    const body = JSON.stringify({ deliverable_id: deliverableId })
    return this.request<SocialPost>(`/api/socials/posts/${postId}/photos/${encodeURIComponent(slot)}`, { method: 'PUT', body })
  }

  /** GET /api/deliverables of one artifact type, newest first (the editor's Library, US-B109). */
  async listDeliverables(params: { artifact_type?: string; limit?: number; offset?: number } = {}): Promise<DeliverableSummaryList> {
    const query = new URLSearchParams()
    if (params.artifact_type) query.set('artifact_type', params.artifact_type)
    if (params.limit) query.set('limit', String(params.limit))
    if (params.offset) query.set('offset', String(params.offset))
    const suffix = query.toString() ? `?${query.toString()}` : ''
    return this.request<DeliverableSummaryList>(`/api/deliverables${suffix}`)
  }

  /** GET /api/socials/footage (D12): what a template's slots can be filled with here. */
  async getSocialFootageSources(): Promise<SocialFootageSources> {
    return this.request<SocialFootageSources>('/api/socials/footage')
  }

  async setWorkspaceSocialsEnabled(enabled: boolean): Promise<{ status: string; socials: WorkspaceSocialsState }> {
    return this.request('/api/workspaces/current/socials', {
      method: 'PUT',
      body: JSON.stringify({ socials: { enabled } }),
    })
  }

  /** Settings → Voice → Auto Live: the workspace's own switch (`workspace:manage`). */
  async setWorkspaceVoiceLiveEnabled(enabled: boolean): Promise<{ status: string; voice_live: Record<string, unknown> }> {
    return this.request('/api/workspaces/current/voice-live', {
      method: 'PUT',
      body: JSON.stringify({ voice_live: { enabled } }),
    })
  }

  /** The workspace's posts, newest first; `q` keeps those whose title or brief holds it,
   * case-insensitively (US-205: global search finds a post by its title). */
  async listSocialPosts(params: { q?: string } = {}): Promise<SocialPostsResponse> {
    const text = params.q?.trim()
    const q = text ? `?q=${encodeURIComponent(text)}` : ''
    return this.request<SocialPostsResponse>(`/api/socials/posts${q}`)
  }

  async createSocialPost(input: CreateSocialPostInput): Promise<SocialPost> {
    return this.request<SocialPost>('/api/socials/posts', { method: 'POST', body: JSON.stringify(input) })
  }

  async getSocialPost(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}`)
  }

  async updateSocialPost(postId: string, changes: UpdateSocialPostInput): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}`, { method: 'PATCH', body: JSON.stringify(changes) })
  }

  /** Delete a post that has not gone out (owner or admin); 409 while it renders or publishes. */
  async deleteSocialPost(postId: string): Promise<void> {
    await this.request<void>(`/api/socials/posts/${postId}`, { method: 'DELETE' })
  }

  async submitSocialPost(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/submit`, { method: 'POST' })
  }

  /** Approve the version the reviewer saw (D6). `postNow` (its button said "Approve & post now"): the server publishes
   * it at once if it agrees (no slot, no schedule). It answers scheduled, publishing (`posting_not_started` if that did
   * not start) or approved; 409 when changed since; 422 naming unsourced claims unless `overrideUnsourced` (D7). */
  async approveSocialPost(
    postId: string,
    contentHash: string,
    options: { comment?: string; overrideUnsourced?: boolean; postNow?: boolean } = {},
  ): Promise<SocialPost & { posting_not_started?: boolean }> {
    return this.request<SocialPost & { posting_not_started?: boolean }>(`/api/socials/posts/${postId}/approve`, {
      method: 'POST',
      body: JSON.stringify({
        content_hash: contentHash,
        comment: options.comment || null,
        override_unsourced: !!options.overrideUnsourced, post_now: !!options.postNow,
      }),
    })
  }

  async requestSocialPostChanges(postId: string, comment: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/request-changes`, { method: 'POST', body: JSON.stringify({ comment }) })
  }

  async rejectSocialPost(postId: string, reason?: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/reject`, {
      method: 'POST',
      body: JSON.stringify({ reason: reason || null }),
    })
  }

  /** Publish an approved or scheduled post now (Wave 3, US-301): answers 202 with
   * the post in `publishing`; the publish ends it `published`, `partially_published`
   * or `failed`, each target with its receipt. 409 = its approval no longer matches. */
  async publishSocialPostNow(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/publish-now`, { method: 'POST' })
  }

  /** Publish again the failed targets of a failed or partially published post (US-301). */
  async retrySocialPost(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/retry`, { method: 'POST' })
  }

  /** Schedule an approved post, or move a scheduled or missed one (PRD-251 D10, US-306):
   * `scheduledFor` is the slot (an ISO instant), `timezone` the IANA zone it is shown in.
   * The approval stands; 409 = the post changed, 422 = a slot in the past. */
  async scheduleSocialPost(postId: string, scheduledFor: string, timezone: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/schedule`, {
      method: 'POST',
      body: JSON.stringify({ scheduled_for: scheduledFor, timezone }),
    })
  }

  /** Take a scheduled post off its slot; it stays approved (US-306). */
  async unscheduleSocialPost(postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/unschedule`, { method: 'POST' })
  }

  /** Start a render (S1.1c): answers with the post in `rendering`; the render
   * ends it in `needs_approval` or `failed`. 429 = no render minutes left this month. */
  async renderSocialPost(postId: string, options: { preview?: boolean } = {}): Promise<SocialPost> {
    if (!options.preview) return this.request<SocialPost>(`/api/socials/posts/${postId}/render`, { method: 'POST' })
    // US-208: the composer's half-resolution preview; the post keeps its status, media and hash.
    return this.request<SocialPost>(`/api/socials/posts/${postId}/render`, {
      method: 'POST',
      body: JSON.stringify({ preview: true }),
    })
  }

  /** GET /api/socials/sources (D7): what a claim can be bound to, from this workspace. */
  async searchSocialSources(params: { q?: string; kind?: string; limit?: number } = {}): Promise<{
    candidates: SocialSourceCandidate[]
    total: number
  }> {
    const query = new URLSearchParams()
    if (params.q) query.set('q', params.q)
    if (params.kind) query.set('kind', params.kind)
    if (params.limit) query.set('limit', String(params.limit))
    const suffix = query.toString() ? `?${query}` : ''
    return this.request(`/api/socials/sources${suffix}`)
  }

  async getSocialsUsage(): Promise<SocialsUsageResponse> {
    return this.request<SocialsUsageResponse>('/api/socials/usage')
  }

  /** The post's media as presigned inline links (D9): the exact files an approver sees. */
  async getSocialPostMedia(postId: string): Promise<SocialPostMediaLink[]> {
    return this.request<SocialPostMediaLink[]>(`/api/socials/posts/${postId}/media`)
  }

  /** PUT /api/socials/posts/{id}/slot (PRD-251B US-B105): the slot the post is planned for, in its zone.
   * Before approval it is set alone (never a content change); an approved or scheduled post is
   * rescheduled; a missed post without an approval restarts as a draft at the new slot. */
  async setSocialPostSlot(postId: string, plannedFor: string | null, timezone?: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/slot`, {
      method: 'PUT',
      body: JSON.stringify({ planned_for: plannedFor, timezone }),
    })
  }

  /** GET /api/socials/templates (PRD-251B US-B102): the workspace's social templates for the
   * gallery, with their declared lengths and thumbnails; `format` narrows to one post format's kind. */
  async listSocialTemplates(format?: string): Promise<SocialTemplateSummary[]> {
    const query = format ? `?format=${encodeURIComponent(format)}` : ''
    return this.request<SocialTemplateSummary[]>(`/api/socials/templates${query}`)
  }

  /** POST /api/socials/templates/{id}/preview-page (PRD-251D US-D201): the image template as one
   * self-contained page for the words on screen, filled and escaped on the server. It runs only in
   * a frame with sandbox="allow-scripts"; 422 says why a template or a value cannot make one. */
  async getSocialTemplatePreviewPage(templateId: string, input: SocialPreviewPageInput): Promise<SocialPreviewPage> {
    return this.request<SocialPreviewPage>(`/api/socials/templates/${templateId}/preview-page`, {
      method: 'POST',
      body: JSON.stringify(input),
    })
  }

  /** GET /api/socials/brand-kit/preview-fonts (PRD-251D US-D201): the kit's font faces for the
   * instant preview, fetched once per kit (the page's `fonts_version`). */
  async getSocialPreviewFonts(): Promise<SocialPreviewFonts> {
    return this.request<SocialPreviewFonts>('/api/socials/brand-kit/preview-fonts')
  }

  /** The workspace's connected social channels and the post kinds each can publish (D8). */
  /** POST /api/socials/compose (US-207): a brief becomes a draft proposal, not saved.
   * 502 when the model's answer cannot be read; 504 when it is too slow. */
  async composeSocialPost(input: SocialComposeInput): Promise<SocialComposeProposal> {
    return this.request<SocialComposeProposal>('/api/socials/compose', {
      method: 'POST',
      body: JSON.stringify(input),
    })
  }

  async listSocialChannels(): Promise<SocialChannel[]> {
    return this.request<SocialChannel[]>('/api/socials/channels')
  }

  /** Replace where the post publishes (US-204): one target per channel and post kind. The
   * channels are approved content, so changing an approved post's resets its approval.
   * 422 names a kind the workspace cannot post now, and why. */
  async setSocialPostTargets(postId: string, targets: SocialPostTargetInput[]): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/targets`, {
      method: 'PUT',
      body: JSON.stringify({ targets }),
    })
  }

  /** The voices a post can be spoken with (S1.5): Kokoro, the connected voice toolkits, and the ones to connect. */
  async getSocialVoiceSources(): Promise<SocialVoiceSourcesResponse> {
    return this.request<SocialVoiceSourcesResponse>('/api/socials/voices')
  }

  /** A connected voice toolkit's voices, optionally only those whose name holds `query`. */
  async listSocialToolkitVoices(toolkit: string, query?: string): Promise<SocialToolkitVoicesResponse> {
    const q = query && query.trim() ? `?q=${encodeURIComponent(query.trim())}` : ''
    return this.request<SocialToolkitVoicesResponse>(`/api/socials/voices/${encodeURIComponent(toolkit)}${q}`)
  }

  // ===== PRD-251 S2.4 (D6): campaigns and series approval =====
  /** Turn the workspace's series approval on or off (workspace:manage). */
  async setWorkspaceSeriesApproval(on: boolean): Promise<{ status: string; socials: WorkspaceSocialsState }> {
    return this.request('/api/workspaces/current/socials', {
      method: 'PUT',
      body: JSON.stringify({ socials: { series_approval: on } }),
    })
  }

  async listSocialCampaigns(): Promise<SocialCampaignsResponse> {
    return this.request<SocialCampaignsResponse>('/api/socials/campaigns')
  }

  async createSocialCampaign(input: {
    name: string
    approval_mode?: SocialCampaignApprovalMode
  }): Promise<SocialCampaignWithPosts> {
    return this.request<SocialCampaignWithPosts>('/api/socials/campaigns', {
      method: 'POST',
      body: JSON.stringify(input),
    })
  }

  async getSocialCampaign(campaignId: string): Promise<SocialCampaignWithPosts> {
    return this.request<SocialCampaignWithPosts>(`/api/socials/campaigns/${campaignId}`)
  }

  async updateSocialCampaign(
    campaignId: string,
    changes: { name?: string; approval_mode?: SocialCampaignApprovalMode },
  ): Promise<SocialCampaignWithPosts> {
    return this.request<SocialCampaignWithPosts>(`/api/socials/campaigns/${campaignId}`, {
      method: 'PATCH',
      body: JSON.stringify(changes),
    })
  }

  /** Put a post in the campaign (sets its campaign_id); its approval is untouched. */
  async addSocialCampaignPost(campaignId: string, postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/campaigns/${campaignId}/posts/${postId}`, { method: 'POST' })
  }

  /** Take a post out of the campaign (clears its campaign_id). */
  async removeSocialCampaignPost(campaignId: string, postId: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/campaigns/${campaignId}/posts/${postId}`, { method: 'DELETE' })
  }

  /** PRD-251C US-C205: approve a plan's week (or month) in one sitting, each post by the hash shown. */
  async approveSocialPlanBatch(planId: string, batchKey: string, posts: SocialSeriesShownPost[]): Promise<{ approved: SocialPost[]; left: SocialSeriesLeftPost[] }> {
    return this.request<{ approved: SocialPost[]; left: SocialSeriesLeftPost[] }>(
      `/api/socials/plans/${planId}/batches/${encodeURIComponent(batchKey)}/approve`, { method: 'POST', body: JSON.stringify({ posts }) },
    )
  }

  /** Approve the posts the approver was shown as one series (D6): each with the content_hash
   * on screen. The answer reports the posts approved and each post left, with why; 409 when
   * the workspace's series approval is off or the campaign approves post by post. */
  async approveSocialCampaignSeries(
    campaignId: string,
    posts: SocialSeriesShownPost[],
    comment?: string,
  ): Promise<SocialSeriesApproval> {
    return this.request<SocialSeriesApproval>(`/api/socials/campaigns/${campaignId}/approve`, {
      method: 'POST',
      body: JSON.stringify({ posts, comment: comment || null }),
    })
  }

  /** PRD-251C US-C408: Posted, what went out, newest first, filtered by plan, channel and format. */
  async listSocialPosted(filters: SocialPostedFilters = {}): Promise<SocialPostedResponse> {
    const query = new URLSearchParams()
    if (filters.planId) query.set('plan_id', filters.planId)
    if (filters.channel) query.set('channel', filters.channel)
    if (filters.format) query.set('format', filters.format)
    const suffix = query.toString() ? `?${query.toString()}` : ''
    return this.request<SocialPostedResponse>(`/api/socials/posted${suffix}`)
  }

  // PRD-251B Wave 2: plans (a campaign of kind plan), their slots and their content bank.
  async listSocialPlans(): Promise<SocialPlansResponse> {
    return this.request<SocialPlansResponse>('/api/socials/plans')
  }

  async createSocialPlan(input: SocialPlanInput): Promise<SocialPlan> {
    return this.request<SocialPlan>('/api/socials/plans', { method: 'POST', body: JSON.stringify(input) })
  }

  /** Plan with Auto: a plan drafted from what the person says, not saved. */
  async draftSocialPlan(input: SocialPlanAutoRequest): Promise<SocialPlanAutoDraft> {
    return this.request<SocialPlanAutoDraft>('/api/socials/plans/draft', { method: 'POST', body: JSON.stringify(input) })
  }

  async getSocialPlan(planId: string): Promise<SocialPlan> {
    return this.request<SocialPlan>(`/api/socials/plans/${planId}`)
  }

  async updateSocialPlan(planId: string, input: SocialPlanInput): Promise<SocialPlan> {
    return this.request<SocialPlan>(`/api/socials/plans/${planId}`, { method: 'PUT', body: JSON.stringify(input) })
  }

  /** PRD-251C US-C404: Auto's proposals for the plan, from its results; each applied by updateSocialPlan. */
  async getSocialPlanProposals(planId: string): Promise<{ proposals: SocialPlanProposal[] }> {
    return this.request<{ proposals: SocialPlanProposal[] }>(`/api/socials/plans/${planId}/proposals`)
  }

  /** PRD-251C US-C406: the owner's voice examples, newest first. */
  async listSocialVoiceExamples(): Promise<{ examples: SocialVoiceExample[] }> {
    return this.request<{ examples: SocialVoiceExample[] }>('/api/socials/voice-examples')
  }

  /** PRD-251C US-C406: remove one voice example; the composer never reads it again. */
  async deleteSocialVoiceExample(exampleId: string): Promise<void> {
    await this.request<void>(`/api/socials/voice-examples/${exampleId}`, { method: 'DELETE' })
  }

  /** PRD-251C US-C407: what needs the owner in the plan now, each with its action. */
  async getSocialPlanHealth(planId: string): Promise<{ items: SocialPlanHealthItem[] }> {
    return this.request<{ items: SocialPlanHealthItem[] }>(`/api/socials/plans/${planId}/health`)
  }

  async pauseSocialPlan(planId: string): Promise<SocialPlan> {
    return this.request<SocialPlan>(`/api/socials/plans/${planId}/pause`, { method: 'POST' })
  }

  async resumeSocialPlan(planId: string): Promise<SocialPlan> {
    return this.request<SocialPlan>(`/api/socials/plans/${planId}/resume`, { method: 'POST' })
  }

  async endSocialPlan(planId: string): Promise<SocialPlan> {
    return this.request<SocialPlan>(`/api/socials/plans/${planId}/end`, { method: 'POST' })
  }

  /** Delete the plan and its content bank (owners and admins); the posts it made stay, unlinked. */
  async deleteSocialPlan(planId: string): Promise<void> {
    await this.request<void>(`/api/socials/plans/${planId}`, { method: 'DELETE' })
  }

  /** Research again (US-B204): a missing research playbook is put back first; 409, with why, when it cannot be (PRD-251C US-C102). */
  async researchSocialPlan(planId: string): Promise<{ plan_id: string; execution_id: string }> {
    return this.request<{ plan_id: string; execution_id: string }>(`/api/socials/plans/${planId}/research`, { method: 'POST' })
  }

  /** The plan's planned and made slots in [start, end) (ISO with a zone; at most 62 days). */
  async listSocialPlanSlots(planId: string, start: string, end: string): Promise<SocialPlanSlotsResponse> {
    const query = `?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`
    return this.request<SocialPlanSlotsResponse>(`/api/socials/plans/${planId}/slots${query}`)
  }

  /** Move a planned slot (`to`), put it back (`to: null`) or skip it (B208): the cadence stays. */
  async moveSocialPlanSlot(planId: string, slotKey: string, move: { to?: string | null; skip?: boolean }): Promise<unknown> {
    return this.request<unknown>(`/api/socials/plans/${planId}/slots/${encodeURIComponent(slotKey)}`, {
      method: 'PUT',
      body: JSON.stringify(move),
    })
  }

  async listSocialPlanTopics(planId: string): Promise<SocialTopicsResponse> {
    return this.request<SocialTopicsResponse>(`/api/socials/plans/${planId}/topics`)
  }

  async addSocialPlanTopic(planId: string, input: SocialTopicInput): Promise<SocialTopic & { warning?: string | null }> {
    return this.request<SocialTopic & { warning?: string | null }>(`/api/socials/plans/${planId}/topics`, { method: 'POST', body: JSON.stringify(input) })
  }

  async updateSocialPlanTopic(planId: string, topicId: string, input: SocialTopicInput): Promise<SocialTopic> {
    return this.request<SocialTopic>(`/api/socials/plans/${planId}/topics/${topicId}`, { method: 'PUT', body: JSON.stringify(input) })
  }

  async pinSocialPlanTopic(planId: string, topicId: string, pinnedOn: string | null): Promise<SocialTopic> {
    return this.request<SocialTopic>(`/api/socials/plans/${planId}/topics/${topicId}/pin`, {
      method: 'PUT',
      body: JSON.stringify({ pinned_on: pinnedOn }),
    })
  }

  async deleteSocialPlanTopic(planId: string, topicId: string): Promise<void> {
    await this.request<void>(`/api/socials/plans/${planId}/topics/${topicId}`, { method: 'DELETE' })
  }

  /** The music library a post may pick from instead of its template's track. */
  async listSocialMusic(): Promise<SocialMusicResponse> {
    return this.request<SocialMusicResponse>('/api/socials/music')
  }

  // ===== PRD-251B Wave 3: the brand kit's style references, the AI tools, AI-made visuals =====
  /** The style references, the profile Auto read from them, and whether liked images go to AI tools (US-B302, US-B303). */
  async getBrandStyle(): Promise<BrandStyleResponse> {
    return this.request<BrandStyleResponse>('/api/documents/brand-kit/references')
  }

  /** A PNG, JPEG or WebP the brand likes or avoids, with a note on why (the server checks the type and size). */
  async uploadBrandReference(file: File, note: string, stance: BrandReferenceStance): Promise<BrandStyleResponse> {
    const form = new FormData()
    form.append('file', file)
    form.append('note', note)
    form.append('stance', stance)
    return this.request<BrandStyleResponse>('/api/documents/brand-kit/references', { method: 'POST', body: form })
  }

  async updateBrandReference(refId: string, changes: BrandReferenceChange): Promise<BrandStyleResponse> {
    return this.request<BrandStyleResponse>(`/api/documents/brand-kit/references/${encodeURIComponent(refId)}`, {
      method: 'PUT',
      body: JSON.stringify(changes),
    })
  }

  async deleteBrandReference(refId: string): Promise<BrandStyleResponse> {
    return this.request<BrandStyleResponse>(`/api/documents/brand-kit/references/${encodeURIComponent(refId)}`, { method: 'DELETE' })
  }

  /** Read the references again now: 502 when the model's answer is not a profile, 504 when it is too slow. */
  async readBrandStyle(): Promise<BrandStyleResponse> {
    return this.request<BrandStyleResponse>('/api/documents/brand-kit/style/read', { method: 'POST' })
  }

  async setBrandStyleSendLiked(sendLiked: boolean): Promise<BrandStyleResponse> {
    return this.request<BrandStyleResponse>('/api/documents/brand-kit/style', {
      method: 'PUT',
      body: JSON.stringify({ send_liked: sendLiked }),
    })
  }

  /** The AI tools section: toolkit rows, the choices and defaults per media type, both caps and the spend (US-B304). */
  async getSocialMediaTools(): Promise<SocialMediaToolsResponse> {
    return this.request<SocialMediaToolsResponse>('/api/socials/media-tools')
  }

  async updateSocialMediaTools(input: SocialMediaToolsInput): Promise<SocialMediaToolsResponse> {
    return this.request<SocialMediaToolsResponse>('/api/socials/media-tools', { method: 'PUT', body: JSON.stringify(input) })
  }

  /** Four AI options for one of the post's template image slots, made in the background (US-B305). */
  async makeSocialAiOptions(postId: string, slot: string, prompt: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/ai-options`, {
      method: 'POST',
      body: JSON.stringify({ slot, prompt }),
    })
  }

  /** The option picked becomes the slot's file, as a render's would; an approval stands. */
  async pickSocialAiOption(postId: string, slot: string, name: string): Promise<SocialPost> {
    return this.request<SocialPost>(`/api/socials/posts/${postId}/ai-options/${encodeURIComponent(slot)}`, {
      method: 'PUT',
      body: JSON.stringify({ name }),
    })
  }

  // ===== PRD-261 themes (plan §2.2): every theme route by name, so the route-contract check sees it =====
  /**
   * GET /api/themes/active: the member's choice and its active install. parseActiveInstall
   * (lib/theme-host/sources.ts) checks the answer, so it is unknown here.
   */
  async getActiveTheme(): Promise<unknown> {
    return this.request<unknown>('/api/themes/active')
  }

  /**
   * GET /api/themes/boot/{installId}: the install's first-paint data, asked by the browser when the
   * page's boot carries none (lib/theme-host/boot-client.ts). parseInstalledBoot checks it, so it is unknown here.
   */
  async getThemeBoot(installId: string): Promise<unknown> {
    return this.request<unknown>(`/api/themes/boot/${encodeURIComponent(installId)}`)
  }

  /** GET /api/themes/installed: the workspace's installs, each with its opt-in, revocation and drift. */
  async getInstalledThemes(): Promise<{ installs: InstalledTheme[] }> {
    return this.request<{ installs: InstalledTheme[] }>('/api/themes/installed')
  }

  /** GET /api/menu (PRD-288 §9.4): the menu for this caller, unchecked; hooks/use-menu.ts checks it. */
  async getMenu(): Promise<unknown> {
    return this.request<unknown>('/api/menu')
  }

  /** PUT /api/themes/choice: the member's choice here; answers the active theme it gives (403 when members may not choose). */
  async putThemeChoice(choice: ThemeChoiceValue): Promise<unknown> {
    return this.request<unknown>('/api/themes/choice', { method: 'PUT', body: JSON.stringify({ choice }) })
  }

  /**
   * POST /api/themes/import: upload a .autotheme into this workspace (manage + step-up), with its
   * detached .sig.json as the optional `signature` part (C-05d), checked before anything is stored.
   */
  async importTheme(file: File, signature?: File): Promise<ThemeUpload> {
    const form = new FormData()
    form.append('file', file)
    if (signature !== undefined) form.append('signature', signature)
    return this.request<ThemeUpload>('/api/themes/import', { method: 'POST', body: form })
  }

  /** POST /api/themes/installs/{id}/opt-in: opt in to the package the dialog showed (step-up; 409 for any other). */
  async optInTheme(installId: string, packageId: string): Promise<{ installId: string; optIn: ThemeOptInState }> {
    return this.request<{ installId: string; optIn: ThemeOptInState }>(
      `/api/themes/installs/${encodeURIComponent(installId)}/opt-in`,
      { method: 'POST', body: JSON.stringify({ packageId }) },
    )
  }

  /** PUT /api/themes/default: the workspace default, or null to clear it (manage + step-up; 409 for unreviewed). */
  async setDefaultTheme(installId: string | null): Promise<{ defaultInstallId: string | null }> {
    return this.request<{ defaultInstallId: string | null }>('/api/themes/default', {
      method: 'PUT',
      body: JSON.stringify({ installId }),
    })
  }

  /** GET /api/themes/installs/{id}/compare/{packageId}: versions, changed files and the scan diff (manage). */
  async compareThemeUpdate(installId: string, packageId: string): Promise<ThemeUpdateComparison> {
    return this.request<ThemeUpdateComparison>(
      `/api/themes/installs/${encodeURIComponent(installId)}/compare/${encodeURIComponent(packageId)}`,
    )
  }

  /** POST /api/themes/installs/{id}/update: move to a newer package; the old one becomes the rollback (manage + step-up). */
  async updateThemeInstall(installId: string, packageId: string): Promise<InstalledTheme> {
    return this.request<InstalledTheme>(`/api/themes/installs/${encodeURIComponent(installId)}/update`, {
      method: 'POST',
      body: JSON.stringify({ packageId }),
    })
  }

  /** POST /api/themes/installs/{id}/rollback: back to the previous package (manage + step-up). */
  async rollbackTheme(installId: string): Promise<InstalledTheme> {
    return this.request<InstalledTheme>(`/api/themes/installs/${encodeURIComponent(installId)}/rollback`, { method: 'POST' })
  }

  /** DELETE /api/themes/installs/{id}: soft uninstall; looks stay (manage). */
  async uninstallTheme(installId: string): Promise<{ uninstalled: string }> {
    return this.request<{ uninstalled: string }>(`/api/themes/installs/${encodeURIComponent(installId)}`, { method: 'DELETE' })
  }

  /** GET /api/themes/settings: the workspace's theme settings and what this caller may do. */
  async getThemeSettings(): Promise<ThemeSettings> {
    return this.request<ThemeSettings>('/api/themes/settings')
  }

  /** PUT /api/themes/settings: change the keys sent, all or none (manage + step-up). */
  async putThemeSettings(changes: ThemeSettingsChange): Promise<ThemeSettings> {
    return this.request<ThemeSettings>('/api/themes/settings', { method: 'PUT', body: JSON.stringify(changes) })
  }

  /** GET /api/themes/looks/{themeId}: the caller's own looks for the theme, fitted to its schema. */
  async getThemeLooks(themeId: string): Promise<ThemeLooks> {
    return this.request<ThemeLooks>(`/api/themes/looks/${themeIdPath(themeId)}`)
  }

  /** PUT /api/themes/looks/{themeId}: replace the caller's looks; both keys are required (active may be null). */
  async putThemeLooks(
    themeId: string,
    looks: { looks: Record<string, unknown>[]; active: Record<string, unknown> | null },
  ): Promise<ThemeLooks> {
    return this.request<ThemeLooks>(`/api/themes/looks/${themeIdPath(themeId)}`, {
      method: 'PUT',
      body: JSON.stringify({ looks: looks.looks, active: looks.active }),
    })
  }

  /** GET /api/themes/studio-look (PRD-301): the workspace look and locks, the caller's own, the presets, the fonts, the resolved look. */
  async getStudioLook(): Promise<StudioLookState> {
    return this.request<StudioLookState>('/api/themes/studio-look')
  }

  /** GET /api/themes/studio-look/resolved (PRD-301): the look the caller sees, with its tokens; the first paint and the phone read it. */
  async getResolvedStudioLook(): Promise<ResolvedStudioLook> {
    return this.request<ResolvedStudioLook>('/api/themes/studio-look/resolved')
  }

  /** PUT /api/themes/studio-look/mine (PRD-301): replace the caller's changes and saved looks; 422 names a failing field. */
  async putMyStudioLook(body: PutMyStudioLook): Promise<StudioLookState> {
    return this.request<StudioLookState>('/api/themes/studio-look/mine', { method: 'PUT', body: JSON.stringify(body) })
  }

  /** PUT /api/themes/studio-look/workspace (PRD-301, workspace:manage): replace the workspace look and its locks. */
  async putWorkspaceStudioLook(body: PutWorkspaceStudioLook): Promise<StudioLookState> {
    return this.request<StudioLookState>('/api/themes/studio-look/workspace', { method: 'PUT', body: JSON.stringify(body) })
  }

  /**
   * GET /api/themes/mobile/{installId}: the install's theme as data for the phone (colours, font and
   * mascot file URLs, never code). Authorised by membership of the install's workspace; 404 otherwise.
   */
  async getMobileTheme(installId: string): Promise<MobileTheme> {
    return this.request<MobileTheme>(`/api/themes/mobile/${encodeURIComponent(installId)}`)
  }

  // ===== PRD-261 W-C2: the Marketplace's Themes tab and the admin review queue (W-C1 routes, plan §2.2) =====
  /** GET /api/marketplace/themes: every approved theme, one card each (member). */
  async getThemeListings(): Promise<{ listings: ThemeListing[] }> {
    return this.request<{ listings: ThemeListing[] }>('/api/marketplace/themes')
  }

  /** GET /api/marketplace/themes/{listingId}: previews per preset, docs and the versions map (member). */
  async getThemeListing(listingId: string): Promise<ThemeListingDetail> {
    return this.request<ThemeListingDetail>(`/api/marketplace/themes/${encodeURIComponent(listingId)}`)
  }

  /**
   * POST /api/marketplace/themes/{listingId}/install: add a listed version to this workspace by
   * reference (manage + who installs + step-up). Without a packageId the server installs the
   * newest version this host runs.
   */
  async installThemeListing(listingId: string, packageId?: string): Promise<ThemeListingInstallResult> {
    return this.request<ThemeListingInstallResult>(`/api/marketplace/themes/${encodeURIComponent(listingId)}/install`, {
      method: 'POST',
      body: JSON.stringify(packageId === undefined ? {} : { packageId }),
    })
  }

  /** POST /api/marketplace/themes/submit: submit a .autotheme for review (member + step-up). */
  async submitTheme(file: File): Promise<ThemeSubmission> {
    const form = new FormData()
    form.append('file', file)
    return this.request<ThemeSubmission>('/api/marketplace/themes/submit', { method: 'POST', body: form })
  }

  /** GET /api/admin/themes/pending: the versions waiting for review, oldest first (platform admin). */
  async getPendingThemes(limit?: number): Promise<{ pending: ThemePendingVersion[] }> {
    const query = limit === undefined ? '' : `?limit=${encodeURIComponent(String(limit))}`
    return this.request<{ pending: ThemePendingVersion[] }>(`/api/admin/themes/pending${query}`)
  }

  /** GET /api/admin/themes/{packageId}/report: scan report, note, history and signature request (platform admin). */
  async getThemeReport(packageId: string): Promise<ThemeReviewReport> {
    return this.request<ThemeReviewReport>(`/api/admin/themes/${encodeURIComponent(packageId)}/report`)
  }

  /** POST /api/admin/themes/{packageId}/report-note: store the isolated review job's summary (admin + step-up). */
  async addThemeReportNote(
    packageId: string,
    note: { summary: string; outcome: ThemeReportNoteOutcome },
  ): Promise<ThemeReportNoteResult> {
    return this.request<ThemeReportNoteResult>(`/api/admin/themes/${encodeURIComponent(packageId)}/report-note`, {
      method: 'POST',
      body: JSON.stringify({ summary: note.summary, outcome: note.outcome }),
    })
  }

  /** POST /api/admin/themes/{packageId}/approve: refused for a blocked or not-run scan (admin + step-up). */
  async approveTheme(packageId: string): Promise<ThemeApprovalResult> {
    return this.request<ThemeApprovalResult>(`/api/admin/themes/${encodeURIComponent(packageId)}/approve`, { method: 'POST' })
  }

  /** POST /api/admin/themes/{packageId}/reject: reject a pending version with a reason (platform admin). */
  async rejectTheme(packageId: string, reason: string): Promise<ThemeRejectionResult> {
    return this.request<ThemeRejectionResult>(`/api/admin/themes/${encodeURIComponent(packageId)}/reject`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    })
  }

  /** POST /api/admin/themes/{packageId}/deactivate: take an approved version down (admin + step-up). */
  async deactivateTheme(packageId: string, reason: string): Promise<ThemeDeactivationResult> {
    return this.request<ThemeDeactivationResult>(`/api/admin/themes/${encodeURIComponent(packageId)}/deactivate`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    })
  }

  /** POST /api/admin/themes/{packageId}/signature: the kit's base64 Ed25519 signature for the open request (admin + step-up). */
  async storeThemeSignature(packageId: string, requestId: string, signature: string): Promise<ThemeSignatureResult> {
    return this.request<ThemeSignatureResult>(`/api/admin/themes/${encodeURIComponent(packageId)}/signature`, {
      method: 'POST',
      body: JSON.stringify({ requestId, signature }),
    })
  }

  // ===== PRD-261 W-C4: revocations, their sync and the review job's inputs (W-C3 routes, plan §2.2.7) =====
  /** GET /api/admin/themes/{packageId}/review-package: the kit review job's package link and digest (platform admin). */
  async getThemeReviewPackage(packageId: string): Promise<ThemeReviewPackageLink> {
    return this.request<ThemeReviewPackageLink>(`/api/admin/themes/${encodeURIComponent(packageId)}/review-package`)
  }

  /** GET /api/admin/themes/revocations: every revocation, live ones first, then the newest (platform admin). */
  async getThemeRevocations(limit?: number): Promise<{ revocations: ThemeRevocationRow[] }> {
    const query = limit === undefined ? '' : `?limit=${encodeURIComponent(String(limit))}`
    return this.request<{ revocations: ThemeRevocationRow[] }>(`/api/admin/themes/revocations${query}`)
  }

  /** POST /api/admin/themes/revocations: revoke a digest, or a theme id with an optional range (admin + step-up). */
  async createThemeRevocation(revocation: ThemeRevocationCreate): Promise<ThemeRevocationCreateResult> {
    return this.request<ThemeRevocationCreateResult>('/api/admin/themes/revocations', {
      method: 'POST',
      body: JSON.stringify(revocation),
    })
  }

  /** POST /api/admin/themes/revocations/{revocationId}/lift: a 409 for a feed row while sync works (admin + step-up). */
  async liftThemeRevocation(revocationId: string): Promise<ThemeRevocationLiftResult> {
    return this.request<ThemeRevocationLiftResult>(
      `/api/admin/themes/revocations/${encodeURIComponent(revocationId)}/lift`,
      { method: 'POST' },
    )
  }

  /** GET /api/admin/themes/revocations/sync: the local edition's feed pull status (platform admin; 404 hosted). */
  async getThemeRevocationSync(): Promise<ThemeRevocationSyncStatus> {
    return this.request<ThemeRevocationSyncStatus>('/api/admin/themes/revocations/sync')
  }

  /** POST /api/admin/themes/revocations/sync/pull: Check now; 502 with the pull's error, 409 with no feed URL. */
  async pullThemeRevocations(): Promise<ThemeRevocationSyncStatus> {
    return this.request<ThemeRevocationSyncStatus>('/api/admin/themes/revocations/sync/pull', { method: 'POST' })
  }

  // ===== PRD-288 Wave 1: the module host (§9.3; every route is scoped to the caller's workspace) =====
  /** GET /api/modules: every module the install knows, with its states for this workspace (any member). */
  async getModules(): Promise<ModuleRow[]> {
    return modulesOf(await this.request<unknown>('/api/modules'))
  }

  /** GET /api/modules: modules plus the configured per-agent module limit (PRD-297 US-101). */
  async getModulesCatalog(): Promise<ModulesCatalog> {
    return modulesCatalogOf(await this.request<unknown>('/api/modules'))
  }

  /** GET /api/modules/{id}: one module (any member); 404 for one the install does not know. */
  async getModule(moduleId: string): Promise<ModuleRow> {
    return moduleOf(await this.request<unknown>(`/api/modules/${encodeURIComponent(moduleId)}`))
  }

  /**
   * POST /api/modules/{id}/on: switch it on with the scopes the person was shown (manage + step-up). Other
   * scopes than the manifest's change nothing and the answer says to look again. The key's secret comes once.
   */
  async switchModuleOn(moduleId: string, scopes: readonly string[]): Promise<ModuleSwitchOnResult> {
    return this.request<ModuleSwitchOnResult>(`/api/modules/${encodeURIComponent(moduleId)}/on`, {
      method: 'POST',
      body: JSON.stringify({ scopes }),
    })
  }

  /** POST /api/modules/{id}/off: switch it off and revoke its key; nothing else is deleted (manage). */
  async switchModuleOff(moduleId: string): Promise<ModuleSwitchOffResult> {
    return this.request<ModuleSwitchOffResult>(`/api/modules/${encodeURIComponent(moduleId)}/off`, { method: 'POST' })
  }

  /**
   * POST /api/modules/{id}/key/rotate: mint a new service key without switching the module off, keeping the
   * previous key active for overlap (manage + step-up). The new key's secret is returned once.
   */
  async rotateModuleKey(moduleId: string): Promise<ModuleRotateKeyResult> {
    return this.request<ModuleRotateKeyResult>(`/api/modules/${encodeURIComponent(moduleId)}/key/rotate`, {
      method: 'POST',
    })
  }

  /**
   * POST /api/modules/{id}/key/revoke-previous: revoke the previous overlap key(s), keeping the newest active (manage).
   * Sends `previous_key_id` when supplied so a stale page refuses with 409 instead of revoking a different key.
   */
  async revokePreviousModuleKey(
    moduleId: string,
    previousKeyId?: string,
  ): Promise<ModuleRevokePreviousKeyResult> {
    return this.request<ModuleRevokePreviousKeyResult>(
      `/api/modules/${encodeURIComponent(moduleId)}/key/revoke-previous`,
      {
        method: 'POST',
        ...(previousKeyId ? { body: JSON.stringify({ previous_key_id: previousKeyId }) } : {}),
      },
    )
  }

  /** POST /api/modules/{id}/install-request: file one Task for the operator, or answer the one open (manage). */
  async requestModuleInstall(moduleId: string): Promise<ModuleInstallRequestResult> {
    return this.request<ModuleInstallRequestResult>(
      `/api/modules/${encodeURIComponent(moduleId)}/install-request`,
      { method: 'POST' },
    )
  }

  /**
   * POST /api/modules/{id}/defaults/{kind}/{key}/replace: replace this workspace's copy of the module's agent or
   * Playbook with its newer default (manage, PRD-290 US-103). 409 when there is no newer default.
   */
  async replaceModuleDefault(
    moduleId: string,
    kind: 'agent' | 'playbook',
    key: string,
  ): Promise<ModuleReplaceDefaultResult> {
    return this.request<ModuleReplaceDefaultResult>(
      `/api/modules/${encodeURIComponent(moduleId)}/defaults/${encodeURIComponent(kind)}/${encodeURIComponent(key)}/replace`,
      { method: 'POST' },
    )
  }

  /**
   * PUT /api/modules/{id}/package: add the module's package to the install, or replace the one there (a system
   * admin + step-up, PRD-288 D24). 422 says what to change; 409 when another request added it at the same moment.
   */
  async putModulePackage(moduleId: string, body: ModulePackageBody): Promise<ModulePackageResult> {
    return this.request<ModulePackageResult>(`/api/modules/${encodeURIComponent(moduleId)}/package`, {
      method: 'PUT',
      body: JSON.stringify(body),
    })
  }

  // ===== PRD-288 Wave 3: a module's records (§11.3) and its described pages (§11.6) =====
  /** One path segment of a records or page route: never '', '.' or '..' (lib/described-pages/requests.ts). */
  private segment(value: string): string {
    return pathSegment(value)
  }

  /** GET /api/modules/{id}/records: the module's types and actions, as this caller may use them. */
  async getModuleRecordTypes(moduleId: string): Promise<RecordsAnswer> {
    const answer = await this.request<unknown>(`/api/modules/${this.segment(moduleId)}/records`)
    return readAnswer(answer, parseRecordsAnswer, UNREADABLE_RECORDS)
  }

  /** GET /api/modules/{id}/records/{type}: a page of records (limit, cursor, sort, order, where.<field>). */
  async listModuleRecords(moduleId: string, type: string, query?: RecordsQuery): Promise<RecordsPage> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}${recordsSearch(query)}`,
    )
    return readAnswer(answer, parseRecordsPage, UNREADABLE_RECORD_PAGE)
  }

  /** GET /api/modules/{id}/records/{type}/count: how many records match the filters. */
  async countModuleRecords(moduleId: string, type: string, where?: Where): Promise<number> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}/count${whereSearch(where)}`,
    )
    return readAnswer(answer, parseCount, UNREADABLE_COUNT)
  }

  /** GET /api/modules/{id}/records/{type}/{record_id}: one record. */
  async getModuleRecord(moduleId: string, type: string, recordId: string): Promise<ModuleRecordData> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}/${this.segment(recordId)}`,
    )
    return readAnswer(answer, parseRecord, UNREADABLE_RECORD)
  }

  /** POST /api/modules/{id}/records/{type}: makes a record (201); 422 names the field the data breaks. */
  async createModuleRecord(moduleId: string, type: string, data: Record<string, FieldValue>): Promise<ModuleRecordData> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}`,
      { method: 'POST', body: JSON.stringify({ data }) },
    )
    return readAnswer(answer, parseRecord, UNREADABLE_RECORD)
  }

  /** PATCH /api/modules/{id}/records/{type}/{record_id}: the fields to change; a null removes an optional one. */
  async changeModuleRecord(moduleId: string, type: string, recordId: string, data: Record<string, FieldValue>): Promise<ModuleRecordData> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}/${this.segment(recordId)}`,
      { method: 'PATCH', body: JSON.stringify({ data }) },
    )
    return readAnswer(answer, parseRecord, UNREADABLE_RECORD)
  }

  /** DELETE /api/modules/{id}/records/{type}/{record_id}: 204; refused while the type's keep_days holds it. */
  async deleteModuleRecord(moduleId: string, type: string, recordId: string): Promise<void> {
    await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}/${this.segment(recordId)}`,
      { method: 'DELETE' },
    )
  }

  /** POST /api/modules/{id}/records/{type}/{record_id}/actions/{action}: the record after the action. */
  async runModuleRecordAction(moduleId: string, type: string, recordId: string, action: string): Promise<ModuleRecordData> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/records/${this.segment(type)}/${this.segment(recordId)}/actions/${this.segment(action)}`,
      { method: 'POST' },
    )
    return readAnswer(answer, parseRecord, UNREADABLE_RECORD)
  }

  /** POST /api/modules/{id}/records-export: at most 500 records; the page with no next_cursor marks the export taken. */
  async exportModuleRecords(moduleId: string, cursor?: string | null): Promise<RecordsExportPage> {
    const answer = await this.request<unknown>(`/api/modules/${this.segment(moduleId)}/records-export`, {
      method: 'POST',
      body: JSON.stringify({ cursor: cursor ?? null }),
    })
    return readAnswer(answer, parseExportPage, UNREADABLE_EXPORT)
  }

  /** DELETE /api/modules/{id}/records: every record of the module here (owner, step-up, after an export). */
  async deleteModuleRecords(moduleId: string): Promise<{ deleted: number; kept: number }> {
    const answer = await this.request<unknown>(`/api/modules/${this.segment(moduleId)}/records`, { method: 'DELETE' })
    return readAnswer(answer, parseDeleted, UNREADABLE_DELETED)
  }

  /** GET /api/modules/{id}/pages/{page_id}: the page as this caller sees it; refused whole when unreadable. */
  async getModulePage(moduleId: string, pageId: string): Promise<ModulePageAnswer> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/pages/${this.segment(pageId)}`,
    )
    return readAnswer(answer, parsePageAnswer, DOCUMENT_REFUSED)
  }

  /** PUT /api/modules/{id}/pages/{page_id}/version: saves the workspace's version (manager). */
  async saveModulePageVersion(moduleId: string, pageId: string, document: PageMessage, note?: string): Promise<ModulePageAnswer> {
    // a workspace's version never carries the lock (only a module's default does), so it is left out
    const workspaceDocument = withoutLock(document)
    const body = note === undefined ? { document: workspaceDocument } : { document: workspaceDocument, note }
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/pages/${this.segment(pageId)}/version`,
      { method: 'PUT', body: JSON.stringify(body) },
    )
    return readAnswer(answer, parsePageAnswer, DOCUMENT_REFUSED)
  }

  /** DELETE /api/modules/{id}/pages/{page_id}/version: back to the default; a waiting version goes too. */
  async removeModulePageVersion(moduleId: string, pageId: string): Promise<ModulePageAnswer> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/pages/${this.segment(pageId)}/version`,
      { method: 'DELETE' },
    )
    return readAnswer(answer, parsePageAnswer, DOCUMENT_REFUSED)
  }

  /** GET /api/modules/{id}/pages/{page_id}/compare?against=default|waiting. */
  async compareModulePage(moduleId: string, pageId: string, against: 'default' | 'waiting'): Promise<PageComparison> {
    const answer = await this.request<unknown>(
      `/api/modules/${this.segment(moduleId)}/pages/${this.segment(pageId)}/compare?against=${encodeURIComponent(against)}`,
    )
    return readAnswer(answer, parseComparison, UNREADABLE_COMPARISON)
  }

  /** POST …/versions/{version_id}/approve or /refuse: answers a version that waits (another manager). */
  async decideModulePageVersion(
    moduleId: string,
    pageId: string,
    versionId: string,
    decision: 'approve' | 'refuse',
  ): Promise<ModulePageAnswer> {
    const [page, version] = [this.segment(pageId), this.segment(versionId)]
    const answer = decision === 'approve'
      ? await this.request<unknown>(`/api/modules/${this.segment(moduleId)}/pages/${page}/versions/${version}/approve`, { method: 'POST' })
      : await this.request<unknown>(`/api/modules/${this.segment(moduleId)}/pages/${page}/versions/${version}/refuse`, { method: 'POST' })
    return readAnswer(answer, parsePageAnswer, DOCUMENT_REFUSED)
  }

  // ===== PRD-300: dashboards (§5.10, §5.13); every answer read by lib/dashboards/parse.ts =====
  /** GET /api/dashboards: the dashboards this caller may open. */
  async listDashboards(): Promise<readonly DashboardListItem[]> {
    const answer = await this.request<unknown>('/api/dashboards')
    return readAnswer(answer, dashboardAnswers.parseDashboardList, dashboardWords.UNREADABLE_LIST)
  }

  /** GET /api/dashboards/{id}: the dashboard, its read's message and its feeds' states. */
  async getDashboard(id: string): Promise<DashboardAnswer> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}`)
    return readAnswer(answer, dashboardAnswers.parseDashboardAnswer, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** GET /api/dashboards/{id}/data: the latest figures, as one `updateDataModel` message. */
  async getDashboardData(id: string): Promise<DashboardData> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}/data`)
    return readAnswer(answer, dashboardAnswers.parseDashboardData, dashboardWords.UNREADABLE_FIGURES)
  }

  /** POST /api/dashboards: makes a dashboard and its first version (manager). */
  async makeDashboard(body: NewDashboard): Promise<DashboardChange> {
    const answer = await this.request<unknown>('/api/dashboards', { method: 'POST', body: JSON.stringify(body) })
    return readAnswer(answer, dashboardAnswers.parseDashboardChange, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** PATCH /api/dashboards/{id}: its title or who can see it (manager). */
  async changeDashboard(id: string, body: DashboardSettings): Promise<DashboardChange> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    })
    return readAnswer(answer, dashboardAnswers.parseDashboardChange, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** DELETE /api/dashboards/{id}: the dashboard, its versions and its stored figures (manager). */
  async deleteDashboard(id: string): Promise<DeletedAnswer> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}`, { method: 'DELETE' })
    return readAnswer(answer, dashboardAnswers.parseDeleted, dashboardWords.UNREADABLE_DELETED)
  }

  /** PUT /api/dashboards/{id}/version: saves a version made from `baseVersion`; 409 when someone saved since. */
  async saveDashboardVersion(id: string, document: PageMessage, note?: string, baseVersion?: string | null): Promise<DashboardChange> {
    const body = { document, ...(note === undefined ? {} : { note }), ...(baseVersion ? { base_version: baseVersion } : {}) }
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}/version`, {
      method: 'PUT',
      body: JSON.stringify(body),
    })
    return readAnswer(answer, dashboardAnswers.parseDashboardChange, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** GET /api/dashboards/{id}/versions: every version, newest first (manager). */
  async listDashboardVersions(id: string): Promise<readonly VersionRow[]> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}/versions`)
    return readAnswer(answer, dashboardAnswers.parseVersions, dashboardWords.UNREADABLE_HISTORY)
  }

  /** GET /api/dashboards/{id}/versions/{version_id}: one version and its document (manager). */
  async getDashboardVersion(id: string, versionId: string): Promise<VersionDetail> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}/versions/${this.segment(versionId)}`)
    return readAnswer(answer, dashboardAnswers.parseVersionDetail, dashboardWords.UNREADABLE_VERSION)
  }

  /** POST /api/dashboards/{id}/versions/{version_id}/restore: shows a version shown before again, as a new version. */
  async restoreDashboardVersion(id: string, versionId: string, note?: string, baseVersion?: string | null): Promise<DashboardChange> {
    const answer = await this.request<unknown>(
      `/api/dashboards/${this.segment(id)}/versions/${this.segment(versionId)}/restore`,
      { method: 'POST', body: JSON.stringify({ ...(note === undefined ? {} : { note }), ...(baseVersion ? { base_version: baseVersion } : {}) }) },
    )
    return readAnswer(answer, dashboardAnswers.parseDashboardChange, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** GET /api/dashboards/{id}/compare?against=previous|waiting: two versions side by side. */
  async compareDashboard(id: string, against: 'previous' | 'waiting'): Promise<DashboardComparison> {
    const answer = await this.request<unknown>(
      `/api/dashboards/${this.segment(id)}/compare?against=${encodeURIComponent(against)}`,
    )
    return readAnswer(answer, dashboardAnswers.parseComparison, dashboardWords.UNREADABLE_COMPARISON)
  }

  /** POST …/versions/{version_id}/approve or /refuse: answers a version that waits (another manager). */
  async decideDashboardVersion(id: string, versionId: string, decision: 'approve' | 'refuse'): Promise<DashboardChange> {
    const [dashboard, version] = [this.segment(id), this.segment(versionId)]
    const answer = decision === 'approve'
      ? await this.request<unknown>(`/api/dashboards/${dashboard}/versions/${version}/approve`, { method: 'POST' })
      : await this.request<unknown>(`/api/dashboards/${dashboard}/versions/${version}/refuse`, { method: 'POST' })
    return readAnswer(answer, dashboardAnswers.parseDashboardChange, dashboardWords.UNREADABLE_DASHBOARD)
  }

  /** POST /api/dashboards/{id}/refresh: asks for new figures now; 429 with Retry-After inside a minute. */
  async refreshDashboard(id: string): Promise<RefreshAnswer> {
    const answer = await this.request<unknown>(`/api/dashboards/${this.segment(id)}/refresh`, { method: 'POST' })
    return readAnswer(answer, dashboardAnswers.parseRefresh, dashboardWords.UNREADABLE_REFRESH)
  }

  /** GET /api/dashboards/catalogue: core's catalog document, and the catalogue in words. */
  async getDashboardCatalogue(): Promise<CatalogueAnswer> {
    const answer = await this.request<unknown>('/api/dashboards/catalogue')
    return readAnswer(answer, dashboardAnswers.parseCatalogue, dashboardWords.UNREADABLE_CATALOGUE)
  }

  /** GET /api/dashboards/sources[?app=&datasource=]: what a feed can read, including telemetry datasources (manager). */
  async getDashboardSources(
    appOrParams?: string | { readonly app?: string; readonly datasource?: string },
  ): Promise<SourcesAnswer> {
    const query = new URLSearchParams()
    if (typeof appOrParams === 'string') {
      query.set('app', appOrParams)
    } else if (appOrParams) {
      if (appOrParams.app) query.set('app', appOrParams.app)
      if (appOrParams.datasource) query.set('datasource', appOrParams.datasource)
    }
    const qs = query.toString()
    const answer = await this.request<unknown>(`/api/dashboards/sources${qs ? `?${qs}` : ''}`)
    return readAnswer(answer, dashboardAnswers.parseSources, dashboardWords.UNREADABLE_SOURCES)
  }

  /** GET /api/workspaces/current/alerts: workspace-scoped threshold & infrastructure alert history (manager), a page
   * at a time (`limit` from `offset`), with the whole's `total` and `firing` counts. */
  async listWorkspaceAlerts(params?: {
    readonly status?: 'firing' | 'resolved'
    readonly severity?: string
    readonly limit?: number
    readonly offset?: number
  }): Promise<WorkspaceAlertsAnswer> {
    const query = new URLSearchParams()
    if (params?.status) query.set('status', params.status)
    if (params?.severity) query.set('severity', params.severity)
    if (params?.limit !== undefined) query.set('limit', String(params.limit))
    if (params?.offset !== undefined) query.set('offset', String(params.offset))
    const qs = query.toString()
    const answer = await this.request<unknown>(`/api/workspaces/current/alerts${qs ? `?${qs}` : ''}`)
    return readAnswer(answer, dashboardAnswers.parseWorkspaceAlerts, dashboardWords.UNREADABLE_ALERTS)
  }

  /** POST /api/dashboards/feeds/try: runs one feed definition once and stores nothing (manager). */
  async tryDashboardFeed(feed: Readonly<Record<string, unknown>>): Promise<FeedTrial> {
    const answer = await this.request<unknown>('/api/dashboards/feeds/try', {
      method: 'POST',
      body: JSON.stringify({ feed }),
    })
    return readAnswer(answer, dashboardAnswers.parseTrial, dashboardWords.UNREADABLE_TRIAL)
  }

  /** POST /api/dashboards/draft: the figures of a document that is not saved; nothing is stored. */
  async draftDashboard(document: PageMessage, dashboardId?: string): Promise<DraftAnswer> {
    const body = dashboardId === undefined ? { document } : { document, dashboard_id: dashboardId }
    const answer = await this.request<unknown>('/api/dashboards/draft', { method: 'POST', body: JSON.stringify(body) })
    return readAnswer(answer, dashboardAnswers.parseDraftAnswer, dashboardWords.UNREADABLE_DRAFT)
  }

  /** GET /api/dashboards/starters: the starting points, and whether each one's apps are connected. */
  async getDashboardStarters(): Promise<readonly Starter[]> {
    const answer = await this.request<unknown>('/api/dashboards/starters')
    return readAnswer(answer, dashboardAnswers.parseStarters, dashboardWords.UNREADABLE_STARTERS)
  }
}

export const apiClient = new ApiClient()
export default apiClient
