// Type definitions for PRD-27 AI Chatbot Upgrade

import type { DashboardDraft, PageMessage } from '@/lib/dashboards/types'
import type { AppRollout, BuildCodes, BuildToApprove } from '@/types/pdlc-build'

/**
 * Artifact types supported by the system
 */
export type ArtifactKind = 'code' | 'text' | 'image' | 'sheet' | 'document'

/**
 * Artifact data structure
 */
export interface Artifact {
  id: string
  kind: ArtifactKind
  title: string
  content: string
  language?: string // For code artifacts
  metadata?: Record<string, any>
  createdAt?: string
}

export interface PandasAIChart {
  filename: string
  mime_type: string
  base64: string
}

export interface PandasAIInsight {
  summary: string
  charts?: PandasAIChart[]
  error?: string
}

export type ToolCallState = 'running' | 'completed' | 'error'

/**
 * Tool call lifecycle state for UI transparency
 */
export interface ToolCall {
  toolCallId: string
  toolName: string
  state: ToolCallState
  input?: any
  error?: string
  durationMs?: number
  startedAt?: string
  endedAt?: string
  /** PRD-238 S3: one-line result headline from the server (never raw payloads). */
  summary?: string
  /** PRD-238 S3: the loop de-duplicated this call — it never ran. */
  skipped?: boolean
  /** P256-FIX-RVW-22: an ask for the owner's click — it waits on its card, it did not fail. */
  waiting?: boolean
}

/** PRD-238 S6: the compact, live-updatable card for a board ticket in the chat. */
export interface TaskCardData {
  id: number
  /** PRD-252 R4: the ticket's number, #0042; the card names the ticket by it. */
  number?: string | null
  title: string
  status: string
  assigned_agent: string
  runtime?: string | null
  last_tool?: string | null
  files_touched?: number
  exit_reason?: string | null
  denials?: number
  started_at?: string | null
  completed_at?: string | null
}

/** PRD-238 S3: a cap ended the turn; the chat says so instead of going quiet. */
export interface LimitReached {
  limit: string
  value: number
  message: string
}

/** F091-C2: the owner said no while a request of Auto's still waits on a yes. */
export interface WithdrawOffer {
  message: string
  requests: Array<{ grant_id: number; action?: string | null; reason?: string | null }>
}

/** PRD-239 S4: a turn that failed — one plain sentence and a stable code. */
export interface TurnError {
  message: string
  code?: string | null
}

/**
 * Database query result
 */
export interface DatabaseResult {
  database: string
  status?: string
  sql: string
  row_count: number
  data: any[]
  columns: string[]
  execution_time_ms: number
  pandas_ai?: PandasAIInsight
  explanation?: string
  rephrased_query?: string
  visualization?: any
  follow_up_questions?: string[]
  clarifications?: string[]
  clarification_answers?: Record<string, any>
  original_query?: string
  message?: string
}

/**
 * Code snippet from CodeGraph
 */
export interface CodeSnippet {
  language: string
  code: string
  file_path: string
  line_number?: number
  symbol_name?: string
  explanation?: string
}

/**
 * Document reference from RAG
 */
export interface DocumentReference {
  id: number
  filename: string
  title?: string
  excerpt: string
  content?: string
  preview?: string
  chunk_count?: number
  chunk_index?: number
  preview_chunk_start?: number
  preview_chunk_end?: number
  similarity: number
  has_full_content?: boolean
  file_path?: string
  download_url?: string
  relevance?: number
  full_content?: string
  chunks?: Array<{ content: string; excerpt: string }>
}

/**
 * Routing decision metadata from universal router
 */
export interface RoutingInfo {
  requestId?: string
  agentId: number
  agentName?: string
  confidence: number
  routeType: string
  reasoning: string
}

/**
 * Message metadata
 */
export interface MessageMetadata {
  intent?: string
  confidence?: number
  // PRD-205 S7: background-authored messages carry their persisted
  // source.label ("Auto · background") through this slot — any string
  // renders as a neutral badge; the literals keep their colour branches.
  source?: 'rag' | 'semantic' | 'codegraph' | 'llm' | 'database' | (string & {})
  processing_time?: number
  tools_used?: string[]
  database_count?: number
  routing?: RoutingInfo
}

/**
 * A chat message: its id, who wrote it, its parts, and what the turn that wrote it did
 */
export type ChatMessage = {
  id: string
  role: 'system' | 'user' | 'assistant'
  metadata?: MessageMetadata
  parts: MessagePart[]
  codeSnippets?: CodeSnippet[]
  documents?: DocumentReference[]
  database_results?: DatabaseResult[]
  toolCalls?: ToolCall[]
  routingInfo?: RoutingInfo
  limitReached?: LimitReached
  /** F091-C2: offer to withdraw a pending request after a "no" in chat. */
  withdrawOffer?: WithdrawOffer
  /** PRD-238 S1: live reasoning text while a reply streams (persisted as a part). */
  reasoning?: string
  /** PRD-238 S4: progress lines from a long-running tool call (device-only, not persisted). */
  progress?: string[]
  /** PRD-238 S6: tickets this reply filed or checked — rendered as live cards. */
  taskCards?: TaskCardData[]
  /** PRD-239 S4: the turn failed; shown in the bubble instead of silence. */
  error?: TurnError
  /** PRD-256: what the turn's calls did, live from the `receipts` frame (saved as a part). */
  receipts?: Receipt[]
  /** PRD-256 US-002: the lines the platform puts above the reply (a refused write, work not done),
   * live from the same frame; a reloaded message has them at the top of its text. */
  receiptsAbove?: string[]
  /** PRD-268 US-W03a: the replies the turn offered as taps, live from its `turn_parts` frame (saved as a
   * `reply_chips@1` part); drawn under the message while it is the chat's newest (lib/chat/turn-parts.ts). */
  replyChips?: string[]
  /** PRD-268 US-W03a: the follow-ups the turn scheduled, live from the same frame (saved as `follow_up@1` parts). */
  followUps?: TurnFollowUp[]
  /** PRD-286 W4: the apps Auto asked the person to connect, live from the same frame (saved as `connect_app@1` parts). */
  connectApps?: TurnConnectApp[]
  /** PRD-287 D12: the providers Auto asked for a key for, live from the same frame (saved as `model_key@1` parts). */
  modelKeys?: TurnModelKey[]
  /** Track B (IDEA-068): guided credential setup cards (`setup_connection@1`). */
  setupConnections?: TurnSetupConnection[]
  /** PRD-304 Wave 1: Deliverables generated in this turn, live from `turn_parts` or reloaded from `deliverable_card@1`. */
  deliverableCards?: TurnDeliverableCard[]
  /** PRD-300 US-213: the dashboard Auto drafted in this turn, live from its `tool-data` frame (not saved); the reply
   * offers it as a card that opens it (lib/chat/dashboard-draft.ts). */
  dashboardDraft?: ChatDashboardDraft
  /** PRD-300 (owner's decision of 13 Dec 2026): the one dashboard tile Auto drew under this reply, live from its
   * `turn_parts` frame (saved as a `dashboard_card@1` part); drawn with its figures read when it is shown
   * (lib/chat/dashboard-card-part.ts). */
  dashboardCard?: TurnDashboardCard
  /** PRD-306: the interview Auto asked under this reply, live from its `turn_parts` frame (saved as a `grill_me_card@1`
   * part); one submit locks it (lib/chat/grill-me-card-part.ts). */
  grillMeCard?: TurnGrillMeCard
  /** PRD-320: the workflow Auto drafted or offers to start under this reply, live from its `turn_parts` frame (saved as a
   * `workflow_card@1` part; lib/chat/workflow-card-part.ts). */
  workflowCard?: TurnWorkflowCard
  /** PRD-326: the live PDLC Change Timeline card under this reply (`change_timeline@1`; lib/chat/change-timeline-part.ts). */
  changeTimeline?: TurnChangeTimeline
  /** PRD-326 Wave 2A: unified pre-prod Automation Blueprint approval card (`blueprint_approval@1`; lib/chat/blueprint-approval-part.ts). */
  blueprintApproval?: TurnBlueprintApproval
}

/** PRD-326 Wave 2A: unified pre-prod Automation Blueprint approval card (`blueprint_approval@1`). */
export interface TurnBlueprintApproval {
  readonly schema_version: 'blueprint_approval@1'
  readonly blueprint_id: string
  readonly app_id: string
  readonly app_name: string
  readonly trigger_event: string
  readonly webhook_profile: string
  readonly connector_action: string
  readonly required_scope_tier: string
  readonly connection_ready: boolean
  readonly llm_tokens_at_runtime: number
  readonly redact_fields: readonly string[]
  readonly stg_verified: boolean
  readonly prod_namespace: string
  readonly prod_replicas: number
  readonly source_run_id?: string | null
  readonly image_digest?: string | null
  readonly scorecard_verified?: boolean
  readonly status: string
  readonly approval_grant_id?: number | null
  readonly connect_app_needed?: boolean
  readonly build?: BuildToApprove | null
  readonly approved_build?: BuildCodes | null
  readonly app_rollout?: AppRollout | null
  readonly pull_request?: string | null
  readonly app_rollout_says?: string | null
  readonly needs_another_person?: boolean
}

/** PRD-326 Wave 3 (US-303): one post-deploy Compound Learning badge/link on a timeline stage. */
export interface TurnChangeTimelineStageItem {
  readonly id: string
  readonly title: string
  readonly kind?: string
  readonly status?: string
  readonly href?: string | null
}

/** PRD-326: unified live PDLC Change Timeline (`change_timeline@1`) rendered inline in chat and PDLC Studio. */
export interface TurnChangeTimelineStage {
  readonly key: string
  readonly label: string
  readonly status: 'completed' | 'in_progress' | 'action_required' | 'pending' | 'failed' | 'rolled_back'
  readonly ref?: string | null
  readonly href?: string | null
  readonly environment?: string | null
  readonly approval_grant_id?: number | null
  readonly blueprint_id?: string | null
  readonly count?: number | null
  readonly items?: readonly TurnChangeTimelineStageItem[]
}

export interface TurnChangeTimeline {
  readonly schema_version: 'change_timeline@1'
  readonly run_id: string
  readonly app_id: string | null
  readonly app_name: string | null
  readonly title: string
  readonly overall_status: string
  readonly plain_english_summary: string
  readonly stages: readonly TurnChangeTimelineStage[]
  readonly deploy_bridge?: {
    readonly mode?: string | null
    readonly gitops_pr_url?: string | null
    readonly cluster_agent_id?: string | null
  } | null
  readonly updated_at: string
}

/** PRD-320: a workflow under a reply, by its id: a draft to look at, or the form that starts one with the facts Auto knew. */
export type TurnWorkflowCard =
  | { readonly kind: 'draft'; readonly id: string }
  | { readonly kind: 'start'; readonly id: string; readonly facts: Record<string, unknown> }

/** PRD-306: one answer a question of an interview card offers. Plain text throughout. */
export interface GrillMeOption {
  readonly id: string
  readonly label: string
  readonly rationale: string | null
  readonly recommended: boolean
}

export interface GrillMeQuestion {
  readonly id: string
  readonly prompt: string
  readonly multiSelect: boolean
  /** The person may answer in their own words. */
  readonly allowOther: boolean
  readonly options: readonly GrillMeOption[]
}

export interface GrillMeAnswer {
  readonly questionId: string
  readonly selectedOptionIds: readonly string[]
  readonly otherText: string | null
  readonly skipped: boolean
}

/** PRD-306: several decisions asked at once (`platform_ask_interview`), as a reply's `grill_me_card@1` part holds them. */
export interface TurnGrillMeCard {
  readonly cardId: string
  /** The saved message that holds the card: where its answers are sent. */
  readonly messageId: string
  readonly title: string
  readonly context: string | null
  readonly questions: readonly GrillMeQuestion[]
  /** The choices are also added to a ticket's notes, or saved as a decision log for a Deliverable: its name; null when
   * linked to none. */
  readonly linkedTicket: string | null
  readonly linkedDeliverable: string | null
  readonly locked: boolean
  /** One for each question once locked; empty before. */
  readonly answers: readonly GrillMeAnswer[]
  /** `user:<id>`; null before, and once that person is erased. */
  readonly answeredBy: string | null
  readonly answeredAt: string | null
}

/**
 * PRD-300: a dashboard tile Auto drew in a reply (`platform_show_dashboard_tile`), as its `dashboard_card@1` part holds
 * it: layout and feed definitions only, never figures. The card reads the figures through the draft route.
 */
export interface TurnDashboardCard {
  /** The tile's label, which also titles a new dashboard made from the card: 1 to 120 characters. */
  readonly title: string
  /** The person's own sentence, or null. */
  readonly describedAs: string | null
  /** One root Stack holding one tile, and the tile's one feed. */
  readonly document: PageMessage
}

/**
 * PRD-300 US-213: a draft Auto handed over in a chat, stamped with the id of the workspace current when it arrived
 * (none when no workspace was known). The card offers it only while that workspace is the current one, and holds it
 * for that workspace.
 */
export interface ChatDashboardDraft extends DashboardDraft {
  readonly workspaceId?: string
}

/**
 * PRD-287 D12: a provider Auto asked the person to add a key for (`platform_show_key_card`), as its `model_key@1` part
 * names it. The part never carries a key. The reply draws the shared key card, fixed to the provider.
 */
export interface TurnModelKey {
  /** The provider's slug (openai, azure, own_server). */
  provider: string
  /** The provider's name as shown, at most 80 characters. */
  label: string
  /** The provider's key is saved with an address (Azure OpenAI, your own model server). */
  needsAddress: boolean
  /** Why Auto asks, in one line; null when the part gives none. */
  reason: string | null
}

/** PRD-304 Wave 1: a Deliverable generated in a chat turn (`deliverable_card@1`), persisted in Message.parts. */
export interface TurnDeliverableCard {
  id: string
  title: string
  kind: 'document' | 'image' | 'video'
}

export interface TurnSetupField {
  readonly name: string
  readonly label: string
  readonly kind: 'secret' | 'secret_multiline' | 'text' | 'url'
  readonly required: boolean
  readonly placeholder: string
}

/** Track B (IDEA-068): server-pinned guided setup card (`setup_connection@1`) carrying zero secrets. */
export interface TurnSetupConnection {
  readonly credentialType: string
  readonly displayName: string
  readonly category: string
  readonly deepLinkUrl: string
  readonly deepLinkLabel: string
  readonly setupSteps: readonly string[]
  readonly requiredScopes: readonly string[]
  readonly fields: readonly TurnSetupField[]
  readonly supportsVaultRef: boolean
  readonly slotName: string | null
  readonly reason: string | null
}

/**
 * PRD-286 W4: an app Auto asked the person to connect in its reply (`platform_connect_app`), as its `connect_app@1`
 * part names it: the app's name (GMAIL) and the name shown for it (Gmail). The reply draws the inline connect card.
 */
export interface TurnConnectApp {
  appName: string
  displayName: string
  /** Track B (IDEA-068): missing OAuth scopes reported on HTTP 403 insufficient scope errors. */
  missingScopes?: readonly string[]
  reconnectReason?: string | null
  /** PRD-326 Wave 2A: requested Composio scope tier (`read_only` or `write_approved`). */
  scopeTier?: 'read_only' | 'write_approved'
  /** PRD-326 Wave 2A: force OAuth re-authorization even when an active read-only connection exists. */
  forceReauth?: boolean
  /** PRD-326: optional setup card hint accompanying a connect card. */
  setupCardHint?: string
}

/**
 * PRD-268 US-W03a: a follow-up a chat turn scheduled, as its `follow_up@1` part names it: the row's id and the
 * time it fires (UTC ISO). Never its reason: that stays on the server.
 */
export interface TurnFollowUp {
  followUpId: number
  at: string
}

/**
 * PRD-256: one call of a turn, as the platform recorded it from the call that ran.
 * The model never writes it.
 */
export interface Receipt {
  action: string
  kind: 'read' | 'write'
  /** waiting: an ask for the owner's click, its approval card raised; nothing ran, nothing was refused. */
  status: 'done' | 'refused' | 'skipped' | 'waiting'
  /** The thing by number or name: "#0422", an agent, a document's title; '' when none. */
  subject: string
  /** What the call did, in plain words: "moved to Done", "sent back to its agent". */
  effect: string
  /** The page of what a done call touched (its card, its agent). */
  link: string | null
  /** Why a refused or skipped call did nothing, on one line. */
  reason: string | null
}

/**
 * Message part types (text, file, tool result)
 */
export type MessagePart =
  | { type: 'text'; text: string }
  /** PRD-238 S1: the model's deliberation, stored beside the answer, shown collapsed. */
  | { type: 'reasoning'; reasoning: string }
  /** F186: what the model said before its tool calls, stored beside the answer, shown in the activity trail. */
  | { type: 'narration'; narration: string }
  /** PRD-256: what the turn's calls did, built by the platform, shown above the reply. */
  | { type: 'receipts'; receipts: Receipt[] }
  /** PRD-239 S2: a ticket card persisted with the reply (a session agent's turn). */
  | { type: 'task_card'; card: TaskCardData }
  | { type: 'file'; filename: string; mediaType: string; url: string }
  | { type: 'tool-result'; toolName: string; result: any }
  | { type: 'artifact'; artifact: Artifact }

/**
 * App usage/token tracking
 */
export interface AppUsage {
  promptTokens: number
  completionTokens: number
  totalTokens: number
  cost?: number
}

/**
 * Chat visibility type
 */
export type VisibilityType = 'private' | 'public'

/**
 * Chat session
 */
export interface Chat {
  id: string
  userId: string
  title: string
  createdAt: string
  updatedAt: string
  visibility: VisibilityType
  lastContext?: AppUsage
  /** PRD-220: latest message text (truncated server-side) for thread lists. */
  lastMessagePreview?: string | null
  /** PRD-205: 'auto' marks the per-user thread where Auto speaks unprompted. */
  kind?: 'user' | 'auto'
  /** PRD-237 S7: a reply is still being produced server-side (page reloaded mid-turn). */
  turnInFlight?: boolean
}

/**
 * Use chat helpers type
 */
export interface UseChatHelpers<T> {
  messages: T[]
  setMessages: (messages: T[] | ((prev: T[]) => T[])) => void
  input: string
  setInput: (input: string) => void
  append: (message: T) => Promise<void>
  reload: () => void
  stop: () => void
  status: 'idle' | 'streaming' | 'awaiting_message'
}
