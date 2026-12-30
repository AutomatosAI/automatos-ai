/**
 * PRD-268 §6.3, §6.6, K12, K13 (US-W03a) — what a chat turn left the person to act on, beside its text.
 *
 * The backend builds the turn's parts once its tool loop has ended (consumers/chatbot/turn_parts.py):
 * `{type: 'reply_chips@1', replies}`, the two or three short answers Auto offered as taps, and one
 * `{type: 'follow_up@1', follow_up_id, at}` for each follow-up the turn scheduled. Live, they come once,
 * before the answer, on a `tool-data` frame under `turn_parts`, and go on the reply being streamed as its
 * `replyChips` and `followUps` (as the receipts do: ./receipts.ts). Reloaded, the saved message carries them
 * after its text part. Either way they are read here off the wire, with checks: a part that is not what it
 * says is left out, never thrown on, and the rest are kept. The chips stay text, and one that reads as a
 * slash command is no reply (the composer runs those). The voice and the theme chats read a message's text
 * parts only (./message-text.ts), so neither says the chips. Nothing here mutates what it reads.
 *
 * PRD-286 W4: `{type: 'connect_app@1', app_name, display_name}`, one for each app Auto asked the person to connect
 * (`platform_connect_app` answered with a sign-in, or it gave an agent an app that is not connected), comes the same
 * way and goes on the reply as `connectApps`; the
 * reply draws the inline connect card for each. The app's name goes into the connect route's path, so only a name of
 * letters, digits, `_` and `-` is read; each app counts once.
 *
 * PRD-287 D12: `{type: 'model_key@1', provider, label, needs_address, reason}`, one for each provider Auto asked the
 * person to add a key for (`platform_show_key_card`), comes the same way and goes on the reply as `modelKeys`; the reply
 * draws the shared key card for each, in order. The part never carries a key. Only a provider slug (lower-case letters,
 * digits, `_` and `-`) is read, since it goes back in the key save's body; a part without one is not drawn. The label
 * is cut to 80 characters (the provider's slug when there is none), `needs_address` is true only when it says true,
 * and a reason that is not some text is none. Unknown fields are ignored; each provider counts once.
 *
 * PRD-300 (owner's decision of 13 Dec 2026): `{type: 'dashboard_card@1', title, described_as, document}`, the one
 * dashboard tile Auto drew under the reply, comes the same way and goes on the reply as `dashboardCard`: the last good
 * one, read with its checks by ./dashboard-card-part.ts.
 *
 * PRD-306: `{type: 'grill_me_card@1', …}`, the interview Auto asked, comes the same way and goes on the reply as
 * `grillMeCard` (./grill-me-card-part.ts). Its answers are sent to the message that holds it, so it is read with that
 * message's id: a live frame says it as `message_id`; a saved message's is its own.
 *
 * PRD-320: `{type: 'workflow_card@1', kind, id, facts?}`, the workflow Auto drafted or offers to start, comes the same way and
 * goes on the reply as `workflowCard` (./workflow-card-part.ts).
 */
import { recordOf } from '@/lib/proactive/wire'
import { isDeliverableId, UNTITLED, type DeliverableKind } from '@/lib/chat/deliverables'
import type {
  ChatMessage,
  TurnBlueprintApproval,
  TurnChangeTimeline,
  TurnConnectApp,
  TurnDashboardCard,
  TurnDeliverableCard,
  TurnFollowUp,
  TurnGrillMeCard,
  TurnModelKey,
  TurnSetupConnection,
  TurnSetupField,
  TurnWorkflowCard,
} from '@/types'

import { BLUEPRINT_APPROVAL_PART, blueprintApprovalOfParts } from './blueprint-approval-part'
import { CHANGE_TIMELINE_PART, changeTimelineOfParts } from './change-timeline-part'
import { dashboardCardOfParts } from './dashboard-card-part'
import { grillMeCardOfParts } from './grill-me-card-part'
import { workflowCardOfParts } from './workflow-card-part'

export { BLUEPRINT_APPROVAL_PART, CHANGE_TIMELINE_PART }

export const REPLY_CHIPS_PART = 'reply_chips@1'
export const FOLLOW_UP_PART = 'follow_up@1'
export const CONNECT_APP_PART = 'connect_app@1'
export const MODEL_KEY_PART = 'model_key@1'
export const SETUP_CONNECTION_PART = 'setup_connection@1'
export const DELIVERABLE_CARD_PART = 'deliverable_card@1'
/** A provider's slug as the provider registry spells it (openai, own_server): the key save's body names it. */
const PROVIDER_SLUG = /^[a-z0-9][a-z0-9_-]{0,63}$/
/** The longest provider label a `model_key@1` part is drawn with. */
export const MODEL_KEY_LABEL_MAX = 80
/** The longest reason line a `model_key@1` part is drawn with: the server's bound (`key_card.REASON_MAX`). */
export const MODEL_KEY_REASON_MAX = 160
/** An app name as Composio spells it (GMAIL, GOOGLE_DRIVE): the connect route takes it in its path. */
const APP_NAME = /^[A-Za-z0-9_-]{1,64}$/
/** The `tool-data` key the backend puts the turn's parts under (consumers/chatbot/turn_parts.py LIVE_KEY). */
export const LIVE_KEY = 'turn_parts'
/** The composer runs a message that starts with this as a command (`/mission …`): a chip never does. */
const SLASH_COMMAND = '/'

export type LiveTurnParts = Pick<
  ChatMessage,
  | 'replyChips'
  | 'followUps'
  | 'connectApps'
  | 'modelKeys'
  | 'setupConnections'
  | 'deliverableCards'
  | 'dashboardCard'
  | 'grillMeCard'
  | 'workflowCard'
  | 'changeTimeline'
  | 'blueprintApproval'
>

/** The replies a `reply_chips@1` part offers, trimmed, as text; undefined for any other value. */
function chipsOfPart(value: unknown): string[] | undefined {
  const part = recordOf(value)
  if (part?.type !== REPLY_CHIPS_PART || !Array.isArray(part.replies)) return undefined
  const replies: readonly unknown[] = part.replies
  if (!replies.every((reply) => typeof reply === 'string')) return undefined
  return (replies as readonly string[])
    .map((reply) => reply.trim())
    .filter((reply) => reply !== '' && !reply.startsWith(SLASH_COMMAND))
}

/** The follow-up a `follow_up@1` part names: a row id and a time; undefined for any other value. */
function followUpOfPart(value: unknown): TurnFollowUp | undefined {
  const part = recordOf(value)
  if (part?.type !== FOLLOW_UP_PART) return undefined
  const { follow_up_id: followUpId, at } = part
  if (typeof followUpId !== 'number' || !Number.isSafeInteger(followUpId) || followUpId <= 0) return undefined
  if (typeof at !== 'string' || Number.isNaN(Date.parse(at))) return undefined
  return { followUpId, at }
}

/** The app a `connect_app@1` part names: its app name (upper-cased) and the name shown; undefined for any other value. */
function connectAppOfPart(value: unknown): TurnConnectApp | undefined {
  const part = recordOf(value)
  if (part?.type !== CONNECT_APP_PART) return undefined
  const { app_name: appName, display_name: displayName } = part
  if (typeof appName !== 'string' || !APP_NAME.test(appName.trim())) return undefined
  if (typeof displayName !== 'string' || displayName.trim() === '') return undefined
  const missingScopes = Array.isArray(part.missing_scopes)
    ? (part.missing_scopes as readonly unknown[])
        .filter((s): s is string => typeof s === 'string' && s.trim() !== '')
        .map((s) => s.trim().slice(0, 120))
        .slice(0, 8)
    : undefined
  const reconnectReason = trimmedTextOf(part.reconnect_reason ?? part.reason)?.slice(0, 200)
  const rawTier = trimmedTextOf(part.scope_tier)?.toLowerCase()
  const scopeTier = rawTier === 'read_only' || rawTier === 'write_approved' ? rawTier : undefined
  const forceReauth = part.forceReauth === true || part.force_reauth === true
  const setupCardHint = trimmedTextOf(part.setup_card_hint)?.slice(0, 120)
  return {
    appName: appName.trim().toUpperCase(),
    displayName: displayName.trim(),
    ...(missingScopes !== undefined ? { missingScopes } : {}),
    ...(reconnectReason ? { reconnectReason } : {}),
    ...(scopeTier ? { scopeTier } : {}),
    ...(forceReauth ? { forceReauth: true } : {}),
    ...(setupCardHint ? { setupCardHint } : {}),
  }
}

const SETUP_FIELD_KINDS = new Set<TurnSetupField['kind']>(['secret', 'secret_multiline', 'text', 'url'])
const ALLOWED_SETUP_URLS = new Set([
  'https://app.docker.com/settings/personal-access-tokens',
  'https://dash.cloudflare.com/profile/api-tokens',
  'https://github.com/settings/apps',
  'https://id.atlassian.com/manage-profile/security/api-tokens',
])
const URL_IN_REASON_RE = /(?:https?:\/\/|:\/\/|\bwww\.|javascript:|data:)/i

function isSafeSetupUrl(raw: unknown): raw is string {
  if (typeof raw !== 'string') return false
  const cleaned = raw.trim()
  if (!ALLOWED_SETUP_URLS.has(cleaned)) return false
  try {
    const parsed = new URL(cleaned)
    return (
      parsed.protocol === 'https:' &&
      !parsed.username &&
      !parsed.password &&
      !parsed.port &&
      !parsed.search &&
      !parsed.hash
    )
  } catch {
    return false
  }
}

function setupFieldOf(value: unknown): TurnSetupField | undefined {
  const rec = recordOf(value)
  if (!rec) return undefined
  const name = trimmedTextOf(rec.name)
  const label = trimmedTextOf(rec.label)
  const kind = typeof rec.kind === 'string' && SETUP_FIELD_KINDS.has(rec.kind as TurnSetupField['kind'])
    ? (rec.kind as TurnSetupField['kind'])
    : undefined
  if (!name || !label || !kind) return undefined
  return {
    name,
    label: label.slice(0, 80),
    kind,
    required: rec.required !== false,
    placeholder: typeof rec.placeholder === 'string' ? rec.placeholder.slice(0, 120) : '',
  }
}

function setupConnectionOfPart(value: unknown): TurnSetupConnection | undefined {
  const part = recordOf(value)
  if (part?.type !== SETUP_CONNECTION_PART) return undefined
  const credentialType = trimmedTextOf(part.credential_type)?.toLowerCase()
  const displayName = trimmedTextOf(part.display_name)
  if (!credentialType || !PROVIDER_SLUG.test(credentialType) || !displayName) return undefined
  if (!isSafeSetupUrl(part.deep_link_url)) return undefined
  const fields = Array.isArray(part.fields)
    ? part.fields.map(setupFieldOf).filter((f): f is TurnSetupField => f !== undefined)
    : []
  if (fields.length === 0) return undefined
  const setupSteps = Array.isArray(part.setup_steps)
    ? (part.setup_steps as readonly unknown[]).filter((s): s is string => typeof s === 'string' && s.trim() !== '').slice(0, 8)
    : []
  const requiredScopes = Array.isArray(part.required_scopes)
    ? (part.required_scopes as readonly unknown[]).filter((s): s is string => typeof s === 'string' && s.trim() !== '').slice(0, 10)
    : []
  const rawReason = trimmedTextOf(part.reason)?.slice(0, MODEL_KEY_REASON_MAX) ?? null
  const reason = rawReason && !URL_IN_REASON_RE.test(rawReason) ? rawReason : null
  return {
    credentialType,
    displayName: displayName.slice(0, MODEL_KEY_LABEL_MAX),
    category: trimmedTextOf(part.category) ?? 'integration',
    deepLinkUrl: part.deep_link_url.trim(),
    deepLinkLabel: (trimmedTextOf(part.deep_link_label) ?? `Open ${displayName}`).slice(0, 80),
    setupSteps,
    requiredScopes,
    fields,
    supportsVaultRef: part.supports_vault_ref === true,
    slotName: trimmedTextOf(part.slot_name)?.slice(0, 64) ?? null,
    reason,
  }
}

/** Some trimmed text, or undefined for anything else and for blank text. */
function trimmedTextOf(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : undefined
}

/** The provider a `model_key@1` part asks a key for; undefined for any other value and for a part with no provider. */
function modelKeyOfPart(value: unknown): TurnModelKey | undefined {
  const part = recordOf(value)
  if (part?.type !== MODEL_KEY_PART) return undefined
  const provider = trimmedTextOf(part.provider)?.toLowerCase()
  if (provider === undefined || !PROVIDER_SLUG.test(provider)) return undefined
  return {
    provider,
    label: (trimmedTextOf(part.label) ?? provider).slice(0, MODEL_KEY_LABEL_MAX),
    needsAddress: part.needs_address === true,
    reason: trimmedTextOf(part.reason)?.slice(0, MODEL_KEY_REASON_MAX) ?? null,
  }
}

const DELIVERABLE_KINDS: ReadonlySet<string> = new Set(['document', 'image', 'video'])

/** The Deliverable a `deliverable_card@1` part names; undefined when malformed or invalid id. */
function deliverableCardOfPart(value: unknown): TurnDeliverableCard | undefined {
  const part = recordOf(value)
  if (part?.type !== DELIVERABLE_CARD_PART) return undefined
  const id = trimmedTextOf(part.deliverable_id)
  if (id === undefined || !isDeliverableId(id)) return undefined
  const rawKind = trimmedTextOf(part.kind)?.toLowerCase()
  const kind: DeliverableKind = rawKind && DELIVERABLE_KINDS.has(rawKind) ? (rawKind as DeliverableKind) : 'document'
  return {
    id,
    title: (trimmedTextOf(part.title) ?? UNTITLED).slice(0, 160),
    kind,
  }
}

/** Each value once, the first of each key, in order. */
export function onceEach<T>(values: readonly T[], keyOf: (value: T) => unknown): T[] {
  const seen = new Set<unknown>()
  const result: T[] = []
  for (const value of values) {
    const key = keyOf(value)
    if (seen.has(key)) continue
    seen.add(key)
    result.push(value)
  }
  return result
}

/** The turn's parts in a list of parts, live or saved: the first chips part with a reply left, each follow-up once,
 * each app to connect once, each provider to add a key for once, and the last dashboard card. */
export function turnPartsOf(parts: unknown): LiveTurnParts {
  const list: readonly unknown[] = Array.isArray(parts) ? parts : []
  const replyChips = list.map(chipsOfPart).find((chips) => chips !== undefined && chips.length > 0)
  const named = list.map(followUpOfPart).filter((followUp): followUp is TurnFollowUp => followUp !== undefined)
  const followUps = onceEach(named, (followUp) => followUp.followUpId)
  const asked = list.map(connectAppOfPart).filter((app): app is TurnConnectApp => app !== undefined)
  const connectApps = onceEach(asked, (app) => app.appName)
  const keysAsked = list.map(modelKeyOfPart).filter((key): key is TurnModelKey => key !== undefined)
  const modelKeys = onceEach(keysAsked, (key) => key.provider)
  const setupsAsked = list
    .map(setupConnectionOfPart)
    .filter((setup): setup is TurnSetupConnection => setup !== undefined)
  const setupConnections = onceEach(setupsAsked, (setup) => setup.credentialType)
  const made = list
    .map(deliverableCardOfPart)
    .filter((card): card is TurnDeliverableCard => card !== undefined)
  const deliverableCards = onceEach(made, (card) => card.id)
  const dashboardCard = dashboardCardOfParts(list)
  const workflowCard = workflowCardOfParts(list)
  const changeTimeline = changeTimelineOfParts(list)
  const blueprintApproval = blueprintApprovalOfParts(list)
  return {
    ...(replyChips && replyChips.length > 0 ? { replyChips } : {}),
    ...(followUps.length > 0 ? { followUps } : {}),
    ...(connectApps.length > 0 ? { connectApps } : {}),
    ...(modelKeys.length > 0 ? { modelKeys } : {}),
    ...(setupConnections.length > 0 ? { setupConnections } : {}),
    ...(deliverableCards.length > 0 ? { deliverableCards } : {}),
    ...(dashboardCard ? { dashboardCard } : {}),
    ...(workflowCard ? { workflowCard } : {}),
    ...(changeTimeline ? { changeTimeline } : {}),
    ...(blueprintApproval ? { blueprintApproval } : {}),
  }
}

/** What a `tool-data` part forwarded by useChat's data callback sets on the live reply, when it carries the
 * turn's parts; undefined for any other part, and for a frame with none that can be read. */
export function liveTurnPartsFromToolData(part: unknown): LiveTurnParts | undefined {
  const forwarded = recordOf(part)
  if (forwarded?.type !== 'tool-data') return undefined
  const data = recordOf(forwarded.data)
  const grillMeCard = grillMeCardOfParts(data?.[LIVE_KEY], data?.message_id)
  const live = { ...turnPartsOf(data?.[LIVE_KEY]), ...(grillMeCard ? { grillMeCard } : {}) }
  return Object.keys(live).length > 0 ? live : undefined
}

/** `messages` with the turn's live parts on the reply being streamed (the last assistant message). Never mutates. */
export function withTurnPartsOnTheReply(messages: ChatMessage[], live: LiveTurnParts): ChatMessage[] {
  const at = messages.findLastIndex((m) => m.role === 'assistant')
  return at < 0 ? messages : messages.map((m, i) => (i === at ? { ...m, ...live } : m))
}

type WithTurnParts = Pick<
  ChatMessage,
  | 'role'
  | 'parts'
  | 'replyChips'
  | 'followUps'
  | 'connectApps'
  | 'modelKeys'
  | 'setupConnections'
  | 'deliverableCards'
  | 'dashboardCard'
  | 'workflowCard'
  | 'changeTimeline'
  | 'blueprintApproval'
>

/** The replies an assistant message offers: live from the frame, else from its saved part; undefined when none. */
export function replyChipsOfMessage(message: WithTurnParts, saved?: LiveTurnParts): string[] | undefined {
  if (message.role !== 'assistant') return undefined
  return message.replyChips ?? (saved ?? turnPartsOf(message.parts)).replyChips
}

/** The follow-ups an assistant message's turn scheduled: live from the frame, else from its saved parts. */
export function followUpsOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnFollowUp[] {
  if (message.role !== 'assistant') return []
  return message.followUps ?? (saved ?? turnPartsOf(message.parts)).followUps ?? []
}

/** The apps an assistant message asked the person to connect: live from the frame, else from its saved parts. */
export function connectAppsOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnConnectApp[] {
  if (message.role !== 'assistant') return []
  return message.connectApps ?? (saved ?? turnPartsOf(message.parts)).connectApps ?? []
}

/** The providers an assistant message asked a key for: live from the frame, else from its saved parts, in order. */
export function modelKeysOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnModelKey[] {
  if (message.role !== 'assistant') return []
  return message.modelKeys ?? (saved ?? turnPartsOf(message.parts)).modelKeys ?? []
}

/** Track B (IDEA-068): guided setup cards an assistant message offered (`setup_connection@1`). */
export function setupConnectionsOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnSetupConnection[] {
  if (message.role !== 'assistant') return []
  return message.setupConnections ?? (saved ?? turnPartsOf(message.parts)).setupConnections ?? []
}

/** The Deliverables an assistant message created: live from `turn_parts`, else from saved `deliverable_card@1` parts. */
export function deliverableCardsOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnDeliverableCard[] {
  if (message.role !== 'assistant') return []
  return message.deliverableCards ?? (saved ?? turnPartsOf(message.parts)).deliverableCards ?? []
}

/** The dashboard tile an assistant message drew: live from the frame, else from its saved parts; undefined when none. */
export function dashboardCardOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnDashboardCard | undefined {
  if (message.role !== 'assistant') return undefined
  return message.dashboardCard ?? (saved ?? turnPartsOf(message.parts)).dashboardCard
}

/** The workflow an assistant message drafted or offers to start: live from the frame, else from its saved part. */
export function workflowCardOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnWorkflowCard | undefined {
  if (message.role !== 'assistant') return undefined
  return message.workflowCard ?? (saved ?? turnPartsOf(message.parts)).workflowCard
}

/** PRD-326: the PDLC Change Timeline card under an assistant message (`change_timeline@1`). */
export function changeTimelineOfMessage(message: WithTurnParts, saved?: LiveTurnParts): TurnChangeTimeline | undefined {
  if (message.role !== 'assistant') return undefined
  return message.changeTimeline ?? (saved ?? turnPartsOf(message.parts)).changeTimeline
}

/** PRD-326 Wave 2A: the unified pre-prod Blueprint Approval card under an assistant message (`blueprint_approval@1`). */
export function blueprintApprovalOfMessage(
  message: WithTurnParts,
  saved?: LiveTurnParts,
): TurnBlueprintApproval | undefined {
  if (message.role !== 'assistant') return undefined
  return message.blueprintApproval ?? (saved ?? turnPartsOf(message.parts)).blueprintApproval
}

/** The interview an assistant message asked: live from the frame, else from its saved part, whose message is this one;
 * undefined when none. */
export function grillMeCardOfMessage(
  message: Pick<ChatMessage, 'id' | 'role' | 'parts' | 'grillMeCard'>,
): TurnGrillMeCard | undefined {
  if (message.role !== 'assistant') return undefined
  return message.grillMeCard ?? grillMeCardOfParts(message.parts, message.id)
}
