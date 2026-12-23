import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, HOUR_MS, hoursFromNow, many, SAMPLE_AGENTS, SAMPLE_TICKET_TITLES } from './sample'

// PRD-315 fixes 2.1 and 6.9: a busy workspace's approvals, for Command Center > Governance: two a person can still
// act on, 180 whose time ran out with nobody answering, and 12 somebody answered. The store leaves those as "pending"; the list
// says beside it that they stopped waiting (`stopped_waiting`, orchestrator/services/approvals_waiting.py).

export const LIVE_APPROVALS = 2
export const EXPIRED_APPROVALS = 180
export const DECIDED_APPROVALS = 12

const PENDING = 'pending'
const EXPIRED = 'expired'
const ANSWERS = ['granted', 'denied', 'revoked'] as const
const APPROVAL = 'approval'
const HOURS_TO_ANSWER = 24
/** The newest expired approval was asked this long ago; the rest go back from it. */
const NEWEST_EXPIRED_HOURS = 40
const HOURS_BETWEEN = 5
const FIRST_TICKET_ID = 400
const TOOLS = ['send_newsletter', 'publish_page', 'refund_order', 'delete_contact'] as const

/** `OversightMapping.to_dict` (orchestrator/modules/policy/ai_act.py), about as long as the real sentence. */
const OVERSIGHT = {
  risk_class: 'external',
  tier: 'human_in_the_loop',
  rationale:
    'External side-effect: acts on a system outside the workspace, such as a mailing list or a shop. '
    + 'It cannot be taken back, so a person must approve it before it runs.',
  requires_approval: true,
} as const

interface Ask {
  readonly id: number
  readonly title: string
  readonly number: string
  readonly ticketId: number
  readonly agentId: number
  readonly agentName: string
  readonly askedAt: string
  readonly expiresAt: string
}

function ask(index: number, hoursAgo: number): Ask {
  const agent = cycle(SAMPLE_AGENTS, index)
  const ticketId = FIRST_TICKET_ID + index
  return {
    id: 9_000 - index,
    title: cycle(SAMPLE_TICKET_TITLES, index),
    number: `#${String(ticketId).padStart(4, '0')}`,
    ticketId,
    agentId: agent.id,
    agentName: agent.name,
    askedAt: hoursFromNow(-hoursAgo),
    expiresAt: hoursFromNow(HOURS_TO_ANSWER - hoursAgo),
  }
}

const LIVE_ASKS: readonly Ask[] = many(LIVE_APPROVALS, (index) => ask(index, index + 1))
const EXPIRED_ASKS: readonly Ask[] = many(EXPIRED_APPROVALS, (index) => (
  ask(LIVE_APPROVALS + index, NEWEST_EXPIRED_HOURS + index * HOURS_BETWEEN)
))

/** Asked before the oldest expired one, and answered an hour later. */
const OLDEST_EXPIRED_HOURS = NEWEST_EXPIRED_HOURS + EXPIRED_APPROVALS * HOURS_BETWEEN
const DECIDED_ASKS: readonly Ask[] = many(DECIDED_APPROVALS, (index) => (
  ask(LIVE_APPROVALS + EXPIRED_APPROVALS + index, OLDEST_EXPIRED_HOURS + index * HOURS_BETWEEN)
))

/** One row of `GET /api/v1/approval-grants` (`ApprovalGrant`, frontend/lib/api-client.ts). */
function grantRow(item: Ask, index: number): JsonObject {
  return {
    id: item.id, workspace_id: null, subject_type: 'board_task', subject_id: String(item.ticketId),
    tool_name: cycle(TOOLS, index), risk_tier: OVERSIGHT.risk_class, agent_id: item.agentId, status: PENDING,
    reason: 'The next step reaches people outside the workspace, so it waits for a person.', estimated_cost_usd: '0.12',
    kind: APPROVAL, question_md: null, options: null, answer_text: null, answered_by: null, answered_at: null,
    asked_by_agent_id: null, channel_refs: {}, requested_at: item.askedAt, expires_at: item.expiresAt,
    granted_at: null, granted_by: null, revoked_at: null, revoked_by: null, details: {}, oversight: OVERSIGHT,
    owner: {
      agent: { id: item.agentId, name: item.agentName },
      ticket: { id: item.ticketId, title: item.title, number: item.number },
    },
  }
}

/** Newest first, as the backend sends them. */
const GRANTS: readonly JsonObject[] = [
  ...LIVE_ASKS.map(grantRow),
  ...EXPIRED_ASKS.map((item, index) => ({ ...grantRow(item, index), stopped_waiting: EXPIRED })),
]

function decidedRow(item: Ask, index: number): JsonObject {
  const status = cycle(ANSWERS, index)
  const answeredAt = new Date(Date.parse(item.askedAt) + HOUR_MS).toISOString()
  return {
    ...grantRow(item, index), status, granted_at: answeredAt, granted_by: 'owner',
    ...(status === 'revoked' ? { revoked_at: answeredAt, revoked_by: 'owner' } : {}),
  }
}

const DECIDED: readonly JsonObject[] = DECIDED_ASKS.map(decidedRow)

/** The rows with the status and the kind asked. There are no questions, so `kind=question` is empty. */
function grantsAnswer(url: URL): JsonObject {
  const status = url.searchParams.get('status')
  const kind = url.searchParams.get('kind')
  const rows = kind && kind !== APPROVAL ? [] : [...GRANTS, ...DECIDED]
  return { grants: rows.filter((row) => !status || row.status === status) }
}

/** `GET /api/activity/needs-you` counts what can still be answered: the two live approvals. */
const NEEDS_YOU = {
  total: LIVE_APPROVALS,
  counts: { review: 0, question: 0, approval: LIVE_APPROVALS, stuck: 0, failed: 0 },
  rows: {
    review: [], question: [], stuck: [], failed: [],
    approval: LIVE_ASKS.map((item) => ({
      source: 'grant', id: String(item.id), title: item.title, ticket_id: item.ticketId, number: item.number,
      agent_name: item.agentName, mission_id: null, mission_number: null, mission_title: null, at: item.askedAt,
      display_state: 'needs_you', next_step: null, retry: null,
    })),
  },
} as const

export async function answerGovernance(page: Page): Promise<void> {
  await answerRead(page, '/api/v1/approval-grants', grantsAnswer)
  await answerRead(page, '/api/activity/needs-you', NEEDS_YOU)
}
