import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, hoursFromNow, many, SAMPLE_AGENTS, SAMPLE_TICKET_TITLES } from './sample'

// PRD-315 fixes 4.1, 4.2 and 4.8: a busy day of runs for Activity, a month of deliverables with nothing made
// today, and a library of Playbooks and Missions for Assignments.

const MINUTES_PER_HOUR = 60
const ROUTINE_EVERY_MINUTES = 5
/** The backend sends at most this many rows of the feed (frontend/components/command-center/activity-tab.tsx). */
const FEED_ROWS = 100
/** One row in this many is something other than the routine. */
const OTHER_WORK_EVERY = 10

function agentAt(index: number): JsonObject {
  const agent = cycle(SAMPLE_AGENTS, index)
  return { id: agent.id, name: agent.name, avatar_url: null }
}

/** `ActivityFeedItem` (frontend/hooks/use-activity-api.ts): one routine every few minutes, with other work between. */
function run(index: number): JsonObject {
  const other = index % OTHER_WORK_EVERY === OTHER_WORK_EVERY - 1
  const startedAt = hoursFromNow(-(index * ROUTINE_EVERY_MINUTES) / MINUTES_PER_HOUR)
  const agent = agentAt(other ? index : 0)
  return {
    id: `run-${index + 1}`, type: other ? 'task' : 'routine',
    name: other ? cycle(SAMPLE_TICKET_TITLES, index) : 'Inbox check',
    status: 'completed', started_at: startedAt, completed_at: startedAt, duration_seconds: 20, agent, agents: [agent],
    summary: 'Read the new messages and left nothing for you.', source_id: other ? String(index) : 'routine-1',
    source_url: null, trigger: other ? 'manual' : 'heartbeat', error_message: null,
  }
}

export async function answerActivity(page: Page): Promise<void> {
  await answerRead(page, '/api/activity/feed', { items: many(FEED_ROWS, run), total: FEED_ROWS, limit: FEED_ROWS, offset: 0 })
}

const DELIVERABLE_KINDS = ['report', 'document', 'image', 'spreadsheet'] as const
const DELIVERABLES_EACH = 24
const FIRST_MADE_HOURS_AGO = 30

/** `Deliverable` (frontend/hooks/use-deliverables-api.ts). */
function deliverable(kind: string, index: number): JsonObject {
  const agent = cycle(SAMPLE_AGENTS, index)
  const madeAt = hoursFromNow(-FIRST_MADE_HOURS_AGO - index)
  return {
    id: `${kind}-${index + 1}`, workspace_id: 'sample', source_type: 'task', source_id: String(index), agent_id: agent.id,
    agent_name: agent.name, artifact_type: kind, title: cycle(SAMPLE_TICKET_TITLES, index), summary: 'A short summary of what is in it.',
    storage_type: 's3', file_path: `sample/${kind}-${index + 1}`, file_name: `${kind}-${index + 1}`, file_type: null,
    file_size_bytes: 24_000, preview_url: null, preview_type: null, thumbnail_url: null, extra: {}, status: 'ready',
    created_at: madeAt, updated_at: madeAt,
  }
}

/** The list the address asks for. What was made today is asked for with `date_from`, and there is none of it. */
function deliverables(url: URL): JsonObject {
  const kind = url.searchParams.get('artifact_type')
  const asked = DELIVERABLE_KINDS.filter((one) => kind === null || one === kind)
  const found = url.searchParams.has('date_from') ? [] : asked.flatMap((one) => many(DELIVERABLES_EACH, (index) => deliverable(one, index)))
  const limit = Number(url.searchParams.get('limit') ?? DELIVERABLES_EACH)
  const offset = Number(url.searchParams.get('offset') ?? 0)
  return { success: true, deliverables: found.slice(offset, offset + limit), total: found.length, limit, offset }
}

export async function answerDeliverables(page: Page): Promise<void> {
  await answerRead(page, '/api/deliverables', deliverables)
  await answerRead(page, '/api/deliverables/stats', {
    success: true, total: DELIVERABLE_KINDS.length * DELIVERABLES_EACH,
    by_type: Object.fromEntries(DELIVERABLE_KINDS.map((kind) => [kind, DELIVERABLES_EACH])), by_agent: [],
  })
}

const PLAYBOOKS = 40
const MISSIONS = 30
const MISSION_STATES = ['running', 'completed', 'paused', 'failed', 'completed'] as const

/** What the library reads of `WorkflowRecipe.to_dict()` (`PlaybookLike`, assignments/studio/playbook-card.tsx). */
function playbook(index: number): JsonObject {
  return {
    id: index + 1, template_id: `sample-playbook-${index + 1}`, name: `${cycle(SAMPLE_TICKET_TITLES, index)}, every week`,
    description: 'The same steps each time: read the sources, write the summary, send it for review.', icon: null,
    category: 'reports', use_count: 40 - index, execution_count: 40 - index, success_rate: 96, is_featured: false,
    steps: many(3, (step) => ({ order: step + 1 })), schedule_config: { type: 'manual' }, is_system: false,
  }
}

/** `MissionResponse` (frontend/types/missions.ts), as the list sends it. */
function mission(index: number): JsonObject {
  const madeAt = hoursFromNow(-6 * (index + 1))
  const state = cycle(MISSION_STATES, index)
  return {
    id: `00000000-0000-4000-8000-${String(index + 1).padStart(12, '0')}`, workspace_id: 'sample',
    goal: cycle(SAMPLE_TICKET_TITLES, index), state, state_type: state === 'running' || state === 'paused' ? 'active' : 'terminal',
    plan: null, config: null, check_each_step: false, output_summary: null, token_budget_estimate: null, tokens_used: 42_000,
    max_retries: 2, max_concurrent: 2, complexity_tier: 'medium', parallel_groups: ['research', 'write'],
    has_synthesis_tasks: false, created_by: 'sample', created_by_name: null, stop_reason: null, stop_detail: null,
    started_at: madeAt, completed_at: null, created_at: madeAt, updated_at: madeAt,
  }
}

function limitOf(url: URL, most: number): number {
  return Math.min(most, Number(url.searchParams.get('limit') ?? most))
}

function missions(url: URL): JsonObject {
  const state = url.searchParams.get('state')
  const found = many(MISSIONS, mission).filter((one) => state === null || one.state === state)
  const limit = limitOf(url, MISSIONS)
  return { missions: found.slice(0, limit), total: found.length, limit, offset: 0 }
}

export async function answerAssignments(page: Page): Promise<void> {
  await answerRead(page, '/api/workflow-recipes', (url) => {
    const limit = limitOf(url, PLAYBOOKS)
    return { items: many(limit, playbook), total: PLAYBOOKS, skip: 0, limit }
  })
  await answerRead(page, '/api/missions', missions)
}
