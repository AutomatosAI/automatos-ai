/**
 * PRD-291 US-110 (§4.8) — the Roster's entries: the page's status words (D9), the reasons from both reads,
 * the pin, and the pills (Needs attention offered only above zero, and filtering to the agents that cannot run).
 */
import { describe, expect, it } from 'vitest'

import type { AgentCannotRun, CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { asPageAgent } from '../../page/agent-page-types'
import type { PageAgent } from '../../page/agent-page-types'
import {
  cardLabel, effectiveFilter, filterOffered, lastRunOf, provenSuccessRateOf, reasonLine, roleLine, rosterCounts,
  rosterEntries, successRateOf, tasksCompletedOf, teamOf, visibleEntries,
} from '../roster-model'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account."
const editor = { canEdit: true, role: 'editor' as const }

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const value = asPageAgent({ id, name, status: 'active', ...extra })
  if (!value) throw new Error('fixture is not an agent')
  return value
}

function row(agentId: number, code: string): AgentCannotRun {
  return {
    agent_id: agentId, name: `Agent ${agentId}`, provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-old',
    is_auto: false, reason: { code, message: `The key was refused. Add a new one.` }, fix: null,
  }
}

function read(agents: AgentCannotRun[]): CannotRunRead {
  return { agents, total: agents.length, more: 0, listed_max: 50, running_by_fallback: [], limited: false }
}

const AGENTS = [
  agent(1, 'Invoice Desk', { job_title: 'Accounts payable clerk' }),
  agent(2, 'Research', { status: 'paused' }),
  agent(3, 'Site Support', { unavailable: CREDIT }),
  agent(4, 'Ledger Check', { status: 'inactive' }),
  agent(5, 'Repo Helper'),
]

describe('rosterEntries', () => {
  it("gives each agent the page's word: Active, Paused for any other stored status, Error when it cannot run", () => {
    const entries = rosterEntries(AGENTS, read([row(5, 'key_refused')]), editor, [])
    expect(entries.map((entry) => entry.status.word)).toEqual(['Active', 'Paused', 'Error', 'Paused', 'Error'])
    expect(entries.map((entry) => entry.status.tone)).toEqual(['active', 'paused', 'error', 'paused', 'error'])
  })

  it('carries the reasons of both reads, and none for an agent that can run', () => {
    const entries = rosterEntries(AGENTS, read([row(5, 'key_refused')]), editor, [])
    expect(entries[0].reasons).toEqual([])
    expect(entries[2].reasons.map((reason) => reason.source)).toEqual(['availability'])
    expect(entries[4].reasons.map((reason) => reason.code)).toEqual(['key_refused'])
  })

  it("marks the pinned agents, and keeps the list's order", () => {
    const entries = rosterEntries(AGENTS, null, editor, [4, 1])
    expect(entries.map((entry) => entry.agent.id)).toEqual([1, 2, 3, 4, 5])
    expect(entries.filter((entry) => entry.pinned).map((entry) => entry.agent.id)).toEqual([1, 4])
  })
})

describe('the pills', () => {
  it('count the agents by their word, Needs attention being those that cannot run', () => {
    const counts = rosterCounts(rosterEntries(AGENTS, read([row(5, 'key_refused')]), editor, []))
    expect(counts).toEqual({ all: 5, active: 1, paused: 2, attention: 2 })
  })

  it('offer Needs attention only above zero, and fall back to All when it reaches zero', () => {
    const none = rosterCounts(rosterEntries([AGENTS[0], AGENTS[1]], null, editor, []))
    expect(none.attention).toBe(0)
    expect(filterOffered('attention', none)).toBe(false)
    expect(filterOffered('paused', none)).toBe(true)
    expect(effectiveFilter('attention', none)).toBe('all')
    const some = rosterCounts(rosterEntries(AGENTS, null, editor, []))
    expect(filterOffered('attention', some)).toBe(true)
    expect(effectiveFilter('attention', some)).toBe('attention')
  })

  it('filter to the agents that need attention, and by search together', () => {
    const entries = rosterEntries(AGENTS, read([row(5, 'key_refused')]), editor, [])
    expect(visibleEntries(entries, '', 'attention').map((entry) => entry.agent.id)).toEqual([3, 5])
    expect(visibleEntries(entries, 'repo', 'attention').map((entry) => entry.agent.id)).toEqual([5])
    expect(visibleEntries(entries, '', 'paused').map((entry) => entry.agent.id)).toEqual([2, 4])
    expect(visibleEntries(entries, 'clerk', 'all').map((entry) => entry.agent.id)).toEqual([1])
  })

  it("find an agent by an assigned tool's name", () => {
    const withSlack = agent(6, 'Notifier', { tools: [{ id: 41, name: 'SLACK' }] })
    const entries = rosterEntries([...AGENTS, withSlack], null, editor, [])
    expect(visibleEntries(entries, 'slack', 'all').map((entry) => entry.agent.id)).toEqual([6])
  })
})

describe('the lines a card shows', () => {
  it('leads with the first sentence of the first reason, and names the role', () => {
    const [desk, , support] = rosterEntries(AGENTS, null, editor, [])
    expect(reasonLine(desk)).toBeNull()
    expect(reasonLine(support)).toBe("Can't run now: your AI credit ran out")
    expect(roleLine(desk.agent)).toMatch(/ · Accounts payable clerk$/)
  })

  it('labels the link with the name, the word, the reason and the pin', () => {
    const [desk, , support] = rosterEntries(AGENTS, null, editor, [1])
    expect(cardLabel(desk, 'Pinned to Chat')).toBe('Invoice Desk, Active, Pinned to Chat')
    expect(cardLabel(support, 'Pinned to Chat')).toBe("Site Support, Error, Can't run now: your AI credit ran out")
  })

  it('reads the performance numbers from the record, with none as null and zero', () => {
    const measured = agent(9, 'Measured', { performance_metrics: { success_rate: 0.96, tasks_completed: 12 } })
    expect(successRateOf(measured)).toBe(0.96)
    expect(tasksCompletedOf(measured)).toBe(12)
    expect(successRateOf(AGENTS[0])).toBeNull()
    expect(tasksCompletedOf(AGENTS[0])).toBe(0)
  })

  it('takes the last run from the last task or the last model call, the later of the two (PRD-315 4.14)', () => {
    const ran = (task: unknown, call: unknown) => lastRunOf(
      agent(9, 'Measured', { performance_metrics: { last_task_at: task }, model_usage_stats: { last_used_at: call } }),
    )
    expect(ran('2026-06-10T12:00:00+02:00', undefined)).toBe('2026-06-10T10:00:00.000Z')
    // The model call's time is stored in UTC and says no offset.
    expect(ran(undefined, '2026-06-10T11:30:00.123456')).toBe('2026-06-10T11:30:00.123Z')
    expect(ran('2026-06-10T10:00:00Z', '2026-06-10T11:30:00')).toBe('2026-06-10T11:30:00.000Z')
    expect(ran('2026-06-10T12:00:00Z', '2026-06-10T11:30:00')).toBe('2026-06-10T12:00:00.000Z')
    expect(ran('soon', null)).toBeNull()
    expect(lastRunOf(AGENTS[0])).toBeNull()
  })

  it('gives a success rate only to an agent that has run, and a team only when it has one (PRD-315 4.14)', () => {
    const rated = (more: Record<string, unknown>) => agent(9, 'Measured', { performance_metrics: { success_rate: 0, ...more } })
    expect(provenSuccessRateOf(rated({}))).toBeNull()
    expect(provenSuccessRateOf(rated({ tasks_completed: 3 }))).toBe(0)
    expect(provenSuccessRateOf(rated({ last_task_at: '2026-06-10T10:00:00Z' }))).toBe(0)
    expect(teamOf(agent(9, 'Measured', { team: ' Finance ' }))).toBe('Finance')
    expect(teamOf(agent(9, 'Measured', { team: null }))).toBe('')
  })
})
