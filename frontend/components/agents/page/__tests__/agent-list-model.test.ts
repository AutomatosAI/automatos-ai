/** PRD-291 US-102 — the agent list's search (name, job title, category, capabilities) and its order. */
import { describe, expect, it } from 'vitest'

import { listRows, matchesQuery, searchWordsOf, sortForList } from '../agent-list-model'
import { asPageAgent } from '../agent-page-types'
import type { PageAgent } from '../agent-page-types'

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const made = asPageAgent({ id, name, status: 'active', agent_type: 'custom', ...extra })
  if (!made) throw new Error('not an agent')
  return made
}

const invoice = agent(1, 'Invoice Desk', { job_title: 'Accounts payable clerk', marketplace_category: 'business' })
const research = agent(2, 'research', { job_title: 'Market researcher', status: 'inactive', skills: [{ id: 9, name: 'Web search' }] })
const site = agent(3, 'Site Support', { marketplace_category: 'support', plugins: [{ plugin_id: 'p', name: 'Zendesk tools' }] })
const ledger = agent(4, 'Ledger Check', { job_title: 'Reconciliation analyst' })

describe('matchesQuery', () => {
  it('matches the name, ignoring case and spaces around the query', () => {
    expect(matchesQuery(invoice, '  INVOICE ')).toBe(true)
  })

  it('matches the job title', () => {
    expect(matchesQuery(ledger, 'reconcil')).toBe(true)
  })

  it('matches the category by its shown name', () => {
    expect(matchesQuery(site, 'support')).toBe(true)
    expect(matchesQuery(invoice, 'business')).toBe(true)
  })

  it('matches capabilities: a skill or a plugin by name', () => {
    expect(matchesQuery(research, 'web sea')).toBe(true)
    expect(matchesQuery(site, 'zendesk')).toBe(true)
  })

  it("matches an assigned tool by name, the app its card shows as a logo", () => {
    const mailer = agent(5, 'Mailer', { tools: [{ id: 41, name: 'SLACK' }, { id: 42, name: 'GMAIL' }] })
    expect(matchesQuery(mailer, 'slack')).toBe(true)
    expect(searchWordsOf(mailer)).toEqual(['Mailer', 'Custom', 'SLACK', 'GMAIL'])
    expect(matchesQuery(invoice, 'slack')).toBe(false)
  })

  it('does not match what the agent has nowhere', () => {
    expect(matchesQuery(invoice, 'zendesk')).toBe(false)
  })

  it('matches every agent for an empty query', () => {
    expect(matchesQuery(invoice, '   ')).toBe(true)
  })

  it('names the words it searches', () => {
    expect(searchWordsOf(research)).toEqual(['research', 'Market researcher', 'Custom', 'Web search'])
  })
})

describe('sortForList', () => {
  it('puts the agents that cannot run first, then A to Z ignoring case, without changing its input', () => {
    const input = [site, ledger, research, invoice]
    const sorted = sortForList(input, new Set([3, 4]))
    expect(sorted.map((a) => a.name)).toEqual(['Ledger Check', 'Site Support', 'Invoice Desk', 'research'])
    expect(input.map((a) => a.id)).toEqual([3, 4, 2, 1])
  })
})

describe('listRows', () => {
  it('searches, orders, and gives each row its status word and pin mark', () => {
    const rows = listRows([invoice, research, site, ledger], { query: '', cannotRun: new Set([3]), pinnedIds: [1] })
    expect(rows.map((row) => [row.agent.name, row.status.word, row.pinned, row.needsAttention])).toEqual([
      ['Site Support', 'Error', false, true],
      ['Invoice Desk', 'Active', true, false],
      ['Ledger Check', 'Active', false, false],
      ['research', 'Paused', false, false],
    ])
  })

  it('keeps only the matches', () => {
    const rows = listRows([invoice, research, site, ledger], { query: 'invoice', cannotRun: new Set(), pinnedIds: [] })
    expect(rows.map((row) => row.agent.id)).toEqual([1])
  })
})
