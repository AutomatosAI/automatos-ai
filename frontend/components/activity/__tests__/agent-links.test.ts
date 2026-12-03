/**
 * PRD-291 US-111 — the activity cards send a person to the agent page's own addresses.
 * Source-level: these cards need a router, query client and animation set-up to render, and the
 * thing to pin is which address each handler builds.
 */
import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

const read = (file: string) => readFileSync(path.resolve(__dirname, '..', file), 'utf8')
const OLD_ADDRESS = '/agents?agent='

describe('activity cards link to one agent through agentHref', () => {
  it('the run detail Edit opens the Heartbeat tab, not the roster with ?tab=heartbeat', () => {
    const src = read('execution-detail.tsx')
    expect(src).toContain("agentHref(item.agent.id, 'heartbeat')")
    expect(src).not.toContain(OLD_ADDRESS)
    expect(src).not.toContain('tab=heartbeat')
  })

  it('the routine card Edit opens the agent', () => {
    const src = read('routine-card.tsx')
    expect(src).toContain('agentHref(heartbeat.agent_id)')
    expect(src).not.toContain(OLD_ADDRESS)
  })

  it('the feed item Configure opens the agent', () => {
    const src = read('activity-feed-item.tsx')
    expect(src).toContain('agentHref(item.agent.id)')
    expect(src).not.toContain(OLD_ADDRESS)
  })
})
