/**
 * PRD-291 US-111 — the run detail sends a person to the agent page's own address.
 * Source-level: it needs a router, query client and animation set-up to render, and the
 * thing to pin is which address its handler builds.
 */
import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

const read = (file: string) => readFileSync(path.resolve(__dirname, '..', file), 'utf8')
const OLD_ADDRESS = '/agents?agent='

describe('the run detail links to one agent through agentHref', () => {
  it('the run detail Edit opens the Heartbeat tab, not the roster with ?tab=heartbeat', () => {
    const src = read('execution-detail.tsx')
    expect(src).toContain("agentHref(item.agent.id, 'heartbeat')")
    expect(src).not.toContain(OLD_ADDRESS)
    expect(src).not.toContain('tab=heartbeat')
  })
})
