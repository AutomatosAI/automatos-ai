/**
 * PRD-291 §4.8 — the Roster's chosen pill: a Needs attention that falls back to All because no agent needs
 * attention any more is forgotten, so a later failing agent does not bring the filter back by itself.
 */
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { asPageAgent } from '../../page/agent-page-types'
import type { PageAgent } from '../../page/agent-page-types'
import { rosterEntries } from '../roster-model'
import type { RosterEntry } from '../roster-model'
import { useRosterFilters } from '../use-roster-filters'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account."
const editor = { canEdit: true, role: 'editor' as const }

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const value = asPageAgent({ id, name, status: 'active', ...extra })
  if (!value) throw new Error('fixture is not an agent')
  return value
}

function entries(failingIds: readonly number[]): RosterEntry[] {
  const agents = [1, 2].map((id) => agent(id, `Agent ${id}`, failingIds.includes(id) ? { unavailable: CREDIT } : {}))
  return rosterEntries(agents, null, editor, [])
}

describe('useRosterFilters', () => {
  it('forgets a Needs attention pick once it falls back to All, and keeps All when an agent fails later', () => {
    const { result, rerender } = renderHook(({ list }) => useRosterFilters(list), { initialProps: { list: entries([1]) } })
    act(() => result.current.setFilter('attention'))
    expect(result.current.filter).toBe('attention')

    rerender({ list: entries([]) })
    expect(result.current.filter).toBe('all')

    rerender({ list: entries([2]) })
    expect(result.current.counts.attention).toBe(1)
    expect(result.current.filter).toBe('all')
  })

  it('keeps a Needs attention pick while some agent still needs attention', () => {
    const { result, rerender } = renderHook(({ list }) => useRosterFilters(list), { initialProps: { list: entries([1, 2]) } })
    act(() => result.current.setFilter('attention'))
    rerender({ list: entries([2]) })
    expect(result.current.filter).toBe('attention')
  })
})
