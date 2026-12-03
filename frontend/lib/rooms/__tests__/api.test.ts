/**
 * PRD-289 Wave 2 (D14) — one agent's asks are read through apiClient at `GET /api/rooms/asks?agent_id=`, with the
 * cursor of an older page when one is given; the answer is handed back as it came.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const get = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { get } }))

import { AGENT_ASKS_PATH, listAgentAsks } from '../api'
import type { AgentAsksPage } from '../types'

const PAGE: AgentAsksPage = {
  asks: [{
    id: 'a1',
    direction: 'sent',
    other: { type: 'agent', id: 4, name: 'Ada' },
    room: { id: 'r1', title: 'Launch' },
    state: 'answered',
    createdAt: '2026-12-03T10:00:00+00:00',
    answeredAt: '2026-12-03T10:01:00+00:00',
  }],
  hasMore: true,
  nextBefore: 'a1',
}

afterEach(() => get.mockReset())

describe('listAgentAsks', () => {
  it('asks for one agent’s asks', async () => {
    get.mockResolvedValue(PAGE)
    await expect(listAgentAsks(7)).resolves.toEqual(PAGE)
    expect(AGENT_ASKS_PATH).toBe('/api/rooms/asks')
    expect(get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=7')
  })

  it('pages back from a cursor', async () => {
    get.mockResolvedValue({ asks: [], hasMore: false, nextBefore: null })
    await listAgentAsks(7, 'a 1/2')
    expect(get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=7&before=a%201%2F2')
  })
})
