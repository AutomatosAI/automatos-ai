/**
 * PRD-290 D9 — the status control's rules: two choices, anything but active reads Paused, Paused writes a
 * value the update route takes, and the board's count of tickets in progress.
 */
import { describe, expect, it } from 'vitest'

import { STATUS_CHOICES, STORED_STATUS, choiceOf, inProgressCountOf, tasksInProgressPath } from '../status-model'
import { statusNotChanged } from '../head-actions-copy'

describe('the status choices', () => {
  it('are Active and Paused only', () => {
    expect(STATUS_CHOICES).toEqual(['active', 'paused'])
  })

  it('read active as Active and every other stored status as Paused', () => {
    expect(choiceOf('active')).toBe('active')
    for (const stored of ['inactive', 'paused', 'maintenance', 'training', 'error', '']) {
      expect(choiceOf(stored)).toBe('paused')
    }
  })

  it("write the update route's values: active, and inactive for Paused", () => {
    expect(STORED_STATUS).toEqual({ active: 'active', paused: 'inactive' })
  })
})

describe('tasks in progress', () => {
  it("read the agent's tickets in progress from the board, counting only", () => {
    expect(tasksInProgressPath(12)).toBe('/api/v1/tasks?agent_id=12&status=in_progress&limit=1')
  })

  it("take the board's total, and nothing else", () => {
    expect(inProgressCountOf({ tasks: [{}], total: 3 })).toBe(3)
    expect(inProgressCountOf({ tasks: [], total: 0 })).toBe(0)
    expect(inProgressCountOf({ tasks: [] })).toBeNull()
    expect(inProgressCountOf({ total: '3' })).toBeNull()
    expect(inProgressCountOf({ total: -1 })).toBeNull()
    expect(inProgressCountOf(null)).toBeNull()
  })
})

describe('a failed change', () => {
  it("names the server's reason when it refused, else says to try again", () => {
    expect(statusNotChanged('Agent not found.')).toBe('The status was not changed: Agent not found.')
    expect(statusNotChanged(null)).toBe('The status was not changed. Try again.')
  })
})
