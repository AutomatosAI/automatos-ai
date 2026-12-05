/**
 * PRD-294 US-201 (§4.5) — a prompt's test cases are read and changed through apiClient at
 * `/api/admin/prompts/{id}/cases`: list (GET), add (POST), replace (PUT) and delete (DELETE), the
 * whole case as the body; the answer is handed back as it came.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import {
  addTestCase,
  deleteTestCase,
  editTestCase,
  listTestCases,
  type PromptTestCase,
  type PromptTestCaseInput,
} from '../system-prompts'

const BODY: PromptTestCaseInput = {
  name: 'Greets by name',
  input: { message: 'Hello, who are you?' },
  must_contain: ['Auto'],
  must_not_contain: [],
  expectation: 'The reply introduces itself in one sentence.',
}

const CASE: PromptTestCase = {
  ...BODY,
  id: 'c1',
  seeded: false,
  created_by: 7,
  created_at: '2026-12-05T10:00:00',
  updated_at: '2026-12-05T10:00:00',
}

afterEach(() => request.mockReset())

describe('test cases', () => {
  it('lists a prompt’s cases', async () => {
    request.mockResolvedValue([CASE])
    await expect(listTestCases('p1')).resolves.toEqual([CASE])
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/cases')
  })

  it('adds a case with the whole case as the body', async () => {
    request.mockResolvedValue(CASE)
    await expect(addTestCase('p1', BODY)).resolves.toEqual(CASE)
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/cases', { method: 'POST', body: JSON.stringify(BODY) })
  })

  it('replaces a case', async () => {
    request.mockResolvedValue(CASE)
    await editTestCase('p1', 'c1', BODY)
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/cases/c1', { method: 'PUT', body: JSON.stringify(BODY) })
  })

  it('deletes a case', async () => {
    request.mockResolvedValue(null)
    await deleteTestCase('p1', 'c1')
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/cases/c1', { method: 'DELETE' })
  })
})
