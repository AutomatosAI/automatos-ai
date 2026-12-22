/**
 * PRD-294 US-103, US-113 — a prompt's versions through apiClient under `/api/admin/prompts/{id}`. Saving a draft
 * never asks for it to go live (no `activate=` anywhere); Make live and Roll back each send the reason; no call
 * reaches a third-party scoring route. Moved here from the deleted Prompts tab's test
 * (system-prompts-tab-no-scoring.test.tsx): the screen's own cases live in the Prompts section's tests.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import { listVersions, makeLive, rollBack, saveDraft } from '../system-prompts'

const SCORING_ROUTE = /futureagi-toggle|assessment-runs|\/assess(\?|$)/

const paths = () => request.mock.calls.map(([path]) => String(path))
const bodyOf = (index: number) => JSON.parse(request.mock.calls[index][1].body)

afterEach(() => {
  request.mockReset()
})

describe('a prompt’s versions (PRD-294 US-113)', () => {
  it('saves a draft with its text and note only, and never asks for it to go live', async () => {
    request.mockResolvedValue({})
    await saveDraft('p1', 'You are {assistant_name}.', 'third')

    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/versions', expect.objectContaining({ method: 'POST' }))
    expect(bodyOf(0)).toEqual({ content: 'You are {assistant_name}.', change_note: 'third' })
    expect(paths().filter((path) => path.includes('activate='))).toEqual([])
  })

  it('makes a version live with the reason typed', async () => {
    request.mockResolvedValue({})
    await makeLive('p1', 'v3', 'Shorter answers')

    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/versions/v3/activate', expect.objectContaining({ method: 'POST' }))
    expect(bodyOf(0)).toEqual({ reason: 'Shorter answers' })
  })

  it('rolls back to the version chosen, with the reason typed', async () => {
    request.mockResolvedValue({})
    await rollBack('p1', 'v1', 'Back to the first')

    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/rollback', expect.objectContaining({ method: 'POST' }))
    expect(bodyOf(0)).toEqual({ version_id: 'v1', reason: 'Back to the first' })
  })

  it('reaches no third-party scoring route (PRD-294 US-103)', async () => {
    request.mockResolvedValue([])
    await listVersions('p1')
    await saveDraft('p1', 'text', null)
    await makeLive('p1', 'v3', 'why')
    await rollBack('p1', 'v1', 'why')

    expect(paths().filter((path) => SCORING_ROUTE.test(path))).toEqual([])
  })
})
