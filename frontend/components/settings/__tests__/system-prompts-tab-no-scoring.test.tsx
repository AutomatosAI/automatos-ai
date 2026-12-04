/**
 * PRD-294 US-103: the Prompts screen carries no third-party scoring. Opening a prompt makes no
 * request to the scoring routes, shows no Assessments tab or scoring switch, and still lists versions.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { SystemPromptsTab } from '../SystemPromptsTab'

const PROMPT = {
  id: 'p1',
  slug: 'auto-core',
  display_name: 'Auto core',
  category: 'personality',
  description: null,
  variables: null,
  is_active: true,
  active_version_number: 2,
  active_content: 'You are Auto.',
  version_count: 2,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-02T00:00:00Z',
}

const VERSIONS = [
  { id: 'v2', version_number: 2, content: 'You are Auto.', change_note: 'second', status: 'active', created_by: null, created_at: '2026-01-02T00:00:00Z' },
  { id: 'v1', version_number: 1, content: 'Old.', change_note: 'first', status: 'archived', created_by: null, created_at: '2026-01-01T00:00:00Z' },
]

const SCORING_ROUTE = /futureagi-toggle|assessment-runs|\/assess(\?|$)/

function answer(path: string): unknown {
  if (path.startsWith('/api/admin/prompts/categories')) return [{ category: 'personality', count: 1 }]
  if (path.startsWith('/api/admin/prompts/p1/versions')) return VERSIONS
  if (path.startsWith('/api/admin/prompts/p1')) return PROMPT
  return [PROMPT]
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  api.request.mockImplementation(async (path: string) => answer(path))
})
afterEach(cleanup)

describe('Prompts screen without third-party scoring (PRD-294 US-103)', () => {
  it('makes no request to a scoring route and shows no Assessments tab or scoring switch', async () => {
    render(<SystemPromptsTab />)
    fireEvent.click(await screen.findByText('Auto core'))
    fireEvent.click(await screen.findByRole('button', { name: /versions/i }))

    expect(await screen.findByText('v1')).toBeTruthy()
    expect(screen.getByText('second')).toBeTruthy()

    expect(screen.queryByRole('button', { name: /assessments/i })).toBeNull()
    expect(screen.queryByText(/live scoring/i)).toBeNull()
    expect(screen.queryByText(/quality scores/i)).toBeNull()

    await waitFor(() => expect(api.request).toHaveBeenCalled())
    const paths = api.request.mock.calls.map(([path]) => String(path))
    expect(paths.filter((path) => SCORING_ROUTE.test(path))).toEqual([])
  })
})
