/**
 * PRD-294 US-103: the Prompts screen carries no third-party scoring. Opening a prompt makes no
 * request to the scoring routes, shows no Assessments tab or scoring switch, and still lists versions.
 * PRD-294 US-113: saving never asks for a version to go live, and Make live and Roll back send the
 * reason typed above the versions (without one they cannot be pressed).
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
  placeholders: ['assistant_name'],
  max_chars: 40000,
  is_active: true,
  active_version_number: 2,
  active_content: 'You are Auto.',
  draft_version_number: 3,
  version_count: 3,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-02T00:00:00Z',
}

const VERSIONS = [
  { id: 'v3', version_number: 3, content: 'You are {assistant_name}.', change_note: 'third', status: 'draft', created_by: '7', created_at: '2026-01-03T00:00:00Z' },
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

async function openVersions() {
  render(<SystemPromptsTab />)
  fireEvent.click(await screen.findByText('Auto core'))
  fireEvent.click(await screen.findByRole('button', { name: /^versions$/i }))
  await screen.findByText('v1')
}

function postsTo(suffix: string) {
  return api.request.mock.calls.filter(([path, init]) => String(path).endsWith(suffix) && init?.method === 'POST')
}

describe('Prompts screen without third-party scoring (PRD-294 US-103)', () => {
  it('makes no request to a scoring route and shows no Assessments tab or scoring switch', async () => {
    await openVersions()
    expect(screen.getByText('second')).toBeTruthy()

    expect(screen.queryByRole('button', { name: /assessments/i })).toBeNull()
    expect(screen.queryByText(/live scoring/i)).toBeNull()
    expect(screen.queryByText(/quality scores/i)).toBeNull()

    await waitFor(() => expect(api.request).toHaveBeenCalled())
    const paths = api.request.mock.calls.map(([path]) => String(path))
    expect(paths.filter((path) => SCORING_ROUTE.test(path))).toEqual([])
  })
})

describe('Prompts screen: a version goes live only with a reason (PRD-294 US-113)', () => {
  it('cannot make live or roll back without a reason, and sends the reason when given', async () => {
    await openVersions()
    const makeLive = screen.getByRole('button', { name: 'Make v3 live' }) as HTMLButtonElement
    const rollBack = screen.getByRole('button', { name: 'Roll back to v1' }) as HTMLButtonElement
    expect(makeLive.disabled && rollBack.disabled).toBe(true)

    fireEvent.change(screen.getByLabelText('Reason'), { target: { value: 'Shorter answers' } })
    fireEvent.click(makeLive)
    await waitFor(() => expect(postsTo('/p1/versions/v3/activate')).toHaveLength(1))
    expect(JSON.parse(postsTo('/p1/versions/v3/activate')[0][1].body)).toEqual({ reason: 'Shorter answers' })

    fireEvent.change(screen.getByLabelText('Reason'), { target: { value: 'Back to the first' } })
    fireEvent.click(screen.getByRole('button', { name: 'Roll back to v1' }))
    await waitFor(() => expect(postsTo('/p1/rollback')).toHaveLength(1))
    expect(JSON.parse(postsTo('/p1/rollback')[0][1].body)).toEqual({ version_id: 'v1', reason: 'Back to the first' })

    const paths = api.request.mock.calls.map(([path]) => String(path))
    expect(paths.filter((path) => path.includes('activate='))).toEqual([])
  })

  it('shows the server sentence when a version is refused', async () => {
    await openVersions()
    api.request.mockImplementation(async (path: string, init?: { method?: string }) => {
      if (init?.method === 'POST') throw new Error('This version drops {assistant_name}. It cannot be made live.')
      return answer(path)
    })
    fireEvent.change(screen.getByLabelText('Reason'), { target: { value: 'Try it' } })
    fireEvent.click(screen.getByRole('button', { name: 'Make v3 live' }))
    expect((await screen.findByRole('alert')).textContent).toBe('This version drops {assistant_name}. It cannot be made live.')
  })
})
