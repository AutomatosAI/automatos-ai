/** The list of saved workspaces says how long ago each was changed as the rest of the app does. */
import { render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

const store = vi.hoisted(() => {
  const fourteenDaysAgo = new Date(Date.now() - 14 * 86_400_000).toISOString()
  const saved = (id: string, name: string, updated_at: string | null) => ({ id, name, description: null, layout_mode: 'grid', updated_at })
  return {
    savedWorkspaces: [saved('a', 'Quarter plan', fourteenDaysAgo), saved('b', 'Never dated', null)],
    currentWorkspaceId: null,
    isLoading: false,
    isSaving: false,
    loadWorkspaces: () => undefined,
  }
})
vi.mock('@/stores/workspace-store', () => ({ useWorkspaceStore: (pick: (state: typeof store) => unknown) => pick(store) }))

import { WorkspaceManager } from '../WorkspaceManager'

it('counts the days, and says nothing for one with no date', () => {
  render(<WorkspaceManager />)
  expect(screen.getByText('14d ago')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Never dated' })).toBeInTheDocument()
})
