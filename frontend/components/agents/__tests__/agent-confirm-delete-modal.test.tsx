/**
 * PRD-291 US-106 — Delete keeps today's confirm, and the confirm shows the call in flight. On react-query 4 a
 * mutation in flight is `isLoading`: while the delete runs, the button reads "Deleting..." and cannot be
 * pressed again. (It read v5's `isPending`, which v4 does not have, so the button stayed live.)
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ deleting: false, mutateAsync: vi.fn() }))

vi.mock('@/hooks/use-agent-api', () => ({
  useAgent: () => ({ data: { id: 12, name: 'Invoice Desk' }, isLoading: false }),
  useDeleteAgent: () => ({ mutateAsync: world.mutateAsync, isLoading: world.deleting }),
}))

import { AgentConfirmDeleteModal } from '../agent-confirm-delete-modal'

function renderModal() {
  render(<AgentConfirmDeleteModal agentId={12} open onClose={vi.fn()} />)
}

afterEach(() => {
  cleanup()
  world.deleting = false
  world.mutateAsync.mockReset()
})

describe('AgentConfirmDeleteModal', () => {
  it('lets Delete work only once the box is ticked', () => {
    renderModal()
    const confirm = screen.getByRole('button', { name: 'Delete Agent' })
    expect(confirm).toBeDisabled()

    fireEvent.click(screen.getByRole('checkbox'))

    expect(confirm).toBeEnabled()
  })

  it('reads "Deleting..." and cannot be pressed while the delete is in flight', () => {
    world.deleting = true
    renderModal()
    fireEvent.click(screen.getByRole('checkbox'))

    const confirm = screen.getByRole('button', { name: 'Deleting...' })
    expect(confirm).toBeDisabled()
    expect(screen.queryByRole('button', { name: 'Delete Agent' })).toBeNull()
  })
})
