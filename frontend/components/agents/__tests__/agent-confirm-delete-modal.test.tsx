/**
 * PRD-291 US-106, PRD-315 8.5 — Delete asks in the shared dialog, by the agent's name, with a box to tick first. While
 * the delete runs Delete cannot be pressed again; a refused delete keeps the question open.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ mutateAsync: vi.fn() }))

vi.mock('@/hooks/use-agent-api', () => ({
  useAgent: () => ({ data: { id: 12, name: 'Invoice Desk' }, isLoading: false }),
  useDeleteAgent: () => ({ mutateAsync: world.mutateAsync, isLoading: false }),
}))

import { AgentConfirmDeleteModal } from '../agent-confirm-delete-modal'

function renderModal() {
  const handlers = { onClose: vi.fn(), onDeleted: vi.fn() }
  render(<AgentConfirmDeleteModal agentId={12} open {...handlers} />)
  return handlers
}

const deleteButton = () => screen.getByRole('button', { name: 'Delete' })

afterEach(() => {
  cleanup()
  world.mutateAsync.mockReset()
})

describe('AgentConfirmDeleteModal', () => {
  it('names the agent, says what goes with it, and lets Delete work only once the box is ticked', () => {
    renderModal()
    expect(screen.getByRole('alertdialog', { name: 'Delete the agent Invoice Desk?' })).toHaveTextContent(
      'Its unfinished tickets go back to the inbox.',
    )
    expect(deleteButton()).toBeDisabled()

    fireEvent.click(screen.getByRole('checkbox'))

    expect(deleteButton()).toBeEnabled()
  })

  it('Cancel deletes nothing', () => {
    const { onClose } = renderModal()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(onClose).toHaveBeenCalled()
    expect(world.mutateAsync).not.toHaveBeenCalled()
  })

  it('cannot be pressed again while the delete is in flight, then says it is deleted and closes', async () => {
    let finish: () => void = () => undefined
    world.mutateAsync.mockReturnValue(new Promise<void>((resolve) => { finish = resolve }))
    const { onClose, onDeleted } = renderModal()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(deleteButton())

    await waitFor(() => expect(deleteButton()).toBeDisabled())
    expect(onDeleted).not.toHaveBeenCalled()
    finish()

    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
    expect(world.mutateAsync).toHaveBeenCalledTimes(1)
    expect(world.mutateAsync).toHaveBeenCalledWith('12')
    expect(onDeleted).toHaveBeenCalledTimes(1)
  })

  it('stays open, ready to try again, when the server refuses', async () => {
    world.mutateAsync.mockRejectedValue(new Error('Agent is used by 1 Playbook(s).'))
    const { onClose, onDeleted } = renderModal()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(deleteButton())

    await waitFor(() => expect(world.mutateAsync).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(deleteButton()).toBeEnabled())
    expect(onClose).not.toHaveBeenCalled()
    expect(onDeleted).not.toHaveBeenCalled()
  })
})
