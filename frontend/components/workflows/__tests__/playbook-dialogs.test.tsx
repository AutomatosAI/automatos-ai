/**
 * PlaybookDialogs: the one home of a Playbook's details, the Playbook editor and
 * the delete confirmation, shared by the Classic and the Studio library.
 *
 * The two heavy modals are stubs that expose the props they were given and
 * their handlers; the delete confirmation is the real dialog.
 */
import { describe, it, expect, vi, beforeEach, afterEach, type Mock } from 'vitest'
import { render, screen, cleanup, fireEvent, waitFor, within } from '@testing-library/react'

const hooks = vi.hoisted(() => ({
  deleteAsync: vi.fn(),
  submitAsync: vi.fn(),
  executionsAsked: [] as Array<[string | undefined, unknown]>,
}))
const toasts = vi.hoisted(() => ({ shown: vi.fn(), error: vi.fn() }))

vi.mock('sonner', () => ({ toast: Object.assign(toasts.shown, { error: toasts.error }) }))
vi.mock('@/hooks/use-playbook-api', () => ({
  useDeletePlaybook: () => ({ mutateAsync: hooks.deleteAsync, isLoading: false }),
  useSubmitPlaybookToMarketplace: () => ({ mutateAsync: hooks.submitAsync }),
  usePlaybookSuggestions: () => ({ data: undefined }),
  usePlaybookExecutions: (address: string | undefined, params: unknown) => {
    hooks.executionsAsked.push([address, params])
    return { data: { items: [] }, isLoading: false }
  },
}))
vi.mock('@/components/workflows/create-playbook-modal', () => ({
  CreatePlaybookModal: (props: {
    open: boolean
    onClose: () => void
    onSave?: (data: unknown, staysOpen?: boolean) => void
    initialData?: { name: string }
    recipeId?: string
  }) =>
    props.open ? (
      <div data-testid="editor" data-recipe-id={props.recipeId ?? ''}>
        <span data-testid="editor-name">{props.initialData?.name ?? ''}</span>
        <button type="button" onClick={props.onClose}>editor close</button>
        <button type="button" onClick={() => props.onSave?.(props.initialData)}>editor save</button>
        <button type="button" onClick={() => props.onSave?.(props.initialData, true)}>editor save and stay</button>
      </div>
    ) : null,
}))
vi.mock('@/components/workflows/view-playbook-modal', () => ({
  ViewPlaybookModal: (props: {
    open: boolean
    recipe: { name?: string } | null
    onEdit?: () => void
    onExecute?: () => void
    onShare?: () => void
    onViewExecution?: (executionId: string) => void
  }) =>
    props.open ? (
      <div data-testid="details">
        <span data-testid="details-name">{props.recipe?.name}</span>
        <button type="button" onClick={props.onEdit}>details edit</button>
        <button type="button" onClick={props.onExecute}>details execute</button>
        {props.onShare && <button type="button" onClick={props.onShare}>details share</button>}
        <button type="button" onClick={() => props.onViewExecution?.('exec-5')}>details open run</button>
      </div>
    ) : null,
}))

import { PlaybookDialogs } from '../playbook-dialogs'
import { usePlaybookDialogState, type DialogPlaybook } from '../playbook-dialog-state'

const DIGEST: DialogPlaybook = {
  id: 7,
  template_id: 'weekly-digest-1',
  name: 'Weekly digest',
  steps: [{ step_id: 's1', order: 1, agent_id: 3, prompt_template: 'Summarise' }],
}

interface Handlers {
  onRun: Mock
  onViewExecution: Mock
  onChanged: Mock
  onCreateClosed: Mock
}

function Harness({ handlers }: { handlers: Handlers }) {
  const dialog = usePlaybookDialogState()
  return (
    <>
      <button type="button" onClick={() => dialog.view(DIGEST)}>open details</button>
      <button type="button" onClick={() => dialog.remove(DIGEST)}>open delete</button>
      <span data-testid="state">{dialog.state.kind}</span>
      <PlaybookDialogs
        dialog={dialog}
        onRun={handlers.onRun}
        onViewExecution={handlers.onViewExecution}
        onChanged={handlers.onChanged}
        onCreateClosed={handlers.onCreateClosed}
      />
    </>
  )
}

function renderDialogs(): Handlers {
  const handlers: Handlers = {
    onRun: vi.fn(),
    onViewExecution: vi.fn(),
    onChanged: vi.fn(),
    onCreateClosed: vi.fn(),
  }
  render(<Harness handlers={handlers} />)
  return handlers
}

const stateIs = (kind: string) => expect(screen.getByTestId('state')).toHaveTextContent(kind)

beforeEach(() => {
  hooks.deleteAsync.mockReset()
  hooks.submitAsync.mockReset()
  hooks.executionsAsked = []
  toasts.shown.mockReset()
  toasts.error.mockReset()
})
afterEach(cleanup)

describe("from a Playbook's details", () => {
  it('asks for its recent runs only while the details are open, five of them', () => {
    renderDialogs()
    expect(hooks.executionsAsked.every(([address]) => address === undefined)).toBe(true)

    fireEvent.click(screen.getByText('open details'))

    expect(screen.getByTestId('details-name')).toHaveTextContent('Weekly digest')
    expect(hooks.executionsAsked[hooks.executionsAsked.length - 1]).toEqual(['weekly-digest-1', { limit: 5 }])
  })

  it("Edit opens the editor with that Playbook's id and starting values", () => {
    renderDialogs()
    fireEvent.click(screen.getByText('open details'))

    fireEvent.click(screen.getByText('details edit'))

    expect(screen.queryByTestId('details')).toBeNull()
    expect(screen.getByTestId('editor')).toHaveAttribute('data-recipe-id', 'weekly-digest-1')
    expect(screen.getByTestId('editor-name')).toHaveTextContent('Weekly digest')
    stateIs('edit')
  })

  it('Execute runs the Playbook and closes the details', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))

    fireEvent.click(screen.getByText('details execute'))

    expect(handlers.onRun).toHaveBeenCalledWith(DIGEST)
    expect(screen.queryByTestId('details')).toBeNull()
    stateIs('closed')
  })

  it('opening one of its runs hands over the Playbook and the run, and closes the details', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))

    fireEvent.click(screen.getByText('details open run'))

    expect(handlers.onViewExecution).toHaveBeenCalledWith(DIGEST, 'exec-5')
    stateIs('closed')
  })

  it('a share is sent with its own values, then the library refreshes', async () => {
    hooks.submitAsync.mockResolvedValue({ auto_approved: true })
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))

    fireEvent.click(screen.getByText('details share'))

    await waitFor(() => expect(handlers.onChanged).toHaveBeenCalledTimes(1))
    expect(hooks.submitAsync).toHaveBeenCalledWith({ recipe_id: 'weekly-digest-1', category: undefined, icon: undefined })
    expect(toasts.shown).toHaveBeenCalledWith('Published to Marketplace', expect.anything())
  })
})

describe('the editor', () => {
  it('a save closes it, says the editor closed, and refreshes the library', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))
    fireEvent.click(screen.getByText('details edit'))

    fireEvent.click(screen.getByText('editor save'))

    expect(handlers.onChanged).toHaveBeenCalledTimes(1)
    expect(handlers.onCreateClosed).toHaveBeenCalledTimes(1)
    expect(screen.queryByTestId('editor')).toBeNull()
    stateIs('closed')
  })

  it('a save that shows a new webhook address leaves the editor open and refreshes the library', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))
    fireEvent.click(screen.getByText('details edit'))

    fireEvent.click(screen.getByText('editor save and stay'))

    expect(handlers.onChanged).toHaveBeenCalledTimes(1)
    expect(handlers.onCreateClosed).not.toHaveBeenCalled()
    expect(screen.getByTestId('editor')).toBeInTheDocument()
    stateIs('edit')
  })

  it('closing it without saving refreshes nothing', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open details'))
    fireEvent.click(screen.getByText('details edit'))

    fireEvent.click(screen.getByText('editor close'))

    expect(handlers.onCreateClosed).toHaveBeenCalledTimes(1)
    expect(handlers.onChanged).not.toHaveBeenCalled()
  })
})

describe('the delete confirmation', () => {
  const question = () => screen.getByRole('alertdialog', { name: 'Delete the Playbook Weekly digest?' })

  it("confirming deletes the Playbook by its address, then refreshes the library and closes", async () => {
    hooks.deleteAsync.mockResolvedValue(undefined)
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open delete'))
    expect(question()).toHaveTextContent('its past runs and what it learned from them are deleted')

    fireEvent.click(within(question()).getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(handlers.onChanged).toHaveBeenCalledTimes(1))
    expect(hooks.deleteAsync).toHaveBeenCalledWith('weekly-digest-1')
    expect(hooks.deleteAsync.mock.invocationCallOrder[0]).toBeLessThan(handlers.onChanged.mock.invocationCallOrder[0])
    await waitFor(() => stateIs('closed'))
  })

  it('a refused delete says why, and keeps the question open', async () => {
    hooks.deleteAsync.mockRejectedValue(new Error('System recipes cannot be deleted'))
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open delete'))
    fireEvent.click(within(question()).getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('The Playbook was not deleted', { description: 'System recipes cannot be deleted' }))
    await waitFor(() => expect(within(question()).getByRole('button', { name: 'Delete' })).toBeEnabled())
    expect(handlers.onChanged).not.toHaveBeenCalled()
    stateIs('delete')
  })

  it('Cancel deletes nothing', () => {
    const handlers = renderDialogs()
    fireEvent.click(screen.getByText('open delete'))

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(hooks.deleteAsync).not.toHaveBeenCalled()
    expect(handlers.onChanged).not.toHaveBeenCalled()
    stateIs('closed')
  })
})
