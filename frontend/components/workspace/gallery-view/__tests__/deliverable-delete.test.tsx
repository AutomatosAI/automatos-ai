/**
 * PRD-315 8.5: Delete in a Deliverable's panel deleted it on the click. It asks first now, naming the Deliverable;
 * a refusal leaves the question and the panel open.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const remove = vi.hoisted(() => vi.fn())
const onOpenChange = vi.fn()

vi.mock('@/lib/api-client', () => ({
  apiClient: { getBaseUrl: () => 'https://api.test', getAuthHeaders: async () => ({}) },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('@/components/ui/sheet', () => ({
  Sheet: ({ open, children }: { open: boolean; children: React.ReactNode }) => (open ? <div>{children}</div> : null),
  SheetContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
}))
vi.mock('@/hooks/use-deliverables-api', () => ({
  useDeliverable: (id: string | null) => ({
    data: id ? { success: true, deliverable: INVOICE } : undefined,
    isLoading: false,
    isError: false,
  }),
  useDeleteDeliverable: () => ({ mutateAsync: remove, isLoading: false }),
}))
vi.mock('@/components/widgets/FileWidget/FilePreview', () => ({
  FilePreview: () => <div data-testid="file-preview" />,
  inferPreviewType: () => 'markdown',
}))
vi.mock('../deliverable-knowledge-button', () => ({ DeliverableKnowledgeButton: () => null }))
vi.mock('../deliverable-collab-actions', () => ({ DeliverableCollabActions: () => null }))

import { DeliverablePreview } from '../deliverable-preview'

const INVOICE = {
  id: 'd-1',
  title: 'Invoice HL-2026-0145',
  agent_name: 'Ops Manager',
  artifact_type: 'report',
  file_path: 'reports/invoice.md',
  file_name: 'invoice.md',
  file_type: 'md',
  summary: null,
  preview_url: null,
  content: '# Invoice',
  content_url: null,
  content_error: null,
  created_at: '2026-10-07T09:00:00Z',
}

/** Opens the panel, presses Delete, and hands back the question. */
function askToDelete(): HTMLElement {
  render(<DeliverablePreview deliverableId="d-1" open onOpenChange={onOpenChange} />)
  fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
  return screen.getByRole('alertdialog', { name: 'Delete “Invoice HL-2026-0145”?' })
}

const press = (question: HTMLElement, name: string) => fireEvent.click(within(question).getByRole('button', { name }))

beforeEach(() => {
  remove.mockReset()
  onOpenChange.mockReset()
})
afterEach(cleanup)

describe('Delete in a Deliverable’s panel', () => {
  it('asks first, and Cancel deletes nothing', () => {
    const question = askToDelete()
    expect(question).toHaveTextContent('This cannot be undone.')
    press(question, 'Cancel')
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(remove).not.toHaveBeenCalled()
    expect(onOpenChange).not.toHaveBeenCalled()
  })

  it('Escape closes the question, not the panel behind it', () => {
    fireEvent.keyDown(askToDelete(), { key: 'Escape' })
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(onOpenChange).not.toHaveBeenCalled()
  })

  it('deletes it on Delete, and closes the panel', async () => {
    remove.mockResolvedValue({ success: true, deliverable_id: 'd-1' })
    press(askToDelete(), 'Delete')
    await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false))
    expect(remove).toHaveBeenCalledWith('d-1')
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  })

  it.each([
    ['refuses', () => remove.mockRejectedValue(new Error('Permission denied: documents:delete'))],
    ['answers that it did not delete it', () => remove.mockResolvedValue({ success: false, deliverable_id: 'd-1', error: 'Deliverable not found' })],
  ])('stays open, and so does the panel, when the server %s', async (_how, answer) => {
    answer()
    press(askToDelete(), 'Delete')
    await waitFor(() => expect(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Delete' })).toBeEnabled())
    expect(remove).toHaveBeenCalledTimes(1)
    expect(onOpenChange).not.toHaveBeenCalled()
  })
})
