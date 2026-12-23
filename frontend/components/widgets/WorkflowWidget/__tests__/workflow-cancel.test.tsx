/** PRD-315 8.5: Cancel asks in the page, by the workflow's name. A refusal is said and keeps the question open. */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError, info: vi.fn() } }))

import { WorkflowWidget } from '../index'
import type { WorkflowWidgetData } from '../../types'

const DATA: WorkflowWidgetData = { workflowId: 'w-1', workflowName: 'Weekly report', status: 'running', steps: [] }

function draw(onAction: () => Promise<void>) {
  render(
    <WorkflowWidget id="widget-1" title="Weekly report" data={DATA} onAction={onAction}
      metadata={{ source: { type: 'user', name: 'Sales' }, createdAt: new Date(0) }} />,
  )
  fireEvent.click(screen.getByRole('button', { name: 'Cancel workflow' }))
}

const question = () => screen.findByRole('alertdialog')
const answer = async (name: string) => fireEvent.click(within(await question()).getByRole('button', { name }))

beforeEach(() => {
  toastError.mockReset()
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  // jsdom has no ResizeObserver; the list's Radix scroll area observes its viewport.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

describe('Cancel on a workflow', () => {
  it('names the workflow and cancels it once the question is answered', async () => {
    const onAction = vi.fn(async () => undefined)
    draw(onAction)
    expect(await question()).toHaveTextContent('Cancel Weekly report?')
    expect(await question()).toHaveTextContent('cannot be undone')
    expect(onAction).not.toHaveBeenCalled()

    await answer('Cancel workflow')
    await waitFor(() => expect(onAction).toHaveBeenCalledWith(expect.objectContaining({ id: 'workflow-cancel' })))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('keeps it running on Keep it', async () => {
    const onAction = vi.fn(async () => undefined)
    draw(onAction)
    await answer('Keep it')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(onAction).not.toHaveBeenCalled()
  })

  it('says it was not cancelled, and keeps the question open', async () => {
    draw(vi.fn(async () => { throw new Error('refused') }))
    await answer('Cancel workflow')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The workflow was not cancelled', { description: 'Try again in a moment.' }))
    expect(await question()).toBeInTheDocument()
  })
})
