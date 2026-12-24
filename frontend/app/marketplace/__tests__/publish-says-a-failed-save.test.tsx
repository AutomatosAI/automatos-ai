/**
 * The publish wizard saves and submits through the shared API client, says when that failed, and stays on the step
 * whose save failed.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ post: vi.fn(), put: vi.fn() }))
const toastError = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('@/components/shared/page-header', () => ({ PageHeader: () => null }))

import PublishWizardPage from '../publish/page'

const WIDGETS = '/api/widget-marketplace/widgets'
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
const onStep = (name: string) => screen.findByRole('heading', { name })

/** The first step, filled in. */
function start() {
  render(<PublishWizardPage />)
  fireEvent.change(screen.getByLabelText(/Widget Name/), { target: { value: 'my-widget' } })
  fireEvent.change(screen.getByLabelText(/Display Name/), { target: { value: 'My Widget' } })
  fireEvent.change(screen.getByLabelText(/Description/), { target: { value: 'It helps.' } })
  press('analytics')
}

beforeEach(() => {
  api.post.mockReset().mockResolvedValue({ id: 'w-1' })
  api.put.mockReset().mockResolvedValue({})
  toastError.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the publish wizard', () => {
  it('creates the draft with its first version, updates it, and submits it', async () => {
    start()
    press('Next')
    await onStep('Technical')
    expect(api.post).toHaveBeenCalledWith(WIDGETS, expect.objectContaining({ name: 'my-widget', version: '1.0.0' }))
    for (const next of ['Media', 'Pricing', 'Review']) {
      press('Next')
      await onStep(next)
    }
    expect(api.put).toHaveBeenCalledWith(`${WIDGETS}/w-1`, expect.objectContaining({ display_name: 'My Widget' }))
    press('Submit for Review')
    expect(await screen.findByText('Widget Submitted for Review')).toBeInTheDocument()
    expect(api.post).toHaveBeenLastCalledWith(`${WIDGETS}/w-1/submit`)
    expect(toastError).not.toHaveBeenCalled()
  })

  it('says a draft was not created, and stays on the first step', async () => {
    api.post.mockRejectedValue(new Error('A widget with this name already exists'))
    start()
    press('Next')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The draft was not saved', { description: 'A widget with this name already exists' }))
    expect(screen.getByRole('heading', { name: 'Basic Info' })).toBeInTheDocument()
  })

  it('says a draft was not updated, and does not go on', async () => {
    start()
    press('Next')
    await onStep('Technical')
    api.put.mockRejectedValue(new Error('network'))
    press('Next')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The draft was not saved', { description: 'network' }))
    expect(screen.getByRole('heading', { name: 'Technical' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Media' })).toBeNull()
  })

  it('says a widget was not submitted', async () => {
    start()
    for (const next of ['Technical', 'Media', 'Pricing', 'Review']) {
      press('Next')
      await onStep(next)
    }
    api.post.mockRejectedValue(new Error('network'))
    press('Submit for Review')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The widget was not submitted for review', { description: 'network' }))
    expect(screen.queryByText('Widget Submitted for Review')).toBeNull()
  })
})
