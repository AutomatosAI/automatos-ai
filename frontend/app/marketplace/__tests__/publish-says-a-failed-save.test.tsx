/**
 * The publish wizard saves and submits through the shared API client, says when that failed, and stays on the step
 * whose save failed. Opened with `?edit=<id>`, it edits that widget and creates no second draft. A published widget
 * changes for everyone when it is saved, so it is saved once, at the end.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn() }))
const nav = vi.hoisted(() => ({ search: '' }))
const toastError = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
}))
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
  nav.search = ''
  api.get.mockReset()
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

describe('the publish wizard opened with ?edit=<id>', () => {
  const STORED = {
    id: 'w-7', name: 'my-widget', display_name: 'My Widget', description: 'It helps.', categories: ['analytics'],
    readme: 'How it works', min_plan: null, screenshots: null,
  }

  function open() {
    nav.search = 'edit=w-7'
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><PublishWizardPage /></QueryClientProvider>)
  }

  it('fills the form with the widget, keeps its name, and saves to that widget', async () => {
    api.get.mockResolvedValue(STORED)
    open()
    expect(await screen.findByLabelText(/Display Name/)).toHaveValue('My Widget')
    expect(screen.getByLabelText(/Widget Name/)).toBeDisabled()
    expect(api.get).toHaveBeenCalledWith(`${WIDGETS}/w-7`)
    fireEvent.change(screen.getByLabelText(/Display Name/), { target: { value: 'My Better Widget' } })
    press('Next')
    await onStep('Technical')
    expect(api.put).toHaveBeenCalledWith(`${WIDGETS}/w-7`, expect.objectContaining({
      display_name: 'My Better Widget', readme: 'How it works', min_plan: '', screenshots: [],
    }))
    expect(api.post).not.toHaveBeenCalled()
  })

  /** The published widget, renamed and taken to the last step. */
  async function changePublished() {
    api.get.mockResolvedValue({ ...STORED, status: 'published' })
    open()
    fireEvent.change(await screen.findByLabelText(/Display Name/), { target: { value: 'My Better Widget' } })
    for (const next of ['Technical', 'Media', 'Pricing', 'Review']) {
      press('Next')
      await onStep(next)
    }
  }

  it('saves a published widget once, at the end, and sends it to no review', async () => {
    await changePublished()
    expect(api.put).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /Submit for Review|Save Draft/ })).toBeNull()
    press('Save changes')
    expect(await screen.findByText('Changes saved')).toBeInTheDocument()
    expect(api.put.mock.calls).toEqual([[`${WIDGETS}/w-7`, expect.objectContaining({ display_name: 'My Better Widget' })]])
    expect(api.post).not.toHaveBeenCalled()
  })

  it('says the changes to a published widget were not saved, and keeps them on screen', async () => {
    await changePublished()
    api.put.mockRejectedValue(new Error('network'))
    press('Save changes')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The changes were not saved', { description: 'network' }))
    expect(screen.queryByText('Changes saved')).toBeNull()
    expect(screen.getByText('My Better Widget')).toBeInTheDocument()
  })

  it.each([['review', /being reviewed/], ['suspended', /is suspended/]])('opens no form for a widget in "%s", and says why', async (status, why) => {
    api.get.mockResolvedValue({ ...STORED, status })
    open()
    expect(await screen.findByText(why)).toBeInTheDocument()
    expect(screen.queryByLabelText(/Display Name/)).toBeNull()
  })

  it('says a widget could not be loaded, and reads it again when asked', async () => {
    api.get.mockRejectedValueOnce(new Error('Widget not found')).mockResolvedValue(STORED)
    open()
    expect(await screen.findByText('Widget not found')).toBeInTheDocument()
    expect(screen.queryByLabelText(/Display Name/)).toBeNull()
    press('Try again')
    expect(await screen.findByLabelText(/Display Name/)).toHaveValue('My Widget')
  })
})
