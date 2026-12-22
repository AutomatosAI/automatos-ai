/**
 * PRD-315 2.32: the page of one Playbook run, in Studio and in Classic.
 * - one header: one title, one Back, and a line that promises nothing the page does not do;
 * - Back goes to the page you came from, or to the Command Center when the run was opened on its own;
 * - the viewer is no taller than the room left on one screen;
 * - a link that names no run says so.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const nav = vi.hoisted(() => ({ push: vi.fn(), back: vi.fn(), query: '' }))
const api = vi.hoisted(() => ({ getRecipeExecution: vi.fn(), cancelRecipeExecution: vi.fn() }))
const look = vi.hoisted(() => ({ studio: true }))
const toasts = vi.hoisted(() => ({ error: vi.fn() }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, back: nav.back }),
  usePathname: () => '/activity/execution',
  useSearchParams: () => new URLSearchParams(nav.query),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => look.studio }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: toasts.error }) }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/workflows/workflow-stream-viewer', () => ({ WorkflowStreamViewer: () => null }))
vi.mock('@/components/workflows/playbook-step-progress', () => ({ PlaybookStepProgress: () => <div>The steps</div> }))
vi.mock('@/components/workflows/playbook-suggestions-panel', () => ({ PlaybookSuggestionsPanel: () => null }))

import ExecutionPage from '@/app/activity/execution/page'

const RUN = { recipe_name: 'Weekly digest', status: 'running', step_results: [], current_step: 1, total_steps: 2 }

/** The browser's answer to "is there an earlier page?"; undefined leaves only its history to go by. */
function browserSays(canGoBack: boolean | undefined): void {
  Object.defineProperty(window, 'navigation', { configurable: true, value: canGoBack === undefined ? undefined : { canGoBack } })
}

beforeEach(() => {
  nav.query = 'id=exec-1&recipeId=weekly-digest-1'
  look.studio = true
  api.getRecipeExecution.mockResolvedValue(RUN)
  api.cancelRecipeExecution.mockResolvedValue({})
  browserSays(undefined)
  Element.prototype.scrollIntoView = vi.fn()
  // jsdom has no ResizeObserver; the log's Radix scroll area observes its viewport.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

describe.each([['Studio', true], ['Classic', false]])('the header of a Playbook run in %s', (_style, studio) => {
  beforeEach(() => { look.studio = studio })

  it('is one title and one Back, and offers no replay and no branch', async () => {
    const { container } = render(<ExecutionPage />)
    await waitFor(() => expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Weekly digest'))
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
    expect(screen.getAllByRole('button', { name: 'Back' })).toHaveLength(1)
    expect(container).not.toHaveTextContent(/replay|branch/i)
    expect(container).toHaveTextContent('The page updates by itself')
  })

  it('takes no more than the room left on one screen', async () => {
    render(<ExecutionPage />)
    const frame = await screen.findByTestId('execution-frame')
    expect(frame.className).toMatch(/h-\[calc\(100dvh-/)
    expect(frame.className).not.toMatch(/(^|\s)(min-)?h-screen(\s|$)/)
  })
})

describe('Back', () => {
  it('goes to the page you came from', async () => {
    browserSays(true)
    render(<ExecutionPage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.back).toHaveBeenCalledTimes(1)
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('goes to the Command Center when the run was opened on its own', async () => {
    browserSays(false)
    render(<ExecutionPage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.push).toHaveBeenCalledWith('/command-center')
    expect(nav.back).not.toHaveBeenCalled()
  })

  it.each([[1, 0], [3, 1]])('in a browser that cannot say, goes by its history (%i pages)', async (pages, backs) => {
    Object.defineProperty(window.history, 'length', { configurable: true, value: pages })
    render(<ExecutionPage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.back).toHaveBeenCalledTimes(backs)
    expect(nav.push).toHaveBeenCalledTimes(1 - backs)
  })
})

describe('Cancel', () => {
  it('cancels the run and says it is cancelled', async () => {
    render(<ExecutionPage />)
    await screen.findByRole('heading', { name: 'Weekly digest' })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByText('Cancelled')).toBeInTheDocument())
    expect(api.cancelRecipeExecution).toHaveBeenCalledWith('weekly-digest-1', 'exec-1')
  })

  it('says so when the run could not be cancelled', async () => {
    api.cancelRecipeExecution.mockRejectedValue(new Error('busy'))
    render(<ExecutionPage />)
    await screen.findByRole('heading', { name: 'Weekly digest' })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('The run could not be cancelled. Try again.'))
    expect(screen.queryByText('Cancelled')).toBeNull()
  })
})

describe('a link that does not name a run', () => {
  it.each(['', 'id=exec-1', 'recipeId=weekly-digest-1'])('says so, with a way back (address "%s")', (query) => {
    nav.query = query
    browserSays(false)
    render(<ExecutionPage />)
    expect(screen.getByText('This link does not name a Playbook run')).toBeInTheDocument()
    expect(api.getRecipeExecution).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(nav.push).toHaveBeenCalledWith('/command-center')
  })
})
