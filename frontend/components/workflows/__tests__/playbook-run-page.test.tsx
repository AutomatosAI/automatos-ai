/**
 * PRD-315 2.32: the page of one Playbook run, in Studio and in Classic.
 * - one header: one title, one Back, and a line that promises nothing the page does not do;
 * - Back goes to the page you came from, or to the Command Center when the run was opened on its own;
 * - the viewer is no taller than the room left on one screen;
 * - a link that names no run says so;
 * - the run is read again until it finishes, not while the tab is hidden; a run that is not there says so and is not
 *   asked for again, and one that cannot be read says so and is asked for less often.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider, focusManager } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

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
vi.mock('@/components/workflows/playbook-step-progress', () => ({ PlaybookStepProgress: () => <div>The steps</div> }))

import ExecutionPage from '@/app/activity/execution/page'

const RUN = { recipe_name: 'Weekly digest', status: 'running', step_results: [], current_step: 1, total_steps: 2 }

/** An API error as the client throws one, with the answer's status. */
const refusal = (status: number) => Object.assign(new Error(`HTTP ${status}`), { status })

function openPage() {
  const client = new QueryClient({ logger: { log: () => undefined, warn: () => undefined, error: () => undefined } })
  return render(<QueryClientProvider client={client}><ExecutionPage /></QueryClientProvider>)
}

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
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe.each([['Studio', true], ['Classic', false]])('the header of a Playbook run in %s', (_style, studio) => {
  beforeEach(() => { look.studio = studio })

  it('is one title and one Back, and offers no replay and no branch', async () => {
    const { container } = openPage()
    await waitFor(() => expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Weekly digest'))
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
    expect(screen.getAllByRole('button', { name: 'Back' })).toHaveLength(1)
    expect(container).not.toHaveTextContent(/replay|branch/i)
    expect(container).toHaveTextContent('The page updates by itself')
  })

  it('takes no more than the room left on one screen', async () => {
    openPage()
    const frame = await screen.findByTestId('execution-frame')
    expect(frame.className).toMatch(/h-\[calc\(100dvh-/)
    expect(frame.className).not.toMatch(/(^|\s)(min-)?h-screen(\s|$)/)
  })
})

describe('Back', () => {
  it('goes to the page you came from', async () => {
    browserSays(true)
    openPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.back).toHaveBeenCalledTimes(1)
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('goes to the Command Center when the run was opened on its own', async () => {
    browserSays(false)
    openPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.push).toHaveBeenCalledWith('/command-center')
    expect(nav.back).not.toHaveBeenCalled()
  })

  it.each([[1, 0], [3, 1]])('in a browser that cannot say, goes by its history (%i pages)', async (pages, backs) => {
    Object.defineProperty(window.history, 'length', { configurable: true, value: pages })
    openPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))
    expect(nav.back).toHaveBeenCalledTimes(backs)
    expect(nav.push).toHaveBeenCalledTimes(1 - backs)
  })
})

describe('Cancel', () => {
  it('cancels the run and says it is cancelled', async () => {
    api.cancelRecipeExecution.mockImplementation(async () => {
      api.getRecipeExecution.mockResolvedValue({ ...RUN, status: 'cancelled' })
      return { status: 'cancelled' }
    })
    openPage()
    await screen.findByRole('heading', { name: 'Weekly digest' })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByText('Cancelled')).toBeInTheDocument())
    expect(api.cancelRecipeExecution).toHaveBeenCalledWith('weekly-digest-1', 'exec-1')
  })

  it('shows how the run really ended when it had finished just before', async () => {
    api.cancelRecipeExecution.mockImplementation(async () => {
      api.getRecipeExecution.mockResolvedValue({ ...RUN, status: 'completed', output_data: { final_output: 'The digest' } })
      return { status: 'completed' }
    })
    openPage()
    await screen.findByRole('heading', { name: 'Weekly digest' })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByText('The digest')).toBeInTheDocument()
    expect(screen.queryByText('Cancelled')).toBeNull()
  })

  it('says so when the run could not be cancelled', async () => {
    api.cancelRecipeExecution.mockRejectedValue(new Error('busy'))
    openPage()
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
    openPage()
    expect(screen.getByText('This link does not name a Playbook run')).toBeInTheDocument()
    expect(api.getRecipeExecution).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(nav.push).toHaveBeenCalledWith('/command-center')
  })
})

describe('reading the run', () => {
  const NOT_READ = 'This run cannot be read right now. The page keeps trying.'
  /** Lets this much time pass, and every read that falls in it answer. */
  const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })

  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => {
    focusManager.setFocused(undefined)
    vi.useRealTimers()
  })

  it('asks again every few seconds while it is going, and stops when it has finished', async () => {
    openPage()
    await pass(10)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(1)
    await pass(3_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(2)
    api.getRecipeExecution.mockResolvedValue({ ...RUN, status: 'completed', output_data: { final_output: 'The digest' } })
    await pass(3_100)
    expect(screen.getByText('The digest')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull()
    await pass(30_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(3)
  })

  it('keeps asking about a run in a state the page has no word for', async () => {
    api.getRecipeExecution.mockResolvedValue({ ...RUN, status: 'waiting' })
    openPage()
    await pass(3_100)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(2)
  })

  it('asks nothing while the tab is hidden, and at once when the person comes back', async () => {
    openPage()
    await pass(10)
    act(() => focusManager.setFocused(false))
    await pass(60_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(1)
    act(() => focusManager.setFocused(true))
    await pass(10)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(2)
  })

  it.each([404, 403])('says a run that is not there could not be found, and does not ask again (%i)', async (status) => {
    browserSays(false)
    api.getRecipeExecution.mockRejectedValue(refusal(status))
    openPage()
    await pass(10)
    expect(screen.getByText('This run could not be found')).toBeInTheDocument()
    expect(screen.queryByText('Running the steps...')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull()
    await pass(60_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(nav.push).toHaveBeenCalledWith('/command-center')
  })

  it('says so after three failed reads, asks less often, and recovers', async () => {
    api.getRecipeExecution.mockRejectedValue(refusal(500))
    openPage()
    await pass(3_100)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(2)
    expect(screen.queryByText(NOT_READ)).toBeNull()
    await pass(3_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(3)
    expect(screen.getByText(NOT_READ)).toBeInTheDocument()
    expect(screen.queryByText('Running the steps...')).toBeNull()
    await pass(12_000)
    expect(api.getRecipeExecution).toHaveBeenCalledTimes(3)
    api.getRecipeExecution.mockResolvedValue(RUN)
    await pass(3_100)
    expect(screen.queryByText(NOT_READ)).toBeNull()
    expect(screen.getByRole('heading', { name: 'Weekly digest' })).toBeInTheDocument()
  })

  it('keeps what it has read on screen while later reads fail', async () => {
    openPage()
    await pass(10)
    api.getRecipeExecution.mockRejectedValue(refusal(503))
    await pass(9_500)
    expect(screen.getByText(NOT_READ)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Weekly digest' })).toBeInTheDocument()
    expect(screen.getByText('Step 1 of 2')).toBeInTheDocument()
  })
})
