/**
 * PRD-291 §4.11 (US-308, D25) — the Processing page's two buttons read the documents again through the one read the
 * Knowledge Base page makes (the `onRefreshDocuments` prop), and neither throws.
 *
 * PRD-315 2.16, 3.7, 3.8 — it opens on the list its tab's count is about, says only what is so, counts and lists what
 * the server holds, and shows one card with Upload before the first document.
 *
 * PRD-315 4.12 — which list shows is a filter over them, not a second row of tabs under the page's.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'

import type { BackendDocument } from '../sections/types'

const start = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))
const toastError = vi.hoisted(() => vi.fn())
const view = vi.hoisted(() => ({ studio: true }))
/** What the server answers: its count of each status, the documents of each list, and the live queue. */
const server = vi.hoisted(() => ({
  statuses: {} as Record<string, number>,
  documents: [] as Array<{ id: number; filename: string; status: string }>,
  queue: null as Record<string, unknown> | null,
  hasMore: false,
  showMore: vi.fn(),
  refreshLists: vi.fn(),
  asked: [] as Array<{ team: string | null; statuses?: readonly string[]; pageSize: number; total?: number }>,
}))

// The tile the empty card draws is a theme's to replace; here it is the plain one.
vi.mock('@/components/theme-host/placement-slot', () => ({
  EMPTY_STATE_MASCOT_SLOT: 'empty-state.mascot@1', usePlacementBase: () => ({}), PlacementSlot: ({ fallback }: { fallback: ReactNode }) => fallback,
}))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
}))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('@/lib/logger', () => ({ logger: { error: vi.fn(), warn: vi.fn(), info: vi.fn(), debug: vi.fn() } }))
vi.mock('@/hooks/use-document-api', () => ({
  useProcessingQueue: () => ({ data: undefined }),
  useStartProcessing: () => start,
}))
vi.mock('@/hooks/use-document-lists', () => ({
  useDocumentTotals: () => ({
    data: { total: Object.values(server.statuses).reduce((sum, count) => sum + count, 0), chunks: 0, statuses: server.statuses },
    isLoading: false, error: null, refetch: vi.fn(),
  }),
  useDocumentPages: (query: { team: string | null; statuses?: readonly string[]; pageSize: number; total?: number }) => {
    server.asked.push(query)
    return {
      documents: server.documents.filter((document) => query.statuses?.includes(document.status)),
      loading: false, error: null, hasMore: server.hasMore, loadingMore: false, showMore: server.showMore, retry: vi.fn(),
    }
  },
  useRefreshDocumentLists: () => server.refreshLists,
}))
vi.mock('@/hooks/use-processing-queue-websocket', () => ({
  useProcessingQueueWebSocket: () => ({ queueStatus: server.queue, isConnected: true, lastUpdate: null, isLoading: false }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => view.studio }))
vi.mock('../processing/live-indicator', () => ({ LiveIndicator: () => null }))
vi.mock('../processing/processing-steps', () => ({ ProcessingSteps: () => null }))
vi.mock('../processing/live-progress-bar', () => ({ LiveProgressBar: ({ progress }: { progress: number }) => <div data-testid="progress">{progress}</div> }))

import { DocumentProcessing } from '../document-processing'

const WAITING_DOCUMENT = { id: 1, filename: 'report.pdf', file_type: 'pdf', file_size: 1048576, status: 'uploaded' }

type PageProps = Parameters<typeof DocumentProcessing>[0]

function renderPage(onRefreshDocuments?: () => Promise<unknown>, props: Partial<PageProps> = {}) {
  return render(
    <DocumentProcessing
      team={null} onDocumentSelect={vi.fn()} onRefreshDocuments={onRefreshDocuments} onOpenUpload={vi.fn()} canEdit {...props}
    />,
  )
}

/** The server holds these documents, and nothing else unless `statuses` says so. */
function serverHolds(documents: Array<BackendDocument & { status: string }>, statuses?: Record<string, number>) {
  const counted = documents.reduce<Record<string, number>>(
    (counts, { status }) => ({ ...counts, [status]: (counts[status] ?? 0) + 1 }), {},
  )
  Object.assign(server, { documents, statuses: statuses ?? counted })
}

const openList = (name: RegExp) => fireEvent.click(screen.getByRole('button', { name }))
const chosenList = () => screen.getByRole('button', { pressed: true }).textContent

/** A promise the case settles by hand, to look at the page while the call is in flight. */
function deferred() {
  let resolve: (value?: unknown) => void = () => undefined
  const promise = new Promise((done) => {
    resolve = done
  })
  return { promise, resolve }
}

beforeEach(() => {
  start.mutateAsync = vi.fn().mockResolvedValue(undefined)
  start.isLoading = false
  toastError.mockClear()
  view.studio = true
  Object.assign(server, { queue: null, hasMore: false, showMore: vi.fn(), refreshLists: vi.fn().mockResolvedValue(undefined), asked: [] })
  serverHolds([WAITING_DOCUMENT])
})
afterEach(cleanup)

describe('DocumentProcessing buttons', () => {
  it('Refresh reads the documents again', async () => {
    const refresh = vi.fn().mockResolvedValue(undefined)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    expect(refresh).toHaveBeenCalledTimes(1)
    expect(server.refreshLists).toHaveBeenCalledTimes(1)
  })

  it('Refresh is disabled and says so while the read is in flight, and cannot be pressed twice', async () => {
    const pending = deferred()
    const refresh = vi.fn().mockReturnValue(pending.promise)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    const busy = screen.getByRole('button', { name: /refreshing/i })
    expect(busy).toBeDisabled()
    fireEvent.click(busy)
    expect(refresh).toHaveBeenCalledTimes(1)
    await act(async () => {
      pending.resolve()
    })
    expect(screen.getByRole('button', { name: /^refresh$/i })).toBeEnabled()
  })

  it('Refresh throws nothing when no re-read is passed, and tells the person when the read fails', async () => {
    renderPage(undefined)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    cleanup()
    renderPage(vi.fn().mockRejectedValue(new Error('network')))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    expect(toastError).toHaveBeenCalledWith('Could not refresh the documents')
  })

  it('Start calls its API for that document, then reads the documents again', async () => {
    const order: string[] = []
    start.mutateAsync = vi.fn().mockImplementation(async () => {
      order.push('start')
    })
    const refresh = vi.fn().mockImplementation(async () => {
      order.push('refresh')
    })
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /start/i }))
    })
    // As text: given a number, the hook starts no document at all.
    expect(start.mutateAsync).toHaveBeenCalledWith('1')
    expect(order).toEqual(['start', 'refresh'])
  })

  it('a failed Start throws nothing and does not read again (the hook tells the person)', async () => {
    start.mutateAsync = vi.fn().mockRejectedValue(new Error('boom'))
    const refresh = vi.fn().mockResolvedValue(undefined)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /start/i }))
    })
    expect(start.mutateAsync).toHaveBeenCalledTimes(1)
    expect(refresh).not.toHaveBeenCalled()
  })

  it('Start is disabled while its call is in flight', () => {
    start.isLoading = true
    renderPage(vi.fn())
    expect(screen.getByRole('button', { name: /start/i })).toBeDisabled()
  })
})

describe('what the Processing tab opens on (PRD-315 2.16)', () => {
  const FAILED = { id: 7, filename: 'broken.pdf', status: 'failed', processed_date: '2026-02-25T16:02:28.672843' }

  it('opens on Failed when any document failed, with its reason and a Retry that runs that document', async () => {
    serverHolds([FAILED, WAITING_DOCUMENT], { failed: 12, uploaded: 1, processed: 1930 })
    server.queue = { processing: [], pending: [], failed: [{ document_id: 7, error: 'The file is password protected' }] }
    renderPage(vi.fn().mockResolvedValue(undefined))
    expect(chosenList()).toBe('Failed 12')
    expect(screen.getByRole('heading', { name: 'Failed Processing (12)' })).toBeInTheDocument()
    expect(screen.getByText('broken.pdf')).toBeInTheDocument()
    expect(screen.getByText('The file is password protected')).toBeInTheDocument()
    expect(screen.queryByText(/T16:02/)).toBeNull()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    })
    expect(start.mutateAsync).toHaveBeenCalledWith('7')
  })

  it.each([['Studio', true], ['Classic', false]] as const)('%s: the lists are a filter, one of them pressed, and draw no tabs', (_style, studio) => {
    view.studio = studio
    serverHolds([FAILED, WAITING_DOCUMENT])
    renderPage()
    const lists = within(screen.getByRole('group', { name: 'Documents by progress' })).getAllByRole('button')
    expect(lists.map((list) => list.textContent)).toEqual(['Processing Queue 1', 'Active Processing', 'Completed', 'Failed 1'])
    expect(screen.queryByRole('tab')).toBeNull()
    openList(/Processing Queue/)
    expect(chosenList()).toBe('Processing Queue 1')
    expect(screen.getByText('report.pdf')).toBeInTheDocument()
    expect(screen.queryByText('broken.pdf')).toBeNull()
  })

  it('stays on Failed when the last failure is retried, and says there are none', () => {
    serverHolds([FAILED])
    const { rerender } = renderPage()
    serverHolds([{ ...FAILED, status: 'processing' }])
    rerender(<DocumentProcessing team={null} onDocumentSelect={vi.fn()} onOpenUpload={vi.fn()} canEdit />)
    expect(chosenList()).toBe('Failed')
    expect(screen.getByText('No document has failed')).toBeInTheDocument()
  })

  it('with no failures, opens on what is being processed, then on what waits', () => {
    serverHolds([{ id: 2, filename: 'live.pdf', status: 'processing' }, WAITING_DOCUMENT])
    renderPage()
    expect(chosenList()).toBe('Active Processing 1')
    expect(screen.getByText('live.pdf')).toBeInTheDocument()
    cleanup()
    serverHolds([WAITING_DOCUMENT])
    renderPage()
    expect(chosenList()).toBe('Processing Queue 1')
  })

  it('an empty queue names what is still being processed or has failed, and never says all is done', () => {
    serverHolds([FAILED], { failed: 12, processing: 3 })
    renderPage()
    openList(/Processing Queue/)
    expect(screen.getByText('No document is waiting: 3 being processed now, 12 failed.')).toBeInTheDocument()
    cleanup()
    serverHolds([], { processed: 40 })
    renderPage()
    openList(/Processing Queue/)
    expect(screen.getByText('Every document has been processed.')).toBeInTheDocument()
  })

  it('draws no progress it was not told', () => {
    serverHolds([{ id: 2, filename: 'live.pdf', status: 'processing' }])
    renderPage()
    expect(screen.queryByTestId('progress')).toBeNull()
    cleanup()
    server.queue = { processing: [{ document_id: 2, filename: 'live.pdf', progress: 30, current_step: 'chunking' }], pending: [], failed: [] }
    renderPage()
    expect(screen.getByTestId('progress')).toHaveTextContent('30')
  })
})

describe('the figures over the lists (PRD-315 3.5, 6.10)', () => {
  /** The figures of the one line above the lists, in order. */
  const figures = () => within(screen.getByRole('list', { name: 'Processing figures' })).getAllByRole('listitem').map((item) => item.textContent)

  it('have a dash while the queue has not been read, never a zero', () => {
    renderPage()
    expect(figures()).toEqual(['— processed today', '0 being processed', '— average time', '— success rate'])
  })

  it('show a zero the queue did send', () => {
    server.queue = { processing: [], pending: [], failed: [], total_processed_today: 0, average_processing_time: 4, success_rate: 0 }
    renderPage()
    expect(figures()).toEqual(['0 processed today', '0 being processed', '4s average time', '0% success rate'])
  })

  it('say what was found besides text when the queue sends it', () => {
    server.queue = { processing: [], pending: [], failed: [], total_processed_today: 3, average_processing_time: 4, success_rate: 98, multimodal_items_extracted: 1204 }
    renderPage()
    expect(figures()).toContain('1,204 tables, images and formulas found')
  })
})

describe('the Completed list (PRD-315 3.8)', () => {
  const finished = Array.from({ length: 10 }, (_, index) => ({ id: index + 1, filename: `done-${index + 1}.pdf`, status: 'processed', chunk_count: 4 }))

  it('opens with ten, says how many there are, and asks the server for more', () => {
    serverHolds(finished, { processed: 1930, completed: 12 })
    server.hasMore = true
    renderPage(undefined, { team: 'sales' })
    expect(chosenList()).toBe('Completed 1,942')
    expect(server.asked[server.asked.length - 1]).toEqual({ team: 'sales', statuses: ['processed', 'completed'], pageSize: 10, total: 1942 })
    expect(screen.getByText('Showing 10 of 1,942')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(server.showMore).toHaveBeenCalledTimes(1)
  })

  it('opens a document from its card or from its name, once', () => {
    const open = vi.fn()
    serverHolds(finished)
    renderPage(undefined, { onDocumentSelect: open })
    fireEvent.click(screen.getByRole('button', { name: 'done-3.pdf' }))
    expect(open.mock.calls).toEqual([[3]])
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })
})

describe('before the first document (PRD-315 3.7)', () => {
  it('shows one card with the button that brings one, and no figures at zero', () => {
    const upload = vi.fn()
    serverHolds([])
    renderPage(undefined, { onOpenUpload: upload })
    expect(screen.getByText('No documents yet')).toBeInTheDocument()
    expect(screen.queryByRole('list', { name: 'Processing figures' })).toBeNull()
    expect(screen.queryByRole('group')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Upload documents' }))
    expect(upload).toHaveBeenCalledTimes(1)
  })

  it('a viewer cannot press it, and a team with none is not told the workspace is empty', () => {
    serverHolds([])
    renderPage(undefined, { canEdit: false, team: 'sales' })
    expect(screen.getByRole('button', { name: 'Upload documents' })).toBeDisabled()
    expect(screen.getByText('No documents for this team yet')).toBeInTheDocument()
  })
})
