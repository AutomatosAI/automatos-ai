/**
 * PRD-288 §11.4 — a `RecordList` on a described page: what it asks `GET /records/{type}` for (its sort, its
 * where, the filters set, the record the address names for `of`, the cursor of the page it is on) and what
 * it draws (a table headed by the fields' labels, the title first; a row that links to its record; a link to
 * the `create` page; an empty state). Changing a filter goes back to the first page.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModulePage: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  listModuleRecords: vi.fn(),
  countModuleRecords: vi.fn(),
  getModuleRecord: vi.fn(),
  createModuleRecord: vi.fn(),
  changeModuleRecord: vi.fn(),
  runModuleRecordAction: vi.fn(),
}))
// One object for every render of a test; each test sets the address before it renders.
const navigation = vi.hoisted(() => ({
  router: { replace: vi.fn(), push: vi.fn() },
  search: new URLSearchParams(''),
}))
const workspace = vi.hoisted(() => ({ value: { workspace: { id: 'ws-1', name: 'Acme', role: 'member' } } }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace.value }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: toasts }))
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('next/navigation')>()),
  usePathname: () => '/m/automatos/example/incidents',
  useRouter: () => navigation.router,
  useSearchParams: () => navigation.search,
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
// The page is drawn by the A2UI renderer in the browser only (PRD-300 US-221): hand over the live surface at once.
vi.mock('next/dynamic', async () => {
  const live = await import('../live-module-surface')
  return { default: () => live.LiveModuleSurface }
})
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))

import { refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
import { QueryClientProvider } from '@tanstack/react-query'

import { DescribedPage } from '@/components/described-pages/described-page'
import { MODULE_ID } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

/** The address names `recordId`, or no record. */
function address(recordId: string | null) {
  navigation.search = new URLSearchParams(recordId === null ? '' : `record=${recordId}`)
}

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  for (const mock of [...Object.values(navigation.router), ...Object.values(toasts)]) mock.mockReset()
  address(null)
})
import { CANNOT_READ_TYPE, NEXT_PAGE, NO_RECORDS, OPEN_A_RECORD_FIRST, PREVIOUS_PAGE } from '@/lib/described-pages/labels'
import type { ComponentOf } from '@/lib/described-pages/types'
import {
  INCIDENT_ONE,
  INCIDENT_TWO,
  RECORD_ONE,
  RECORD_TWO,
  DESCRIBED_PAGES,
  documentOf,
  moduleRecord,
  recordsWith,
  rowWithDescribedPages,
} from '@/lib/described-pages/__tests__/page-fixtures'

const LIST: ComponentOf<'RecordList'> = {
  id: 'open',
  component: 'RecordList',
  type: 'incident',
  columns: ['summary', 'severity', 'status'],
  filters: ['severity', 'urgent'],
  where: { status: 'open' },
  sort: { by: 'opened_on', order: 'desc' },
  open: 'incident',
  create: 'new-incident',
}
const FIRST_QUERY = { limit: 25, sort: 'opened_on', order: 'desc', where: { status: 'open' } }
const RECORD_THREE = '0b6c6f2e-1d2a-4c3b-9f10-00000000a003'
const INCIDENT_THREE = moduleRecord(RECORD_THREE, { summary: 'Printer jam', severity: 'medium', status: 'open' })

/** Three pages: the first, then `c-2`, then `c-3`, one record each. */
function servePages() {
  api.listModuleRecords.mockImplementation((_module: string, _type: string, query: { cursor?: string }) => {
    if (query.cursor === 'c-2') return Promise.resolve({ records: [INCIDENT_TWO], next_cursor: 'c-3' })
    if (query.cursor === 'c-3') return Promise.resolve({ records: [INCIDENT_THREE], next_cursor: null })
    return Promise.resolve({ records: [INCIDENT_ONE], next_cursor: 'c-2' })
  })
}

describe('what a list asks for and draws', () => {
  it('asks for the first page in its sort with its where, and draws the title first, then its columns', async () => {
    api.listModuleRecords.mockResolvedValue({ records: [INCIDENT_ONE, INCIDENT_TWO], next_cursor: null })
    renderDescribed(api, documentOf(LIST))

    const row = await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    expect(api.listModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', FIRST_QUERY)
    expect(screen.getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual(['Summary', 'Severity', 'Status'])
    expect(within(row).getByRole('link', { name: 'Disk full' })).toHaveAttribute('href', `/m/automatos/example/incident?record=${RECORD_ONE}`)
    expect(within(row).getAllByRole('cell').map((cell) => cell.textContent)).toEqual(['Disk full', 'high', 'open'])
    expect(screen.getByTestId(`dp-row-${RECORD_TWO}`)).toHaveTextContent('Slow login')
    expect(screen.getByRole('link', { name: 'New Incident' })).toHaveAttribute('href', '/m/automatos/example/incidents/new')
    expect(screen.queryByRole('button', { name: NEXT_PAGE })).toBeNull()
  })

  it('navigates to the record detail page when clicking a row, while ignoring link and modifier clicks', async () => {
    api.listModuleRecords.mockResolvedValue({ records: [INCIDENT_ONE, INCIDENT_TWO], next_cursor: null })
    renderDescribed(api, documentOf(LIST))

    const row = await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    expect(row).toHaveClass('cursor-pointer')
    // Clicking a non-link cell navigates via router.push.
    fireEvent.click(within(row).getByText('high'))
    expect(navigation.router.push).toHaveBeenCalledWith(`/m/automatos/example/incident?record=${RECORD_ONE}`)

    // Modifier clicks and direct clicks on the title link are left to the browser/link.
    navigation.router.push.mockClear()
    fireEvent.click(within(row).getByText('high'), { metaKey: true })
    fireEvent.click(within(row).getByRole('link', { name: 'Disk full' }))
    expect(navigation.router.push).not.toHaveBeenCalled()
  })

  it('resolves record-type columns in a list table to their title and link without hijacking link clicks', async () => {
    const NOTE_ID = '0b6c6f2e-1d2a-4c3b-9f10-00000000b010'
    const NOTE_LIST: ComponentOf<'RecordList'> = {
      id: 'notes',
      component: 'RecordList',
      type: 'note',
      columns: ['text', 'incident'],
      open: 'incident',
    }
    api.listModuleRecords.mockResolvedValue({
      records: [moduleRecord(NOTE_ID, { text: 'Investigating', incident: RECORD_ONE }, { type: 'note' })],
      next_cursor: null,
    })
    api.getModuleRecord.mockResolvedValue(INCIDENT_ONE)
    renderDescribed(api, documentOf(NOTE_LIST))

    const row = await screen.findByTestId(`dp-row-${NOTE_ID}`)
    const refLink = await within(row).findByRole('link', { name: 'Disk full' })
    expect(refLink).toHaveAttribute('href', `/m/automatos/example/incident?record=${RECORD_ONE}`)
    fireEvent.click(refLink)
    expect(navigation.router.push).not.toHaveBeenCalled()
  })

  it('offers a choice filter’s choices and a boolean filter’s yes and no, each after Any', async () => {
    api.listModuleRecords.mockResolvedValue({ records: [INCIDENT_ONE], next_cursor: null })
    renderDescribed(api, documentOf(LIST))

    await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    const options = (label: string) =>
      Array.from((screen.getByLabelText(label) as HTMLSelectElement).options).map((option) => [option.value, option.text])
    expect(options('Severity')).toEqual([['', 'Any'], ['low', 'low'], ['medium', 'medium'], ['high', 'high']])
    expect(options('Urgent')).toEqual([['', 'Any'], ['true', 'Yes'], ['false', 'No']])
  })

  it('shows the empty state for a list with no records, and no create link for a caller who cannot change the type', async () => {
    api.listModuleRecords.mockResolvedValue({ records: [], next_cursor: null })
    renderDescribed(api, documentOf(LIST), { records: recordsWith({}, { can_change: false }) })

    expect(await screen.findByText(NO_RECORDS)).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'New Incident' })).toBeNull()
  })

  it('shows the server’s sentence when the records cannot be read', async () => {
    api.listModuleRecords.mockRejectedValue(refusal(403, 'Your role cannot see these incidents.'))
    renderDescribed(api, documentOf(LIST))

    expect(await screen.findByText('Your role cannot see these incidents.')).toBeInTheDocument()
  })

  it('says so, and asks nothing, for a type the caller may not read', async () => {
    renderDescribed(api, documentOf(LIST), { records: recordsWith({}, { can_read: false }) })

    expect(await screen.findByText(CANNOT_READ_TYPE)).toBeInTheDocument()
    expect(api.listModuleRecords).not.toHaveBeenCalled()
  })
})

describe('the pager and the filters', () => {
  it('follows next_cursor with Next, and comes back with Back', async () => {
    servePages()
    renderDescribed(api, documentOf(LIST))

    await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    expect(screen.getByRole('button', { name: PREVIOUS_PAGE })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: NEXT_PAGE }))
    expect(await screen.findByTestId(`dp-row-${RECORD_TWO}`)).toBeInTheDocument()
    expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'incident', { ...FIRST_QUERY, cursor: 'c-2' })

    fireEvent.click(screen.getByRole('button', { name: NEXT_PAGE }))
    expect(await screen.findByTestId(`dp-row-${RECORD_THREE}`)).toBeInTheDocument()
    expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'incident', { ...FIRST_QUERY, cursor: 'c-3' })
    expect(screen.getByRole('button', { name: NEXT_PAGE })).toBeDisabled()

    fireEvent.click(screen.getByRole('button', { name: PREVIOUS_PAGE }))
    expect(await screen.findByTestId(`dp-row-${RECORD_TWO}`)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: PREVIOUS_PAGE }))
    expect(await screen.findByTestId(`dp-row-${RECORD_ONE}`)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: PREVIOUS_PAGE })).toBeDisabled()
  })

  it('goes back to the first page when a filter changes, and asks with the filters set', async () => {
    servePages()
    renderDescribed(api, documentOf(LIST))

    await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    fireEvent.click(screen.getByRole('button', { name: NEXT_PAGE }))
    await screen.findByTestId(`dp-row-${RECORD_TWO}`)

    fireEvent.change(screen.getByLabelText('Severity'), { target: { value: 'high' } })
    await waitFor(() =>
      expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'incident', {
        ...FIRST_QUERY, where: { status: 'open', severity: 'high' },
      }),
    )
    fireEvent.change(screen.getByLabelText('Urgent'), { target: { value: 'false' } })
    await waitFor(() =>
      expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'incident', {
        ...FIRST_QUERY, where: { status: 'open', severity: 'high', urgent: false },
      }),
    )
    expect(await screen.findByTestId(`dp-row-${RECORD_ONE}`)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: PREVIOUS_PAGE })).toBeDisabled()
  })
})

describe('a list of what belongs to the record the address names', () => {
  const NOTES: ComponentOf<'RecordList'> = { id: 'notes', component: 'RecordList', type: 'note', columns: ['text'], of: 'incident' }

  it('asks for the records whose field is that record', async () => {
    address(RECORD_ONE)
    api.listModuleRecords.mockResolvedValue({ records: [], next_cursor: null })
    renderDescribed(api, documentOf(NOTES), { pageId: 'incident' })

    await screen.findByText(NO_RECORDS)
    expect(api.listModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'note', { limit: 25, where: { incident: RECORD_ONE } })
  })

  it('starts again from the first page when the address names another record', async () => {
    address(RECORD_ONE)
    api.listModuleRecords.mockImplementation((_module: string, _type: string, query: { cursor?: string }) =>
      Promise.resolve({ records: [INCIDENT_ONE], next_cursor: query.cursor === undefined ? 'c-2' : null }),
    )
    const view = renderDescribed(api, documentOf(NOTES), { pageId: 'incident' })

    await screen.findByTestId(`dp-row-${RECORD_ONE}`)
    fireEvent.click(screen.getByRole('button', { name: NEXT_PAGE }))
    await waitFor(() =>
      expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'note', { limit: 25, where: { incident: RECORD_ONE }, cursor: 'c-2' }),
    )

    address(RECORD_TWO)
    view.rerender(
      <QueryClientProvider client={view.client}>
        <DescribedPage row={rowWithDescribedPages()} page={DESCRIBED_PAGES[1]} />
      </QueryClientProvider>,
    )
    await waitFor(() =>
      expect(api.listModuleRecords).toHaveBeenLastCalledWith(MODULE_ID, 'note', { limit: 25, where: { incident: RECORD_TWO } }),
    )
  })

  it('asks nothing, and says so, while the address names no record', async () => {
    renderDescribed(api, documentOf(NOTES), { pageId: 'incident' })

    expect(await screen.findByText(OPEN_A_RECORD_FIRST)).toBeInTheDocument()
    expect(api.listModuleRecords).not.toHaveBeenCalled()
  })
})
