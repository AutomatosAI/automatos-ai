/**
 * PRD-288 §11.4: the other catalogue components on a described page: `Tiles` (one count per tile, a dash
 * when a count cannot be read, never a made-up 0), `Record` (labelled values; a sensitive value left out
 * says so), `Timeline` (newest first by its `at` field, for the record the address names), `Button` (a
 * link that keeps the record, or an action that asks first and then runs), and the layout components.
 *
 * Since PRD-300 Wave 2 (US-221) each is drawn from the page's A2UI message by the renderer (the live surface is
 * handed over at once by the `next/dynamic` mock), and a Button raises its event for the page's host to act on.
 */
import type { MouseEventHandler, ReactNode } from 'react'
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
  default: ({ href, children, onClick }: { href: string; children: ReactNode; onClick?: MouseEventHandler<HTMLAnchorElement> }) => (
    <a href={href} onClick={onClick}>{children}</a>
  ),
}))
vi.mock('next/dynamic', async () => {
  const live = await import('../live-module-surface')
  return { default: () => live.LiveModuleSurface }
})
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))

import { refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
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
import { TARGET_ON_TILE, perCent, shareLine } from '@/lib/dashboards/labels'
import { ACTION_NEEDS_RECORD, HIDDEN_FROM_YOU, NO_RECORD_IN_ADDRESS } from '@/lib/described-pages/labels'
import type { PageComponent as MessagePart } from '@/lib/dashboards/types'
import type { ComponentOf } from '@/lib/described-pages/types'
import {
  EXAMPLE_DOCUMENT,
  INCIDENT_ONE,
  RECORDS,
  RECORD_ONE,
  documentOf,
  messageOf,
  moduleRecord,
  recordsWith,
} from '@/lib/described-pages/__tests__/page-fixtures'

const EXAMPLE = EXAMPLE_DOCUMENT
const CLOSE: ComponentOf<'Button'> = {
  id: 'close',
  component: 'Button',
  label: 'Close incident',
  action: { event: { name: 'record_action', context: { action: 'close' } } },
}

describe('Tiles', () => {
  it('asks one count per tile with its where, and shows a dash for a count that cannot be read', async () => {
    api.countModuleRecords.mockImplementation((_module: string, _type: string, where?: object) =>
      where === undefined ? Promise.reject(refusal(500, 'The count failed.')) : Promise.resolve(2),
    )
    api.listModuleRecords.mockResolvedValue({ records: [], next_cursor: null })
    renderDescribed(api, EXAMPLE)

    await waitFor(() => expect(screen.getByTestId('dp-tile-counts-0')).toHaveTextContent(/^2 Open$/))
    await waitFor(() => expect(screen.getByTestId('dp-tile-counts-1')).toHaveTextContent(/^— All$/))
    expect(api.countModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', { status: 'open' })
    expect(api.countModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', undefined)
  })

  it('shows a dash, and asks nothing, for a type the caller may not read', async () => {
    const tiles: ComponentOf<'Tiles'> = { id: 'counts', component: 'Tiles', tiles: [{ label: 'All', type: 'incident' }] }
    renderDescribed(api, documentOf(tiles), { records: recordsWith({}, { can_read: false }) })

    await waitFor(() => expect(screen.getByTestId('dp-tile-counts-0')).toHaveTextContent(/^— All$/))
    expect(api.countModuleRecords).not.toHaveBeenCalled()
  })
})

describe('Record', () => {
  const RECORD: ComponentOf<'Record'> = { id: 'one', component: 'Record', type: 'incident', fields: ['summary', 'severity', 'reporter'] }

  it('shows the named record’s fields as labelled values, a withheld one as hidden', async () => {
    address(RECORD_ONE)
    api.getModuleRecord.mockResolvedValue({ ...INCIDENT_ONE, withheld: ['reporter'] })
    renderDescribed(api, documentOf(RECORD), { pageId: 'incident' })

    await waitFor(() => expect(screen.getByTestId('dp-one')).toHaveTextContent('Disk full'))
    expect(api.getModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE)
    const shown = within(screen.getByTestId('dp-one'))
    expect(shown.getAllByRole('term').map((term) => term.textContent)).toEqual(['Summary', 'Severity', 'Reporter'])
    expect(shown.getAllByRole('definition').map((value) => value.textContent)).toEqual(['Disk full', 'high', HIDDEN_FROM_YOU])
  })

  it('says so, and asks nothing, when the address names no record (or names one that is not a UUID)', async () => {
    navigation.search = new URLSearchParams('record=..')
    renderDescribed(api, documentOf(RECORD), { pageId: 'incident' })

    expect(await screen.findByText(NO_RECORD_IN_ADDRESS)).toBeInTheDocument()
    expect(api.getModuleRecord).not.toHaveBeenCalled()
  })

  it('resolves a record-type field to the referenced record’s title and links to its detail page', async () => {
    const NOTE_ID = '0b6c6f2e-1d2a-4c3b-9f10-00000000b001'
    const NOTE_VIEW: ComponentOf<'Record'> = { id: 'one', component: 'Record', type: 'note', fields: ['text', 'incident'] }
    const noteRecord = moduleRecord(NOTE_ID, { text: 'Escalated', incident: RECORD_ONE }, { type: 'note' })
    address(NOTE_ID)
    api.getModuleRecord.mockImplementation((_module: string, type: string, id: string) => {
      if (type === 'note' && id === NOTE_ID) return Promise.resolve(noteRecord)
      if (type === 'incident' && id === RECORD_ONE) return Promise.resolve(INCIDENT_ONE)
      return Promise.reject(refusal(404, 'Not found.'))
    })
    renderDescribed(api, documentOf(NOTE_VIEW), { pageId: 'incident' })

    const link = await screen.findByRole('link', { name: 'Disk full' })
    expect(link).toHaveAttribute('href', `/m/automatos/example/incident?record=${RECORD_ONE}`)
    expect(api.getModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE)
  })

  it('falls back to the raw ID when a record-type reference cannot be resolved or read', async () => {
    const NOTE_ID = '0b6c6f2e-1d2a-4c3b-9f10-00000000b002'
    const NOTE_VIEW: ComponentOf<'Record'> = { id: 'one', component: 'Record', type: 'note', fields: ['text', 'incident'] }
    const noteRecord = moduleRecord(NOTE_ID, { text: 'Orphaned', incident: RECORD_ONE }, { type: 'note' })
    address(NOTE_ID)
    api.getModuleRecord.mockImplementation((_module: string, type: string) => {
      if (type === 'note') return Promise.resolve(noteRecord)
      return Promise.reject(refusal(404, 'Not found.'))
    })
    const unreadableTarget = {
      ...RECORDS,
      types: RECORDS.types.map((t) => (t.name === 'incident' ? { ...t, can_read: false } : t)),
    }
    renderDescribed(api, documentOf(NOTE_VIEW), { pageId: 'incident', records: unreadableTarget })

    await waitFor(() => expect(screen.getByTestId('dp-one')).toHaveTextContent(RECORD_ONE))
    expect(screen.queryByRole('link', { name: RECORD_ONE })).toBeNull()
    expect(api.getModuleRecord).not.toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE)
  })

  it('renders plain text with no link when a referenced record returns 404 (deleted)', async () => {
    const NOTE_ID = '0b6c6f2e-1d2a-4c3b-9f10-00000000b003'
    const NOTE_VIEW: ComponentOf<'Record'> = { id: 'one', component: 'Record', type: 'note', fields: ['text', 'incident'] }
    const noteRecord = moduleRecord(NOTE_ID, { text: 'Dangling', incident: RECORD_ONE }, { type: 'note' })
    address(NOTE_ID)
    api.getModuleRecord.mockImplementation((_module: string, type: string) => {
      if (type === 'note') return Promise.resolve(noteRecord)
      return Promise.reject(refusal(404, 'Not found.'))
    })
    renderDescribed(api, documentOf(NOTE_VIEW), { pageId: 'incident' })

    await waitFor(() => expect(screen.getByTestId('dp-one')).toHaveTextContent(RECORD_ONE))
    expect(screen.queryByRole('link', { name: RECORD_ONE })).toBeNull()
  })
})

describe('Timeline', () => {
  it('asks for the record’s entries newest first by `at`, and shows each date, title and body', async () => {
    const timeline: ComponentOf<'Timeline'> = { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', body: 'text', of: 'incident' }
    const later = moduleRecord('0b6c6f2e-1d2a-4c3b-9f10-00000000c002', { incident: RECORD_ONE, text: 'Fixed.', at: '2026-12-03T12:00:00+00:00' }, { type: 'note' })
    const earlier = moduleRecord('0b6c6f2e-1d2a-4c3b-9f10-00000000c001', { incident: RECORD_ONE, text: 'Seen.', at: '2026-12-03T09:00:00+00:00' }, { type: 'note' })
    address(RECORD_ONE)
    api.listModuleRecords.mockResolvedValue({ records: [later, earlier], next_cursor: null })
    renderDescribed(api, documentOf(timeline), { pageId: 'incident' })

    await waitFor(() => expect(within(screen.getByTestId('dp-events')).getAllByRole('listitem')).toHaveLength(2))
    expect(api.listModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'note', {
      limit: 100, sort: 'at', order: 'desc', where: { incident: RECORD_ONE },
    })
    const entries = within(screen.getByTestId('dp-events')).getAllByRole('listitem')
    expect(entries[0]).toHaveTextContent('Fixed.')
    expect(entries[0]).toHaveTextContent(new Date('2026-12-03T12:00:00+00:00').toLocaleString())
    expect(entries[1]).toHaveTextContent('Seen.')
  })
})

describe('Button', () => {
  it('opens a page of the module, keeping the record the address names', async () => {
    address(RECORD_ONE)
    const back: ComponentOf<'Button'> = {
      id: 'edit',
      component: 'Button',
      label: 'Edit',
      action: { event: { name: 'open_page', context: { page: 'new-incident' } } },
    }
    renderDescribed(api, documentOf(back), { pageId: 'incident' })

    const link = await screen.findByRole('link', { name: 'Edit' })
    expect(link).toHaveAttribute('href', `/m/automatos/example/incidents/new?record=${RECORD_ONE}`)
    fireEvent.click(link)
    await waitFor(() => expect(navigation.router.push).toHaveBeenCalledWith(`/m/automatos/example/incidents/new?record=${RECORD_ONE}`))
  })

  it('asks first with the action’s sentence, then runs it on the record and reloads the records', async () => {
    address(RECORD_ONE)
    api.runModuleRecordAction.mockResolvedValue({ ...INCIDENT_ONE, data: { ...INCIDENT_ONE.data, status: 'closed' } })
    renderDescribed(api, documentOf(CLOSE), { pageId: 'incident' })

    fireEvent.click(await screen.findByRole('button', { name: 'Close incident' }))
    const dialog = await screen.findByRole('alertdialog')
    expect(dialog).toHaveTextContent('Close this incident?')
    expect(dialog).toHaveStyle({ transform: 'translate(-50%, -50%)' })
    expect(dialog.className).toContain('slide-in-from-left-1/2')
    expect(dialog.className).toContain('slide-in-from-top-1/2')
    expect(dialog.className).not.toMatch(/zoom-/)
    expect(within(dialog).getAllByRole('button').map((button) => button.textContent)).toEqual(['Cancel', 'Close'])
    expect(api.runModuleRecordAction).not.toHaveBeenCalled()

    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(api.runModuleRecordAction).toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE, 'close'))
    await waitFor(() => expect(api.getModuleRecordTypes).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(toasts.success).toHaveBeenCalled()
  })

  it('runs nothing on Cancel', async () => {
    address(RECORD_ONE)
    renderDescribed(api, documentOf(CLOSE), { pageId: 'incident' })

    fireEvent.click(await screen.findByRole('button', { name: 'Close incident' }))
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.runModuleRecordAction).not.toHaveBeenCalled()
  })

  it('is disabled while the address names no record, or when the caller cannot run the action', async () => {
    const view = renderDescribed(api, documentOf(CLOSE), { pageId: 'incident' })
    expect(await screen.findByRole('button', { name: 'Close incident' })).toBeDisabled()
    expect(screen.getByText(ACTION_NEEDS_RECORD)).toBeInTheDocument()
    view.unmount()

    address(RECORD_ONE)
    const refused = { ...RECORDS, actions: RECORDS.actions.map((action) => ({ ...action, can_run: false })) }
    renderDescribed(api, documentOf(CLOSE), { pageId: 'incident', records: refused })
    expect(await screen.findByRole('button', { name: 'Close incident' })).toBeDisabled()
  })

  it('hides the action button once the record already matches the action’s set map, and after transitioning', async () => {
    address(RECORD_ONE)
    const recordsWithSet = {
      ...RECORDS,
      actions: RECORDS.actions.map((action) => ({ ...action, set: { status: 'closed' } })),
    }
    const closedIncident = { ...INCIDENT_ONE, data: { ...INCIDENT_ONE.data, status: 'closed' } }
    api.getModuleRecord.mockResolvedValueOnce(INCIDENT_ONE).mockResolvedValue(closedIncident)
    api.runModuleRecordAction.mockResolvedValue(closedIncident)

    renderDescribed(api, documentOf(CLOSE), { pageId: 'incident', records: recordsWithSet })
    fireEvent.click(await screen.findByRole('button', { name: 'Close incident' }))
    const dialog = await screen.findByRole('alertdialog')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Close incident' })).toBeNull())
  })
})

describe('the layout components', () => {
  it('draws a heading, plain text and columns, each in its own wrapper', async () => {
    const parts: readonly MessagePart[] = [
      { id: 'row', component: 'Columns', children: ['title', 'words'] },
      { id: 'title', component: 'Heading', text: 'Incidents' },
      { id: 'words', component: 'Text', text: 'Everything that went wrong.' },
    ]
    renderDescribed(api, messageOf([{ id: 'root', component: 'Stack', children: ['row'] }, ...parts]))

    const row = await screen.findByTestId('dp-row')
    expect(within(row).getByRole('heading', { name: 'Incidents' })).toBeInTheDocument()
    expect(within(row).getByTestId('dp-words')).toHaveTextContent('Everything that went wrong.')
  })

  it('draws a section, a list and a target written into the page, and no manager line', async () => {
    const parts: readonly MessagePart[] = [
      { id: 'week', component: 'Section', title: 'This week', children: ['latest', 'closed'] },
      { id: 'latest', component: 'List', label: 'Latest incidents', items: [{ title: 'Door left open', status: 'Open' }] },
      { id: 'closed', component: 'Progress', label: 'Closed this week', value: 6, of: 8 },
    ]
    renderDescribed(api, messageOf([{ id: 'root', component: 'Stack', children: ['week'] }, ...parts]))

    const week = await screen.findByRole('region', { name: 'This week' })
    expect(screen.getByTestId('dp-week')).toContainElement(week)
    const latest = within(week).getByRole('region', { name: 'Latest incidents' })
    expect(within(latest).getByRole('listitem')).toHaveTextContent('Door left open')
    const closed = within(week).getByRole('region', { name: 'Closed this week' })
    expect(within(closed).getByRole('progressbar', { name: perCent(75) })).toHaveAttribute('aria-valuenow', '75')
    expect(within(closed).getByText(shareLine(75, false))).toBeInTheDocument()
    expect(within(closed).queryByText(new RegExp(TARGET_ON_TILE))).toBeNull()
    expect(screen.queryByTestId('described-page-surface-refused')).toBeNull()
  })
})
