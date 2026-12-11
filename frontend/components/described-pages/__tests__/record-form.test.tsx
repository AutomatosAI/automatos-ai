/**
 * PRD-288 §11.4 — a `RecordForm` on a described page: one input for each field by its type, each labelled
 * with the field's label. It makes a record when the address names none and changes the one it names
 * otherwise (sending only what changed); after saving it opens the page `then` for the saved record, or
 * stays and says it saved. The server's 422 sentence shows beside the form. It is disabled, with the
 * reason, while nothing may be written or when the caller cannot change the type.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, waitFor } from '@testing-library/react'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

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
import { MODULE_ID } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

/** The address names `recordId`, or no record. */
function address(recordId: string | null) {
  navigation.search = new URLSearchParams(recordId === null ? '' : `record=${recordId}`)
}

beforeAll(() => {
  // jsdom has no ResizeObserver; the form's Radix switch measures its hidden input with it.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterAll(() => {
  vi.unstubAllGlobals()
})

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  for (const mock of [...Object.values(navigation.router), ...Object.values(toasts)]) mock.mockReset()
  address(null)
})
import { CANNOT_CHANGE_TYPE, SAVE, SAVED } from '@/lib/described-pages/labels'
import type { ComponentOf } from '@/lib/described-pages/types'
import { fromDatetimeLocal } from '@/lib/described-pages/values'
import {
  INCIDENT_ONE,
  INCIDENT_TWO,
  RECORD_ONE,
  documentOf,
  moduleRecord,
  recordsWith,
} from '@/lib/described-pages/__tests__/page-fixtures'

const FORM: ComponentOf<'RecordForm'> = {
  id: 'form',
  component: 'RecordForm',
  type: 'incident',
  fields: ['summary', 'severity', 'opened_on', 'urgent', 'cost'],
  then: 'incident',
}
const STAY: ComponentOf<'RecordForm'> = { ...FORM, then: undefined }

function enter(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
}

function save() {
  fireEvent.click(screen.getByRole('button', { name: SAVE }))
}

describe('making a record', () => {
  it('sends every input that holds a value, then opens the page `then` for the saved record', async () => {
    api.createModuleRecord.mockResolvedValue(INCIDENT_ONE)
    renderDescribed(api, documentOf(FORM), { pageId: 'new-incident' })

    await screen.findByTestId('dp-form')
    const severity = screen.getByLabelText('Severity') as HTMLSelectElement
    expect(Array.from(severity.options).map((option) => option.value)).toEqual(['low', 'medium', 'high'])
    expect(screen.getByLabelText('Opened')).toHaveAttribute('type', 'date')
    expect(screen.getByLabelText('Cost')).toHaveAttribute('type', 'number')
    enter('Summary', 'Disk full')
    enter('Severity', 'high')
    enter('Cost', '12')
    fireEvent.click(screen.getByLabelText('Urgent'))
    save()

    await waitFor(() =>
      expect(navigation.router.push).toHaveBeenCalledWith(`/m/automatos/example/incident?record=${RECORD_ONE}`),
    )
    expect(api.createModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'incident', {
      summary: 'Disk full', severity: 'high', urgent: true, cost: 12,
    })
    expect(api.changeModuleRecord).not.toHaveBeenCalled()
  })

  it('shows the server’s 422 sentence beside the form, and stays', async () => {
    api.createModuleRecord.mockRejectedValue(refusal(422, 'Summary is required.'))
    renderDescribed(api, documentOf(FORM), { pageId: 'new-incident' })

    await screen.findByTestId('dp-form')
    save()

    expect(await screen.findByRole('alert')).toHaveTextContent('Summary is required.')
    expect(navigation.router.push).not.toHaveBeenCalled()
  })

  it('empties the form after a save that stays, so a second Save does not make a duplicate', async () => {
    api.createModuleRecord.mockResolvedValueOnce(INCIDENT_ONE).mockRejectedValueOnce(refusal(422, 'Summary is required.'))
    renderDescribed(api, documentOf(STAY), { pageId: 'new-incident' })

    await screen.findByTestId('dp-form')
    enter('Summary', 'Disk full')
    save()
    expect(await screen.findByText(SAVED)).toBeInTheDocument()
    expect(screen.getByLabelText('Summary')).toHaveValue('')

    save()
    await waitFor(() => expect(api.createModuleRecord).toHaveBeenCalledTimes(2))
    const made = api.createModuleRecord.mock.calls.filter((call) => (call[2] as { summary?: string }).summary === 'Disk full')
    expect(made).toHaveLength(1)
  })

  it('offers a record field’s choices by title, and sends a date and time with the browser’s offset', async () => {
    const note: ComponentOf<'RecordForm'> = { id: 'note', component: 'RecordForm', type: 'note', fields: ['incident', 'text', 'at'] }
    api.listModuleRecords.mockResolvedValue({ records: [INCIDENT_ONE, INCIDENT_TWO], next_cursor: null })
    api.createModuleRecord.mockResolvedValue(moduleRecord('0b6c6f2e-1d2a-4c3b-9f10-00000000b001', {}, { type: 'note' }))
    renderDescribed(api, documentOf(note), { pageId: 'new-incident' })

    await waitFor(() => expect(screen.getByLabelText('Incident')).toHaveTextContent('Slow login'))
    expect(api.listModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', { limit: 100 })
    const incident = screen.getByLabelText('Incident') as HTMLSelectElement
    expect(Array.from(incident.options).map((option) => option.text)).toEqual(['Choose a record', 'Disk full', 'Slow login'])
    expect(screen.getByLabelText('Note').tagName).toBe('TEXTAREA')
    expect(screen.getByLabelText('When')).toHaveAttribute('type', 'datetime-local')
    enter('Incident', RECORD_ONE)
    enter('Note', 'Called the vendor.')
    enter('When', '2026-12-03T10:30')
    save()

    expect(await screen.findByText(SAVED)).toBeInTheDocument()
    expect(api.createModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'note', {
      incident: RECORD_ONE, text: 'Called the vendor.', at: fromDatetimeLocal('2026-12-03T10:30'),
    })
  })
})

describe('changing the record the address names', () => {
  it('starts from the record, sends only what changed, and says it saved', async () => {
    address(RECORD_ONE)
    api.getModuleRecord.mockResolvedValue(INCIDENT_ONE)
    api.changeModuleRecord.mockResolvedValue({ ...INCIDENT_ONE, data: { ...INCIDENT_ONE.data, summary: 'Disk almost full' } })
    renderDescribed(api, documentOf(STAY), { pageId: 'incident' })

    await waitFor(() => expect(screen.getByLabelText('Summary')).toHaveValue('Disk full'))
    expect(api.getModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE)
    expect(screen.getByLabelText('Severity')).toHaveValue('high')
    enter('Summary', 'Disk almost full')
    save()

    expect(await screen.findByText(SAVED)).toBeInTheDocument()
    expect(api.changeModuleRecord).toHaveBeenCalledWith(MODULE_ID, 'incident', RECORD_ONE, { summary: 'Disk almost full' })
    expect(api.createModuleRecord).not.toHaveBeenCalled()
    expect(navigation.router.push).not.toHaveBeenCalled()
  })
})

describe('a form that cannot be used', () => {
  it('says why while nothing may be written, and cannot be saved', async () => {
    renderDescribed(api, documentOf(FORM), { pageId: 'new-incident', records: recordsWith({ writable: false, reason: 'This module is read-only here.' }) })

    expect(await screen.findByText('This module is read-only here.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: SAVE })).toBeDisabled()
    expect(screen.getByLabelText('Summary')).toBeDisabled()
  })

  it('says why for a caller whose role cannot change the type', async () => {
    renderDescribed(api, documentOf(FORM), { pageId: 'new-incident', records: recordsWith({}, { can_change: false }) })

    expect(await screen.findByText(CANNOT_CHANGE_TYPE)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: SAVE })).toBeDisabled()
  })
})
