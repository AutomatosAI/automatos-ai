/**
 * PRD-300 §5.2 and §5.14 (US-221): the six record components drawn from one A2UI message by the module page's
 * catalogue (lib/a2ui/record-implementations.tsx). Each draws the body a module's page always drew, inside its
 * `dp-<id>` wrapper, from the properties the message gives it. The live surface is handed over at once by the
 * `next/dynamic` mock; the renderer's first frame is empty, so each assertion waits for what it reads.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  getModulePage: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  listModuleRecords: vi.fn(),
  countModuleRecords: vi.fn(),
  getModuleRecord: vi.fn(),
  createModuleRecord: vi.fn(),
  changeModuleRecord: vi.fn(),
  runModuleRecordAction: vi.fn(),
}))
const navigation = vi.hoisted(() => ({
  router: { replace: vi.fn(), push: vi.fn() },
  search: new URLSearchParams(''),
}))
const workspace = vi.hoisted(() => ({ value: { workspace: { id: 'ws-1', name: 'Acme', role: 'member' } } }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace.value }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('next/navigation')>()),
  usePathname: () => '/m/automatos/example/incident',
  useRouter: () => navigation.router,
  useSearchParams: () => navigation.search,
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('next/dynamic', async () => {
  const live = await import('../live-module-surface')
  return { default: () => live.LiveModuleSurface }
})
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))

import { SAVE } from '@/lib/described-pages/labels'
import {
  INCIDENT_ONE,
  RECORD_ONE,
  documentOf,
  moduleRecord,
} from '@/lib/described-pages/__tests__/page-fixtures'
import { MODULE_ID } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

const NOTE = moduleRecord('0b6c6f2e-1d2a-4c3b-9f10-00000000c001', { incident: RECORD_ONE, text: 'Seen.', at: '2026-12-03T09:00:00+00:00' }, { type: 'note' })

/** One page holding each of the six record components, as a module's package may give it. */
const SIX = documentOf(
  { id: 'counts', component: 'Tiles', tiles: [{ label: 'All', type: 'incident' }] },
  { id: 'open', component: 'RecordList', type: 'incident', columns: ['summary', 'severity'] },
  { id: 'one', component: 'Record', type: 'incident', fields: ['summary', 'severity'] },
  { id: 'form', component: 'RecordForm', type: 'incident', fields: ['summary'] },
  { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', of: 'incident' },
  { id: 'close', component: 'Button', label: 'Close incident', action: { event: { name: 'record_action', context: { action: 'close' } } } },
)

beforeEach(() => {
  for (const mock of [...Object.values(api), ...Object.values(navigation.router)]) mock.mockReset()
  navigation.search = new URLSearchParams(`record=${RECORD_ONE}`)
  api.countModuleRecords.mockResolvedValue(3)
  api.getModuleRecord.mockResolvedValue(INCIDENT_ONE)
  api.listModuleRecords.mockImplementation((_module: string, type: string) =>
    Promise.resolve({ records: type === 'note' ? [NOTE] : [INCIDENT_ONE], next_cursor: null }),
  )
})

describe('the six record components, drawn from the message', () => {
  it('draws each one in its own wrapper, from the properties the message gives it', async () => {
    renderDescribed(api, SIX, { pageId: 'incident' })

    await waitFor(() => expect(screen.getByTestId('dp-tile-counts-0')).toHaveTextContent(/^3 All$/))
    expect(screen.getByTestId('dp-counts')).toContainElement(screen.getByTestId('dp-tile-counts-0'))
    expect(api.countModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', undefined)

    expect(await within(screen.getByTestId('dp-open')).findByTestId(`dp-row-${RECORD_ONE}`)).toHaveTextContent('Disk full')
    expect(api.listModuleRecords).toHaveBeenCalledWith(MODULE_ID, 'incident', expect.objectContaining({ limit: 25 }))

    await waitFor(() => expect(within(screen.getByTestId('dp-one')).getAllByRole('definition').map((value) => value.textContent)).toEqual(['Disk full', 'high']))

    const form = screen.getByTestId('dp-form')
    await waitFor(() => expect(within(form).getByLabelText('Summary')).toHaveValue('Disk full'))
    expect(within(form).getByRole('button', { name: SAVE })).toBeInTheDocument()

    await waitFor(() => expect(within(screen.getByTestId('dp-events')).getAllByRole('listitem')).toHaveLength(1))
    expect(screen.getByTestId('dp-events')).toHaveTextContent('Seen.')

    expect(within(screen.getByTestId('dp-close')).getByRole('button', { name: 'Close incident' })).toBeEnabled()
  })

  it('raises the Button’s event, and the page’s host asks first with the action’s sentence', async () => {
    renderDescribed(api, SIX, { pageId: 'incident' })

    fireEvent.click(await screen.findByRole('button', { name: 'Close incident' }))

    const dialog = await screen.findByRole('alertdialog')
    expect(dialog).toHaveTextContent('Close incident')
    expect(dialog).toHaveTextContent('Close this incident?')
    expect(api.runModuleRecordAction).not.toHaveBeenCalled()
  })
})
