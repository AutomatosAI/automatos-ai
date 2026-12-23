/**
 * PRD-288 Wave 3 (D39) on the PRD-293 anatomy — a module's two data actions, in the side column of the opened
 * module: export (joins the pages into one file) and delete (the owner only, after an export), the delete a
 * dangerous action that asks with a box to tick.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ exportModuleRecords: vi.fn(), deleteModuleRecords: vi.fn() }))
const workspaceState = vi.hoisted(() => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'owner' } }))
const typesState = vi.hoisted(() => ({ data: { exported_at: null as string | null } }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspaceState }))
vi.mock('@/hooks/use-module-records', () => ({
  useModuleRecordTypes: () => typesState,
  moduleRecordKeys: { types: (ws: string | undefined, m: string) => ['modules', ws, 'records', m, 'types'] as const },
}))
vi.mock('sonner', () => ({ toast }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { MODULE_ID, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import { DELETE_CONFIRM, DELETE_RECORDS, EXPORT_FIRST, EXPORT_RECORDS } from '@/components/settings/modules/module-data-labels'
import { refusal, renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { DELETE_TICK } from '../copy'
import { keepsRecords } from '../module-groups'
import { ModuleRecords } from '../module-records'

const record = (id: string) => ({ id, type: 'incident', data: {}, withheld: [], created_at: 'c', updated_at: 'u' })
const exportPage = (over: Record<string, unknown>) => ({
  module: MODULE_ID, version: '0.1.0', exported_at: '2026-12-03T10:00:00Z', types: [], records: {}, next_cursor: null, ...over,
})

// jsdom's Blob has no text(): read it with a FileReader
const readBlob = (blob: Blob) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(reader.error)
    reader.readAsText(blob)
  })

let blobs: Blob[]
let names: string[]

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  toast.error.mockReset()
  workspaceState.workspace.role = 'owner'
  typesState.data.exported_at = null
  blobs = []
  names = []
  URL.createObjectURL = vi.fn((blob: Blob) => { blobs.push(blob); return 'blob:test' })
  URL.revokeObjectURL = vi.fn()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    names.push(this.download)
  })
})

const button = (name: string) => screen.getByRole('button', { name })
const exportTwoPages = () =>
  api.exportModuleRecords
    .mockResolvedValueOnce(exportPage({ records: { incident: [record('1')] }, next_cursor: 'c1' }))
    .mockResolvedValueOnce(exportPage({ records: { incident: [record('2')] }, exported_at: '2026-12-03T10:05:00Z' }))

/** Opens the delete's confirm, ticks its box and confirms. */
async function confirmDelete() {
  fireEvent.click(button(DELETE_RECORDS))
  const box = await screen.findByTestId('confirm-with-tick')
  expect(within(box).getByRole('button', { name: DELETE_CONFIRM })).toBeDisabled()
  fireEvent.click(within(box).getByRole('checkbox', { name: DELETE_TICK }))
  fireEvent.click(within(box).getByRole('button', { name: DELETE_CONFIRM }))
  return box
}

describe('which modules have it', () => {
  it('is for a module with a records part', () => {
    expect(keepsRecords(moduleRow())).toBe(true)
    expect(keepsRecords(moduleRow({ parts: [{ socket: 'screens', form: 'data', files: [], left_out_for: null }] }))).toBe(false)
  })
})

describe('export', () => {
  it('joins every page into one file named for the module and the day', async () => {
    exportTwoPages()
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    fireEvent.click(button(EXPORT_RECORDS))
    await waitFor(() => expect(names).toEqual([`${MODULE_ID}-records-2026-12-03.json`]))
    expect(api.exportModuleRecords.mock.calls).toEqual([[MODULE_ID, null], [MODULE_ID, 'c1']])
    expect(blobs).toHaveLength(1)
    const file = JSON.parse(await readBlob(blobs[0]))
    expect(file.records.incident.map((r: { id: string }) => r.id)).toEqual(['1', '2'])
    expect(file.exported_at).toBe('2026-12-03T10:05:00Z')
    expect(await screen.findByTestId('module-data-result')).toHaveTextContent('Exported 2 records')
  })

  it('downloads nothing when a later page fails, and says so', async () => {
    api.exportModuleRecords
      .mockResolvedValueOnce(exportPage({ next_cursor: 'c1' }))
      .mockRejectedValueOnce(refusal(500, 'The store is busy.'))
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    fireEvent.click(button(EXPORT_RECORDS))
    await waitFor(() => expect(toast.error).toHaveBeenCalled())
    expect(toast.error.mock.calls[0][0]).toContain('no file was made')
    expect(URL.createObjectURL).not.toHaveBeenCalled()
    expect(names).toEqual([])
  })
})

describe('delete, the dangerous action', () => {
  it('is hidden from an admin', () => {
    workspaceState.workspace.role = 'admin'
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    expect(button(EXPORT_RECORDS)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: DELETE_RECORDS })).toBeNull()
  })

  it('waits for an export, and says so', () => {
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    expect(button(DELETE_RECORDS)).toBeDisabled()
    expect(screen.getByTestId('module-delete-records')).toHaveTextContent(EXPORT_FIRST)
  })

  it('is ready when the server already holds an export', () => {
    typesState.data.exported_at = '2026-12-01T00:00:00Z'
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    expect(button(DELETE_RECORDS)).toBeEnabled()
    expect(screen.getByTestId('module-delete-records')).not.toHaveTextContent(EXPORT_FIRST)
  })

  it('after an export asks, with a box to tick, calls the API and tells the counts', async () => {
    exportTwoPages()
    api.deleteModuleRecords.mockResolvedValue({ deleted: 4, kept: 1 })
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    fireEvent.click(button(EXPORT_RECORDS))
    await waitFor(() => expect(button(DELETE_RECORDS)).toBeEnabled())
    expect(api.deleteModuleRecords).not.toHaveBeenCalled()
    await confirmDelete()

    await waitFor(() => expect(api.deleteModuleRecords).toHaveBeenCalledWith(MODULE_ID))
    expect(await screen.findByText(/Deleted 4 records\. 1 was kept/)).toBeInTheDocument()
  })

  it('shows the server’s refusal as it is and stays open', async () => {
    typesState.data.exported_at = '2026-12-01T00:00:00Z'
    const sentence = 'A record changed after the export. Export again first.'
    api.deleteModuleRecords.mockRejectedValue(refusal(409, sentence))
    renderWithQuery(<ModuleRecords row={moduleRow()} />)
    const box = await confirmDelete()

    expect(await within(box).findByRole('alert')).toHaveTextContent(sentence)
    expect(screen.getByTestId('confirm-with-tick')).toBeInTheDocument()
  })
})
