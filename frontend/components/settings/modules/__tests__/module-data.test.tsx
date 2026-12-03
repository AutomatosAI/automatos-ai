/**
 * PRD-288 Wave 3 (D39) — a module's two data actions in Settings › Modules: export (joins the pages
 * into one file) and delete (the owner only, after an export).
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
import { ModuleData, keepsRecords } from '../module-data'
import { DELETE_CONFIRM, DELETE_RECORDS, EXPORT_FIRST, EXPORT_RECORDS } from '../module-data-labels'
import { refusal, renderWithQuery } from './modules-fixtures'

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

describe('which rows have it', () => {
  it('is for a module with a records part', () => {
    expect(keepsRecords(moduleRow())).toBe(true)
    expect(keepsRecords(moduleRow({ parts: [{ socket: 'screens', form: 'data', files: [], left_out_for: null }] }))).toBe(false)
  })
})

describe('export', () => {
  it('joins every page into one file named for the module and the day', async () => {
    exportTwoPages()
    renderWithQuery(<ModuleData row={moduleRow()} />)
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
    renderWithQuery(<ModuleData row={moduleRow()} />)
    fireEvent.click(button(EXPORT_RECORDS))
    await waitFor(() => expect(toast.error).toHaveBeenCalled())
    expect(toast.error.mock.calls[0][0]).toContain('no file was made')
    expect(URL.createObjectURL).not.toHaveBeenCalled()
    expect(names).toEqual([])
  })
})

describe('delete', () => {
  it('is hidden from an admin', () => {
    workspaceState.workspace.role = 'admin'
    renderWithQuery(<ModuleData row={moduleRow()} />)
    expect(button(EXPORT_RECORDS)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: DELETE_RECORDS })).toBeNull()
  })

  it('is disabled before an export, with the reason', () => {
    renderWithQuery(<ModuleData row={moduleRow()} />)
    expect(button(DELETE_RECORDS)).toBeDisabled()
    expect(screen.getByText(EXPORT_FIRST)).toBeInTheDocument()
  })

  it('is enabled when the server already holds an export', () => {
    typesState.data.exported_at = '2026-12-01T00:00:00Z'
    renderWithQuery(<ModuleData row={moduleRow()} />)
    expect(button(DELETE_RECORDS)).toBeEnabled()
  })

  it('after an export asks, calls the API and tells the counts', async () => {
    exportTwoPages()
    api.deleteModuleRecords.mockResolvedValue({ deleted: 4, kept: 1 })
    renderWithQuery(<ModuleData row={moduleRow()} />)
    fireEvent.click(button(EXPORT_RECORDS))
    await waitFor(() => expect(button(DELETE_RECORDS)).toBeEnabled())
    fireEvent.click(button(DELETE_RECORDS))
    const dialog = await screen.findByTestId('module-delete-records-dialog')
    expect(api.deleteModuleRecords).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: DELETE_CONFIRM }))
    await waitFor(() => expect(api.deleteModuleRecords).toHaveBeenCalledWith(MODULE_ID))
    expect(await screen.findByText(/Deleted 4 records\. 1 was kept/)).toBeInTheDocument()
  })

  it('shows the server’s refusal as it is and stays open', async () => {
    typesState.data.exported_at = '2026-12-01T00:00:00Z'
    const sentence = 'A record changed after the export. Export again first.'
    api.deleteModuleRecords.mockRejectedValue(refusal(409, sentence))
    renderWithQuery(<ModuleData row={moduleRow()} />)
    fireEvent.click(button(DELETE_RECORDS))
    fireEvent.click(within(await screen.findByTestId('module-delete-records-dialog')).getByRole('button', { name: DELETE_CONFIRM }))
    expect(await screen.findByTestId('module-delete-refusal')).toHaveTextContent(sentence)
    expect(screen.getByTestId('module-delete-records-dialog')).toBeInTheDocument()
  })
})
