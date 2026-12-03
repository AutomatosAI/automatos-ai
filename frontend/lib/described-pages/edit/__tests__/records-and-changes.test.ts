import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PageComparison, RecordsExportPage } from '@/lib/described-pages/types'
import { describeChanges } from '../describe-changes'
import { downloadJson, exportFileName, fetchAllExportPages, joinExportPages } from '../records-export'
import { DOCUMENT } from './page-fixtures'

const record = (id: string) => ({ id, type: 'incident', data: {}, withheld: [], created_at: 'c', updated_at: 'u' })
const page = (over: Partial<RecordsExportPage>): RecordsExportPage => ({
  module: 'acme.incidents', version: '1.0.0', exported_at: '2026-12-03T10:00:00Z', types: [{ name: 'incident' }],
  records: {}, next_cursor: null, ...over,
})

describe('describeChanges', () => {
  it('names each part by its catalogue name and id', () => {
    const comparison: PageComparison = {
      left: { name: 'Your version', document: DOCUMENT },
      right: { name: 'Default', document: DOCUMENT },
      changes: [
        { component: 'open', change: 'changed', props: ['columns', 'filters'] },
        { component: 'counts', change: 'changed', props: ['tiles'] },
        { component: 'intro', change: 'added', props: [] },
        { component: 'gone', change: 'removed', props: [] },
      ],
    }
    expect(describeChanges(comparison)).toEqual([
      'The list open: columns and filters changed',
      'The tiles counts: tiles changed',
      'A paragraph of text intro: added',
      'gone: removed',
    ])
  })

  it('says a changed lock in plain words', () => {
    const comparison: PageComparison = {
      left: { name: 'Your version', document: DOCUMENT },
      right: { name: 'Default', document: DOCUMENT },
      changes: [{ component: '(page)', change: 'changed', props: ['locked'] }],
    }
    expect(describeChanges(comparison)).toEqual(['The page: whether it is locked changed'])
  })
})

describe('export file', () => {
  it('joins pages into one file and names it by day', () => {
    const file = joinExportPages([
      page({ records: { incident: [record('1')] }, next_cursor: 'c1', exported_at: 'first' }),
      page({ records: { incident: [record('2')], note: [record('3')] }, exported_at: '2026-12-03T10:01:00Z' }),
    ])
    expect(file.records.incident.map((r) => r.id)).toEqual(['1', '2'])
    expect(file.records.note).toHaveLength(1)
    expect(file.exported_at).toBe('2026-12-03T10:01:00Z')
    expect(exportFileName('acme.incidents', file.exported_at)).toBe('acme.incidents-records-2026-12-03.json')
  })

  it('follows the cursor, and stops on the first failure', async () => {
    const fetchPage = vi.fn().mockResolvedValueOnce(page({ next_cursor: 'c1' })).mockResolvedValueOnce(page({}))
    expect(await fetchAllExportPages(fetchPage)).toHaveLength(2)
    expect(fetchPage.mock.calls.map((c) => c[0])).toEqual([null, 'c1'])
    const failing = vi.fn().mockResolvedValueOnce(page({ next_cursor: 'c1' })).mockRejectedValueOnce(new Error('down'))
    await expect(fetchAllExportPages(failing)).rejects.toThrow('down')
  })

  it('refuses a cursor that does not move on', async () => {
    const stuck = vi.fn().mockResolvedValue(page({ next_cursor: 'same' }))
    await expect(fetchAllExportPages(stuck)).rejects.toThrow()
  })
})

describe('downloadJson', () => {
  afterEach(() => vi.restoreAllMocks())
  // jsdom's Blob has no text(): read it with a FileReader
  const readBlob = (blob: Blob) =>
    new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result))
      reader.onerror = () => reject(reader.error)
      reader.readAsText(blob)
    })
  it('hands a blob to a temporary link', async () => {
    let blob: Blob | undefined
    URL.createObjectURL = vi.fn((b: Blob) => { blob = b; return 'blob:x' })
    URL.revokeObjectURL = vi.fn()
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
    downloadJson('f.json', { a: 1 })
    expect(click).toHaveBeenCalled()
    expect(JSON.parse(await readBlob(blob!))).toEqual({ a: 1 })
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:x')
  })
})
