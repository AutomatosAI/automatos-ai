/**
 * PRD-288 Wave 3 (§11.3, D39) — Settings › Modules › Export records: the module's records come in
 * pages of at most 500; this joins them into ONE file and hands it to the browser as a download.
 * Nothing is kept in the browser's storage.
 */
import type { ModuleRecord, RecordsExportPage } from '../types'

export interface RecordsExportFile {
  readonly module: string
  readonly version: string
  readonly exported_at: string
  readonly types: readonly unknown[]
  readonly records: Readonly<Record<string, readonly ModuleRecord[]>>
}

/** A guard against a server that never stops giving a cursor. */
export const MAX_EXPORT_PAGES = 10_000
const DATE_LENGTH = 10
const JSON_TYPE = 'application/json'

function mergedRecords(pages: readonly RecordsExportPage[]): Readonly<Record<string, readonly ModuleRecord[]>> {
  const merged: Record<string, readonly ModuleRecord[]> = {}
  for (const page of pages) {
    for (const [type, records] of Object.entries(page.records)) {
      merged[type] = [...(merged[type] ?? []), ...records]
    }
  }
  return merged
}

/** The pages, first to last, as one file: the first page's module, version and types, the last page's time. */
export function joinExportPages(pages: readonly RecordsExportPage[]): RecordsExportFile {
  const first = pages[0]
  const last = pages[pages.length - 1]
  return {
    module: first.module,
    version: first.version,
    exported_at: last.exported_at,
    types: first.types,
    records: mergedRecords(pages),
  }
}

/** `<module id>-records-<date>.json`, the date being the day of the export (`YYYY-MM-DD`). */
export function exportFileName(moduleId: string, exportedAt: string): string {
  return `${moduleId}-records-${exportedAt.slice(0, DATE_LENGTH)}.json`
}

/** Every page, by following `next_cursor` until it is null. Throws on the first failed page. */
export async function fetchAllExportPages(
  fetchPage: (cursor: string | null) => Promise<RecordsExportPage>,
): Promise<readonly RecordsExportPage[]> {
  const pages: RecordsExportPage[] = []
  let cursor: string | null = null
  do {
    const page: RecordsExportPage = await fetchPage(cursor)
    pages.push(page)
    if (page.next_cursor !== null && page.next_cursor === cursor) throw new Error('The export did not move on.')
    cursor = page.next_cursor
  } while (cursor !== null && pages.length < MAX_EXPORT_PAGES)
  if (cursor !== null) throw new Error('The export is too large to take in one go.')
  return pages
}

/** Hands `file` to the browser: a Blob and a temporary link, nothing stored. */
export function downloadJson(fileName: string, file: unknown): void {
  const blob = new Blob([JSON.stringify(file, null, 2)], { type: JSON_TYPE })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}
