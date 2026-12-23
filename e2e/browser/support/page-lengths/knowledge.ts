import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, hoursFromNow, many, SAMPLE_TICKET_TITLES } from './sample'

// PRD-315 fix 4.11: 240 documents, some of them from a connected drive, for Knowledge Base > Documents.

const DOCUMENTS = 240
const CHUNKS_EACH = 12
/** One document in this many came from a drive's sync. */
const FROM_A_DRIVE_EVERY = 4
const FILE_TYPES = ['pdf', 'docx', 'md', 'csv'] as const

function fromADrive(index: number): boolean {
  return index % FROM_A_DRIVE_EVERY === FROM_A_DRIVE_EVERY - 1
}

/** `BackendDocument` (frontend/components/documents/sections/types.ts), newest first. */
function document(index: number): JsonObject {
  const type = cycle(FILE_TYPES, index)
  const name = `${cycle(SAMPLE_TICKET_TITLES, index)} ${index + 1}.${type}`
  return {
    id: DOCUMENTS - index, filename: name, original_filename: name, file_type: type, file_size: 48_000 + index,
    status: 'completed', chunk_count: CHUNKS_EACH, upload_date: hoursFromNow(-3 * (index + 1)), processed_date: null,
    team_access: [], created_by: fromADrive(index) ? 'cloud_sync_dropbox' : 'sample', kept_pct: 100, partial: false,
  }
}

const ALL = many(DOCUMENTS, (index) => index)

/** The places in the list of the documents the address asks for: every one, a drive's, or all but a drive's. */
function asked(url: URL): readonly number[] {
  const synced = url.searchParams.get('synced')
  return synced === null ? ALL : ALL.filter((index) => fromADrive(index) === (synced === 'true'))
}

/** The backend's own page when the address names none (orchestrator/api/documents.py). */
const LIST_PAGE = 100

function documentsPage(url: URL): readonly JsonObject[] {
  const skip = Number(url.searchParams.get('skip') ?? 0)
  const limit = Number(url.searchParams.get('limit') ?? LIST_PAGE)
  return asked(url).slice(skip, skip + limit).map(document)
}

function documentCounts(url: URL): JsonObject {
  const total = asked(url).length
  return {
    counts: {}, untagged: DOCUMENTS, total: DOCUMENTS, agent_outputs: 0,
    scope: { total, chunks: total * CHUNKS_EACH, statuses: { completed: total } },
  }
}

const DRIVE = {
  id: 1, app_name: 'DROPBOX', status: 'active', connected_at: hoursFromNow(-24 * 60), sync_enabled: true,
  total_documents_synced: ALL.filter(fromADrive).length, last_successful_sync: hoursFromNow(-2), root_folder_path: '/Reports',
} as const

export async function answerDocuments(page: Page): Promise<void> {
  await answerRead(page, '/api/documents', documentsPage)
  await answerRead(page, '/api/documents/team-counts', documentCounts)
  await answerRead(page, '/api/cloud-documents/connections', [DRIVE])
}
