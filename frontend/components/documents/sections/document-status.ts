/**
 * PRD-291 §4.11 (US-302) — the one rule for which document statuses the Knowledge Base counts as finished.
 *
 * The backend writes `uploaded`, `processing`, `processed`, `completed` and `failed` to a document's status. The
 * browser may also hold `pending` or `uploading` for a file it is still sending. The number cards' old rule counted
 * only `pending`, `processing` and `uploading`, so it missed `uploaded`, the status every new upload starts in.
 */

/** A document whose text the knowledge base holds: agents can search it. */
const FINISHED_STATUSES: ReadonlySet<string> = new Set(['processed', 'completed'])

/** Processing stopped with an error. */
const FAILED_STATUS = 'failed'

/** Still on its way in: written by the backend (`uploaded`, `processing`) or held by the browser (`pending`, `uploading`). */
const IN_FLIGHT_STATUSES: ReadonlySet<string> = new Set(['uploaded', 'processing', 'pending', 'uploading'])

/** Where a document stands. `unknown` is a status this rule does not name, or none at all. */
export type DocumentProgress = 'finished' | 'in-flight' | 'failed' | 'unknown'

/** The document's progress from its status, read without regard to case or surrounding space. */
export function documentProgress(status: string | null | undefined): DocumentProgress {
  const normalised = (status ?? '').trim().toLowerCase()
  if (FINISHED_STATUSES.has(normalised)) return 'finished'
  if (normalised === FAILED_STATUS) return 'failed'
  if (IN_FLIGHT_STATUSES.has(normalised)) return 'in-flight'
  return 'unknown'
}

/** The one in-flight status that means the pipeline is working on the document now. */
const PROCESSING_STATUS = 'processing'

/** The Processing tab's four lists. `waiting` also holds a document whose status is unknown or missing. */
export interface DocumentPartition<T> {
  readonly waiting: readonly T[]
  readonly processing: readonly T[]
  readonly finished: readonly T[]
  readonly failed: readonly T[]
}

/**
 * Sorts by status into the Processing tab's lists. `waiting` takes the in-flight statuses other than `processing`, and
 * any unknown or missing status so that a person still sees a document not known to be done: only `processed` and
 * `completed` are known to mean the text is searchable.
 */
export function partitionDocuments<T extends { readonly status?: string | null }>(
  documents: readonly T[],
): DocumentPartition<T> {
  const isProcessing = (document: T) => (document.status ?? '').trim().toLowerCase() === PROCESSING_STATUS
  const ofProgress = (progress: DocumentProgress) => documents.filter((document) => documentProgress(document.status) === progress)
  const inFlight = ofProgress('in-flight')
  return {
    waiting: [...inFlight.filter((document) => !isProcessing(document)), ...ofProgress('unknown')],
    processing: inFlight.filter(isProcessing),
    finished: ofProgress('finished'),
    failed: ofProgress('failed'),
  }
}

/** The Processing tab's lists, by name. */
export type DocumentList = keyof DocumentPartition<unknown>

/** How many documents a list holds, and the statuses, as the server writes them, that it is read by. */
export interface ListCount {
  readonly count: number
  readonly statuses: readonly string[]
}

export type DocumentCounts = Readonly<Record<DocumentList, ListCount>>

interface StatusCount {
  readonly status: string
  readonly count: number
}

const listCount = (entries: readonly StatusCount[]): ListCount => ({
  count: entries.reduce((sum, entry) => sum + entry.count, 0),
  statuses: entries.map((entry) => entry.status),
})

/**
 * PRD-315 3.3 — how many documents each list holds, from the server's count of every status. The tab's label and the
 * lists read this one count, so they cannot differ, and it covers the documents the page has not loaded.
 */
export function documentCounts(statuses: Readonly<Record<string, number>>): DocumentCounts {
  const lists = partitionDocuments(Object.entries(statuses).map(([status, count]) => ({ status, count })))
  return {
    waiting: listCount(lists.waiting),
    processing: listCount(lists.processing),
    finished: listCount(lists.finished),
    failed: listCount(lists.failed),
  }
}

/** What Processing opens on: failures first, then what is being worked on, then what waits, then what is done. */
const OPENING_ORDER: readonly DocumentList[] = ['failed', 'processing', 'waiting', 'finished']

/** PRD-315 2.16 — the list that holds what the tab's count is about. */
export function openingList(counts: DocumentCounts): DocumentList {
  return OPENING_ORDER.find((list) => counts[list].count > 0) ?? 'waiting'
}
