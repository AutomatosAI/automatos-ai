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

/**
 * True unless the document is finished. An unknown status counts as not finished: only `processed` and `completed`
 * are known to mean the text is searchable, so a document in any other state is not shown as done.
 */
export function isUnfinished(status: string | null | undefined): boolean {
  return documentProgress(status) !== 'finished'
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
 * Sorts documents into the Processing tab's lists with the same rule as the label's count, so the two cannot differ:
 * waiting + processing + failed is always `unfinishedCount`. `waiting` takes the in-flight statuses other than
 * `processing`, and any unknown or missing status so that a person still sees a document not known to be done.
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

/** How many of the documents are not finished: being processed, failed, or in a state this rule does not name. */
export function unfinishedCount(documents: readonly { readonly status?: string | null }[]): number {
  return documents.filter((document) => isUnfinished(document.status)).length
}
