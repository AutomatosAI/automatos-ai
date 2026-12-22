/**
 * PRD-291 §4.11 (US-302) — the one rule for which document statuses count as finished (document-status.ts), which
 * the Processing tab's count reads. The backend writes `uploaded`, `processing`, `processed`, `completed` and
 * `failed`; the browser may hold `pending` or `uploading`. The number cards' old rule missed `uploaded`.
 */
import { describe, expect, it } from 'vitest'

import { documentProgress, isUnfinished, partitionDocuments, unfinishedCount, type DocumentProgress } from '../document-status'

const withStatus = (...statuses: Array<string | undefined>) => statuses.map((status) => ({ status }))

describe('documentProgress', () => {
  it.each<[string, DocumentProgress]>([
    ['uploaded', 'in-flight'],
    ['processing', 'in-flight'],
    ['processed', 'finished'],
    ['completed', 'finished'],
    ['failed', 'failed'],
  ])('reads the backend status %s as %s', (status, progress) => {
    expect(documentProgress(status)).toBe(progress)
  })

  it.each(['pending', 'uploading'])("reads the browser's own status %s as in flight", (status) => {
    expect(documentProgress(status)).toBe('in-flight')
  })

  it('reads a status without regard to case or surrounding space', () => {
    expect(documentProgress(' Completed ')).toBe('finished')
    expect(documentProgress('FAILED')).toBe('failed')
    expect(documentProgress('Uploaded')).toBe('in-flight')
  })

  it.each([['pending_reprocess'], ['indexed'], [''], [undefined], [null]])('reads %s as unknown', (status) => {
    expect(documentProgress(status)).toBe('unknown')
  })
})

describe('isUnfinished', () => {
  it('is false only for a finished document', () => {
    expect(isUnfinished('processed')).toBe(false)
    expect(isUnfinished('completed')).toBe(false)
    for (const status of ['uploaded', 'processing', 'pending', 'uploading', 'failed']) {
      expect(isUnfinished(status), status).toBe(true)
    }
  })

  it('counts an unknown or missing status as not finished: only processed and completed are known to be searchable', () => {
    expect(isUnfinished('pending_reprocess')).toBe(true)
    expect(isUnfinished(undefined)).toBe(true)
  })
})

describe('partitionDocuments', () => {
  const idsOf = (documents: readonly { id: string }[]) => documents.map((document) => document.id)
  const mixed = [
    { id: 'a', status: 'uploaded' },
    { id: 'b', status: 'processing' },
    { id: 'c', status: 'processing' },
    { id: 'd', status: 'failed' },
    { id: 'e', status: 'processed' },
  ]

  it('sorts the example list: uploaded waits, two are active, processed is finished, one failed', () => {
    const lists = partitionDocuments(mixed)
    expect(idsOf(lists.waiting)).toEqual(['a'])
    expect(idsOf(lists.processing)).toEqual(['b', 'c'])
    expect(idsOf(lists.finished)).toEqual(['e'])
    expect(idsOf(lists.failed)).toEqual(['d'])
  })

  it("puts the browser's own pending and uploading in the queue, and completed in finished", () => {
    const lists = partitionDocuments(withStatus('pending', 'uploading', 'completed', 'Processing'))
    expect(lists.waiting).toHaveLength(2)
    expect(lists.processing).toHaveLength(1)
    expect(lists.finished).toHaveLength(1)
  })

  it('puts an unknown or missing status in the queue so a person sees it', () => {
    const lists = partitionDocuments(withStatus('mystery', undefined, 'processed'))
    expect(lists.waiting).toHaveLength(2)
    expect(lists.finished).toHaveLength(1)
  })

  it('shows under queue + active + failed exactly as many documents as the label counts', () => {
    const statuses = ['uploaded', 'processing', 'pending', 'uploading', 'failed', 'processed', 'completed', 'mystery', undefined, ' FAILED ']
    const documents = withStatus(...statuses)
    const lists = partitionDocuments(documents)
    expect(lists.waiting.length + lists.processing.length + lists.failed.length).toBe(unfinishedCount(documents))
    expect(lists.waiting.length + lists.processing.length + lists.failed.length + lists.finished.length).toBe(documents.length)
    expect(unfinishedCount(mixed)).toBe(4)
  })

  it('returns empty lists for no documents', () => {
    expect(partitionDocuments([])).toEqual({ waiting: [], processing: [], finished: [], failed: [] })
  })
})

describe('unfinishedCount', () => {
  it('is zero for no documents', () => {
    expect(unfinishedCount([])).toBe(0)
  })

  it('is zero when every document is finished', () => {
    expect(unfinishedCount(withStatus('processed', 'completed', 'completed'))).toBe(0)
  })

  it('counts two processing and one failed as 3, and leaves the finished ones out', () => {
    expect(unfinishedCount(withStatus('processing', 'processing', 'failed', 'completed', 'processed'))).toBe(3)
  })

  it('counts an upload the backend has only stored (uploaded), which the cards missed', () => {
    expect(unfinishedCount(withStatus('uploaded', 'completed'))).toBe(1)
  })

  it('counts every in-flight, failed and unknown status once', () => {
    expect(unfinishedCount(withStatus('uploaded', 'processing', 'pending', 'uploading', 'failed', 'mystery', undefined))).toBe(7)
  })
})
