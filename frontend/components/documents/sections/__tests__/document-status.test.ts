/**
 * PRD-291 §4.11 (US-302) — the one rule for which document statuses count as finished (document-status.ts), which
 * the Processing tab's counts and lists read. The backend writes `uploaded`, `processing`, `processed`, `completed` and
 * `failed`; the browser may hold `pending` or `uploading`. The number cards' old rule missed `uploaded`.
 */
import { describe, expect, it } from 'vitest'

import { documentCounts, documentProgress, openingList, partitionDocuments, type DocumentProgress } from '../document-status'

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

  it('puts every document in exactly one list', () => {
    const statuses = ['uploaded', 'processing', 'pending', 'uploading', 'failed', 'processed', 'completed', 'mystery', undefined, ' FAILED ']
    const documents = withStatus(...statuses)
    const lists = partitionDocuments(documents)
    expect(lists.waiting.length + lists.processing.length + lists.failed.length + lists.finished.length).toBe(documents.length)
  })

  it('returns empty lists for no documents', () => {
    expect(partitionDocuments([])).toEqual({ waiting: [], processing: [], finished: [], failed: [] })
  })
})

describe('documentCounts', () => {
  /** How many are in each list, from the server's count of each status. */
  const sizes = (statuses: Record<string, number>) => {
    const counts = documentCounts(statuses)
    return [counts.waiting.count, counts.processing.count, counts.finished.count, counts.failed.count]
  }

  it('is zero everywhere for no documents', () => {
    expect(sizes({})).toEqual([0, 0, 0, 0])
  })

  it('counts nothing as unfinished when every document is processed or completed', () => {
    expect(sizes({ processed: 1, completed: 2 })).toEqual([0, 0, 3, 0])
  })

  it('counts two processing and one failed, each in its own list', () => {
    expect(sizes({ processing: 2, failed: 1, completed: 1, processed: 1 })).toEqual([0, 2, 2, 1])
  })

  it('counts an upload the backend has only stored (uploaded), which the cards missed', () => {
    expect(sizes({ uploaded: 1, completed: 1 })).toEqual([1, 0, 1, 0])
  })

  it('counts every in-flight and unknown status as waiting: only processed and completed are known to be searchable', () => {
    expect(sizes({ uploaded: 1, pending: 1, uploading: 1, mystery: 4, unknown: 1 })).toEqual([8, 0, 0, 0])
  })

  it('names the statuses each list is read by, as the server writes them', () => {
    const counts = documentCounts({ processed: 5, Completed: 3, uploaded: 2, unknown: 1, failed: 12 })
    expect(counts.finished.statuses).toEqual(['processed', 'Completed'])
    expect(counts.waiting.statuses).toEqual(['uploaded', 'unknown'])
    expect(counts.failed.statuses).toEqual(['failed'])
    expect(counts.processing.statuses).toEqual([])
  })
})

describe('openingList (PRD-315 2.16)', () => {
  it.each([
    ['failures first, whatever else there is', { failed: 12, processing: 3, uploaded: 1, processed: 90 }, 'failed'],
    ['then what is being processed', { processing: 3, uploaded: 1, processed: 90 }, 'processing'],
    ['then what waits', { uploaded: 1, processed: 90 }, 'waiting'],
    ['then what is done', { processed: 90 }, 'finished'],
    ['and the queue when there is nothing', {}, 'waiting'],
  ])('opens on %s', (_rule, statuses, list) => {
    expect(openingList(documentCounts(statuses))).toBe(list)
  })
})
