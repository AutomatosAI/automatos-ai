/**
 * PRD-291 §4.11 (US-302) — the one rule for which document statuses count as finished (document-status.ts), which
 * the Processing tab's count reads. The backend writes `uploaded`, `processing`, `processed`, `completed` and
 * `failed`; the browser may hold `pending` or `uploading`. The number cards' old rule missed `uploaded`.
 */
import { describe, expect, it } from 'vitest'

import { documentProgress, isUnfinished, unfinishedCount, type DocumentProgress } from '../document-status'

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
