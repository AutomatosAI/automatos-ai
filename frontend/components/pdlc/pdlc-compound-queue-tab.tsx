'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import { type ErrorNoteText, ErrorState, LoadingState } from '@/components/shared'
import { errorText } from '@/lib/error-text'
import {
  approvePdlcCompoundSupersede,
  getPdlcCompoundDrill,
  listPdlcCompoundLearnings,
  proposePdlcCompoundPr,
  rejectPdlcCompoundLearning,
  type PdlcCompoundDecision,
  type PdlcCompoundLearning,
} from '@/lib/api/pdlc-compound'
import { PdlcCompoundQueuePanel } from './pdlc-compound-queue-panel'

const PAGE_SIZE = 50

function togglePendingId(prev: ReadonlySet<string>, id: string, active: boolean): Set<string> {
  const next = new Set(prev)
  if (active) next.add(id)
  else next.delete(id)
  return next
}

/** Lazy-loaded Studio tab container wiring `/api/v1/pdlc/compound` to `PdlcCompoundQueuePanel`. */
export function PdlcCompoundQueueTab() {
  const [items, setItems] = useState<PdlcCompoundLearning[]>([])
  const [total, setTotal] = useState(0)
  const [decisionFilter, setDecisionFilter] = useState<'ALL' | PdlcCompoundDecision>('ALL')
  const [loading, setLoading] = useState(true)
  const [loadingMore, setLoadingMore] = useState(false)
  const [loadError, setLoadError] = useState<unknown>(null)
  const [actionError, setActionError] = useState<ErrorNoteText | null>(null)
  const [pendingIds, setPendingIds] = useState<ReadonlySet<string>>(() => new Set())
  const [patchDiffs, setPatchDiffs] = useState<Record<string, string>>({})
  const loadGenRef = useRef(0)

  const loadPage = useCallback(async (filter: 'ALL' | PdlcCompoundDecision, offset: number, append: boolean) => {
    const gen = ++loadGenRef.current
    if (append) setLoadingMore(true)
    else setLoading(true)
    setLoadError(null)
    try {
      const res = await listPdlcCompoundLearnings({
        decision: filter === 'ALL' ? undefined : filter,
        limit: PAGE_SIZE,
        offset,
      })
      if (gen !== loadGenRef.current) return
      setItems((prev) => (append ? [...prev, ...res.items] : [...res.items]))
      setTotal(res.total)
    } catch (err) {
      if (gen !== loadGenRef.current) return
      if (append) {
        setActionError(errorText(err, 'Could not load more learnings.'))
        return
      }
      setItems([])
      setLoadError(err)
    } finally {
      if (gen === loadGenRef.current) {
        setLoading(false)
        setLoadingMore(false)
      }
    }
  }, [])

  useEffect(() => {
    void loadPage(decisionFilter, 0, false)
  }, [decisionFilter, loadPage])

  const replaceItem = (updated: PdlcCompoundLearning) => {
    setItems((prev) => prev.map((it) => (it.id === updated.id ? updated : it)))
  }

  const runMutation = async (
    id: string,
    fn: () => Promise<PdlcCompoundLearning>,
    fallbackMessage: string,
  ) => {
    setPendingIds((prev) => togglePendingId(prev, id, true))
    setActionError(null)
    try {
      const updated = await fn()
      replaceItem(updated)
      if ('patch_diff' in updated && typeof updated.patch_diff === 'string') {
        const diff = updated.patch_diff
        setPatchDiffs((prev) => ({ ...prev, [id]: diff }))
      }
    } catch (err) {
      setActionError(errorText(err, fallbackMessage))
    } finally {
      setPendingIds((prev) => togglePendingId(prev, id, false))
    }
  }

  if (loading && items.length === 0 && decisionFilter === 'ALL') {
    return <LoadingState label="Loading compound learnings" />
  }
  if (loadError && items.length === 0) {
    return <ErrorState error={loadError} onRetry={() => void loadPage(decisionFilter, 0, false)} />
  }

  return (
    <PdlcCompoundQueuePanel
      items={items}
      decisionFilter={decisionFilter}
      onDecisionFilterChange={setDecisionFilter}
      total={total}
      loading={loading}
      loadingMore={loadingMore}
      onLoadMore={() => void loadPage(decisionFilter, items.length, true)}
      busyIds={pendingIds}
      patchDiffs={patchDiffs}
      error={actionError}
      onApproveSupersede={(id, reason) =>
        runMutation(id, () => approvePdlcCompoundSupersede(id, reason), 'Could not approve supersede.')
      }
      onProposePr={(id) =>
        runMutation(id, () => proposePdlcCompoundPr(id), 'Could not propose pull request.')
      }
      onReject={(id, reason) =>
        runMutation(id, () => rejectPdlcCompoundLearning(id, reason), 'Could not reject learning.')
      }
      onLoadDrill={(id) => getPdlcCompoundDrill(id)}
    />
  )
}
