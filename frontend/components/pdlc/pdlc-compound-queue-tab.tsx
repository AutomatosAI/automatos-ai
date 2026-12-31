'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import type { ErrorNoteText } from '@/components/shared'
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
export function PdlcCompoundQueueTab({ active = true }: { readonly active?: boolean }) {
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
  /** Whether the load that failed was "Load more", so that Try again asks for the same rows. */
  const failedAppendRef = useRef(false)

  const loadPage = useCallback(async (filter: 'ALL' | PdlcCompoundDecision, offset: number, append: boolean) => {
    const gen = ++loadGenRef.current
    if (append) setLoadingMore(true)
    else setLoading(true)
    setLoadError(null)
    setActionError(null)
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
      failedAppendRef.current = append
      setLoadError(err)
    } finally {
      if (gen === loadGenRef.current) {
        setLoading(false)
        setLoadingMore(false)
      }
    }
  }, [])

  // Read again each time the tab is opened: it stays drawn while hidden, and what it shows can be old by then.
  useEffect(() => {
    if (active) void loadPage(decisionFilter, 0, false)
  }, [active, decisionFilter, loadPage])

  const changeFilter = (next: 'ALL' | PdlcCompoundDecision) => {
    if (next === decisionFilter) return
    setItems([])
    setDecisionFilter(next)
  }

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


  return (
    <PdlcCompoundQueuePanel
      items={items}
      decisionFilter={decisionFilter}
      onDecisionFilterChange={changeFilter}
      total={total}
      loading={loading && items.length === 0}
      loadingMore={loadingMore}
      onLoadMore={() => void loadPage(decisionFilter, items.length, true)}
      busyIds={pendingIds}
      patchDiffs={patchDiffs}
      error={actionError}
      loadError={loadError ? errorText(loadError, 'Could not load the learnings.') : null}
      onRetry={() => void loadPage(decisionFilter, failedAppendRef.current ? items.length : 0, failedAppendRef.current)}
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
