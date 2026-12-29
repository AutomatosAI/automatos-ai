'use client'

import { useCallback, useEffect, useState } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import {
  approvePdlcCompoundSupersede,
  getPdlcCompoundDrill,
  listPdlcCompoundLearnings,
  proposePdlcCompoundPr,
  rejectPdlcCompoundLearning,
  type PdlcCompoundLearning,
} from '@/lib/api/pdlc-compound'
import { PdlcCompoundQueuePanel } from './pdlc-compound-queue-panel'

/** Lazy-loaded Studio tab container wiring `/api/v1/pdlc/compound` to `PdlcCompoundQueuePanel`. */
export function PdlcCompoundQueueTab() {
  const [items, setItems] = useState<PdlcCompoundLearning[]>([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<unknown>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [busyId, setBusyId] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setLoadError(null)
    try {
      const res = await listPdlcCompoundLearnings({ limit: 50 })
      setItems([...res.items])
    } catch (err) {
      setLoadError(err)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const replaceItem = (updated: PdlcCompoundLearning) => {
    setItems((prev) => prev.map((it) => (it.id === updated.id ? updated : it)))
  }

  const runMutation = async (
    id: string,
    fn: () => Promise<PdlcCompoundLearning>,
    fallbackMessage: string,
  ) => {
    setBusyId(id)
    setActionError(null)
    try {
      replaceItem(await fn())
    } catch {
      setActionError(fallbackMessage)
    } finally {
      setBusyId(null)
    }
  }

  if (loading && items.length === 0) {
    return <LoadingState label="Loading compound learnings" />
  }
  if (loadError && items.length === 0) {
    return <ErrorState error={loadError} onRetry={() => void load()} />
  }

  return (
    <PdlcCompoundQueuePanel
      items={items}
      busyId={busyId}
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
