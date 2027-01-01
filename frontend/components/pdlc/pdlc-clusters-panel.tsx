'use client'

/**
 * PRD-326 Wave 2B (US-206) — PDLC Studio Private Cluster Agents Panel.
 * Lists outbound Cluster Agents, generates single-use Helm bootstrap snippets,
 * and exposes Jobs, Rotate Keys, and inline-confirmed Revoke actions.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Plus, RefreshCw, Server } from 'lucide-react'

import { EmptyState, type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { listPdlcClusters, type PdlcClusterAgentRecord } from '@/lib/api/pdlc-clusters'
import { errorText } from '@/lib/error-text'
import { PdlcClusterBootstrapForm } from './pdlc-cluster-bootstrap-form'
import { PdlcClusterRow } from './pdlc-cluster-row'
import { SaidLine } from './front/front-parts'

export interface PdlcClustersPanelProps {
  readonly canManage?: boolean
  readonly initialClusters?: readonly PdlcClusterAgentRecord[]
  readonly connectTrigger?: number
  readonly hideConnectButton?: boolean
  /** Given by a page that has its own Refresh: a new number loads the list again, and this part shows no button. */
  readonly refreshSignal?: number
}

export function PdlcClustersPanel({
  canManage = true,
  initialClusters,
  connectTrigger,
  hideConnectButton = false,
  refreshSignal,
}: PdlcClustersPanelProps) {
  const [clusters, setClusters] = useState<readonly PdlcClusterAgentRecord[]>(initialClusters ?? [])
  const [loading, setLoading] = useState(initialClusters === undefined)
  const [showConnectForm, setShowConnectForm] = useState(() => Boolean(connectTrigger && connectTrigger > 0))
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)
  const formAnchorRef = useRef<HTMLDivElement | null>(null)
  const lastTriggerRef = useRef(connectTrigger ?? 0)
  const lastRefreshRef = useRef(refreshSignal)

  useEffect(() => {
    if (connectTrigger && connectTrigger > lastTriggerRef.current) {
      lastTriggerRef.current = connectTrigger
      setShowConnectForm(true)
    }
  }, [connectTrigger])

  useEffect(() => {
    if (!showConnectForm) return
    const el = formAnchorRef.current
    if (!el) return
    if (typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
    const firstInput = el.querySelector<HTMLElement>('input')
    if (firstInput && typeof firstInput.focus === 'function') {
      firstInput.focus({ preventScroll: true })
    }
  }, [showConnectForm])

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    try {
      const res = await listPdlcClusters()
      if (gen === reqGenRef.current) {
        setClusters(Array.isArray(res?.clusters) ? res.clusters : [])
        setErrorMsg(null)
      }
    } catch (err) {
      if (gen === reqGenRef.current) {
        setErrorMsg(errorText(err, 'Could not load private cluster agents.'))
      }
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (initialClusters === undefined) void load()
  }, [initialClusters, load])

  useEffect(() => {
    if (refreshSignal === lastRefreshRef.current) return
    lastRefreshRef.current = refreshSignal
    void load()
  }, [refreshSignal, load])

  /** Nothing could be loaded, so no count and no "none" is true. */
  const unknown = errorMsg !== null && clusters.length === 0

  const handleCreated = (created: PdlcClusterAgentRecord) => {
    setClusters((prev) => [created, ...prev.filter((c) => c.id !== created.id)])
    setStatusMsg(`Registered bootstrap token for ${created.name} (${created.cluster_slug}).`)
  }

  const handleUpdated = (updated: PdlcClusterAgentRecord, msg: string) => {
    setClusters((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
    setStatusMsg(msg)
  }

  return (
    <section
      aria-label="Private cluster agents"
      data-testid="pdlc-clusters-panel"
      className="space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Server className="h-4 w-4 text-primary" aria-hidden="true" />
          <h2 className="text-lg font-semibold text-foreground">Private Cluster Agents</h2>
          {!unknown && <span className="text-xs text-muted-foreground">({clusters.length})</span>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {refreshSignal === undefined && (
            <Button type="button" size="sm" variant="outline" disabled={loading} onClick={() => void load()}>
              <RefreshCw className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
              Refresh
            </Button>
          )}
          {canManage && !hideConnectButton && (
            <Button type="button" size="sm" onClick={() => setShowConnectForm((cur) => !cur)}>
              <Plus className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
              Connect Private Cluster
            </Button>
          )}
        </div>
      </div>

      <SaidLine className="text-xs text-muted-foreground">{statusMsg}</SaidLine>
      <LoadFailedNote error={errorMsg} loading={loading} onRetry={() => void load()} />

      {showConnectForm && canManage && (
        <div ref={formAnchorRef} data-testid="pdlc-cluster-bootstrap-anchor">
          <PdlcClusterBootstrapForm
            onCreated={handleCreated}
            onCancel={() => setShowConnectForm(false)}
          />
        </div>
      )}

      {loading && clusters.length === 0 ? (
        <p className="text-xs text-muted-foreground">Loading private cluster agents…</p>
      ) : unknown ? null : clusters.length === 0 ? (
        <EmptyState
          icon={Server}
          title="No private cluster agents connected"
          description={canManage
            ? 'Connect a private k3s, EKS, or GKE cluster with an outbound-only Helm agent — zero inbound firewall holes.'
            : 'Ask an owner or admin to connect one.'}
        />
      ) : (
        <div className="space-y-3">
          {clusters.map((cluster) => (
            <PdlcClusterRow
              key={cluster.id}
              cluster={cluster}
              canManage={canManage}
              onUpdated={handleUpdated}
            />
          ))}
        </div>
      )}
    </section>
  )
}
