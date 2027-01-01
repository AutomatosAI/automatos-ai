'use client'

/**
 * PRD-327 Wave 1 (US-104) — the Hosting page's list.
 * Surfaces Cloud Hosting targets (Firebase Hosting, AWS Amplify) and Private Kubernetes
 * Cluster Agents side by side with kind filters, live connection probing, and full
 * embedded Day-2 cluster management via `<PdlcClustersPanel />`.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Link from 'next/link'
import { Cloud, Plus, RefreshCw, Rocket, Server } from 'lucide-react'

import { EmptyState, type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  listPdlcDeployTargets,
  type PdlcDeployTargetProviderRecord,
  type PdlcDeployTargetRecord,
} from '@/lib/api/pdlc-deploy-targets'
import { errorText } from '@/lib/error-text'
import { PdlcClustersPanel } from './pdlc-clusters-panel'
import { PdlcDeployTargetRow } from './pdlc-deploy-target-row'

type TargetFilter = 'all' | 'cloud_hosting' | 'cluster_agent'

const DEFAULT_FIREBASE_CONNECT_HREF = '/settings/credentials?open=new&type=google_firebase_hosting'
const DEFAULT_AMPLIFY_CONNECT_HREF = '/settings/credentials?open=new&type=aws_amplify_hosting'

const FILTER_OPTIONS: readonly { readonly id: TargetFilter; readonly label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'cloud_hosting', label: 'Cloud Hosting' },
  { id: 'cluster_agent', label: 'Kubernetes Clusters' },
]

/** Releases are carried out by an Executor, which is not one of the places listed here. */
const RELEASED_ELSEWHERE =
  'Releases can also go out through a system that is not listed here, so your app can say Released while this is empty.'

function resolveProviderConnectHref(
  providers: readonly PdlcDeployTargetProviderRecord[],
  providerId: string,
  fallback: string,
): string {
  const match = providers.find((p) => p.provider_id === providerId)
  const candidate = match?.connect_href?.trim()
  if (candidate && candidate.startsWith('/') && !candidate.startsWith('//')) {
    return candidate
  }
  return fallback
}

function useDeployTargetsList() {
  const [targets, setTargets] = useState<readonly PdlcDeployTargetRecord[]>([])
  const [providers, setProviders] = useState<readonly PdlcDeployTargetProviderRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    try {
      const res = await listPdlcDeployTargets()
      if (gen === reqGenRef.current) {
        setTargets(Array.isArray(res?.targets) ? res.targets : [])
        setProviders(Array.isArray(res?.providers) ? res.providers : [])
        setErrorMsg(null)
      }
    } catch (err) {
      if (gen === reqGenRef.current) {
        setErrorMsg(errorText(err, 'Could not load your hosting.'))
      }
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  return { targets, providers, loading, errorMsg, load }
}

export interface PdlcDeployTargetsPanelProps {
  readonly canManage?: boolean
  /** Opens the form that connects a private cluster (`/pdlc/targets?connect=cluster`). */
  readonly openCluster?: boolean
}

export function PdlcDeployTargetsPanel({ canManage = true, openCluster = false }: PdlcDeployTargetsPanelProps) {
  const { targets, providers, loading, errorMsg, load } = useDeployTargetsList()
  const [filter, setFilter] = useState<TargetFilter>('all')
  const [connectClusterTick, setConnectClusterTick] = useState(openCluster ? 1 : 0)
  const [refreshTick, setRefreshTick] = useState(0)
  /** Nothing could be loaded, so no count and no "none" is true. */
  const unknown = errorMsg !== null && targets.length === 0

  const filteredTargets = useMemo(
    () => (filter === 'all' ? targets : targets.filter((t) => t.kind === filter)),
    [targets, filter],
  )
  const firebaseHref = useMemo(
    () => resolveProviderConnectHref(providers, 'google_firebase_hosting', DEFAULT_FIREBASE_CONNECT_HREF),
    [providers],
  )
  const amplifyHref = useMemo(
    () => resolveProviderConnectHref(providers, 'aws_amplify_hosting', DEFAULT_AMPLIFY_CONNECT_HREF),
    [providers],
  )
  const showClustersPanel = filter === 'all' || filter === 'cluster_agent'

  /** The page's one Refresh: this list and the clusters below it. */
  const refreshAll = () => {
    setRefreshTick((n) => n + 1)
    void load()
  }

  const handleConnectPrivateCluster = () => {
    if (filter === 'cloud_hosting') setFilter('cluster_agent')
    setConnectClusterTick((n) => n + 1)
  }

  return (
    <div data-testid="pdlc-deploy-targets-panel" className="space-y-6">
      <section aria-label="Connected hosting" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Rocket className="h-4 w-4 text-primary" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-foreground">Connected hosting</h2>
            {!unknown && <span className="text-xs text-muted-foreground">({targets.length})</span>}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" size="sm" variant="outline" disabled={loading} onClick={refreshAll}>
              <RefreshCw className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
              Refresh
            </Button>
            {canManage && (
              <>
                <Button asChild size="sm" variant="outline">
                  <Link href={firebaseHref}>
                    <Cloud className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
                    Connect Firebase Hosting
                  </Link>
                </Button>
                <Button asChild size="sm" variant="outline">
                  <Link href={amplifyHref}>
                    <Cloud className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
                    Connect AWS Amplify
                  </Link>
                </Button>
                <Button type="button" size="sm" onClick={handleConnectPrivateCluster}>
                  <Plus className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
                  Connect Private Cluster
                </Button>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap gap-2" role="group" aria-label="Filter hosting">
          {FILTER_OPTIONS.map((option) => {
            const count = option.id === 'all'
              ? targets.length
              : targets.filter((t) => t.kind === option.id).length
            const active = filter === option.id
            return (
              <Button
                key={option.id}
                type="button"
                size="sm"
                variant={active ? 'default' : 'outline'}
                aria-pressed={active}
                onClick={() => setFilter(option.id)}
                className="gap-1.5"
              >
                <span>{option.label}</span>
                {!unknown && <Badge variant="secondary" className="text-[11px]">{count}</Badge>}
              </Button>
            )
          })}
        </div>

        <LoadFailedNote error={errorMsg} loading={loading} onRetry={() => void load()} />

        {loading && targets.length === 0 ? (
          <p className="text-xs text-muted-foreground">Loading hosting…</p>
        ) : unknown ? null : filteredTargets.length === 0 ? (
          <EmptyState
            icon={filter === 'cluster_agent' ? Server : Rocket}
            title={filter === 'cloud_hosting' ? 'No cloud hosting connected' : 'No hosting connected'}
            description={`${RELEASED_ELSEWHERE} ${canManage
              ? 'To add hosting here, use one of the Connect buttons above.'
              : 'To add hosting here, ask an owner or admin.'}`}
          />
        ) : (
          <div className="space-y-3" data-testid="pdlc-deploy-targets-list">
            {filteredTargets.map((target) => (
              <PdlcDeployTargetRow key={target.id} target={target} providers={providers} canManage={canManage} />
            ))}
          </div>
        )}
      </section>

      {showClustersPanel && (
        <div className="border-t border-border pt-6">
          <PdlcClustersPanel
            canManage={canManage}
            connectTrigger={connectClusterTick}
            refreshSignal={refreshTick}
            hideConnectButton
          />
        </div>
      )}
    </div>
  )
}
