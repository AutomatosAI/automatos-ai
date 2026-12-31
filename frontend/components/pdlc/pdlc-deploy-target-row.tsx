'use client'

/**
 * PRD-327 Wave 1 (US-104) — Single Unified Deploy Target row inside PDLC Studio.
 * Shows provider badge, kind, status badge, region/endpoint, and live "Test connection" probe.
 */
import { useState } from 'react'
import { Activity, Cloud, ExternalLink, Globe, Server } from 'lucide-react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  probePdlcDeployTarget,
  type PdlcDeployTargetProviderRecord,
  type PdlcDeployTargetRecord,
  type ProbePdlcDeployTargetResponse,
} from '@/lib/api/pdlc-deploy-targets'
import { PdlcCustomDomainDrawer } from './pdlc-custom-domain-drawer'

const FALLBACK_PROVIDER_NAMES: Readonly<Record<string, string>> = {
  google_firebase_hosting: 'Google Firebase Hosting',
  aws_amplify_hosting: 'AWS Amplify Hosting',
  kubernetes_cluster_agent: 'Kubernetes Cluster Agent',
  k8s_cluster_agent: 'Kubernetes Cluster Agent',
}

export function extractTargetError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

export function targetStatusVariant(status: string): StatusVariant {
  if (status === 'active' || status === 'online') return 'success'
  if (status === 'pending' || status === 'pending_registration') return 'info'
  if (status === 'degraded') return 'warning'
  if (status === 'revoked' || status === 'error') return 'error'
  return 'neutral'
}

export function resolveProviderDisplayName(
  providerId: string,
  providers: readonly PdlcDeployTargetProviderRecord[],
): string {
  const match = providers.find((p) => p.provider_id === providerId)
  if (match?.display_name) return match.display_name
  return FALLBACK_PROVIDER_NAMES[providerId] ?? providerId.replace(/_/g, ' ')
}

function isSafeHttpUrl(raw: string): boolean {
  return raw.startsWith('https://') || raw.startsWith('http://')
}

export interface PdlcDeployTargetRowProps {
  readonly target: PdlcDeployTargetRecord
  readonly providers: readonly PdlcDeployTargetProviderRecord[]
}

export function PdlcDeployTargetRow({ target, providers }: PdlcDeployTargetRowProps) {
  const [probing, setProbing] = useState(false)
  const [probeResult, setProbeResult] = useState<ProbePdlcDeployTargetResponse | null>(null)
  const [probeError, setProbeError] = useState<string | null>(null)
  const [showDns, setShowDns] = useState(false)

  const handleProbe = async () => {
    setProbing(true)
    setProbeError(null)
    try {
      const res = await probePdlcDeployTarget(target.id)
      setProbeResult(res)
    } catch (err) {
      setProbeResult(null)
      setProbeError(extractTargetError(err, 'Connection probe failed.'))
    } finally {
      setProbing(false)
    }
  }

  const providerLabel = resolveProviderDisplayName(target.provider, providers)
  const isCluster = target.kind === 'cluster_agent'
  const Icon = isCluster ? Server : Cloud
  const isHealthyStatus = target.status === 'active' || target.status === 'online'
  const customDomain =
    target.provider === 'aws_amplify_hosting' &&
    typeof target.metadata?.custom_domain === 'string' &&
    target.metadata.custom_domain.trim().length > 0
      ? target.metadata.custom_domain.trim()
      : null
  const isExternalAmplify =
    target.provider === 'aws_amplify_hosting' &&
    typeof target.metadata?.source_kind === 'string' &&
    target.metadata.source_kind !== 'local' &&
    target.metadata.source_kind !== 'internal_encrypted'
  const canInspectDns = Boolean(customDomain) || isExternalAmplify

  return (
    <article
      data-testid={`deploy-target-row-${target.id}`}
      aria-label={`Deploy target ${target.name}`}
      className="rounded-xl border border-border bg-card p-4 space-y-2.5 text-xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Icon className="h-3.5 w-3.5 text-muted-foreground shrink-0" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-foreground">{target.name}</h3>
            <Badge variant="outline" className="text-[11px] font-normal">
              {providerLabel}
            </Badge>
            <StatusBadge status={targetStatusVariant(target.status)} dot={isHealthyStatus}>
              {target.status.replace(/_/g, ' ')}
            </StatusBadge>
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-muted-foreground">
            <span>{isCluster ? 'Kubernetes Cluster' : 'Cloud Hosting'}</span>
            {target.region_or_location && (
              <span className="font-mono">{target.region_or_location}</span>
            )}
            {target.url_or_endpoint && (
              isSafeHttpUrl(target.url_or_endpoint) ? (
                <a
                  href={target.url_or_endpoint}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-mono underline underline-offset-4 hover:text-foreground"
                >
                  {target.url_or_endpoint}
                  <ExternalLink className="h-3 w-3" aria-hidden="true" />
                </a>
              ) : (
                <span className="font-mono">{target.url_or_endpoint}</span>
              )
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canInspectDns && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              aria-expanded={showDns}
              onClick={() => setShowDns((prev) => !prev)}
            >
              <Globe className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
              DNS / CNAMEs
            </Button>
          )}
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={probing}
            onClick={() => void handleProbe()}
          >
            <Activity className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
            {probing ? 'Testing…' : 'Test connection'}
          </Button>
        </div>
      </div>

      {showDns && canInspectDns && (
        <PdlcCustomDomainDrawer targetId={target.id} customDomain={customDomain ?? 'Custom domain'} />
      )}

      {probeResult && (
        <div
          data-testid={`deploy-target-probe-${target.id}`}
          role={probeResult.ok ? 'status' : 'alert'}
          className={`flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 ${
            probeResult.ok
              ? 'border-emerald-500/30 bg-emerald-500/10 text-foreground'
              : 'border-destructive/40 bg-destructive/10 text-destructive'
          }`}
        >
          <StatusBadge size="sm" status={probeResult.ok ? 'success' : 'error'}>
            {probeResult.status}
          </StatusBadge>
          <span>{probeResult.message}</span>
        </div>
      )}

      {probeError && (
        <p role="alert" className="text-destructive">
          {probeError}
        </p>
      )}
    </article>
  )
}
