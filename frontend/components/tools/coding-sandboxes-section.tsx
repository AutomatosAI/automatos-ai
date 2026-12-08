'use client'

/**
 * Coding Sandboxes & Git Branch-Guard Proxy section for `/tools` (PRD-296 Wave 4).
 *
 * Surfaces sandbox runtime readiness (driver, policy plane, Git Proxy, allowed images),
 * active workspace sessions with a one-click Destroy kill-switch, and recent branch-guard
 * audit events. Quietly hides when the endpoint is unavailable or the caller lacks access.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  ChevronRight,
  Container,
  GitBranch,
  RefreshCw,
  ShieldCheck,
  Trash2,
  XCircle,
} from 'lucide-react'

import { apiClient } from '@/lib/api-client'
import { formatRelative } from '@/lib/format-relative'

export interface SandboxSessionView {
  session_id: string
  task_id: string | null
  agent_id: number | null
  driver: string
  status: string
  repo: string | null
  branch_prefix: string | null
  image_ref: string
  egress_mode: string
  allow_write: boolean
  created_at: string | null
  expires_at: string | null
  destroyed_at: string | null
}

export interface SandboxAuditView {
  id: number
  action: string
  success: boolean
  error_message: string | null
  metadata: Record<string, unknown>
  created_at: string | null
}

export interface SandboxStatusView {
  allows_coding_sandboxes: boolean
  edition: string
  allowed_drivers: string[]
  registered_drivers: string[]
  default_driver: string
  allowed_images: string[]
  max_ttl_seconds: number
  max_concurrent_per_workspace: number
  policy_plane_mode: string
  git_proxy_configured: boolean
  runner_configured: boolean
  sessions: SandboxSessionView[]
  recent_audits: SandboxAuditView[]
}

const DESTROYABLE_STATUSES = new Set(['active', 'provisioning', 'destroying', 'failed'])

function isSandboxStatus(value: unknown): value is SandboxStatusView {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false
  const v = value as Partial<SandboxStatusView>
  return (
    typeof v.allows_coding_sandboxes === 'boolean'
    && typeof v.policy_plane_mode === 'string'
    && Array.isArray(v.registered_drivers)
    && Array.isArray(v.allowed_images)
    && Array.isArray(v.sessions)
    && Array.isArray(v.recent_audits)
  )
}

function statusPillClass(status: string): string {
  if (status === 'active') return 'bg-success/15 text-success'
  if (status === 'provisioning') return 'bg-warning/15 text-warning'
  if (status === 'failed') return 'bg-destructive/15 text-destructive'
  return 'bg-muted text-muted-foreground'
}

function formatTtl(seconds: number): string {
  if (seconds >= 3600) return `${Math.round(seconds / 3600)}h`
  return `${Math.round(seconds / 60)}m`
}

function StatusTile({ label, value, ok, detail }: { label: string; value: string; ok: boolean; detail?: string }) {
  return (
    <div className="rounded-lg border border-border bg-muted/20 px-3 py-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{label}</span>
        {ok ? (
          <CheckCircle2 className="h-3.5 w-3.5 text-success" aria-label="Ready" />
        ) : (
          <XCircle className="h-3.5 w-3.5 text-muted-foreground" aria-label="Not ready" />
        )}
      </div>
      <div className="mt-1 truncate text-sm font-medium text-foreground">{value}</div>
      {detail && <div className="mt-0.5 truncate text-[11px] text-muted-foreground">{detail}</div>}
    </div>
  )
}

function DestroyControl({
  session,
  destroying,
  confirming,
  onAskConfirm,
  onCancelConfirm,
  onConfirm,
}: {
  session: SandboxSessionView
  destroying: boolean
  confirming: boolean
  onAskConfirm: () => void
  onCancelConfirm: () => void
  onConfirm: () => void
}) {
  const label = session.task_id || session.session_id.slice(0, 8)
  if (confirming) {
    return (
      <div className="flex items-center gap-1.5">
        <span className="text-[11px] text-destructive">Destroy?</span>
        <button
          type="button"
          disabled={destroying}
          onClick={onConfirm}
          aria-label={`Confirm destroy sandbox ${label}`}
          className="rounded-md bg-destructive px-2 py-1 text-xs font-medium text-destructive-foreground hover:opacity-90 disabled:opacity-50"
        >
          {destroying ? 'Destroying…' : 'Confirm'}
        </button>
        <button
          type="button"
          disabled={destroying}
          onClick={onCancelConfirm}
          className="rounded-md border border-border px-2 py-1 text-xs font-medium hover:bg-muted disabled:opacity-50"
        >
          Cancel
        </button>
      </div>
    )
  }
  return (
    <button
      type="button"
      disabled={destroying}
      onClick={onAskConfirm}
      aria-label={`Destroy sandbox ${label}`}
      className="inline-flex items-center gap-1 rounded-md border border-destructive/40 px-2.5 py-1 text-xs font-medium text-destructive hover:bg-destructive/10 disabled:opacity-50"
    >
      <Trash2 className="h-3 w-3" />
      {session.status === 'failed' || session.status === 'destroying' ? 'Retry destroy' : 'Destroy'}
    </button>
  )
}

function SessionsTable({
  sessions,
  destroyingId,
  confirmingId,
  onAskConfirm,
  onCancelConfirm,
  onDestroy,
}: {
  sessions: SandboxSessionView[]
  destroyingId: string | null
  confirmingId: string | null
  onAskConfirm: (sessionId: string) => void
  onCancelConfirm: () => void
  onDestroy: (sessionId: string) => void
}) {
  if (sessions.length === 0) {
    return (
      <p className="text-xs text-muted-foreground">
        No sandbox sessions right now. Agents provision isolated containers on demand when investigating or patching repositories.
      </p>
    )
  }
  return (
    <div className="space-y-2">
      {sessions.map((s) => {
        const destroyable = DESTROYABLE_STATUSES.has(s.status)
        return (
          <div
            key={s.session_id}
            data-testid="sandbox-session-row"
            className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border px-3 py-2 text-xs"
          >
            <div className="min-w-0 flex-1 space-y-0.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-medium text-foreground">{s.task_id || s.session_id.slice(0, 8)}</span>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${statusPillClass(s.status)}`}>
                  {s.status}
                </span>
                {s.repo && <span className="font-mono text-muted-foreground">{s.repo}</span>}
                {s.branch_prefix && (
                  <span className="inline-flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                    <GitBranch className="h-2.5 w-2.5" />
                    {`${s.branch_prefix}*`}
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
                <span>Driver: {s.driver}</span>
                <span>Image: {s.image_ref}</span>
                <span>Egress: {s.egress_mode}</span>
                {s.expires_at && <span>Expires {formatRelative(s.expires_at)}</span>}
              </div>
            </div>
            {destroyable && (
              <DestroyControl
                session={s}
                destroying={destroyingId === s.session_id}
                confirming={confirmingId === s.session_id}
                onAskConfirm={() => onAskConfirm(s.session_id)}
                onCancelConfirm={onCancelConfirm}
                onConfirm={() => onDestroy(s.session_id)}
              />
            )}
          </div>
        )
      })}
    </div>
  )
}

function auditRefsLabel(meta: Record<string, unknown> | undefined): string | null {
  if (!meta) return null
  if (typeof meta.ref === 'string' && meta.ref) return meta.ref
  if (Array.isArray(meta.refs)) {
    const names = meta.refs.filter((r): r is string => typeof r === 'string' && Boolean(r))
    if (names.length > 0) return names.join(', ')
  }
  return null
}

function AuditTrail({ audits }: { audits: SandboxAuditView[] }) {
  if (audits.length === 0) return null
  return (
    <details className="group/audit rounded-lg border border-border/70 bg-muted/15 px-3 py-2 text-xs">
      <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-foreground [&::-webkit-details-marker]:hidden">
        <span className="flex items-center gap-1.5">
          <ShieldCheck className="h-3.5 w-3.5 text-primary" />
          Recent Sandbox &amp; Branch-Guard Audit ({audits.length})
        </span>
        <ChevronRight
          aria-hidden
          className="h-3.5 w-3.5 text-muted-foreground transition-transform group-open/audit:rotate-90"
        />
      </summary>
      <ul className="mt-2 space-y-1.5 border-t border-border/60 pt-2">
        {audits.slice(0, 10).map((evt) => {
          const refsLabel = auditRefsLabel(evt.metadata)
          const repo = typeof evt.metadata?.repo === 'string' ? evt.metadata.repo : null
          const statusCode = typeof evt.metadata?.status === 'number' ? evt.metadata.status : null
          return (
            <li key={evt.id} className="flex items-start justify-between gap-3 py-0.5">
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  {evt.success ? (
                    <CheckCircle2 className="h-3 w-3 shrink-0 text-success" aria-label="Succeeded" />
                  ) : (
                    <XCircle className="h-3 w-3 shrink-0 text-destructive" aria-label="Denied" />
                  )}
                  <span className="shrink-0 font-mono text-[11px] font-medium text-foreground">{evt.action}</span>
                  {statusCode !== null && (
                    <span className="shrink-0 rounded bg-muted px-1 py-0.2 font-mono text-[10px] text-muted-foreground">
                      HTTP {statusCode}
                    </span>
                  )}
                  {repo && <span className="shrink-0 font-mono text-[11px] text-muted-foreground">{repo}</span>}
                  {refsLabel && <span className="shrink-0 font-mono text-[11px] text-muted-foreground">({refsLabel})</span>}
                </div>
                {evt.error_message && (
                  <p className="break-words pl-5 text-[11px] text-destructive/90">{evt.error_message}</p>
                )}
              </div>
              {evt.created_at && (
                <span className="shrink-0 whitespace-nowrap text-[11px] text-muted-foreground">
                  {formatRelative(evt.created_at)}
                </span>
              )}
            </li>
          )
        })}
      </ul>
    </details>
  )
}

export function CodingSandboxesSection() {
  const [status, setStatus] = useState<SandboxStatusView | null>(null)
  const [includeInactive, setIncludeInactive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [destroyingId, setDestroyingId] = useState<string | null>(null)
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const reqSeq = useRef(0)

  const refresh = useCallback(async (withInactive: boolean, keepExistingOnError = false) => {
    const seq = ++reqSeq.current
    setLoading(true)
    try {
      const res = await apiClient.get<unknown>(
        `/api/sandboxes/status?include_inactive=${withInactive ? 'true' : 'false'}`,
      )
      if (seq !== reqSeq.current) return
      if (isSandboxStatus(res)) setStatus(res)
      else if (!keepExistingOnError) setStatus(null)
    } catch {
      if (seq === reqSeq.current && !keepExistingOnError) setStatus(null)
    } finally {
      if (seq === reqSeq.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh(includeInactive)
  }, [includeInactive, refresh])

  if (!status) return null

  const handleDestroy = async (sessionId: string) => {
    setDestroyingId(sessionId)
    setConfirmingId(null)
    setNotice(null)
    try {
      await apiClient.delete(`/api/sandboxes/${encodeURIComponent(sessionId)}`)
      setNotice(`Destroyed sandbox session ${sessionId.slice(0, 8)} and revoked its Git Proxy grants.`)
    } catch (err: unknown) {
      setNotice(err instanceof Error ? err.message : 'Failed to destroy sandbox session.')
    } finally {
      setDestroyingId(null)
      await refresh(includeInactive, true)
    }
  }

  const driverReady = status.allows_coding_sandboxes && status.registered_drivers.length > 0 && status.runner_configured
  const driverLabel = status.registered_drivers.join(', ') || status.default_driver || 'None registered'
  const imagesLabel = status.allowed_images.length > 0 ? status.allowed_images.join(', ') : 'Enforced by the runner'
  const policyDetail =
    status.policy_plane_mode === 'on' ? 'Enforcing all tool approvals' : 'Sandbox tools always ask for approval'

  return (
    <section aria-label="Coding Sandboxes" className="space-y-4 rounded-xl border border-border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Container className="h-4 w-4 text-primary" />
            Coding Sandboxes &amp; Git Branch-Guard Proxy
          </h2>
          <p className="text-xs text-muted-foreground">
            Ephemeral code execution containers with short-lived Git Proxy grants and branch-prefix push enforcement.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={includeInactive}
              onChange={(e) => setIncludeInactive(e.target.checked)}
              className="rounded border-border"
            />
            Show ended
          </label>
          <button
            type="button"
            onClick={() => void refresh(includeInactive, true)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs font-medium hover:bg-muted disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {notice && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {notice}
        </div>
      )}

      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        <StatusTile
          label="Sandbox Runtime"
          value={driverReady ? driverLabel : 'Not ready'}
          ok={driverReady}
          detail={`Edition: ${status.edition}`}
        />
        <StatusTile
          label="Policy Plane"
          value={status.policy_plane_mode.toUpperCase()}
          ok
          detail={policyDetail}
        />
        <StatusTile
          label="Git Branch-Guard Proxy"
          value={status.git_proxy_configured ? 'Configured' : 'Not configured'}
          ok={status.git_proxy_configured}
          detail="Protected branches blocked (403)"
        />
        <StatusTile
          label="Quotas & Images"
          value={`Max ${status.max_concurrent_per_workspace} · TTL ${formatTtl(status.max_ttl_seconds)}`}
          ok
          detail={imagesLabel}
        />
      </div>

      <div className="space-y-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          {includeInactive ? `Recent Sessions (${status.sessions.length})` : `Active Sandboxes (${status.sessions.length})`}
        </h3>
        <SessionsTable
          sessions={status.sessions}
          destroyingId={destroyingId}
          confirmingId={confirmingId}
          onAskConfirm={setConfirmingId}
          onCancelConfirm={() => setConfirmingId(null)}
          onDestroy={(id) => void handleDestroy(id)}
        />
      </div>

      <AuditTrail audits={status.recent_audits} />
    </section>
  )
}
