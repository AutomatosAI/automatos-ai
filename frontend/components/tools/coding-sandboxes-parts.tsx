'use client'

/**
 * PRD-296 Wave 4 — the parts of Coding sandboxes on `/tools`: a readiness tile, the sessions with their one-press
 * Destroy (it asks first), and the recent branch checks. Moved out of coding-sandboxes-section.tsx (PRD-315 4.3).
 */
import { CheckCircle2, ChevronRight, GitBranch, ShieldCheck, Trash2, XCircle } from 'lucide-react'

import { formatRelative } from '@/lib/format-relative'
import type { SandboxAuditView, SandboxSessionView } from './sandbox-types'

const DESTROYABLE_STATUSES = new Set(['active', 'provisioning', 'destroying', 'failed'])

function statusPillClass(status: string): string {
  if (status === 'active') return 'bg-success/15 text-success'
  if (status === 'provisioning') return 'bg-warning/15 text-warning'
  if (status === 'failed') return 'bg-destructive/15 text-destructive'
  return 'bg-muted text-muted-foreground'
}

export function formatTtl(seconds: number): string {
  if (seconds >= 3600) return `${Math.round(seconds / 3600)}h`
  return `${Math.round(seconds / 60)}m`
}

export function StatusTile({ label, value, ok, detail }: { label: string; value: string; ok: boolean; detail?: string }) {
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

export function SessionsTable({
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

export function AuditTrail({ audits }: { audits: SandboxAuditView[] }) {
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
                    <XCircle className="h-3 w-3 shrink-0 text-destructive" aria-label="Did not succeed" />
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
