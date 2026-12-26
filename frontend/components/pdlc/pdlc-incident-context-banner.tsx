'use client'

import { useEffect, useId, useState } from 'react'
import Link from 'next/link'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import {
  getPdlcIncidentContext,
  type PdlcIncidentContextItem,
  type PdlcIncidentContextTestsSummary,
  type PdlcReleaseStatus,
} from '@/lib/api/pdlc'
import { cn } from '@/lib/utils'

export interface PdlcIncidentContextBannerProps {
  readonly roomId?: string
  readonly taskId?: number | string
  readonly enabled?: boolean
  readonly className?: string
}

const RELEASE_STATUS_STYLE: Record<PdlcReleaseStatus, { label: string; status: StatusVariant }> = {
  released: { label: 'Released', status: 'success' },
  verifying: { label: 'Verifying', status: 'info' },
  rolled_back: { label: 'Rolled back', status: 'warning' },
  releasing: { label: 'Releasing', status: 'info' },
  watching: { label: 'Watching', status: 'info' },
  awaiting_approval: { label: 'Awaiting signatures', status: 'warning' },
  failed: { label: 'Failed', status: 'error' },
  pending: { label: 'Pending', status: 'neutral' },
}

function parseTaskId(raw?: number | string): number | null {
  if (typeof raw === 'number') {
    return Number.isSafeInteger(raw) && raw >= 1 ? raw : null
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim()
    if (!/^\d+$/.test(trimmed)) return null
    const parsed = Number(trimmed)
    return Number.isSafeInteger(parsed) && parsed >= 1 ? parsed : null
  }
  return null
}

function formatTestsSummary(summary: PdlcIncidentContextTestsSummary | null): string | null {
  if (!summary) return null
  if (summary.tests_run !== null && summary.tests_run !== undefined) {
    const failed = summary.failed_count ?? 0
    const passedCount = Math.max(0, summary.tests_run - failed)
    if (failed === 0 && summary.passed !== false) {
      return `${passedCount}/${summary.tests_run} passed`
    }
    return `${passedCount}/${summary.tests_run} passed (${failed} failed)`
  }
  return summary.outcome || null
}

const SAFE_PROOF_HREF_RE = /^\/pdlc\/changes\/[A-Za-z0-9._-]+$/

function safeProofHref(url: string | null): string | null {
  if (!url || url.includes('..') || !SAFE_PROOF_HREF_RE.test(url)) return null
  return url
}

function ContextItemRow({ item }: { item: PdlcIncidentContextItem }) {
  const statusBadge = RELEASE_STATUS_STYLE[item.release_status] ?? RELEASE_STATUS_STYLE.pending
  const testsText = formatTestsSummary(item.tests_summary)
  const href = safeProofHref(item.change_proof_url)
  const shortCommit = item.commit_sha ? item.commit_sha.slice(0, 10) : null
  const shortDigest = item.image_digest ? item.image_digest.slice(0, 19) : null

  return (
    <li className="flex flex-wrap items-start justify-between gap-3 rounded-lg border border-border/70 bg-background/80 p-3 text-xs">
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-foreground">{item.app_name}</span>
          <StatusBadge status={statusBadge.status}>{statusBadge.label}</StatusBadge>
          <span className="inline-flex items-center rounded-full border border-border bg-muted/60 px-2 py-0.5 text-[11px] text-muted-foreground">
            {item.link_kind === 'auto' ? 'Auto-linked' : 'Manual link'}
            {item.match_reason ? ` · ${item.match_reason}` : ''}
          </span>
        </div>

        <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-muted-foreground">
          {shortCommit && (
            <span>
              Commit <code className="font-mono text-foreground">{shortCommit}</code>
            </span>
          )}
          {shortDigest && (
            <span>
              Digest <code className="font-mono text-foreground">{shortDigest}</code>
            </span>
          )}
          {testsText && (
            <span>
              Tests: <strong className="text-foreground">{testsText}</strong>
            </span>
          )}
        </div>

        {(item.approved_by.length > 0 || item.signed_by.length > 0) && (
          <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-muted-foreground">
            {item.approved_by.length > 0 && (
              <span>
                Approved by: <strong className="text-foreground">{item.approved_by.join(', ')}</strong>
              </span>
            )}
            {item.signed_by.length > 0 && (
              <span>
                Signed by: <strong className="text-foreground">{item.signed_by.join(', ')}</strong>
              </span>
            )}
          </div>
        )}
      </div>

      {href && (
        <Link
          href={href}
          className="inline-flex shrink-0 items-center rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primary/90 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          What changed?
        </Link>
      )}
    </li>
  )
}

/** US-303: One-click "What changed?" Change Proof context banner for incident rooms and board tickets. */
export function PdlcIncidentContextBanner({
  roomId,
  taskId,
  enabled = true,
  className,
}: PdlcIncidentContextBannerProps) {
  const listId = useId()
  const numericTaskId = parseTaskId(taskId)
  const cleanRoomId = roomId?.trim() || undefined
  const canQuery = enabled && (Boolean(cleanRoomId) || numericTaskId !== null)
  const targetKey = canQuery ? `${cleanRoomId ?? ''}:${numericTaskId ?? ''}` : null
  const [collapsedForKey, setCollapsedForKey] = useState<string | null>(null)
  const expanded = collapsedForKey !== targetKey
  const [fetched, setFetched] = useState<{
    readonly targetKey: string | null
    readonly items: readonly PdlcIncidentContextItem[]
  }>({ targetKey: null, items: [] })

  useEffect(() => {
    if (!targetKey) {
      setFetched((prev) => (prev.items.length === 0 && prev.targetKey === null ? prev : { targetKey: null, items: [] }))
      return
    }
    let active = true
    const load = async () => {
      try {
        const res = await getPdlcIncidentContext({
          ...(cleanRoomId ? { room_id: cleanRoomId } : {}),
          ...(numericTaskId !== null ? { task_id: numericTaskId } : {}),
        })
        if (active) {
          const next = Array.isArray(res?.items) ? res.items : []
          setFetched((prev) => (prev.items.length === 0 && next.length === 0 ? prev : { targetKey, items: next }))
        }
      } catch {
        // Fail silently: never disrupt room or ticket rendering if PDLC is disabled or no link exists.
        if (active) {
          setFetched((prev) => (prev.items.length === 0 ? prev : { targetKey, items: [] }))
        }
      }
    }
    void load()
    return () => {
      active = false
    }
  }, [targetKey, cleanRoomId, numericTaskId])

  const items = targetKey !== null && fetched.targetKey === targetKey ? fetched.items : []
  if (items.length === 0) return null

  const appNames = [...new Set(items.map((item) => item.app_name))].join(', ')
  const primaryHref = items.map((item) => safeProofHref(item.change_proof_url)).find((url): url is string => url !== null) ?? null

  return (
    <aside
      data-testid="pdlc-incident-context-banner"
      aria-label="Linked release changes"
      className={cn('rounded-xl border border-warning/40 bg-warning/10 p-3.5 space-y-2', className)}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="min-w-0 text-xs font-semibold text-foreground">
          {expanded
            ? `Recent release linked to this incident (${items.length})`
            : `Recent release linked to this incident (${items.length}) · ${appNames}`}
        </p>
        <div className="flex shrink-0 items-center gap-2">
          {!expanded && primaryHref && (
            <Link
              href={primaryHref}
              className="inline-flex shrink-0 items-center rounded-md bg-primary px-3 py-1 text-xs font-medium text-primary-foreground hover:bg-primary/90 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              What changed?
            </Link>
          )}
          <button
            type="button"
            aria-expanded={expanded}
            aria-controls={expanded ? listId : undefined}
            onClick={() => setCollapsedForKey((prev) => (prev === targetKey ? null : targetKey))}
            className="inline-flex shrink-0 items-center rounded-md border border-border bg-background/80 px-2.5 py-1 text-xs font-medium text-foreground hover:bg-accent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {expanded ? 'Hide details' : 'Show details'}
          </button>
        </div>
      </div>
      {expanded && (
        <ul id={listId} className="space-y-2">
          {items.map((item) => (
            <ContextItemRow key={item.link_id} item={item} />
          ))}
        </ul>
      )}
    </aside>
  )
}
