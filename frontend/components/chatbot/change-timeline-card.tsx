'use client'

/**
 * PRD-326 Wave 1 (US-104) — Inline chat & Studio card for `change_timeline@1`.
 * Shows plain-English progress, ordered stage indicators, links to PR/Scorecard/Studio,
 * and an explicit action callout whenever a stage requires human input.
 */
import Link from 'next/link'
import { AlertTriangle, CheckCircle2, Circle, Clock, ExternalLink, RotateCcw, XCircle } from 'lucide-react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import type {
  ChangeTimelinePayload,
  ChangeTimelineStage,
  ChangeTimelineStageItem,
  ChangeTimelineStageStatus,
} from '@/lib/api/pdlc-environments'
import { safeHref } from '@/lib/chat/change-timeline-part'

const STAGE_STATUS_META: Record<ChangeTimelineStageStatus, { label: string; badge: StatusVariant }> = {
  completed: { label: 'Done', badge: 'success' },
  in_progress: { label: 'In progress', badge: 'info' },
  action_required: { label: 'Action required', badge: 'warning' },
  pending: { label: 'Pending', badge: 'neutral' },
  failed: { label: 'Failed', badge: 'error' },
  rolled_back: { label: 'Rolled back', badge: 'error' },
}

function overallBadgeOf(status: string): StatusVariant {
  const s = status.toLowerCase()
  if (s === 'live' || s === 'completed' || s === 'released') return 'success'
  if (s.includes('fail') || s.includes('rollback') || s === 'rolled_back') return 'error'
  if (s.includes('approval') || s.includes('action')) return 'warning'
  if (s.includes('progress') || s.includes('running') || s.includes('deploy')) return 'info'
  return 'neutral'
}

function learningStatusBadgeOf(status?: string): StatusVariant {
  const s = (status ?? '').toLowerCase()
  if (s === 'merged' || s === 'applied_to_memory') return 'success'
  if (s === 'patch_proposed') return 'info'
  if (s === 'rejected') return 'error'
  if (s === 'superseded') return 'warning'
  return 'neutral'
}

function StageIcon({ status }: { readonly status: ChangeTimelineStageStatus }) {
  if (status === 'completed') return <CheckCircle2 className="h-4 w-4 shrink-0 text-success" aria-hidden="true" />
  if (status === 'in_progress') return <Clock className="h-4 w-4 shrink-0 text-info" aria-hidden="true" />
  if (status === 'action_required') return <AlertTriangle className="h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
  if (status === 'failed') return <XCircle className="h-4 w-4 shrink-0 text-destructive" aria-hidden="true" />
  if (status === 'rolled_back') return <RotateCcw className="h-4 w-4 shrink-0 text-destructive" aria-hidden="true" />
  return <Circle className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
}

function StageHrefLink({ href, label }: { readonly href: string; readonly label: string }) {
  const cleaned = safeHref(href)
  if (!cleaned) return null
  if (cleaned.startsWith('https://')) {
    return (
      <a
        href={cleaned}
        target="_blank"
        rel="noreferrer"
        className="inline-flex items-center gap-1 text-xs text-primary underline underline-offset-2"
      >
        {label}
        <ExternalLink className="h-3 w-3" aria-hidden="true" />
      </a>
    )
  }
  return (
    <Link href={cleaned} className="text-xs text-primary underline underline-offset-2">
      {label}
    </Link>
  )
}

function LearningItemBadge({ item }: { readonly item: ChangeTimelineStageItem }) {
  const cleaned = safeHref(item.href)
  const content = (
    <>
      {item.kind && (
        <span className="font-mono text-[11px] text-muted-foreground">{item.kind.replace(/_/g, ' ')}</span>
      )}
      <span className="font-medium">{item.title}</span>
      {item.status && (
        <StatusBadge status={learningStatusBadgeOf(item.status)}>
          {item.status.replace(/_/g, ' ')}
        </StatusBadge>
      )}
    </>
  )
  const baseClass =
    'inline-flex flex-wrap items-center gap-1.5 rounded-md border border-border bg-card px-2 py-1 text-xs'

  if (!cleaned) {
    return (
      <span data-testid={`timeline-learning-item-${item.id}`} className={`${baseClass} text-foreground`}>
        {content}
      </span>
    )
  }
  if (cleaned.startsWith('https://')) {
    return (
      <a
        href={cleaned}
        target="_blank"
        rel="noreferrer"
        data-testid={`timeline-learning-item-${item.id}`}
        className={`${baseClass} text-primary hover:bg-muted/50`}
      >
        {content}
        <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
      </a>
    )
  }
  return (
    <Link
      href={cleaned}
      data-testid={`timeline-learning-item-${item.id}`}
      className={`${baseClass} text-primary hover:bg-muted/50`}
    >
      {content}
    </Link>
  )
}

function firstSafeItemHref(items?: readonly ChangeTimelineStageItem[]): string | null {
  if (!items) return null
  for (const item of items) {
    const cleaned = safeHref(item.href)
    if (cleaned) return cleaned
  }
  return null
}

function StageRow({
  stage,
  showLearningItems,
}: {
  readonly stage: ChangeTimelineStage
  readonly showLearningItems: boolean
}) {
  const meta = STAGE_STATUS_META[stage.status] ?? STAGE_STATUS_META.pending
  const items = stage.key === 'learnings' ? stage.items : undefined
  const badgeCount = typeof stage.count === 'number' ? stage.count : items?.length
  const compactHref = safeHref(stage.href) ?? (showLearningItems ? null : firstSafeItemHref(items))
  const compactLabel = safeHref(stage.href)
    ? 'Open'
    : items && items.length === 1
      ? 'View learning'
      : 'View learnings'

  return (
    <li
      data-testid={`timeline-stage-${stage.key}`}
      data-status={stage.status}
      className="space-y-2 rounded-lg border border-border bg-muted/20 px-3 py-2 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <StageIcon status={stage.status} />
          <div className="min-w-0">
            <p className="font-medium text-foreground">{stage.label}</p>
            {stage.ref && <p className="text-muted-foreground">{stage.ref}</p>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {typeof badgeCount === 'number' && <StatusBadge status="neutral">{badgeCount}</StatusBadge>}
          {compactHref && <StageHrefLink href={compactHref} label={compactLabel} />}
          <StatusBadge status={meta.badge}>{meta.label}</StatusBadge>
        </div>
      </div>

      {showLearningItems && items && items.length > 0 && (
        <div
          data-testid="timeline-learnings-items"
          className="flex flex-wrap gap-1.5 border-t border-border/60 pt-2"
        >
          {items.map((item) => (
            <LearningItemBadge key={item.id} item={item} />
          ))}
        </div>
      )}
    </li>
  )
}

export interface ChangeTimelineCardProps {
  readonly timeline: ChangeTimelinePayload
  readonly showStudioLink?: boolean
  readonly showLearningItems?: boolean
}

export function ChangeTimelineCard({
  timeline,
  showStudioLink = true,
  showLearningItems = false,
}: ChangeTimelineCardProps) {
  const actionStages = timeline.stages.filter((s) => s.status === 'action_required')
  const studioHref = `/pdlc/changes/${encodeURIComponent(timeline.run_id)}`
  const bridge = timeline.deploy_bridge

  return (
    <article
      aria-label={`Change timeline: ${timeline.title}`}
      data-testid="change-timeline-card"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          {timeline.app_name && (
            <p className="text-xs font-mono text-muted-foreground">{timeline.app_name}</p>
          )}
          <h3 className="text-sm font-semibold text-foreground">{timeline.title}</h3>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {bridge?.mode && <StatusBadge status="neutral">{bridge.mode}</StatusBadge>}
          <StatusBadge status={overallBadgeOf(timeline.overall_status)}>
            {timeline.overall_status.replace(/_/g, ' ')}
          </StatusBadge>
        </div>
      </div>

      {timeline.plain_english_summary && (
        <p data-testid="timeline-summary" className="text-xs text-muted-foreground">
          {timeline.plain_english_summary}
        </p>
      )}

      {actionStages.length > 0 && (
        <div
          role="status"
          data-testid="timeline-action-callout"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-foreground"
        >
          <span>
            Action needed: <strong>{actionStages.map((s) => s.label).join(', ')}</strong>
            {actionStages[0]?.approval_grant_id ? ` (Grant #${actionStages[0].approval_grant_id})` : ''}
          </span>
          <Link href={studioHref} className="font-medium text-primary underline underline-offset-2">
            Review in PDLC Studio
          </Link>
        </div>
      )}

      <ol className="space-y-1.5">
        {timeline.stages.map((stage) => (
          <StageRow key={stage.key} stage={stage} showLearningItems={showLearningItems} />
        ))}
      </ol>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {showStudioLink && <StageHrefLink href={studioHref} label="Open in PDLC Studio" />}
          {bridge?.gitops_pr_url && <StageHrefLink href={bridge.gitops_pr_url} label="GitOps PR" />}
        </div>
        {timeline.updated_at && (
          <span className="font-mono text-muted-foreground">Updated {timeline.updated_at}</span>
        )}
      </div>
    </article>
  )
}
