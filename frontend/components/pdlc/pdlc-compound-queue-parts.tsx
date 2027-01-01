'use client'

import { useState, type ReactNode } from 'react'

import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { PdlcAcademyDrill, PdlcCompoundLearning } from '@/lib/api/pdlc-compound'
import { useCanActPdlc, useCanManagePdlc } from './pdlc-change-proof-helpers'
import {
  CompoundDiffPreview,
  ConflictStaleBanner,
  DrillPreviewSection,
  formatStageBLabel,
  isSafeHttpUrl,
} from './pdlc-compound-queue-sections'
import { lessonBadge, lessonLine, lessonWhy, olderLineStays } from './pdlc-compound-words'
import { EngineersPart, SaidLine } from './front/front-parts'

const TERMINAL_STATUSES = new Set(['merged', 'rejected', 'superseded'])

export function canProposePr(item: PdlcCompoundLearning): boolean {
  if (item.decision === 'REJECT' || item.decision === 'HOLD_FOR_HUMAN') return false
  if (TERMINAL_STATUSES.has(item.status) || item.status === 'applied_to_memory') return false
  if (item.decision === 'SUPERSEDE_REQUIRED' && item.supersede_approval_grant_id == null) return false
  return true
}

export function isProposePrDisabled(item: PdlcCompoundLearning, busy: boolean): boolean {
  return busy || !canProposePr(item)
}

function canSupersedeAction(item: PdlcCompoundLearning): boolean {
  return item.decision === 'SUPERSEDE_REQUIRED' && !TERMINAL_STATUSES.has(item.status)
}

export interface CompoundQueueCardProps {
  item: PdlcCompoundLearning
  busy: boolean
  patchDiff?: string
  onApproveSupersede: (learningId: string, reason: string) => void | Promise<unknown>
  onProposePr: (learningId: string) => void | Promise<unknown>
  onReject: (learningId: string, reason: string) => void | Promise<unknown>
  onLoadDrill: (learningId: string) => Promise<PdlcAcademyDrill>
}

type DecisionProps = Pick<CompoundQueueCardProps, 'item' | 'busy' | 'onApproveSupersede' | 'onProposePr' | 'onReject'>

function DecisionButtons({ item, busy, showSupersede, onKeep, onReason }: {
  item: PdlcCompoundLearning
  busy: boolean
  showSupersede: boolean
  onKeep: () => void
  onReason: (action: 'supersede' | 'reject') => void
}) {
  const replaceLabel = item.supersede_approval_grant_id == null ? 'Allow it to replace the older rule' : 'Allow the replacement again'
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {showSupersede && (
        <Button type="button" variant="outline" size="sm" className="h-auto min-h-[36px] whitespace-normal" disabled={busy} onClick={() => onReason('supersede')}>
          {replaceLabel}
        </Button>
      )}
      <Button type="button" variant="secondary" size="sm" disabled={isProposePrDisabled(item, busy)} onClick={onKeep}>
        Keep
      </Button>
      <Button type="button" variant="outline" size="sm" disabled={busy || TERMINAL_STATUSES.has(item.status)} onClick={() => onReason('reject')}>
        Drop
      </Button>
    </div>
  )
}

function ReasonActions({ item, busy, onApproveSupersede, onProposePr, onReject }: DecisionProps) {
  const canManage = useCanManagePdlc()
  const [reason, setReason] = useState('')
  const [validationError, setValidationError] = useState<string | null>(null)
  const showSupersede = canSupersedeAction(item) && canManage

  const handleReasonAction = (action: 'supersede' | 'reject') => {
    const trimmed = reason.trim()
    if (!trimmed) {
      setValidationError(action === 'supersede' ? 'Write why before you allow the replacement.' : 'Write why before you drop it.')
      return
    }
    setValidationError(null)
    void (action === 'supersede' ? onApproveSupersede(item.id, trimmed) : onReject(item.id, trimmed))
  }

  return (
    <div className="space-y-2 border-t border-border pt-3">
      <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
        <Input
          aria-label={`Reason for ${item.title}`}
          data-testid={`compound-reason-${item.id}`}
          placeholder={showSupersede ? 'Why? (needed to drop it, or to allow the replacement)' : 'Why? (needed to drop it)'}
          value={reason}
          onChange={(e) => {
            setReason(e.target.value)
            if (validationError) setValidationError(null)
          }}
          disabled={busy}
          className="h-9 min-w-0 text-xs sm:flex-1"
        />
        <DecisionButtons
          item={item}
          busy={busy}
          showSupersede={showSupersede}
          onKeep={() => void onProposePr(item.id)}
          onReason={handleReasonAction}
        />
      </div>
      {validationError && (
        <p role="alert" data-testid={`compound-validation-${item.id}`} className="text-xs text-destructive">
          {validationError}
        </p>
      )}
    </div>
  )
}

function LessonEngineers({ item, patchDiff, onLoadDrill }: Pick<CompoundQueueCardProps, 'item' | 'patchDiff' | 'onLoadDrill'>) {
  const draftRef = item.proposed_pr_url && !isSafeHttpUrl(item.proposed_pr_url) ? item.proposed_pr_url : null
  return (
    <EngineersPart level={3}>
      <dl className="space-y-1 text-xs">
        <Fact name="Kind" value={item.kind} />
        <Fact name="File it would change" value={item.target_artifact} />
        <Fact name="Decision" value={`${item.decision} · ${formatStageBLabel(item)}`} />
        <Fact name="Status" value={item.status} />
        {item.reason_code && <Fact name="Reason code" value={item.reason_code} />}
        {item.explanation && <Fact name="Explanation" value={item.explanation} />}
        {item.patch_diff_sha256 && (
          <Fact name="Change" value={<span data-testid={`compound-sha-${item.id}`}>sha256:{item.patch_diff_sha256.slice(0, 12)}</span>} />
        )}
        {draftRef && <Fact name="Draft" value={<span data-testid={`compound-draft-ref-${item.id}`}>{draftRef}</span>} />}
      </dl>
      <ConflictStaleBanner item={item} />
      {patchDiff && <CompoundDiffPreview itemId={item.id} patchDiff={patchDiff} />}
      {item.has_academy_drill && <DrillPreviewSection item={item} onLoadDrill={onLoadDrill} />}
    </EngineersPart>
  )
}

function Fact({ name, value }: { name: string; value: ReactNode }) {
  return (
    <div className="flex flex-wrap gap-x-2">
      <dt className="text-muted-foreground">{name}</dt>
      <dd className="min-w-0 break-all font-mono text-foreground">{value}</dd>
    </div>
  )
}

export function CompoundQueueCard(props: CompoundQueueCardProps) {
  const { item } = props
  const canAct = useCanActPdlc()
  const canManage = useCanManagePdlc()
  const badge = lessonBadge(item)
  const why = item.status === 'pending' || item.decision === 'REJECT' ? lessonWhy(item.reason_code) : null
  const safePrUrl = isSafeHttpUrl(item.proposed_pr_url) ? item.proposed_pr_url : null

  return (
    <article
      aria-label={item.title}
      data-testid={`compound-card-${item.id}`}
      className="min-w-0 space-y-3 rounded-lg border border-border bg-background/60 p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h3 className="min-w-0 break-words text-sm font-semibold text-foreground">{item.title}</h3>
        <StatusBadge size="sm" status={badge.status}>{badge.words}</StatusBadge>
      </div>
      <p className="break-words text-xs text-foreground">{item.statement}</p>
      {why && <p className="text-xs text-muted-foreground">{why}</p>}
      <SaidLine className="text-xs text-foreground">{lessonLine(item, canManage)}</SaidLine>
      {olderLineStays(item) && (
        <p className="text-xs text-muted-foreground">The older rule stays written down until someone takes it out.</p>
      )}
      {safePrUrl && (
        <a href={safePrUrl} target="_blank" rel="noreferrer" className="inline-block text-xs text-primary underline underline-offset-2">
          See the proposed change on GitHub
        </a>
      )}
      {canAct && <ReasonActions {...props} />}
      <LessonEngineers item={item} patchDiff={props.patchDiff} onLoadDrill={props.onLoadDrill} />
    </article>
  )
}
