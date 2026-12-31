'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — the approval card of an automation (`blueprint_approval@1`). It says in plain words what is
 * approved, with the signed build the server found for it, and has one button. The request carries the digest and the commit on screen,
 * so a build that changed since then is refused by the server and never approved unseen.
 */
import { useState } from 'react'
import { ShieldCheck } from 'lucide-react'

import {
  BuildByHand,
  BuildDetails,
  BuildInWords,
  CheckAgain,
  NoBuildYet,
  WRAPPING_BUTTON,
  type TypedBuild,
} from '@/components/pdlc/build-to-approve'
import { PromotionStarted } from '@/components/pdlc/promotion-started'
import { ErrorNote, type ErrorNoteText, LoadFailedNote, StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  approveProdPdlcBlueprint,
  type ApproveProdBlueprintRequest,
  type ApproveProdBlueprintResponse,
  type BlueprintApprovalCardPayload,
} from '@/lib/api/pdlc-blueprints'
import { errorText } from '@/lib/error-text'
import type { AppRollout } from '@/types/pdlc-build'
import { Approved, ConnectFirst, codesOfApproval } from './blueprint-approval-notes'
import { BlueprintWorkflowSummary, blueprintStatusVariant } from './blueprint-approval-summary'
import { SOMEONE_ELSE, isSettled, sayApprove, sayWhatItTurnsOn } from './blueprint-approval-words'
import { useFreshApprovalCard } from './use-fresh-approval-card'

export interface BlueprintApprovalCardProps {
  readonly blueprintId: string
  /** What is known of it already, shown until the fresh copy is there. */
  readonly card: BlueprintApprovalCardPayload | null
  readonly onApproved?: (result: ApproveProdBlueprintResponse) => void
}

type BuildOfRequest = Pick<ApproveProdBlueprintRequest, 'image_digest' | 'commit_sha' | 'source_run_id' | 'release_id'>

function buildToSend({ build }: BlueprintApprovalCardPayload): BuildOfRequest | null {
  if (!build?.available || !build.source_run_id) return null
  return {
    image_digest: build.image_digest,
    commit_sha: build.commit_sha,
    source_run_id: build.source_run_id,
    ...(build.release_id ? { release_id: build.release_id } : {}),
  }
}

/** The build, or why there is none. Read out when it changes. */
function BuildOrReason({ card, isFresh, checking }: {
  readonly card: BlueprintApprovalCardPayload
  readonly isFresh: boolean
  readonly checking: boolean
}) {
  const found = card.build?.available && buildToSend(card) ? card.build : null
  return (
    <div role="status" className="space-y-3">
      {!isFresh && checking ? (
        <p className="text-xs text-muted-foreground">Looking for the newest signed build…</p>
      ) : found ? (
        <>
          {card.app_rollout_says && <p className="text-xs text-foreground">{card.app_rollout_says}</p>}
          <BuildInWords appName={card.app_name} build={found} />
        </>
      ) : (
        <NoBuildYet reason={card.build?.available === false ? card.build.reason : null} />
      )}
    </div>
  )
}

function SayYes({ card, isFresh, checking, busy, onApprove }: {
  readonly card: BlueprintApprovalCardPayload
  readonly isFresh: boolean
  readonly checking: boolean
  readonly busy: boolean
  readonly onApprove: (build: BuildOfRequest) => void
}) {
  const sends = buildToSend(card)
  const held = busy || checking || !isFresh || Boolean(card.connect_app_needed)
  if (card.viewer && !card.viewer.may_approve) {
    return <p data-testid="blueprint-may-not-approve" className="text-xs text-foreground">{card.viewer.reason}</p>
  }
  return (
    <>
      {card.needs_another_person && <p className="text-xs text-muted-foreground">{SOMEONE_ELSE}</p>}
      <Button
        type="button" size="sm" className={WRAPPING_BUTTON} data-testid="blueprint-approve-prod-btn" disabled={held || sends === null}
        onClick={() => { if (sends) onApprove(sends) }}
      >
        {busy ? 'Approving…' : sayApprove(card)}
      </Button>
      <BuildByHand
        of={card.app_name} submitLabel="Approve these details" runRequired knownRunId={card.source_run_id} busy={busy} held={held}
        onSubmit={(typed: TypedBuild) => onApprove({ image_digest: typed.imageDigest, commit_sha: typed.commitSha, source_run_id: typed.sourceRunId })}
      />
    </>
  )
}

function CardHead({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-2">
      <div className="min-w-0 space-y-0.5">
        <p className="break-words text-xs font-mono text-muted-foreground">{card.app_name}</p>
        <h3 className="flex items-center gap-1.5 text-sm font-semibold text-foreground">
          <ShieldCheck className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
          <span className="min-w-0 break-words">{isSettled(card.status) ? 'Automation' : 'Approve the automation'} · {card.trigger_event}</span>
        </h3>
      </div>
      <StatusBadge status={blueprintStatusVariant(card.status)}>{card.status.replace(/_/g, ' ')}</StatusBadge>
    </div>
  )
}

function useApprove(
  blueprintId: string,
  replace: (card: BlueprintApprovalCardPayload) => void,
  checkAgain: () => Promise<void>,
  onApproved?: (result: ApproveProdBlueprintResponse) => void,
) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorNoteText | null>(null)
  const [approved, setApproved] = useState<{ result: ApproveProdBlueprintResponse; rollout: AppRollout | null } | null>(null)

  const approve = async (card: BlueprintApprovalCardPayload, build: BuildOfRequest) => {
    setBusy(true)
    setError(null)
    try {
      const result = await approveProdPdlcBlueprint(blueprintId, {
        ...build,
        ...(card.approval_grant_id ? { approval_grant_id: card.approval_grant_id } : {}),
        confirm_approve: true,
      })
      setApproved({ result, rollout: card.app_rollout ?? null })
      replace(result.approval_card)
      onApproved?.(result)
    } catch (err) {
      setError(errorText(err, 'Could not approve this automation for production.'))
      void checkAgain() // what was refused is out of date: the newest state, next to why it was refused
    } finally {
      setBusy(false)
    }
  }
  return { busy, error, approved, approve, forgetError: () => setError(null) }
}

const FRAME = 'rounded-xl border border-border bg-card p-4 space-y-3'

export function BlueprintApprovalCard({ blueprintId, card: given, onApproved }: BlueprintApprovalCardProps) {
  const { card, isFresh, checking, loadError, checkAgain, replace } = useFreshApprovalCard(blueprintId, given)
  const { busy, error, approved, approve, forgetError } = useApprove(blueprintId, replace, checkAgain, onApproved)
  const look = () => {
    forgetError()
    void checkAgain()
  }
  const loadFailed = <LoadFailedNote error={loadError} loading={checking} onRetry={look} />
  if (!card) {
    return (
      <article data-testid="blueprint-approval-card" className={FRAME}>
        {loadError ? loadFailed : <p role="status" className="text-xs text-muted-foreground">Loading this approval…</p>}
      </article>
    )
  }

  const settled = isSettled(card.status)
  const isOn = card.status.toLowerCase() === 'active'
  const linkIsShown = Boolean(approved && !approved.result.renewed && approved.result.promotion?.gitops_pr_url)
  const refusal = typeof error === 'string' ? error : error?.message
  // The newest look can give the same reason in place of the build: it is said once.
  const saidAbove = card.build?.available === false && card.build.reason === refusal
  const codes = card.approved_build ?? (card.build?.available ? card.build : null)
  return (
    <article aria-label={`Automation approval: ${card.app_name} (${card.trigger_event})`} data-testid="blueprint-approval-card" className={FRAME}>
      <CardHead card={card} />
      {!settled && <p className="text-xs text-foreground">{sayWhatItTurnsOn(card)}</p>}
      <BlueprintWorkflowSummary card={card} />
      {!settled && card.connect_app_needed && <ConnectFirst card={card} />}
      {approved && <Approved {...approved} />}
      <div className="space-y-3 border-t border-border pt-3">
        {!isOn && <BuildOrReason card={card} isFresh={isFresh} checking={checking} />}
        {isOn && card.pull_request && !linkIsShown && (
          <p data-testid="blueprint-pull-request" className="text-xs text-foreground">
            <PromotionStarted envName="prod" rollout={null} pullRequest={card.pull_request} />
          </p>
        )}
        {codes && <BuildDetails build={codes} more={approved ? codesOfApproval(approved.result) : []} />}
        {!settled && <SayYes card={card} isFresh={isFresh} checking={checking} busy={busy} onApprove={(build) => void approve(card, build)} />}
        {!saidAbove && <ErrorNote error={error} />}
        {loadFailed}
        {!loadError && <CheckAgain checking={checking} disabled={busy} onCheckAgain={look} />}
      </div>
    </article>
  )
}
