'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — the approval card of an automation (`blueprint_approval@1`). It says in plain words what is
 * approved, with the signed build the server found for it, and has one button. The request carries the digest and the commit on screen.
 */
import { useEffect, useState } from 'react'
import { AlertTriangle, CheckCircle2, ShieldCheck } from 'lucide-react'

import { BuildByHand, BuildInWords, NoBuildYet, type TypedBuild } from '@/components/pdlc/build-to-approve'
import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  approveProdPdlcBlueprint,
  getPdlcBlueprint,
  type ApproveProdBlueprintRequest,
  type ApproveProdBlueprintResponse,
  type BlueprintApprovalCardPayload,
} from '@/lib/api/pdlc-blueprints'
import {
  BlueprintWorkflowSummary,
  blueprintStatusVariant,
  extractBlueprintError,
} from './blueprint-approval-summary'
import { SOMEONE_ELSE, sayApprove, sayWhatItTurnsOn, sayWhatTheAppDoes } from './blueprint-approval-words'

export interface BlueprintApprovalCardProps {
  readonly card: BlueprintApprovalCardPayload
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

/** The card as it was given, until somebody checks again. A card in a chat stays as it was on the day it was sent. */
function useFreshCard(given: BlueprintApprovalCardPayload) {
  const [fresh, setFresh] = useState<BlueprintApprovalCardPayload | null>(null)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const version = [given.blueprint_id, given.status, given.build?.available && given.build.image_digest].join('|')

  useEffect(() => setFresh(null), [version])

  const checkAgain = async () => {
    setChecking(true)
    setError(null)
    try {
      setFresh((await getPdlcBlueprint(given.blueprint_id)).approval_card)
    } catch (err) {
      setError(extractBlueprintError(err, 'Could not look for a signed build. Try again.'))
    } finally {
      setChecking(false)
    }
  }
  return { card: fresh ?? given, checking, checkError: error, checkAgain }
}

function ConnectFirst({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  return (
    <div role="alert" data-testid="blueprint-connect-app-warning" className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
      <p>
        Write OAuth authorization (<span className="font-mono">{card.required_scope_tier}</span>) is required for{' '}
        <span className="font-mono">{card.connector_action}</span> before production approval can proceed.
      </p>
    </div>
  )
}

function Approved({ result }: { readonly result: ApproveProdBlueprintResponse }) {
  return (
    <div role="status" data-testid="blueprint-approved-status" className="flex items-start gap-2 rounded-lg border border-success/40 bg-success/10 p-3 text-xs text-foreground">
      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
      <div className="min-w-0 space-y-0.5">
        <p>The automation is on in production.</p>
        <p className="break-words text-muted-foreground">
          Grant #{result.approval_grant_id} · Workflow <span className="font-mono">{result.prod_workflow_id}</span> · Secret fingerprint{' '}
          <span className="font-mono">{result.secret_fingerprint_sha256.slice(0, 12)}…</span>
        </p>
      </div>
    </div>
  )
}

function WhatIsApproved({ card, busy, checking, onCheckAgain, onApprove }: {
  readonly card: BlueprintApprovalCardPayload
  readonly busy: boolean
  readonly checking: boolean
  readonly onCheckAgain: () => void
  readonly onApprove: (build: BuildOfRequest) => void
}) {
  const sends = buildToSend(card)
  const held = busy || checking || Boolean(card.connect_app_needed)
  return (
    <div className="space-y-3 border-t border-border pt-3">
      {card.build?.available && sends ? (
        <>
          <p className="text-xs text-foreground">{sayWhatTheAppDoes(card)}</p>
          <BuildInWords appName={card.app_name} build={card.build} />
        </>
      ) : (
        <NoBuildYet reason={card.build?.available === false ? card.build.reason : null} checking={checking} onCheckAgain={onCheckAgain} />
      )}
      {card.needs_another_person && <p className="text-xs text-muted-foreground">{SOMEONE_ELSE}</p>}
      <Button
        type="button" size="sm" data-testid="blueprint-approve-prod-btn" disabled={held || sends === null}
        onClick={() => { if (sends) onApprove(sends) }}
      >
        {busy ? 'Approving…' : sayApprove(card)}
      </Button>
      <BuildByHand
        of={card.app_name} submitLabel={`${sayApprove(card)} with these details`} runRequired knownRunId={card.source_run_id} disabled={held}
        onSubmit={(typed: TypedBuild) => onApprove({ image_digest: typed.imageDigest, commit_sha: typed.commitSha, source_run_id: typed.sourceRunId })}
      />
    </div>
  )
}

export function BlueprintApprovalCard({ card: given, onApproved }: BlueprintApprovalCardProps) {
  const { card, checking, checkError, checkAgain } = useFreshCard(given)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [approved, setApproved] = useState<ApproveProdBlueprintResponse | null>(null)
  const status = approved ? 'active' : card.status

  const approve = async (build: BuildOfRequest) => {
    setBusy(true)
    setError(null)
    try {
      const res = await approveProdPdlcBlueprint(card.blueprint_id, {
        ...build,
        ...(card.approval_grant_id ? { approval_grant_id: card.approval_grant_id } : {}),
        confirm_approve: true,
      })
      setApproved(res)
      onApproved?.(res)
    } catch (err) {
      setError(extractBlueprintError(err, 'Could not approve this automation for production.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <article
      aria-label={`Automation approval: ${card.app_name} (${card.trigger_event})`}
      data-testid="blueprint-approval-card"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <p className="text-xs font-mono text-muted-foreground">{card.app_name}</p>
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-foreground">
            <ShieldCheck className="h-4 w-4 text-primary" aria-hidden="true" />
            Approve the automation · {card.trigger_event}
          </h3>
        </div>
        <StatusBadge status={blueprintStatusVariant(status)}>{status.replace(/_/g, ' ')}</StatusBadge>
      </div>
      {status.toLowerCase() !== 'active' && <p className="text-xs text-foreground">{sayWhatItTurnsOn(card)}</p>}
      <BlueprintWorkflowSummary card={card} />
      {card.connect_app_needed && <ConnectFirst card={card} />}
      {approved && <Approved result={approved} />}
      {status.toLowerCase() !== 'active' && (
        <WhatIsApproved
          card={card} busy={busy} checking={checking}
          onCheckAgain={() => void checkAgain()} onApprove={(build) => void approve(build)}
        />
      )}
      {(error ?? checkError) && <p role="alert" className="text-xs text-destructive">{error ?? checkError}</p>}
    </article>
  )
}
