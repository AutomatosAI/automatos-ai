'use client'

import { useState } from 'react'

import { ErrorNote, type ErrorNoteText, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import {
  answerPdlcCard,
  type PdlcAgreementInfo,
  type PdlcBuildOutcome,
  type PdlcChangeProof,
  type PdlcPeopleCard,
  type PdlcReviewRoundItem,
} from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'

const BUILD_BADGE: Record<PdlcBuildOutcome, { label: string; status: StatusVariant }> = {
  built: { label: 'Built (unsigned)', status: 'success' },
  skipped: { label: 'Skipped', status: 'neutral' },
  failed: { label: 'Failed', status: 'error' },
  'could not build': { label: 'Could not build', status: 'warning' },
}

function agreementBadge(agreement: PdlcAgreementInfo | null | undefined): { label: string; status: StatusVariant } {
  if (agreement?.cannot_do) return { label: 'Stopped (Rule 9)', status: 'warning' }
  if (agreement?.clear === false) return { label: 'Needs clarification', status: 'warning' }
  if (agreement?.approval_state === 'failed') return { label: 'Declined', status: 'error' }
  if (agreement?.approved) return { label: 'Agreed', status: 'success' }
  return { label: agreement?.approval_state || agreement?.state || 'Pending', status: 'neutral' }
}

function reviewRoundBadge(r: PdlcReviewRoundItem): { label: string; status: StatusVariant } {
  if (r.fix_check_passed === false) return { label: 'Fix check failed', status: 'error' }
  if (r.check_passed === false) return { label: 'Verifier tests failed', status: 'error' }
  if (r.passed === false) return { label: 'Findings', status: 'error' }
  if (r.passed === true) {
    if (r.tests_added && r.check_passed !== true) {
      return { label: r.state || 'Checking verifier tests', status: 'neutral' }
    }
    return { label: 'Passed', status: 'success' }
  }
  return { label: r.state || 'pending', status: 'neutral' }
}

const MERGE_FAILURE_STATES = new Set(['failed', 'stopped', 'cancelled', 'timed_out', 'error'])

function mergeStatusBadge(merge: PdlcChangeProof['merge']): { label: string; status: StatusVariant } {
  if (merge?.merged) return { label: 'Merged', status: 'success' }
  const state = merge?.merge_state ?? ''
  if (MERGE_FAILURE_STATES.has(state) || Boolean(merge?.error)) {
    const isStopped = state === 'stopped' || state === 'cancelled'
    return { label: isStopped ? 'Merge stopped' : 'Merge failed', status: isStopped ? 'warning' : 'error' }
  }
  if (merge?.allowed === false) return { label: 'Merge off (D6)', status: 'neutral' }
  if (merge?.ready) return { label: 'Ready for merge', status: 'info' }
  return { label: state || 'Waiting', status: 'neutral' }
}

function PeopleCardAction({
  runId,
  card,
  confirmLabel,
  declineLabel,
  onAnswered,
}: {
  runId: string
  card: PdlcPeopleCard
  confirmLabel: string
  declineLabel: string
  onAnswered?: () => void
}) {
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorNoteText | null>(null)

  const submit = async (decision: 'done' | 'no') => {
    setBusy(true)
    setError(null)
    try {
      await answerPdlcCard(runId, card.card_id, {
        answer: decision,
        reason: reason.trim() || undefined,
      })
      onAnswered?.()
    } catch (err) {
      setError(errorText(err, 'Could not record response.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="rounded-lg border border-warning/40 bg-background p-3 space-y-2">
      <p className="text-xs font-medium text-foreground">Waiting for {card.from}</p>
      {card.yours ? (
        <div className="space-y-2">
          <Textarea rows={2} placeholder="Optional note" value={reason} onChange={(e) => setReason(e.target.value)} />
          <ErrorNote error={error} />
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={busy} onClick={() => void submit('done')}>{confirmLabel}</Button>
            <Button size="sm" variant="outline" disabled={busy} onClick={() => void submit('no')}>{declineLabel}</Button>
          </div>
        </div>
      ) : (
        <p className="text-xs text-muted-foreground">{card.why_not}</p>
      )}
    </div>
  )
}

/** Ticket intake and US-201 agreement card for ticket-to-merge runs. */
export function TicketAgreementCard({ proof, onRefresh }: { proof: PdlcChangeProof; onRefresh?: () => void }) {
  const ticket = proof.ticket
  const agreement = proof.agreement
  if (!ticket && !agreement) return null
  const badge = agreementBadge(agreement)

  return (
    <section aria-label="Ticket and agreement" data-testid="pdlc-agreement-section" className="rounded-xl border border-border bg-card p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">
          Ticket &amp; agreement {ticket?.number ? `(${ticket.number})` : ''}
        </h2>
        <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
      </div>
      {ticket?.title && (
        <p className="text-sm font-medium text-foreground">
          {ticket.title}
          {ticket.status ? <span className="ml-2 text-xs text-muted-foreground">({ticket.status})</span> : null}
        </p>
      )}
      {agreement?.question && (
        <div role="alert" className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground space-y-1">
          <p className="font-semibold">Clarifying question / stop reason</p>
          <p className="whitespace-pre-wrap">{agreement.question}</p>
        </div>
      )}
      {agreement?.acceptance_criteria && (
        <div className="space-y-1 text-xs">
          <p className="font-semibold text-foreground">Agreed acceptance criteria</p>
          <p className="whitespace-pre-wrap text-muted-foreground">{agreement.acceptance_criteria}</p>
        </div>
      )}
      {agreement?.plan && (
        <div className="space-y-1 text-xs">
          <p className="font-semibold text-foreground">Plan</p>
          <p className="whitespace-pre-wrap text-muted-foreground">{agreement.plan}</p>
        </div>
      )}
      {agreement?.pending_card && (
        <PeopleCardAction
          runId={proof.run_id}
          card={agreement.pending_card}
          confirmLabel="Confirm & start coding"
          declineLabel="Decline"
          onAnswered={onRefresh}
        />
      )}
    </section>
  )
}

/** Coding check rounds (max 2) and blind verification review rounds (max 3) per Rule 8. */
export function RoundsSummaryCard({ proof, onRefresh }: { proof: PdlcChangeProof; onRefresh?: () => void }) {
  const rounds = proof.rounds
  if (!rounds) return null

  return (
    <section aria-label="Coding and blind verification rounds" data-testid="pdlc-rounds-section" className="rounded-xl border border-border bg-card p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Coding &amp; blind verification rounds</h2>
        <StatusBadge status={rounds.escalated ? 'error' : 'neutral'}>
          {rounds.escalated
            ? 'Escalated (Rule 8)'
            : `${rounds.check_rounds.length} check · ${rounds.review_rounds.length} review`}
        </StatusBadge>
      </div>

      {rounds.escalated && rounds.reason && (
        <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-xs text-foreground">
          {rounds.reason}
        </p>
      )}

      {rounds.check_rounds.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-xs font-semibold text-foreground">Check rounds (cap: 2)</p>
          <ul className="space-y-1.5 text-xs">
            {rounds.check_rounds.map((r) => (
              <li key={r.round} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border p-2.5">
                <span className="font-medium text-foreground">
                  Round {r.round}{r.commit ? ` · ${r.commit.slice(0, 10)}` : ''}
                </span>
                <StatusBadge status={r.passed ? 'success' : r.passed === false ? 'error' : 'neutral'}>
                  {r.outcome || r.state || 'pending'}
                </StatusBadge>
              </li>
            ))}
          </ul>
        </div>
      )}

      {rounds.review_rounds.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-xs font-semibold text-foreground">Blind verification rounds (cap: 3)</p>
          <ul className="space-y-1.5 text-xs">
            {rounds.review_rounds.map((r) => {
              const badge = reviewRoundBadge(r)
              return (
                <li key={r.round} className="rounded-lg border border-border p-2.5 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-foreground">
                      Verify round {r.round}{r.tests_added ? ' · added tests' : ''}
                    </span>
                    <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
                  </div>
                  {r.findings && <p className="text-muted-foreground whitespace-pre-wrap">{r.findings}</p>}
                </li>
              )
            })}
          </ul>
        </div>
      )}

      {rounds.escalation_card && (
        <PeopleCardAction
          runId={proof.run_id}
          card={rounds.escalation_card}
          confirmLabel="Acknowledge escalation"
          declineLabel="Stop run"
          onAnswered={onRefresh}
        />
      )}
    </section>
  )
}

/** D5 rootless container build digest card. */
export function ContainerBuildCard({ proof }: { proof: PdlcChangeProof }) {
  const build = proof.container_build
  if (!build) return null

  const buildBadge = build.outcome
    ? BUILD_BADGE[build.outcome]
    : { label: build.state || 'Pending', status: 'neutral' as const }
  const buildFailed =
    build.passed === false || build.outcome === 'failed' || build.outcome === 'could not build'

  return (
    <section aria-label="Rootless container build" data-testid="pdlc-build-section" className="rounded-xl border border-border bg-card p-5 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Rootless container build</h2>
        <StatusBadge status={buildBadge.status}>{buildBadge.label}</StatusBadge>
      </div>
      {build.digest ? (
        <p className="text-xs font-mono break-all text-foreground">Digest: {build.digest}</p>
      ) : (
        <p className="text-xs text-muted-foreground">
          {build.skipped ? 'Container build is disabled for this app.' : 'No container digest recorded yet.'}
        </p>
      )}
      {build.oci_tar_sha256 && (
        <p className="text-xs font-mono break-all text-muted-foreground">OCI tar: {build.oci_tar_sha256}</p>
      )}
      {build.error && <p role="alert" className="text-xs text-destructive">{build.error}</p>}
      {buildFailed && build.log && (
        <details className="rounded-lg border border-border bg-background p-2.5">
          <summary className="cursor-pointer text-xs font-medium text-foreground">Bounded build log</summary>
          <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-muted-foreground">
            {build.log}
          </pre>
        </details>
      )}
    </section>
  )
}

/** D6 safe merge posture card. */
export function MergeStatusCard({ proof }: { proof: PdlcChangeProof }) {
  const merge = proof.merge
  if (!merge) return null
  const mergeBadge = mergeStatusBadge(merge)

  return (
    <section aria-label="Merge status" data-testid="pdlc-merge-section" className="rounded-xl border border-border bg-card p-5 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Merge status</h2>
        <StatusBadge status={mergeBadge.status}>{mergeBadge.label}</StatusBadge>
      </div>
      {merge.merged && merge.sha ? (
        <p className="text-xs font-mono break-all text-foreground">Merged commit: {merge.sha}</p>
      ) : (
        <p className="text-xs text-muted-foreground">
          {merge.reason || 'Workflow merge waits for required approvals and GitHub check.'}
        </p>
      )}
      {merge.error && <p role="alert" className="text-xs text-destructive">{merge.error}</p>}
    </section>
  )
}

/** D5 rootless container build digest and D6 safe merge posture cards. */
export function BuildAndMergeCards({ proof }: { proof: PdlcChangeProof }) {
  if (!proof.container_build && !proof.merge) return null
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <ContainerBuildCard proof={proof} />
      <MergeStatusCard proof={proof} />
    </div>
  )
}
