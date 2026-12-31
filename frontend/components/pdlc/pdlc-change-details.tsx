'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'

import { ErrorNote, type ErrorNoteText, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import {
  answerPdlcCard,
  type PdlcChangeProof,
  type PdlcCheckOutcome,
  type PdlcPendingCard,
  type PdlcRiskTier,
} from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'
import {
  ChangeProofVerdictStrip,
  filterDuplicateChangedTestReasons,
  formatUtcTimestamp,
} from './pdlc-change-proof-helpers'
import {
  AlertRulesProofCard,
  LinkedIncidentsCard,
  ReleaseAndRollbackCard,
  SignedBuildProvenanceCard,
} from './pdlc-release-proof-cards'
import { ContainerBuildCard, MergeStatusCard, RoundsSummaryCard, TicketAgreementCard } from './pdlc-ticket-proof-cards'
import { PdlcChangeTimeline } from './pdlc-change-timeline'
import { PdlcScorecardPanel } from './pdlc-scorecard-panel'
import { PdlcSpecManifestPanel } from './pdlc-spec-manifest-panel'

const RISK_STYLE: Record<PdlcRiskTier, { label: string; status: StatusVariant }> = {
  sensitive: { label: 'Sensitive risk', status: 'error' },
  standard: { label: 'Standard risk', status: 'warning' },
  routine: { label: 'Routine risk', status: 'info' },
}

const CHECK_STYLE: Record<PdlcCheckOutcome, { label: string; status: StatusVariant }> = {
  passed: { label: 'Passed', status: 'success' },
  'passed (uncounted)': { label: 'Passed (uncounted)', status: 'warning' },
  failed: { label: 'Failed', status: 'error' },
  'no tests found': { label: 'No tests found', status: 'error' },
  'could not check': { label: 'Could not check', status: 'warning' },
}

/** PRD-321 §10: Always lead with risk, what failed, and what changed in tests — never a green tick. */
function RiskBannerCard({ proof }: { proof: PdlcChangeProof }) {
  const tier = proof.risk.tier
  const badge = tier ? RISK_STYLE[tier] : { label: 'Risk pending', status: 'neutral' as const }
  const visibleReasons = filterDuplicateChangedTestReasons(proof.risk.reasons, proof.risk.changed_tests)
  const hasRiskDetails = visibleReasons.length > 0 || proof.risk.changed_tests.length > 0

  return (
    <section aria-label="Risk assessment" data-testid="pdlc-risk-section" className="rounded-xl border border-border bg-card p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold text-foreground">Risk &amp; what changed in tests</h2>
        <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
      </div>
      {visibleReasons.length > 0 && (
        <ul className="list-disc pl-5 space-y-1 text-sm text-foreground">
          {visibleReasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      )}
      {!hasRiskDetails && (
        <p className="text-sm text-muted-foreground">Risk evaluation has not completed yet.</p>
      )}
      {proof.risk.changed_tests.length > 0 && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 space-y-1">
          <p className="text-xs font-semibold text-foreground">Changed or removed test files</p>
          <ul className="list-disc pl-5 text-xs font-mono text-foreground">
            {proof.risk.changed_tests.map((file) => (
              <li key={file}>{file}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

function TestProofCard({ proof }: { proof: PdlcChangeProof }) {
  const outcome = proof.check.outcome
  const badge = outcome ? CHECK_STYLE[outcome] : { label: proof.check.state || 'Pending', status: 'neutral' as const }
  const isUncounted = outcome === 'passed (uncounted)' || proof.check.counted === false

  return (
    <section aria-label="Test proof" data-testid="pdlc-check-section" className="rounded-xl border border-border bg-card p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Test proof</h2>
        <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
      </div>

      <dl className="grid gap-3 text-sm sm:grid-cols-3">
        <div>
          <dt className="text-xs text-muted-foreground">Commit</dt>
          <dd className="font-mono text-foreground">{proof.check.commit ? proof.check.commit.slice(0, 12) : '—'}</dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">Tests run</dt>
          <dd className="text-foreground">
            {isUncounted
              ? 'Uncounted — exit code only'
              : proof.check.tests_run !== null
                ? String(proof.check.tests_run)
                : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">Failed</dt>
          <dd className="text-foreground">
            {proof.check.failed_count !== null ? String(proof.check.failed_count) : '—'}
          </dd>
        </div>
      </dl>

      {isUncounted && outcome === 'passed (uncounted)' && (
        <p className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
          Uncounted — exit code only. Configure a JUnit XML report path on the app so Automatos can verify exact test counts.
        </p>
      )}

      {proof.check.new_failed_tests.length > 0 && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 space-y-1">
          <p className="text-xs font-semibold text-foreground">New failures on this change</p>
          <ul className="list-disc pl-5 text-xs font-mono text-foreground">
            {proof.check.new_failed_tests.map((testName) => (
              <li key={testName}>{testName}</li>
            ))}
          </ul>
        </div>
      )}

      {proof.check.main_failed_tests.length > 0 && (
        <div className="rounded-lg border border-border bg-muted/40 p-3 space-y-1">
          <p className="text-xs font-semibold text-foreground">Pre-existing failures also failing on main</p>
          <ul className="list-disc pl-5 text-xs font-mono text-muted-foreground">
            {proof.check.main_failed_tests.map((testName) => (
              <li key={testName}>{testName}</li>
            ))}
          </ul>
        </div>
      )}

      {proof.check.log && (
        <details className="rounded-lg border border-border bg-background p-3">
          <summary className="cursor-pointer text-xs font-medium text-foreground">Bounded sandbox log</summary>
          <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-muted-foreground">
            {proof.check.log}
          </pre>
        </details>
      )}
    </section>
  )
}

function PendingCardAction({
  runId,
  card,
  barred,
  onAnswered,
}: {
  runId: string
  card: PdlcPendingCard
  /** Why nobody can say yes to it now, as the top of the page says. Saying no stays possible. */
  barred: string | null
  onAnswered: () => void
}) {
  const [reason, setReason] = useState('')
  const [notAuthor, setNotAuthor] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorNoteText | null>(null)
  const needsConfirm = card.unlinked_authors.length > 0 && !card.asker_may

  const submit = async (decision: 'yes' | 'no') => {
    setBusy(true)
    setError(null)
    try {
      await answerPdlcCard(runId, card.card_id, {
        answer: decision,
        reason: reason.trim() || undefined,
        not_an_author: notAuthor,
      })
      onAnswered()
    } catch (err) {
      setError(errorText(err, 'Could not record decision.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="rounded-lg border border-warning/40 bg-background p-3 space-y-2.5">
      <p className="text-sm font-medium text-foreground">
        Waiting for {card.from} ({card.still_needed} needed)
      </p>
      {card.yours ? (
        <div className="space-y-2">
          {needsConfirm && (
            <label className="flex items-start gap-2 text-xs text-foreground">
              <input type="checkbox" checked={notAuthor} onChange={(e) => setNotAuthor(e.target.checked)} className="mt-0.5" />
              <span>I confirm I am not any of the unlinked authors ({card.unlinked_authors.join(', ')}).</span>
            </label>
          )}
          <Textarea rows={2} placeholder="Optional review note" value={reason} onChange={(e) => setReason(e.target.value)} />
          <ErrorNote error={error} />
          {barred && <p className="text-xs text-muted-foreground">{barred}</p>}
          <div className="flex flex-wrap gap-2">
            {!barred && (
              <Button size="sm" disabled={busy || (needsConfirm && !notAuthor)} onClick={() => void submit('yes')}>
                Approve
              </Button>
            )}
            <Button size="sm" variant="outline" disabled={busy} onClick={() => void submit('no')}>
              Don&apos;t approve
            </Button>
          </div>
        </div>
      ) : (
        <p className="text-xs text-muted-foreground">{card.why_not}</p>
      )}
    </div>
  )
}

function githubCheckStatusCopy(gh: PdlcChangeProof['github_check']): { text: string; badge: StatusVariant; label: string } {
  if (gh.posted) {
    return { text: 'Posted to GitHub for this commit and branch.', badge: 'success', label: 'Posted' }
  }
  if (gh.error) {
    return { text: `GitHub check posting error: ${gh.error}`, badge: 'error', label: gh.state === 'failed' ? 'Failed' : 'Retrying' }
  }
  if (gh.why && (gh.state === 'failed' || gh.state === 'waiting' || gh.state === 'working')) {
    return { text: gh.why, badge: gh.state === 'failed' ? 'error' : 'warning', label: gh.state === 'failed' ? 'Failed' : 'Pending' }
  }
  return { text: 'Not posted until all required approvals pass.', badge: 'neutral', label: 'Not posted' }
}

function ApprovalsAndGithubCard({ proof, onRefresh }: { proof: PdlcChangeProof; onRefresh: () => void }) {
  const gh = proof.github_check
  const ghStatus = githubCheckStatusCopy(gh)
  const top = proof.in_words?.approve
  const barred = top && top.answer !== null && !top.may ? top.why_not : null
  return (
    <section aria-label="Approvals and GitHub check" className="rounded-xl border border-border bg-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Approvals &amp; GitHub check</h2>
        {proof.policy.policy && <StatusBadge status="neutral">Policy: {proof.policy.policy}</StatusBadge>}
      </div>

      {proof.approvals.unlinked_authors.length > 0 && (
        <p role="alert" className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
          Unlinked GitHub author(s): {proof.approvals.unlinked_authors.join(', ')}. Under Separate policy, reviewers must confirm they are not these authors.
        </p>
      )}

      {proof.approvals.completed.length > 0 ? (
        <ul className="space-y-2 text-sm">
          {proof.approvals.completed.map((item) => (
            <li key={item.card_id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border p-3">
              <div>
                <p className="font-medium text-foreground">{item.by_name}</p>
                {item.reason && <p className="text-xs text-muted-foreground">{item.reason}</p>}
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {item.self_approved && (
                  <StatusBadge status="warning">
                    Self-approved ({item.policy_at_time ?? 'flexible'})
                  </StatusBadge>
                )}
                <StatusBadge status="success">Approved</StatusBadge>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted-foreground">No approvals recorded yet.</p>
      )}

      {proof.approvals.pending.map((card) => (
        <PendingCardAction key={card.card_id} runId={proof.run_id} card={card} barred={barred} onAnswered={onRefresh} />
      ))}

      <div className="border-t border-border pt-3 flex flex-wrap items-center justify-between gap-2 text-sm">
        <div>
          <p className="font-medium text-foreground">{gh.name || 'GitHub approval check'}</p>
          <p className="text-xs text-muted-foreground">{ghStatus.text}</p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={ghStatus.badge}>{ghStatus.label}</StatusBadge>
          {gh.html_url.startsWith('https://') && (
            <a href={gh.html_url} target="_blank" rel="noreferrer" className="text-xs underline underline-offset-2 text-foreground">
              View on GitHub
            </a>
          )}
        </div>
      </div>
    </section>
  )
}

function AuditTrailCard({ proof }: { proof: PdlcChangeProof }) {
  return (
    <section aria-label="Audit trail" className="rounded-xl border border-border bg-card p-5 space-y-3">
      <h2 className="text-base font-semibold text-foreground">Audit trail</h2>
      {proof.audit_trail.length === 0 ? (
        <p className="text-sm text-muted-foreground">No audit entries recorded yet.</p>
      ) : (
        <ul className="divide-y divide-border text-xs">
          {proof.audit_trail.map((row) => (
            <li key={row.id} className="py-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-foreground">{row.action}</span>
              <span className="text-muted-foreground">
                {row.actor_name || row.actor_type}
                {row.created_at ? (
                  <>
                    {' · '}
                    <time dateTime={row.created_at} title={row.created_at}>
                      {formatUtcTimestamp(row.created_at)}
                    </time>
                  </>
                ) : null}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function NewerCommitNote({ proof }: { proof: PdlcChangeProof }) {
  return (
    <div role="note" className="space-y-0.5 rounded-xl border border-warning bg-warning/10 p-4 text-sm">
      <p className="font-semibold text-foreground">Newer commit detected on this pull request</p>
      <p className="text-xs text-muted-foreground">
        This proof covers <span className="font-mono">{proof.commit?.slice(0, 10)}</span>; PR head is now{' '}
        <span className="font-mono">{proof.latest_pr_commit?.slice(0, 10)}</span>.
      </p>
    </div>
  )
}

function ChangeFacts({ proof }: { proof: PdlcChangeProof }) {
  return (
    <p className="break-words font-mono text-xs leading-relaxed text-muted-foreground">
      {proof.repo || proof.title}{proof.pull ? ` #${proof.pull}` : ''}
      {' · '}Commit {proof.commit ? proof.commit.slice(0, 12) : '—'} · branch {proof.branch || '—'} · state {proof.state}
      {proof.pr_url?.startsWith('https://') && (
        <>
          {' · '}
          <a href={proof.pr_url} target="_blank" rel="noreferrer" className="underline underline-offset-2">Pull request</a>
        </>
      )}
    </p>
  )
}

export interface PdlcChangeDetailsProps {
  readonly proof: PdlcChangeProof
  readonly onRefresh: () => void
}

/** Everything recorded about one change, for engineers: leading with risk and test changes, never with a green tick. */
export function PdlcChangeDetails({ proof, onRefresh }: PdlcChangeDetailsProps) {
  const router = useRouter()
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <ChangeFacts proof={proof} />
        <Button size="sm" variant="outline" onClick={onRefresh}>Refresh</Button>
      </div>

      <ChangeProofVerdictStrip proof={proof} />
      {proof.newer_commit_available && <NewerCommitNote proof={proof} />}
      <PdlcChangeTimeline runId={proof.run_id} />
      <PdlcScorecardPanel proof={proof} />

      {proof.workflow_kind === 'release_build' ? (
        <>
          <SignedBuildProvenanceCard proof={proof} />
          <AlertRulesProofCard proof={proof} />
        </>
      ) : (
        <>
          <RiskBannerCard proof={proof} />
          {proof.workflow_kind === 'ticket_to_merge' && (
            <>
              <TicketAgreementCard proof={proof} onRefresh={onRefresh} />
              <RoundsSummaryCard proof={proof} onRefresh={onRefresh} />
              <ContainerBuildCard proof={proof} />
            </>
          )}
          <TestProofCard proof={proof} />
          <AlertRulesProofCard proof={proof} />
          <PdlcSpecManifestPanel proof={proof} />
          <ApprovalsAndGithubCard proof={proof} onRefresh={onRefresh} />
          {proof.workflow_kind === 'ticket_to_merge' && <MergeStatusCard proof={proof} />}
          <SignedBuildProvenanceCard proof={proof} />
        </>
      )}
      <ReleaseAndRollbackCard
        proof={proof}
        onRefresh={onRefresh}
        onReleaseStarted={(next) => router.push(`/pdlc/changes/${encodeURIComponent(next.run_id)}`)}
      />
      <LinkedIncidentsCard proof={proof} onRefresh={onRefresh} />
      <AuditTrailCard proof={proof} />
    </div>
  )
}
