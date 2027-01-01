'use client'

/** One review in the list: what came of it in words, and its technical half in the engineers' part. */
import { useEffect, useState } from 'react'
import { ChevronDown, ChevronRight, ExternalLink, ShieldCheck } from 'lucide-react'

import { ErrorNote, type ErrorNoteText, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  getPdlcReviewAttestation,
  type PdlcReviewAttestationResponse,
  type PdlcReviewFinding,
  type PdlcReviewRunDetail,
  type PdlcReviewRunSummary,
} from '@/lib/api/pdlc-reviews'
import { errorText } from '@/lib/error-text'
import { EngineersPart } from './front/front-parts'
import { nothingListed, reviewResult, reviewWhen, severityWords } from './pdlc-review-words'

export function safeHttpsUrl(url: string | null | undefined): string | null {
  if (!url) return null
  const trimmed = url.trim()
  if (!/^https:\/\//i.test(trimmed)) return null
  try {
    const parsed = new URL(trimmed)
    return parsed.protocol === 'https:' ? parsed.toString() : null
  } catch {
    return null
  }
}

function severityVariant(severity: string): StatusVariant {
  const s = severity.toLowerCase()
  if (s === 'blocker') return 'error'
  if (s === 'major') return 'warning'
  return 'info'
}

function ExternalButtonLink({ href, children }: { href: string; children: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="inline-flex min-h-[32px] items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-accent/50 transition-colors"
    >
      {children}
      <ExternalLink className="h-3 w-3" aria-hidden="true" />
    </a>
  )
}

interface Attestation {
  readonly att: PdlcReviewAttestationResponse | null
  readonly loading: boolean
  readonly error: ErrorNoteText | null
}

/** The record of a review is unsigned on an installation without a key: that is no sign that anyone changed it. */
const isUnsigned = (att: PdlcReviewAttestationResponse): boolean => att.digest_valid && att.signature_status === 'not_signed'

/** What everybody has to know about the record of a review. A key that is missing here is no sign that anyone changed it. */
function recordWarning(att: PdlcReviewAttestationResponse): string | null {
  if (!att.digest_valid || att.signature_status === 'altered') {
    return "The saved record of this review does not match what was saved at the time. Don't rely on it: ask an engineer to look."
  }
  if (att.verified || isUnsigned(att)) return null
  return 'We cannot confirm that the saved record of this review is unchanged. Ask an engineer to look.'
}

function useAttestation(runId: string, eventId?: string | null): Attestation {
  const [att, setAtt] = useState<PdlcReviewAttestationResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<ErrorNoteText | null>(null)

  useEffect(() => {
    setAtt(null)
    setError(null)
    if (!eventId) {
      setLoading(false)
      return
    }
    let active = true
    setLoading(true)
    getPdlcReviewAttestation(runId)
      .then((res) => {
        if (active) setAtt(res)
      })
      .catch((err) => {
        if (active) setError(errorText(err, 'Could not load the evidence attestation.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [runId, eventId])

  return { att, loading, error }
}

function AttestationBanner({ runId, eventId, attestation }: { runId: string; eventId?: string | null; attestation: Attestation }) {
  const { att, loading, error } = attestation
  if (!eventId) return null
  return (
    <div
      data-testid={`pdlc-review-attestation-${runId}`}
      className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-card/60 px-3.5 py-2 text-xs"
    >
      <div className="flex flex-wrap items-center gap-2">
        <ShieldCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
        <span className="font-medium text-foreground">Evidence attestation</span>
        {loading && <span className="text-muted-foreground">Verifying...</span>}
        {att && (
          <StatusBadge
            status={
              att.verified
                ? 'success'
                : isUnsigned(att)
                  ? 'warning'
                  : 'error'
            }
          >
            {att.verified
              ? `Verified (${att.signature_status})`
              : isUnsigned(att)
                ? 'Unsigned, digest intact'
                : `Check failed (${att.signature_status})`}
          </StatusBadge>
        )}
        <ErrorNote error={error} />
      </div>
      <span className="break-all font-mono text-[11px] text-muted-foreground">
        event={eventId.slice(0, 8)}
        {att?.attestation.diff_sha256 ? ` · diff=${att.attestation.diff_sha256.slice(0, 12)}` : ''}
        {att?.attestation.attestation_sha256 ? ` · sha=${att.attestation.attestation_sha256.slice(0, 12)}` : ''}
      </span>
    </div>
  )
}

function findingKey(finding: PdlcReviewFinding): string {
  return finding.fingerprint || `${finding.path}:${finding.line}:${finding.title}`
}

function where(finding: PdlcReviewFinding): string {
  return finding.line !== null ? `${finding.path}:${finding.line}` : finding.path
}

function FindingItem({ finding }: { finding: PdlcReviewFinding }) {
  return (
    <li className="space-y-1.5 p-3.5">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={severityVariant(finding.severity)}>{severityWords(finding.severity)}</StatusBadge>
        <span className="min-w-0 break-all font-mono text-[11px] text-muted-foreground">{where(finding)}</span>
      </div>
      <p className="break-words text-sm font-medium text-foreground">{finding.title}</p>
      {finding.body && (
        <p className="whitespace-pre-wrap break-words text-xs text-muted-foreground">{finding.body}</p>
      )}
    </li>
  )
}

function Findings({ detail, loading, error, onRetry }: {
  detail?: PdlcReviewRunDetail
  loading: boolean
  error?: ErrorNoteText
  onRetry: () => void
}) {
  if (loading) return <p role="status" className="p-4 text-xs text-muted-foreground">Loading what it found…</p>
  if (error) {
    return (
      <ErrorNote error={error} className="flex flex-wrap items-center justify-between gap-2 bg-destructive/10 p-3">
        <Button size="sm" variant="outline" onClick={onRetry}>
          Retry
        </Button>
      </ErrorNote>
    )
  }
  if (!detail) return null
  if (detail.findings.length === 0) {
    return <p className="p-4 text-xs text-muted-foreground">{nothingListed(detail.state)}</p>
  }
  return (
    <ul className="divide-y divide-border">
      {detail.findings.map((finding) => <FindingItem key={findingKey(finding)} finding={finding} />)}
    </ul>
  )
}

function Fact({ name, value }: { name: string; value: string | number }) {
  return (
    <div className="flex flex-wrap gap-x-2">
      <dt className="text-muted-foreground">{name}</dt>
      <dd className="min-w-0 break-all font-mono text-foreground">{value}</dd>
    </div>
  )
}

function RunFacts({ run }: { run: PdlcReviewRunSummary }) {
  return (
    <dl className="space-y-1 text-xs">
      <Fact name="Repository" value={run.repo ?? 'not known'} />
      <Fact name="Commit" value={run.commit ? run.commit.slice(0, 7) : 'not known'} />
      <Fact name="Branch" value={run.branch || 'not known'} />
      <Fact name="State" value={run.outcome ? `${run.state}: ${run.outcome}` : run.state} />
      <Fact name="Comments" value={`${run.inline_count} inline · ${run.demoted_count} demoted · ${run.resolved_stale_count} resolved`} />
      <Fact name="Findings" value={run.findings_count} />
    </dl>
  )
}

function RunEngineers({ run, detail, attestation }: { run: PdlcReviewRunSummary; detail?: PdlcReviewRunDetail; attestation: Attestation }) {
  const checkUrl = safeHttpsUrl(run.check_url)
  return (
    <EngineersPart level={3}>
      <RunFacts run={run} />
      <div className="flex flex-wrap items-center gap-2">
        {run.forge === 'gitlab' && <StatusBadge status="info">GitLab</StatusBadge>}
        {run.attestation_event_id && <StatusBadge status="success">Attested</StatusBadge>}
        {checkUrl && <ExternalButtonLink href={checkUrl}>Check run</ExternalButtonLink>}
      </div>
      {detail && detail.findings.length > 0 && (
        <ul aria-label="Where each finding is" className="space-y-1 font-mono text-xs text-muted-foreground">
          {detail.findings.map((finding) => (
            <li key={findingKey(finding)} className="break-all">
              {finding.severity} · {where(finding)}{finding.side ? ` (${finding.side})` : ''}
            </li>
          ))}
        </ul>
      )}
      {detail && <AttestationBanner runId={detail.run_id} eventId={detail.attestation_event_id} attestation={attestation} />}
    </EngineersPart>
  )
}

export interface ReviewRunRowProps {
  run: PdlcReviewRunSummary
  name: string
  expanded: boolean
  detail?: PdlcReviewRunDetail
  detailLoading: boolean
  detailError?: ErrorNoteText
  onToggle: () => void
  onRetryDetail: () => void
}

function RowHead({ run, name, expanded, onToggle }: Pick<ReviewRunRowProps, 'run' | 'name' | 'expanded' | 'onToggle'>) {
  const Chevron = expanded ? ChevronDown : ChevronRight
  return (
    <div className="flex flex-wrap items-start justify-between gap-3 p-4">
      <div className="min-w-0 flex-1 space-y-1.5">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={onToggle}
          className="inline-flex items-center gap-1.5 rounded text-left text-sm font-semibold text-foreground hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Chevron className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="min-w-0 break-words">{name}</span>
        </button>
        <p className="text-sm text-foreground">{reviewResult(run)}</p>
        <p className="text-xs text-muted-foreground">{reviewWhen(run)}</p>
        {run.summary && <p className="line-clamp-2 break-words text-xs text-muted-foreground">{run.summary}</p>}
      </div>
      <Button size="sm" variant="outline" onClick={onToggle}>
        {expanded ? 'Hide what it found' : 'See what it found'}
      </Button>
    </div>
  )
}

export function ReviewRunRow(props: ReviewRunRowProps) {
  const { run, name, expanded, detail, detailLoading, detailError, onRetryDetail } = props
  const reviewUrl = safeHttpsUrl(run.review_url)
  const attestation = useAttestation(run.run_id, expanded ? detail?.attestation_event_id : null)
  const warning = attestation.att ? recordWarning(attestation.att) : null
  return (
    <article aria-label={`Review of ${name.charAt(0).toLowerCase()}${name.slice(1)}`} className="bg-card">
      <RowHead run={run} name={name} expanded={expanded} onToggle={props.onToggle} />
      {expanded && (
        <div data-testid={`pdlc-review-findings-${run.run_id}`} className="space-y-3 border-t border-border bg-muted/20 pb-3">
          {warning && <p role="alert" className="bg-destructive/10 p-3 text-sm text-destructive">{warning}</p>}
          <Findings detail={detail} loading={detailLoading} error={detailError} onRetry={onRetryDetail} />
          <div className="space-y-3 px-3">
            {reviewUrl && (
              <ExternalButtonLink href={reviewUrl}>
                {run.forge === 'gitlab' ? 'Read it on GitLab' : 'Read it on GitHub'}
              </ExternalButtonLink>
            )}
            <RunEngineers run={run} detail={detail} attestation={attestation} />
          </div>
        </div>
      )}
    </article>
  )
}
