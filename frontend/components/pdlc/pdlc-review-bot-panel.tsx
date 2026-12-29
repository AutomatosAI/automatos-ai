'use client'

import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { ChevronDown, ChevronRight, ExternalLink, RefreshCw, ShieldCheck } from 'lucide-react'

import {
  EmptyState,
  ErrorState,
  LoadingState,
  StatusBadge,
  type StatusVariant,
} from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  getPdlcReviewAttestation,
  getPdlcReviewRun,
  listPdlcReviewRuns,
  startPdlcReview,
  type PdlcReviewAttestationResponse,
  type PdlcReviewFinding,
  type PdlcReviewMetrics,
  type PdlcReviewRunDetail,
  type PdlcReviewRunSummary,
  type PdlcStartReviewResponse,
} from '@/lib/api/pdlc-reviews'
import type { PdlcApp } from '@/lib/api/pdlc'
import { formatUtcTimestamp } from './pdlc-change-proof-helpers'
import { PdlcReviewConfigEditor } from './pdlc-review-config-editor'

function safeHttpsUrl(url: string | null | undefined): string | null {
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

export function extractReviewApiError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

function stateBadgeVariant(state: string, outcome: string | null): StatusVariant {
  const s = (outcome || state).toLowerCase()
  if (s === 'completed' || s === 'finished' || s === 'done' || s === 'passed' || s === 'approved') {
    return 'success'
  }
  if (s === 'failed' || s === 'error' || s === 'blocked' || s === 'changes_requested') {
    return 'error'
  }
  if (s === 'running' || s === 'pending' || s === 'queued') return 'info'
  return 'neutral'
}

function severityVariant(severity: string): StatusVariant {
  const s = severity.toLowerCase()
  if (s === 'blocker') return 'error'
  if (s === 'major') return 'warning'
  return 'info'
}

function MetricCard({ label, value, caption }: { label: string; value: string | number; caption: string }) {
  return (
    <div className="rounded-xl border border-border bg-card p-4 space-y-1">
      <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="text-2xl font-semibold text-foreground">{value}</p>
      <p className="text-xs text-muted-foreground">{caption}</p>
    </div>
  )
}

function MetricsStrip({ metrics }: { metrics: PdlcReviewMetrics }) {
  const anchorDisplay =
    metrics.inline_anchor_rate === null ? '—' : `${Math.round(metrics.inline_anchor_rate * 100)}%`
  return (
    <section
      aria-label="PR review metrics"
      data-testid="pdlc-review-metrics-strip"
      className="grid grid-cols-2 gap-3 lg:grid-cols-4"
    >
      <MetricCard label="Total Reviews" value={metrics.total_reviews} caption={`${metrics.completed_reviews} completed`} />
      <MetricCard
        label="Inline Anchor Rate"
        value={anchorDisplay}
        caption={`${metrics.total_inline_comments} inline · ${metrics.total_demoted_comments} demoted`}
      />
      <MetricCard label="Auto-Resolved Stale" value={metrics.total_resolved_stale} caption="Resolved threads" />
      <MetricCard label="Blocking Reviews" value={metrics.blocking_reviews} caption="Flagged merge gates" />
    </section>
  )
}

function StartReviewBar({ onStarted }: { onStarted: () => void }) {
  const [prUrl, setPrUrl] = useState('')
  const [starting, setStarting] = useState(false)
  const [startResult, setStartResult] = useState<PdlcStartReviewResponse | null>(null)
  const [startError, setStartError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    const trimmed = prUrl.trim()
    if (!trimmed) {
      setStartError('Enter a GitHub pull request URL first.')
      return
    }
    setStarting(true)
    setStartError(null)
    setStartResult(null)
    try {
      const started = await startPdlcReview({ pr_url: trimmed })
      if (!mountedRef.current) return
      setStartResult(started)
      setPrUrl('')
      onStarted()
    } catch (err) {
      if (mountedRef.current) setStartError(extractReviewApiError(err, 'Could not start PR review.'))
    } finally {
      if (mountedRef.current) setStarting(false)
    }
  }

  const safeStartedPrUrl = safeHttpsUrl(startResult?.pr_url)

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="Run ad-hoc PR review"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="space-y-1">
        <h3 className="text-base font-semibold text-foreground">Run ad-hoc PR / MR review</h3>
        <p className="text-xs text-muted-foreground">
          Trigger an automated multi-lens review against any accessible GitHub pull request or GitLab merge request.
        </p>
      </div>
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1">
          <Label htmlFor="pdlc-review-pr-url">GitHub PR or GitLab MR URL</Label>
          <Input
            id="pdlc-review-pr-url"
            type="url"
            placeholder="https://github.com/owner/repo/pull/4 or https://gitlab.com/group/project/-/merge_requests/12"
            value={prUrl}
            onChange={(e) => setPrUrl(e.target.value)}
            disabled={starting}
          />
        </div>
        <Button type="submit" disabled={starting}>
          {starting ? 'Starting...' : 'Run PR Review'}
        </Button>
      </div>
      {startResult && (
        <div
          role="status"
          className="flex flex-wrap items-center gap-2 rounded-lg border border-success/40 bg-success/10 p-2.5 text-xs text-foreground"
        >
          <span>
            Started review run <strong className="font-mono">{startResult.run_id}</strong> for{' '}
            <span className="font-mono">
              {startResult.repo}#{startResult.pull}
            </span>{' '}
            ({startResult.state}).
          </span>
          {safeStartedPrUrl && (
            <a
              href={safeStartedPrUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 underline hover:text-primary"
            >
              Open PR
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          )}
        </div>
      )}
      {startError && (
        <p role="alert" className="text-sm text-destructive">
          {startError}
        </p>
      )}
    </form>
  )
}

function AttestationBanner({ runId, eventId }: { runId: string; eventId?: string | null }) {
  const [att, setAtt] = useState<PdlcReviewAttestationResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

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
        if (active) setError(extractReviewApiError(err, 'Could not load Evidence Plane attestation.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [runId, eventId])

  if (!eventId) return null
  return (
    <div
      data-testid={`pdlc-review-attestation-${runId}`}
      className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-card/60 px-3.5 py-2 text-xs"
    >
      <div className="flex flex-wrap items-center gap-2">
        <ShieldCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
        <span className="font-medium text-foreground">PRD-313 Evidence Attestation</span>
        {loading && <span className="text-muted-foreground">Verifying...</span>}
        {att && (
          <StatusBadge
            status={
              att.verified
                ? 'success'
                : att.digest_valid && att.signature_status === 'not_signed'
                  ? 'warning'
                  : 'error'
            }
          >
            {att.verified
              ? `Verified (${att.signature_status})`
              : att.digest_valid && att.signature_status === 'not_signed'
                ? 'Unsigned — digest intact'
                : `Check failed (${att.signature_status})`}
          </StatusBadge>
        )}
        {error && <span className="text-destructive">{error}</span>}
      </div>
      <span className="font-mono text-[11px] text-muted-foreground">
        event={eventId.slice(0, 8)}
        {att?.attestation.diff_sha256 ? ` · diff=${att.attestation.diff_sha256.slice(0, 12)}` : ''}
        {att?.attestation.attestation_sha256 ? ` · sha=${att.attestation.attestation_sha256.slice(0, 12)}` : ''}
      </span>
    </div>
  )
}

function FindingsDrawer({
  detail,
  loading,
  error,
  onRetry,
}: {
  detail?: PdlcReviewRunDetail
  loading: boolean
  error?: string
  onRetry: () => void
}) {
  if (loading) {
    return (
      <div className="border-t border-border bg-muted/20 p-4 text-xs text-muted-foreground">
        Loading review findings...
      </div>
    )
  }
  if (error) {
    return (
      <div
        role="alert"
        className="flex flex-wrap items-center justify-between gap-2 border-t border-border bg-destructive/10 p-3 text-xs text-destructive"
      >
        <span>{error}</span>
        <Button size="sm" variant="outline" onClick={onRetry}>
          Retry
        </Button>
      </div>
    )
  }
  if (!detail) return null
  if (detail.findings.length === 0) {
    return (
      <div className="border-t border-border bg-muted/20">
        <AttestationBanner runId={detail.run_id} eventId={detail.attestation_event_id} />
        <p className="p-4 text-xs text-muted-foreground">
          No structured findings recorded for this review run.
        </p>
      </div>
    )
  }
  return (
    <div
      data-testid={`pdlc-review-findings-${detail.run_id}`}
      className="divide-y divide-border border-t border-border bg-muted/20"
    >
      <AttestationBanner runId={detail.run_id} eventId={detail.attestation_event_id} />
      {detail.findings.map((finding: PdlcReviewFinding) => (
        <div key={finding.fingerprint || `${finding.path}:${finding.line}:${finding.title}`} className="p-3.5 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge status={severityVariant(finding.severity)}>{finding.severity}</StatusBadge>
            <span className="font-mono text-xs text-muted-foreground">
              {finding.path}
              {finding.line !== null ? `:${finding.line}` : ''}
              {finding.side ? ` (${finding.side})` : ''}
            </span>
          </div>
          <p className="text-sm font-medium text-foreground">{finding.title}</p>
          {finding.body && (
            <p className="text-xs text-muted-foreground whitespace-pre-wrap">{finding.body}</p>
          )}
        </div>
      ))}
    </div>
  )
}

function ReviewRunRow({
  run,
  expanded,
  detail,
  detailLoading,
  detailError,
  onToggle,
  onRetryDetail,
}: {
  run: PdlcReviewRunSummary
  expanded: boolean
  detail?: PdlcReviewRunDetail
  detailLoading: boolean
  detailError?: string
  onToggle: () => void
  onRetryDetail: () => void
}) {
  const safeReviewUrl = safeHttpsUrl(run.review_url)
  const safeCheckUrl = safeHttpsUrl(run.check_url)
  const shortSha = run.commit ? run.commit.slice(0, 7) : '—'
  const branchLabel = run.branch || '—'
  const pullGlyph = run.forge === 'gitlab' ? '!' : '#'
  const runLabel = run.repo ? (run.pull !== null ? `${run.repo}${pullGlyph}${run.pull}` : run.repo) : run.run_id
  const timestamp = formatUtcTimestamp(run.ended_at ?? run.started_at)

  return (
    <article aria-label={`Review ${runLabel}`} className="bg-card">
      <div className="flex flex-wrap items-start justify-between gap-3 p-4">
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-expanded={expanded}
              onClick={onToggle}
              className="inline-flex items-center gap-1.5 text-left text-sm font-semibold text-foreground hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded"
            >
              {expanded ? (
                <ChevronDown className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
              ) : (
                <ChevronRight className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
              )}
              <span className="font-mono">{runLabel}</span>
            </button>
            {run.forge === 'gitlab' && <StatusBadge status="info">GitLab</StatusBadge>}
            <StatusBadge status={stateBadgeVariant(run.state, run.outcome)}>
              {run.outcome || run.state}
            </StatusBadge>
            {run.blocking && <StatusBadge status="error">Blocking</StatusBadge>}
            {run.attestation_event_id && <StatusBadge status="success">Attested</StatusBadge>}
          </div>
          <p className="text-xs font-mono text-muted-foreground">
            {shortSha} · {branchLabel} · {run.inline_count} inline · {run.demoted_count} demoted ·{' '}
            {run.resolved_stale_count} resolved · {run.findings_count} findings
            {timestamp ? ` · ${timestamp}` : ''}
          </p>
          {run.summary && <p className="text-xs text-muted-foreground line-clamp-2">{run.summary}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {safeReviewUrl && (
            <a
              href={safeReviewUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-accent/50 transition-colors"
            >
              Review
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          )}
          {safeCheckUrl && (
            <a
              href={safeCheckUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-accent/50 transition-colors"
            >
              Check run
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          )}
          <Button size="sm" variant="outline" onClick={onToggle}>
            {expanded ? 'Hide findings' : 'View findings'}
          </Button>
        </div>
      </div>
      {expanded && (
        <FindingsDrawer
          detail={detail}
          loading={detailLoading}
          error={detailError}
          onRetry={onRetryDetail}
        />
      )}
    </article>
  )
}

function ReviewRunsSection({
  runs,
  loading,
  error,
  expandedRunId,
  detailsById,
  loadingDetailId,
  detailErrors,
  onRefresh,
  onToggleRun,
  onRetryDetail,
}: {
  runs: readonly PdlcReviewRunSummary[]
  loading: boolean
  error: unknown
  expandedRunId: string | null
  detailsById: Record<string, PdlcReviewRunDetail>
  loadingDetailId: string | null
  detailErrors: Record<string, string>
  onRefresh: () => void
  onToggleRun: (runId: string) => void
  onRetryDetail: (runId: string) => void
}) {
  return (
    <section aria-label="Recent PR reviews" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-lg font-semibold text-foreground">Recent PR reviews</h3>
        <Button type="button" size="sm" variant="outline" disabled={loading} onClick={onRefresh}>
          <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          Refresh
        </Button>
      </div>
      {error && runs.length === 0 ? (
        <ErrorState error={error} onRetry={onRefresh} />
      ) : (
        <>
          {error ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive"
            >
              <span>{extractReviewApiError(error, 'Could not refresh PR review runs.')}</span>
              <Button size="sm" variant="outline" onClick={onRefresh}>
                Retry
              </Button>
            </div>
          ) : null}
          {loading && runs.length === 0 ? (
            <LoadingState variant="list" label="Loading PR review bot" />
          ) : runs.length === 0 ? (
            <EmptyState
              icon={ShieldCheck}
              title="No PR reviews yet"
              description="Paste a GitHub pull request URL above to run an automated review and inspect structured findings."
            />
          ) : (
            <div className="divide-y divide-border overflow-hidden rounded-xl border border-border">
              {runs.map((run) => (
                <ReviewRunRow
                  key={run.run_id}
                  run={run}
                  expanded={expandedRunId === run.run_id}
                  detail={detailsById[run.run_id]}
                  detailLoading={loadingDetailId === run.run_id}
                  detailError={detailErrors[run.run_id]}
                  onToggle={() => onToggleRun(run.run_id)}
                  onRetryDetail={() => onRetryDetail(run.run_id)}
                />
              ))}
            </div>
          )}
        </>
      )}
    </section>
  )
}

export interface PdlcReviewBotPanelProps {
  apps?: readonly PdlcApp[]
}

const EMPTY_METRICS: PdlcReviewMetrics = {
  total_reviews: 0,
  completed_reviews: 0,
  blocking_reviews: 0,
  total_inline_comments: 0,
  total_demoted_comments: 0,
  inline_anchor_rate: null,
  total_resolved_stale: 0,
}

function summaryFingerprint(run: PdlcReviewRunSummary): string {
  return `${run.state}:${run.outcome ?? ''}:${run.findings_count}:${run.ended_at ?? ''}`
}

function collectChangedRunIds(
  prevFps: Record<string, string>,
  runs: readonly PdlcReviewRunSummary[],
): { nextFps: Record<string, string>; changedIds: string[] } {
  const nextFps: Record<string, string> = {}
  const changedIds: string[] = []
  for (const run of runs) {
    const fp = summaryFingerprint(run)
    nextFps[run.run_id] = fp
    if (prevFps[run.run_id] !== undefined && prevFps[run.run_id] !== fp) {
      changedIds.push(run.run_id)
    }
  }
  return { nextFps, changedIds }
}

/** Studio UI panel for PDLC PR Review Bot metrics, ad-hoc runs, findings drawer, and YAML posture config. */
export function PdlcReviewBotPanel({ apps = [] }: PdlcReviewBotPanelProps) {
  const [runs, setRuns] = useState<readonly PdlcReviewRunSummary[]>([])
  const [metrics, setMetrics] = useState<PdlcReviewMetrics>(EMPTY_METRICS)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<unknown>(null)
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null)
  const [detailsById, setDetailsById] = useState<Record<string, PdlcReviewRunDetail>>({})
  const [loadingDetailId, setLoadingDetailId] = useState<string | null>(null)
  const [detailErrors, setDetailErrors] = useState<Record<string, string>>({})
  const loadGenRef = useRef(0)
  const mountedRef = useRef(true)
  const fingerprintsRef = useRef<Record<string, string>>({})
  const expandedRunIdRef = useRef<string | null>(null)
  const detailGenRef = useRef<Record<string, number>>({})

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    expandedRunIdRef.current = expandedRunId
  }, [expandedRunId])

  const fetchRunDetail = useCallback(async (runId: string) => {
    const gen = (detailGenRef.current[runId] ?? 0) + 1
    detailGenRef.current[runId] = gen
    setLoadingDetailId(runId)
    setDetailErrors((prev) => {
      const next = { ...prev }
      delete next[runId]
      return next
    })
    try {
      const detail = await getPdlcReviewRun(runId)
      if (!mountedRef.current || detailGenRef.current[runId] !== gen) return
      setDetailsById((prev) => ({ ...prev, [runId]: detail }))
    } catch (err) {
      if (!mountedRef.current || detailGenRef.current[runId] !== gen) return
      setDetailErrors((prev) => ({
        ...prev,
        [runId]: extractReviewApiError(err, 'Could not load review findings.'),
      }))
    } finally {
      if (mountedRef.current && detailGenRef.current[runId] === gen) {
        setLoadingDetailId((cur) => (cur === runId ? null : cur))
      }
    }
  }, [])

  const loadRuns = useCallback(async () => {
    const gen = ++loadGenRef.current
    setLoading(true)
    setError(null)
    try {
      const res = await listPdlcReviewRuns({ limit: 25 })
      if (!mountedRef.current || gen !== loadGenRef.current) return
      const { nextFps, changedIds } = collectChangedRunIds(fingerprintsRef.current, res.runs)
      fingerprintsRef.current = nextFps
      setRuns(res.runs)
      setMetrics(res.metrics)
      if (changedIds.length > 0) {
        setDetailsById((prev) => {
          const next = { ...prev }
          for (const id of changedIds) delete next[id]
          return next
        })
        setDetailErrors((prev) => {
          const next = { ...prev }
          for (const id of changedIds) delete next[id]
          return next
        })
        const activeId = expandedRunIdRef.current
        if (activeId && changedIds.includes(activeId)) void fetchRunDetail(activeId)
      }
    } catch (err) {
      if (mountedRef.current && gen === loadGenRef.current) setError(err)
    } finally {
      if (mountedRef.current && gen === loadGenRef.current) setLoading(false)
    }
  }, [fetchRunDetail])

  useEffect(() => {
    void loadRuns()
  }, [loadRuns])

  const handleToggleRun = (runId: string) => {
    if (expandedRunId === runId) {
      setExpandedRunId(null)
      return
    }
    setExpandedRunId(runId)
    if (!detailsById[runId]) void fetchRunDetail(runId)
  }

  return (
    <div className="space-y-6">
      <MetricsStrip metrics={metrics} />
      <StartReviewBar onStarted={() => void loadRuns()} />
      <ReviewRunsSection
        runs={runs}
        loading={loading}
        error={error}
        expandedRunId={expandedRunId}
        detailsById={detailsById}
        loadingDetailId={loadingDetailId}
        detailErrors={detailErrors}
        onRefresh={() => void loadRuns()}
        onToggleRun={handleToggleRun}
        onRetryDetail={(id) => void fetchRunDetail(id)}
      />
      <PdlcReviewConfigEditor apps={apps} />
    </div>
  )
}
