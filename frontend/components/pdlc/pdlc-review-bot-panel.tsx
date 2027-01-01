'use client'

import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { ExternalLink, RefreshCw, ShieldCheck } from 'lucide-react'

import { EmptyState, ErrorNote, type ErrorNoteText, ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  getPdlcReviewRun,
  listPdlcReviewRuns,
  startPdlcReview,
  type PdlcReviewMetrics,
  type PdlcReviewRunDetail,
  type PdlcReviewRunSummary,
  type PdlcStartReviewResponse,
} from '@/lib/api/pdlc-reviews'
import type { PdlcApp } from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'
import { useCanActPdlc } from './pdlc-change-proof-helpers'
import { PdlcReviewConfigEditor } from './pdlc-review-config-editor'
import { ClosedPart, EngineersPart, SaidLine } from './front/front-parts'
import { ReviewRunRow, safeHttpsUrl } from './pdlc-review-row'
import { reviewName } from './pdlc-review-words'

function MetricCard({ value, caption }: { value: number; caption: string }) {
  return (
    <div className="space-y-1 rounded-xl border border-border bg-card p-4">
      <p className="text-2xl font-semibold text-foreground">{value}</p>
      <p className="text-sm text-muted-foreground">{caption}</p>
    </div>
  )
}

/** The server counts the reviews it sends, which are the latest 25 at most. */
function MetricsStrip({ metrics }: { metrics: PdlcReviewMetrics }) {
  const anchor =
    metrics.inline_anchor_rate === null ? 'not known' : `${Math.round(metrics.inline_anchor_rate * 100)}%`
  return (
    <section aria-label="Review numbers" className="space-y-3">
      <div data-testid="pdlc-review-metrics-strip" className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <MetricCard value={metrics.total_reviews} caption="reviews counted here (the latest 25 at most)" />
        <MetricCard value={metrics.blocking_reviews} caption="of them found something that must be fixed first" />
      </div>
      <EngineersPart level={2}>
        <ul data-testid="pdlc-review-metrics-engineers" className="space-y-1 text-xs text-foreground">
          <li>{metrics.completed_reviews} completed</li>
          <li>Inline anchor rate: {anchor}</li>
          <li>{metrics.total_inline_comments} inline · {metrics.total_demoted_comments} demoted</li>
          <li>Auto-resolved stale threads: {metrics.total_resolved_stale}</li>
        </ul>
      </EngineersPart>
    </section>
  )
}

function StartReviewBar({ onStarted }: { onStarted: () => void }) {
  const [prUrl, setPrUrl] = useState('')
  const [starting, setStarting] = useState(false)
  const [startResult, setStartResult] = useState<PdlcStartReviewResponse | null>(null)
  const [startError, setStartError] = useState<ErrorNoteText | null>(null)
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
      setStartError('Paste the link to the change first.')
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
      if (mountedRef.current) setStartError(errorText(err, 'The review did not start.'))
    } finally {
      if (mountedRef.current) setStarting(false)
    }
  }

  const safeStartedPrUrl = safeHttpsUrl(startResult?.pr_url)

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="Review a change now"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="space-y-1">
        <h2 className="text-base font-semibold text-foreground">Review a change now</h2>
        <p className="text-xs text-muted-foreground">
          An AI reads the change and lists what it finds. It can be any change your workspace can see.
        </p>
      </div>
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1">
          <Label htmlFor="pdlc-review-pr-url">The link to it, on GitHub or GitLab</Label>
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
          {starting ? 'Starting…' : 'Review it'}
        </Button>
      </div>
      <SaidLine>
        {startResult && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-success/40 bg-success/10 p-2.5 text-xs text-foreground">
            <span>
              The review of change {startResult.pull} in {startResult.repo} has started.
            </span>
            {safeStartedPrUrl && (
              <a
                href={safeStartedPrUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 underline hover:text-primary"
              >
                Open the change
                <ExternalLink className="h-3 w-3" aria-hidden="true" />
              </a>
            )}
          </div>
        )}
      </SaidLine>
      <ErrorNote error={startError} className="text-sm" />
    </form>
  )
}

function ReviewRunsSection({
  apps,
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
  apps: readonly PdlcApp[]
  runs: readonly PdlcReviewRunSummary[]
  loading: boolean
  error: unknown
  expandedRunId: string | null
  detailsById: Record<string, PdlcReviewRunDetail>
  loadingDetailId: string | null
  detailErrors: Record<string, ErrorNoteText>
  onRefresh: () => void
  onToggleRun: (runId: string) => void
  onRetryDetail: (runId: string) => void
}) {
  const canAct = useCanActPdlc()
  return (
    <section aria-label="Recent reviews" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold text-foreground">Recent reviews</h2>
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
            <ErrorNote
              error={errorText(error, 'Could not refresh the reviews.')}
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-sm"
            >
              <Button size="sm" variant="outline" onClick={onRefresh}>
                Retry
              </Button>
            </ErrorNote>
          ) : null}
          {loading && runs.length === 0 ? (
            <LoadingState variant="list" label="Loading the reviews" />
          ) : runs.length === 0 ? (
            <EmptyState
              icon={ShieldCheck}
              title="No reviews yet"
              description={canAct
                ? 'Paste the link to a change above, and what the review finds is listed here.'
                : 'Reviews appear here once someone with editor access starts one.'}
            />
          ) : (
            <div className="divide-y divide-border overflow-hidden rounded-xl border border-border">
              {runs.map((run) => (
                <ReviewRunRow
                  key={run.run_id}
                  run={run}
                  name={reviewName(run, apps)}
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

/** The Reviews page's numbers, the list of reviews, and how strict a review is. */
export function PdlcReviewBotPanel({ apps = [] }: PdlcReviewBotPanelProps) {
  const [runs, setRuns] = useState<readonly PdlcReviewRunSummary[]>([])
  const [metrics, setMetrics] = useState<PdlcReviewMetrics>(EMPTY_METRICS)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<unknown>(null)
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null)
  const [detailsById, setDetailsById] = useState<Record<string, PdlcReviewRunDetail>>({})
  const [loadingDetailId, setLoadingDetailId] = useState<string | null>(null)
  const [detailErrors, setDetailErrors] = useState<Record<string, ErrorNoteText>>({})
  const canAct = useCanActPdlc()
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
        [runId]: errorText(err, 'Could not load what the review found.'),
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
      {!(error && runs.length === 0) && <MetricsStrip metrics={metrics} />}
      {canAct && <StartReviewBar onStarted={() => void loadRuns()} />}
      <ReviewRunsSection
        apps={apps}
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
      <ClosedPart title="How strict it is">
        <PdlcReviewConfigEditor apps={apps} />
      </ClosedPart>
    </div>
  )
}
