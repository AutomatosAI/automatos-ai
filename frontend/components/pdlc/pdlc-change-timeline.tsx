'use client'

/**
 * PRD-326 Wave 1 (US-104) — PDLC Studio Live Change Timeline wrapper.
 * Loads read-only `GET /api/v1/pdlc/changes/{run_id}/timeline` via `apiClient`
 * and renders the unified `ChangeTimelineCard` with manual Refresh.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { RefreshCw } from 'lucide-react'

import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { ChangeTimelineCard } from '@/components/chatbot/change-timeline-card'
import { Button } from '@/components/ui/button'
import { getPdlcChangeTimeline, type ChangeTimelinePayload } from '@/lib/api/pdlc-environments'
import { errorText } from '@/lib/error-text'

export interface PdlcChangeTimelineProps {
  readonly runId: string
  readonly initialTimeline?: ChangeTimelinePayload | null
}

function isTimelinePayload(value: unknown): value is ChangeTimelinePayload {
  return Boolean(
    value &&
      typeof value === 'object' &&
      'run_id' in value &&
      Array.isArray((value as ChangeTimelinePayload).stages),
  )
}

export function PdlcChangeTimeline({ runId, initialTimeline = null }: PdlcChangeTimelineProps) {
  const [timeline, setTimeline] = useState<ChangeTimelinePayload | null>(initialTimeline)
  const [loading, setLoading] = useState(!initialTimeline)
  const [error, setError] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    setError(null)
    try {
      const next = await getPdlcChangeTimeline(runId)
      if (gen !== reqGenRef.current) return
      setTimeline(isTimelinePayload(next) ? next : null)
    } catch (err) {
      if (gen !== reqGenRef.current) return
      setError(errorText(err, 'Could not load change timeline.'))
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [runId])

  useEffect(() => {
    if (!initialTimeline) {
      void load()
    }
  }, [initialTimeline, load])

  return (
    <section
      aria-label="Live Change Timeline"
      data-testid="pdlc-change-timeline"
      className="space-y-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Live Change Timeline</h2>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={loading}
          onClick={() => void load()}
          className="gap-1.5"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          {loading ? 'Refreshing…' : 'Refresh timeline'}
        </Button>
      </div>

      <ErrorNote error={error} className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2" />

      {timeline ? (
        <ChangeTimelineCard timeline={timeline} showStudioLink={false} showLearningItems />
      ) : !loading && !error ? (
        <p data-testid="pdlc-change-timeline-empty" className="rounded-xl border border-border bg-card p-4 text-xs text-muted-foreground">
          Change timeline data is not available for this run yet.
        </p>
      ) : null}
    </section>
  )
}
