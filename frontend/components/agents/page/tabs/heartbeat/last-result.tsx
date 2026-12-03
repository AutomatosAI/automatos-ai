'use client'

/** PRD-290 §4.3 — the last heartbeat result: when it ran, whether it worked, and what it said. */
import { Label } from '@/components/ui/label'
import { LAST_RESULT_LABEL, NO_DETAILS, SUCCESS_STATUS, UNKNOWN_TIME } from './heartbeat-copy'
import type { HeartbeatResult } from './heartbeat-model'

export function LastResult({ result }: { result: HeartbeatResult | null }) {
  if (!result) return null
  const when = result.created_at ? new Date(result.created_at).toLocaleString() : UNKNOWN_TIME
  const tone = result.status === SUCCESS_STATUS ? 'bg-success' : 'bg-destructive'
  return (
    <div className="space-y-2 pt-4 border-t border-border/30" data-testid="heartbeat-last-result">
      <Label className="text-xs">{LAST_RESULT_LABEL}</Label>
      <div className="p-3 rounded-lg bg-secondary/30 text-sm">
        <div className="flex items-center gap-2 mb-2">
          <span className={`h-2 w-2 rounded-full ${tone}`} />
          <span className="text-xs text-muted-foreground">{when}</span>
        </div>
        <p className="text-xs whitespace-pre-wrap">{result.summary || result.result || NO_DETAILS}</p>
      </div>
    </div>
  )
}
