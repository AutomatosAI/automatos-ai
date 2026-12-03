'use client'

/** PRD-290 §4.3 — the config did not load: say so, draw no fields, and offer Retry. */
import { Button } from '@/components/ui/button'
import { LOAD_FAILED, RETRY } from './heartbeat-copy'

export function HeartbeatLoadFailed({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="space-y-3" data-testid="heartbeat-load-failed">
      <p role="alert" className="text-xs rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-destructive">
        {LOAD_FAILED}
      </p>
      <Button variant="outline" size="sm" onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}
