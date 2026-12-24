'use client'

/**
 * PRD-291 §4.3 — the last heartbeat result: when it ran, whether it worked, and what it said. Nothing while it
 * has never run. §4.9a: a section of the tab's side column, bordered as the General tab's side sections are;
 * a long word in it breaks rather than widening the column.
 */
import { MarkdownView } from '@/components/shared/markdown-view'
import { Label } from '@/components/ui/label'
import { LAST_RESULT_LABEL, NO_DETAILS, SUCCESS_STATUS, UNKNOWN_TIME } from './heartbeat-copy'
import { findingsText } from './heartbeat-model'
import type { HeartbeatResult } from './heartbeat-model'

export function LastResult({ result }: { result: HeartbeatResult | null }) {
  if (!result) return null
  const when = result.created_at ? new Date(result.created_at).toLocaleString() : UNKNOWN_TIME
  const tone = result.status === SUCCESS_STATUS ? 'bg-success' : 'bg-destructive'
  return (
    <section className="flex min-w-0 flex-col gap-2 rounded-md border border-border px-5 py-4" data-testid="heartbeat-last-result">
      <Label className="text-xs">{LAST_RESULT_LABEL}</Label>
      <div className="p-3 rounded-lg bg-secondary/30 text-sm">
        <div className="flex items-center gap-2 mb-2">
          <span className={`h-2 w-2 rounded-full ${tone}`} />
          <span className="text-xs text-muted-foreground">{when}</span>
        </div>
        <MarkdownView density="compact" className="text-xs break-words">
          {findingsText(result.findings) || NO_DETAILS}
        </MarkdownView>
      </div>
    </section>
  )
}
