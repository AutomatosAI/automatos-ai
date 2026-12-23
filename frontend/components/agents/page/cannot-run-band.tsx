'use client'

/**
 * PRD-291 §4.2 — the cannot-run band, under the head on every tab while the agent cannot run: each reason
 * in the server's words and, where there is one, its fix. A model fix is PRD-287's one press ("Move to
 * <model>"), through its own hook; a missing or refused key links to the provider under Settings → Models.
 * Today's reasons (credit, CLI host) say in their own sentence what to do and carry no button.
 */
import Link from 'next/link'
import { AlertTriangle, Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { NOT_MOVED_TITLE } from '@/components/settings/models/agents/agent-move-copy'
import { useFixMove } from '@/components/settings/models/agents/use-agents-cannot-run'
import { CANNOT_RUN_LABEL } from './agent-page-copy'
import type { CannotRunFix, CannotRunReason } from './cannot-run-model'

export interface CannotRunBandProps {
  readonly agentId: number
  readonly reasons: readonly CannotRunReason[]
}

function FixControl({ fix, busy, moving, onMove }: { fix: CannotRunFix; busy: boolean; moving: boolean; onMove: (id: number) => void }) {
  if (fix.kind === 'link') {
    return <Link href={fix.href} aria-label={fix.ariaLabel} className="text-sm font-medium text-foreground underline-offset-4 hover:underline">{fix.label}</Link>
  }
  return (
    <Button type="button" variant="outline" size="sm" disabled={busy} aria-label={fix.ariaLabel} onClick={() => onMove(fix.agentId)}>
      {moving && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
      {fix.label}
    </Button>
  )
}

export function CannotRunBand({ agentId, reasons }: CannotRunBandProps) {
  const move = useFixMove()
  if (reasons.length === 0) return null
  const notMoved = move.notMoved[agentId]
  return (
    <div role="alert" aria-label={CANNOT_RUN_LABEL} data-testid="cannot-run-band"
      className="mb-3.5 flex flex-col gap-2 rounded-lg border border-destructive/50 bg-destructive/10 px-3.5 py-2.5 text-sm">
      {reasons.map((reason) => (
        <div key={`${reason.source}:${reason.code}`} className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5" data-reason={reason.code}>
          <AlertTriangle className="h-4 w-4 shrink-0 text-destructive" aria-hidden="true" />
          {/* On a phone the fix goes under the sentence, never beside it in a narrow column. */}
          <span className="min-w-[14rem] flex-1 text-foreground">{reason.message}</span>
          {reason.fixes.map((fix) => (
            <FixControl key={`${fix.kind}:${fix.label}`} fix={fix} busy={move.movingId !== null}
              moving={move.movingId === agentId} onMove={move.press} />
          ))}
        </div>
      ))}
      {notMoved && <p className="text-xs text-destructive" data-testid="cannot-run-not-moved">{NOT_MOVED_TITLE}: {notMoved}</p>}
    </div>
  )
}
