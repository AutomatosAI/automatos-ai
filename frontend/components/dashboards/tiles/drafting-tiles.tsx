'use client'

/**
 * PRD-300 §5.13, §5.14 (US-210) — what a page shows while Auto drafts a dashboard: a fixed set of placeholder tiles
 * in the look of state 11, "Being drafted". The server hands a draft over whole, so a placeholder has no label, no
 * count and no menu (there is nothing to act on yet); the real tiles replace them when the draft arrives. The Draft
 * screen puts its one status line (what Auto is doing) above them.
 */
import { BEING_DRAFTED } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

/** The figures in the first row, then one wide chart: the shape most drafts take. */
const FIGURE_PLACEHOLDERS = 3

function Mark() {
  return <span className="font-mono text-[10.5px] text-muted-foreground">{BEING_DRAFTED}</span>
}

function Placeholder({ wide }: { wide: boolean }) {
  return (
    <div className="flex min-w-0 flex-col gap-2.5 rounded-lg border border-border bg-card px-4 pb-3 pt-3.5">
      <div className="flex min-h-[22px] items-center gap-2">
        <span aria-hidden className="h-2.5 w-2/5 rounded bg-secondary" />
        <span className="flex-1" />
        <Mark />
      </div>
      {wide ? (
        <div aria-hidden className="h-[150px] rounded-md bg-secondary" />
      ) : (
        <div aria-hidden className="flex flex-col gap-1.5">
          <span className="block h-[30px] w-[46%] rounded bg-secondary" />
          <span className="block h-2.5 w-[70%] rounded bg-secondary" />
        </div>
      )}
      <span aria-hidden className="block h-2.5 w-1/2 rounded bg-secondary" />
    </div>
  )
}

export function DraftingTiles({ className }: { className?: string }) {
  return (
    <div role="status" aria-busy="true" aria-label={BEING_DRAFTED} className={cn('flex flex-col gap-4', className)}>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {Array.from({ length: FIGURE_PLACEHOLDERS }, (_, index) => (
          <Placeholder key={index} wide={false} />
        ))}
      </div>
      <Placeholder wide />
    </div>
  )
}
