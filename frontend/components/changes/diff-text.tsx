/**
 * PRD-316 §4.3 — a change as the Executor wrote it, line by line: what goes, what comes, nothing hidden or cut off.
 */
import { diffLines } from '@/lib/changes/diff'
import type { LineKind } from '@/lib/changes/diff'
import { visible } from '@/lib/changes/visible'
import { cn } from '@/lib/utils'

import { AS_WRITTEN } from './as-written'

const LOOKS: Readonly<Record<LineKind, string>> = {
  added: 'bg-success/15', removed: 'bg-destructive/15', place: 'text-muted-foreground', same: '',
}
const SPOKEN: Readonly<Partial<Record<LineKind, string>>> = { added: 'Added: ', removed: 'Removed: ' }

export function DiffText({ title, text }: { readonly title: string; readonly text: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <h5 className="text-xs font-medium text-muted-foreground">{title}</h5>
      <div className="rounded-lg border border-border bg-secondary/30 p-2 font-mono text-xs leading-relaxed" data-testid="change-diff">
        {diffLines(text).map(({ kind, text: line }, index) => (
          <div key={index} data-kind={kind} className={cn('min-h-[1.4em] whitespace-pre-wrap break-all px-1', AS_WRITTEN, LOOKS[kind])}>
            {SPOKEN[kind] && <span className="sr-only">{SPOKEN[kind]}</span>}
            {visible(line)}
          </div>
        ))}
      </div>
    </div>
  )
}
