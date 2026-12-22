/**
 * PRD-316 §4.3 — a change as the Executor wrote it, line by line: what goes, what comes, nothing hidden or cut off.
 */
import { visible } from '@/lib/changes/visible'
import { cn } from '@/lib/utils'

type LineKind = 'added' | 'removed' | 'place' | 'same'

const LOOKS: Readonly<Record<LineKind, string>> = {
  added: 'bg-success/15', removed: 'bg-destructive/15', place: 'text-muted-foreground', same: '',
}
const SPOKEN: Readonly<Partial<Record<LineKind, string>>> = { added: 'Added: ', removed: 'Removed: ' }

function kindOf(line: string): LineKind {
  if (/^(---|\+\+\+) |^@@/.test(line)) return 'place'
  if (line.startsWith('+')) return 'added'
  return line.startsWith('-') ? 'removed' : 'same'
}

export function DiffText({ title, text }: { readonly title: string; readonly text: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <h5 className="text-xs font-medium text-muted-foreground">{title}</h5>
      <div className="rounded-lg border border-border bg-secondary/30 p-2 font-mono text-xs leading-relaxed" data-testid="change-diff">
        {text.replace(/\n$/, '').split('\n').map((line, index) => {
          const kind = kindOf(line)
          return (
            <div key={index} data-kind={kind} className={cn('min-h-[1.4em] whitespace-pre-wrap break-all px-1', LOOKS[kind])}>
              {SPOKEN[kind] && <span className="sr-only">{SPOKEN[kind]}</span>}
              {visible(line)}
            </div>
          )
        })}
      </div>
    </div>
  )
}
