'use client'

/**
 * PRD-294 §4.8 — two versions side by side from a line diff: the left (the version compared from) keeps its
 * own lines and strikes through the removed ones; the right keeps its own and underlines the added ones. Each
 * marked line also says its state in words for a screen reader.
 */
import type { PromptComparison, PromptDiffLine } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import { ADDED_WORD, REMOVED_WORD, STATE_WORDS, versionWords } from './copy'

const LINE_LOOKS: Readonly<Record<PromptDiffLine['kind'], string>> = {
  same: 'text-foreground',
  removed: 'bg-destructive/15 text-foreground line-through decoration-destructive',
  added: 'bg-success/15 text-foreground underline decoration-success underline-offset-2',
}

const SPOKEN: Readonly<Partial<Record<PromptDiffLine['kind'], string>>> = { removed: REMOVED_WORD, added: ADDED_WORD }

function Side({ title, lines, testId }: { readonly title: string; readonly lines: readonly PromptDiffLine[]; readonly testId: string }) {
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1.5" data-testid={testId}>
      <span className="font-mono text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">{title}</span>
      <div className="flex flex-col rounded-lg border border-border bg-secondary/30 p-3 font-mono text-[12.5px] leading-relaxed">
        {lines.map((line, index) => (
          <div key={index} className={cn('min-h-[1.4em] whitespace-pre-wrap break-words px-1', LINE_LOOKS[line.kind])} data-testid="diff-line" data-kind={line.kind}>
            {SPOKEN[line.kind] && <span className="sr-only">{`${SPOKEN[line.kind]}: `}</span>}
            {line.text}
          </div>
        ))}
      </div>
    </div>
  )
}

export function DiffColumns({ comparison }: { readonly comparison: PromptComparison }) {
  const { base, other, lines } = comparison
  return (
    <div className="flex flex-col gap-3 lg:flex-row" data-testid="prompt-diff">
      <Side
        title={`${versionWords(base.version_number)} · ${STATE_WORDS[base.status]}`}
        lines={lines.filter((line) => line.kind !== 'added')} testId="diff-base"
      />
      <Side
        title={`${versionWords(other.version_number)} · ${STATE_WORDS[other.status]}`}
        lines={lines.filter((line) => line.kind !== 'removed')} testId="diff-other"
      />
    </div>
  )
}
