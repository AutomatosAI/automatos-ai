'use client'

/**
 * PRD-294 §4.5 — one side of a case's result: the answer, with what only this side says marked (struck through on
 * the live side, underlined on the draft's), the tool calls it asked for (shown, never run), and pass or fail for
 * each check with the reason. An answer whose model call failed says its one sentence instead.
 */
import { StateChip } from '@/components/shared/fold/chips'
import type { PromptTestAnswer } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import { ADDED_WORD, ANSWER_CUT_OFF, FAILED, PASSED, REMOVED_WORD, checkWords } from './copy'
import type { WordPart } from './word-diff'

const PART_LOOKS: Readonly<Record<WordPart['kind'], string>> = {
  same: '',
  removed: 'bg-destructive/15 line-through decoration-destructive',
  added: 'bg-success/15 underline decoration-success underline-offset-2',
}

function Verdict({ passed }: { readonly passed: boolean }) {
  return <StateChip tone={passed ? 'info' : 'warning'}>{passed ? PASSED : FAILED}</StateChip>
}

function Marked({ parts }: { readonly parts: readonly WordPart[] }) {
  return (
    <p className="m-0 whitespace-pre-wrap break-words text-[13px] leading-relaxed text-foreground">
      {parts.map((part, index) => (part.kind === 'same' ? <span key={index}>{part.text}</span> : (
        <span key={index} className={PART_LOOKS[part.kind]} data-kind={part.kind}>
          <span className="sr-only">{part.kind === 'added' ? `${ADDED_WORD}: ` : `${REMOVED_WORD}: `}</span>
          {part.text}
        </span>
      )))}
    </p>
  )
}

export interface AnswerViewProps {
  readonly heading: string
  readonly answer: PromptTestAnswer
  readonly parts: readonly WordPart[]
  readonly testId: string
}

export function AnswerView({ heading, answer, parts, testId }: AnswerViewProps) {
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-2 rounded-lg border border-border bg-card p-3" data-testid={testId}>
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">{heading}</span>
        <Verdict passed={answer.passed} />
      </div>
      {answer.error ? <p role="alert" className="m-0 text-[13px] text-destructive">{answer.error}</p> : <Marked parts={parts} />}
      {!answer.error && answer.cut && (
        <p role="note" data-testid="answer-cut-off" className="m-0 text-[12.5px] font-medium text-warning">
          {ANSWER_CUT_OFF}
        </p>
      )}
      {answer.checks.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-1 p-0">
          {answer.checks.map((check, index) => (
            <li key={index} className={cn('text-[12.5px] leading-snug', check.passed ? 'text-foreground' : 'text-destructive')} data-testid="answer-check" data-passed={check.passed}>
              {`${check.passed ? PASSED : FAILED} · ${checkWords(check.check, check.text)}`}
              {check.why && <span className="block text-muted-foreground">{check.why}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
