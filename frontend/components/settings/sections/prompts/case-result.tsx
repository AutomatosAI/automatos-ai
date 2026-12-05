'use client'

/**
 * PRD-294 §4.5, §4.8 (US-207) — one case of a test run: its input, then the live version's answer and the draft's
 * side by side with what differs marked, and pass or fail for each check. A changed case opens by itself. A
 * re-test of the live text shows that version's one answer, never two identical columns.
 */
import { StateChip } from '@/components/settings/parts/chips'
import type { PromptTestCaseResult } from '@/lib/api/system-prompts'

import { AnswerView } from './answer-view'
import { CHANGED, DIFF_LEGEND, DRAFT_ANSWER, INPUT_TITLE, LIVE_ANSWER, NO_LIVE_ANSWER, SAME, answerHeading } from './copy'
import { sideOf, wordDiff, type WordPart } from './word-diff'

export interface CaseResultProps {
  readonly result: PromptTestCaseResult
  readonly draftNumber: number | null
  readonly liveNumber: number | null
  /**
   * A re-test of the live text against itself: one answer, the live version's (the run keeps the same shape, so it
   * is the run's `draft` answer, from the version under test), with no changed-or-same mark and nothing to compare.
   */
  readonly liveRetest: boolean
}

function InputList({ input }: { readonly input: Readonly<Record<string, string>> }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="font-mono text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">{INPUT_TITLE}</span>
      <dl className="m-0 flex flex-col gap-1">
        {Object.entries(input).map(([name, value]) => (
          <div key={name} className="flex flex-col">
            <dt className="font-mono text-[12px] text-muted-foreground">{name}</dt>
            <dd className="m-0 whitespace-pre-wrap break-words text-[13px] text-foreground">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

/** The live version's answer and the draft's, side by side, with what differs marked. */
function SideBySide({ result, draftNumber, liveNumber }: Omit<CaseResultProps, 'liveRetest'>) {
  const parts: WordPart[] = result.live
    ? wordDiff(result.live.answer, result.draft.answer)
    : [{ kind: 'same', text: result.draft.answer }]
  return (
    <>
      <div className="flex flex-col gap-3 lg:flex-row">
        {result.live ? (
          <AnswerView heading={answerHeading(liveNumber, LIVE_ANSWER)} answer={result.live} parts={sideOf(parts, 'live')} testId="answer-live" />
        ) : (
          <p className="m-0 flex-1 text-[13px] text-muted-foreground">{NO_LIVE_ANSWER}</p>
        )}
        <AnswerView heading={answerHeading(draftNumber, DRAFT_ANSWER)} answer={result.draft} parts={sideOf(parts, 'draft')} testId="answer-draft" />
      </div>
      {result.changed && <p className="m-0 text-[12px] text-muted-foreground">{DIFF_LEGEND}</p>}
    </>
  )
}

export function CaseResult({ result, draftNumber, liveNumber, liveRetest }: CaseResultProps) {
  return (
    <details open={result.changed} className="group rounded-lg border border-border bg-card" data-testid={`case-result-${result.case_id}`}>
      <summary className="flex cursor-pointer flex-wrap items-center gap-2 px-4 py-3 text-sm font-medium text-foreground">
        {result.name}
        {!liveRetest && <StateChip tone={result.changed ? 'warning' : 'resting'}>{result.changed ? CHANGED : SAME}</StateChip>}
      </summary>
      <div className="flex flex-col gap-3 border-t border-border px-4 py-3">
        <InputList input={result.input} />
        {liveRetest ? (
          <AnswerView
            heading={answerHeading(liveNumber, LIVE_ANSWER)} answer={result.draft}
            parts={[{ kind: 'same', text: result.draft.answer }]} testId="answer-live"
          />
        ) : (
          <SideBySide result={result} draftNumber={draftNumber} liveNumber={liveNumber} />
        )}
      </div>
    </details>
  )
}
