'use client'

/**
 * PRD-294 §4.5, §4.8 (US-207) — a test run's result, opened in place (`?prompt=<slug>&run=<id>`): its totals and
 * cost, then each case, changed answers first. While the run is queued or running it says so (the read is repeated
 * by `useTestRun`); a failed run says its one sentence. A run that is not this prompt's says "not found". It says
 * who started the run (a name, or "the system"). A re-test of the live text (its draft and live version are the
 * same) reads as a test of the live version on its model route, with that version's passed and failed counts and
 * one answer per case. When reading a run under way kept failing, it says so, with Retry, above the last answer.
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { PromptTestRun } from '@/lib/api/system-prompts'

import { CaseResult } from './case-result'
import {
  CASES_RESULT_LINE, CASES_TITLE_RESULT, COST_FACT, RUN_ACTIVE_LINE, RUN_FOLLOW_STALLED, RUN_LOADING, RUN_NOT_FOUND,
  RUN_READ_FAILED, RUN_TITLE,
  RUN_WORDS, STAT_CASES, STAT_CHANGED, STAT_FAILED, STAT_PASSED, STAT_SAME, liveRetestLine, liveTotals, routeWords, runLine,
  runTotals, startedByLine,
} from './copy'
import { costWords, isLiveRetest, isRunActive, startedBy } from './prompt-model'
import { FailedLine, NotFoundLine, QuietLine } from './status-lines'
import type { TestRunState } from './use-test-run'

function Stat({ value, label }: { readonly value: number; readonly label: string }) {
  return (
    <div className="flex min-w-[7rem] flex-1 flex-col gap-0.5 rounded-lg border border-border bg-secondary/30 px-3.5 py-3">
      <span className="font-serif text-[26px] font-medium leading-none text-foreground">{value}</span>
      <span className="text-[12.5px] text-muted-foreground">{label}</span>
    </div>
  )
}

/** How many cases ran, then changed and same; a re-test of the live text has nothing to compare, so passed and failed. */
function RunStats({ run, liveRetest }: { readonly run: PromptTestRun; readonly liveRetest: boolean }) {
  return (
    <div className="flex flex-wrap gap-3">
      <Stat value={run.cases_run} label={STAT_CASES} />
      {liveRetest ? (
        <>
          <Stat value={run.draft_passed} label={STAT_PASSED} />
          <Stat value={run.draft_failed} label={STAT_FAILED} />
        </>
      ) : (
        <>
          <Stat value={run.answers_changed} label={STAT_CHANGED} />
          <Stat value={run.cases_run - run.answers_changed} label={STAT_SAME} />
        </>
      )}
    </div>
  )
}

function headLine(run: PromptTestRun, promptName: string, liveRetest: boolean): string {
  return liveRetest
    ? liveRetestLine(run.live_version_number, promptName, routeWords(run.route))
    : runLine(run.draft_version_number, run.live_version_number, promptName)
}

function RunHead({ run, promptName }: { readonly run: PromptTestRun; readonly promptName: string }) {
  const liveRetest = isLiveRetest(run)
  const who = startedBy(run)
  return (
    <SettingsCard alwaysOpen title={RUN_TITLE} description={headLine(run, promptName, liveRetest)} testId="test-run-head">
      <div className="flex flex-col gap-3 py-3">
        <span className="text-[13px] font-medium text-foreground" data-testid="test-run-state">{RUN_WORDS[run.state]}</span>
        {who && <p className="m-0 text-[13px] text-muted-foreground" data-testid="test-run-started">{startedByLine(who)}</p>}
        {isRunActive(run.state) && <p role="status" className="m-0 text-[13px] text-muted-foreground">{RUN_ACTIVE_LINE}</p>}
        {run.state === 'failed' && run.error && (
          <p role="alert" className="m-0 text-[13px] text-destructive" data-testid="test-run-error">{run.error}</p>
        )}
        <RunStats run={run} liveRetest={liveRetest} />
        <p className="m-0 text-[13px] text-foreground" data-testid="test-run-totals">{liveRetest ? liveTotals(run) : runTotals(run)}</p>
        <p className="m-0 text-[13px] text-muted-foreground">{`${COST_FACT}: ${costWords(run.total_cost)}`}</p>
      </div>
    </SettingsCard>
  )
}

function RunCases({ run }: { readonly run: PromptTestRun }) {
  const liveRetest = isLiveRetest(run)
  const ordered = [...run.results].sort((a, b) => Number(b.changed) - Number(a.changed))
  if (ordered.length === 0) return null
  return (
    <SettingsCard alwaysOpen title={CASES_TITLE_RESULT} description={liveRetest ? undefined : CASES_RESULT_LINE} testId="test-run-cases">
      <div className="flex flex-col gap-2 py-3">
        {ordered.map((result) => (
          <CaseResult
            key={result.case_id} result={result} draftNumber={run.draft_version_number} liveNumber={run.live_version_number}
            liveRetest={liveRetest}
          />
        ))}
      </div>
    </SettingsCard>
  )
}

export interface TestRunPanelProps {
  readonly state: TestRunState
  readonly promptName: string
}

export function TestRunPanel({ state, promptName }: TestRunPanelProps) {
  const { read } = state
  if (read.kind === 'none') return null
  if (read.kind === 'loading') return <QuietLine text={RUN_LOADING} testId="test-run-loading" />
  if (read.kind === 'missing') return <NotFoundLine text={RUN_NOT_FOUND} testId="test-run-not-found" />
  if (read.kind === 'failed') return <FailedLine text={RUN_READ_FAILED} onRetry={state.retry} testId="test-run-failed" />
  return (
    <div className="flex flex-col gap-4" data-testid="test-run">
      {state.stalled && <FailedLine text={RUN_FOLLOW_STALLED} onRetry={state.retry} testId="test-run-stalled" />}
      <RunHead run={read.run} promptName={promptName} />
      <RunCases run={read.run} />
    </div>
  )
}
