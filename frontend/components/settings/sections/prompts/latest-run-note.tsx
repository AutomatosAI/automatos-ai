'use client'

/**
 * PRD-294 §4.5, D18 (US-205) — in the Make live dialog: the latest test run on that exact version, or, plainly,
 * that there is none (or none that finished), so the change is recorded as made live without a test. It says who
 * started the run (a name, or "the system"; nothing for a person who is gone), and an older version's re-test from
 * while it was live gives that version's own totals. Where the install asks for a passing test before a version goes
 * live (PRD-307), it says that instead.
 */
import type { PromptVersion } from '@/lib/api/system-prompts'

import {
  NEEDS_A_PASSING_TEST, NOT_FINISHED_NOTE, NOT_FINISHED_YET, NOT_PASSED, NO_TEST_RUN, latestRunLine,
} from './copy'
import { dayOf, isLiveRetest, startedBy } from './prompt-model'

export interface LatestRunNoteProps {
  readonly version: PromptVersion
  /** The install makes a draft live only after a test in which every case passed (PRD-307). */
  readonly needsPassingTest: boolean
}

/** What a missing, unfinished or failed test means here; null when the run settles it. */
function consequenceOf({ version, needsPassingTest }: LatestRunNoteProps): string | null {
  const run = version.latest_run
  if (run === null) return needsPassingTest ? NEEDS_A_PASSING_TEST : NO_TEST_RUN
  if (run.state !== 'done') return needsPassingTest ? NOT_FINISHED_YET : NOT_FINISHED_NOTE
  return needsPassingTest && run.draft_failed > 0 ? NOT_PASSED : null
}

export function LatestRunNote({ version, needsPassingTest }: LatestRunNoteProps) {
  const run = version.latest_run
  const finished = run?.state === 'done'
  const consequence = consequenceOf({ version, needsPassingTest })
  return (
    <div
      className="flex flex-col gap-1 rounded-lg border border-border bg-secondary/40 px-3.5 py-3 text-[13px] leading-normal text-foreground"
      data-testid="reason-latest-run" data-tested={finished}
    >
      {run && <p className="m-0">{latestRunLine(run, dayOf(run.finished_at ?? run.started_at), startedBy(run), isLiveRetest(run))}</p>}
      {consequence && <p className={run ? 'm-0 text-muted-foreground' : 'm-0'} data-testid="reason-consequence">{consequence}</p>}
    </div>
  )
}
