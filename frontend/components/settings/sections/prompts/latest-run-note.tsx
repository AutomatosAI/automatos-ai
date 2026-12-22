'use client'

/**
 * PRD-294 §4.5, D18 (US-205) — in the Make live dialog: the latest test run on that exact version, or, plainly,
 * that there is none (or none that finished), so the change is recorded as made live without a test. It says who
 * started the run (a name, or "the system"; nothing for a person who is gone), and an older version's re-test from
 * while it was live gives that version's own totals.
 */
import type { PromptVersion } from '@/lib/api/system-prompts'

import { NOT_FINISHED_NOTE, NO_TEST_RUN, latestRunLine } from './copy'
import { dayOf, isLiveRetest, startedBy } from './prompt-model'

export function LatestRunNote({ version }: { readonly version: PromptVersion }) {
  const run = version.latest_run
  const finished = run?.state === 'done'
  return (
    <div
      className="flex flex-col gap-1 rounded-lg border border-border bg-secondary/40 px-3.5 py-3 text-[13px] leading-normal text-foreground"
      data-testid="reason-latest-run" data-tested={finished}
    >
      {run && <p className="m-0">{latestRunLine(run, dayOf(run.finished_at ?? run.started_at), startedBy(run), isLiveRetest(run))}</p>}
      {!run && <p className="m-0">{NO_TEST_RUN}</p>}
      {run && !finished && <p className="m-0 text-muted-foreground">{NOT_FINISHED_NOTE}</p>}
    </div>
  )
}
