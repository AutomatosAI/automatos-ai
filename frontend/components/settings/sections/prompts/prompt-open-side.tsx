'use client'

/**
 * PRD-294 §4.8 — the side column of an opened prompt: facts (its live version, the last test on its draft), its
 * earlier test runs (each opens its result in place, says who started it, and marks a re-test of the live text as
 * such) and Reset to default (the reason dialog asks; a workspace's own prompt has no default). Beside a run's
 * result: what that test was, and what next (Make live, or keep editing).
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { FOCUS_RING, OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { cn } from '@/lib/utils'

import {
  FACTS_TITLE, LAST_TEST_FACT, LIVE_FACT, NO_DRAFT, NO_RUNS, NO_TEST_FOR_DRAFT, RESET, RESET_LINE, RESET_TITLE, RUNS_FAILED,
  RUNS_TITLE, WORDS_IN_USE, liveWords, runLinkWords, runResultWords,
} from './copy'
import { FactRow } from './fact-row'
import { dayOf, isLiveRetest, newestDraft, startedBy, type OpenedPrompt } from './prompt-model'
import { RunLink, usePromptPlace } from './prompt-place'
import { usePromptRuns, usePromptVersions } from './prompt-queries'
import { ReasonDialog } from './reason-dialog'
import { RunSide } from './run-side'
import { FailedLine, QuietLine } from './status-lines'
import type { TestRunState } from './use-test-run'

const LINK_CLASS = cn('rounded-sm text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)

/** The live version, or, for words nobody has changed since versions began to be kept, that they are in use. */
function liveFact(prompt: OpenedPrompt): string {
  return prompt.active_version_number === null && prompt.active_content ? WORDS_IN_USE : liveWords(prompt.active_version_number)
}

function FactsCard({ prompt }: { readonly prompt: OpenedPrompt }) {
  const versions = usePromptVersions(prompt.id)
  const draft = versions.data ? newestDraft(versions.data) : undefined
  const lastTest = draft?.latest_run ? runResultWords(draft.latest_run) : NO_TEST_FOR_DRAFT
  return (
    <SideCard title={FACTS_TITLE} testId="prompt-facts">
      <dl className="m-0 flex flex-col gap-2">
        <FactRow label={LIVE_FACT} value={liveFact(prompt)} />
        {versions.data && <FactRow label={LAST_TEST_FACT} value={draft ? lastTest : NO_DRAFT} testId="prompt-last-test" />}
      </dl>
    </SideCard>
  )
}

function RunsCard({ prompt }: { readonly prompt: OpenedPrompt }) {
  const runs = usePromptRuns(prompt.id)
  return (
    <SideCard title={RUNS_TITLE} testId="prompt-runs">
      {runs.isError && !runs.data && <FailedLine text={RUNS_FAILED} onRetry={() => { void runs.refetch() }} testId="prompt-runs-failed" />}
      {runs.data && runs.data.length === 0 && <QuietLine text={NO_RUNS} />}
      <ul className="m-0 flex list-none flex-col gap-2 p-0">
        {(runs.data ?? []).map((run) => (
          <li key={run.id} className="flex flex-col gap-0.5">
            <RunLink slug={prompt.slug} runId={run.id} className={LINK_CLASS}>
              {runLinkWords(run.draft_version_number, isLiveRetest(run), dayOf(run.started_at), startedBy(run))}
            </RunLink>
            <span className="text-[12.5px] text-muted-foreground">{runResultWords(run)}</span>
          </li>
        ))}
      </ul>
    </SideCard>
  )
}

function ResetCard({ prompt }: { readonly prompt: OpenedPrompt }) {
  const [asking, setAsking] = useState(false)
  return (
    <SideCard title={RESET_TITLE} testId="prompt-reset">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{RESET_LINE}</p>
      <Button type="button" variant="outline" className={cn(OUTLINE_BUTTON, 'w-fit')} onClick={() => setAsking(true)}>{RESET}</Button>
      <ReasonDialog
        promptId={prompt.id} target={asking ? { action: 'reset' } : null} liveNumber={prompt.active_version_number}
        onClose={() => setAsking(false)}
      />
    </SideCard>
  )
}

export interface PromptOpenSideProps {
  readonly prompt: OpenedPrompt
  readonly runId: string | null
  readonly run: TestRunState
  readonly readOnly: boolean
}

export function PromptOpenSide({ prompt, runId, run, readOnly }: PromptOpenSideProps) {
  const ownPrompt = usePromptPlace() !== null
  if (runId !== null) return <RunSide prompt={prompt} run={run} readOnly={readOnly} />
  return (
    <>
      <FactsCard prompt={prompt} />
      <RunsCard prompt={prompt} />
      {!readOnly && !ownPrompt && <ResetCard prompt={prompt} />}
    </>
  )
}
