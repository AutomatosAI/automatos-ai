'use client'

/**
 * PRD-294 §4.8 (US-207) — beside a test run's result: what the test was (the draft, the live version it ran
 * beside, or the one live version a re-test ran; who started it; when, the cost, the model) and what next: Make
 * live (while that version is still a draft; the reason dialog asks and shows this run) or keep editing (back to
 * the text). A re-test of the live text has no draft, so it offers only keep editing. While the prompt's text has
 * changes not yet saved, Make live waits and says so: the version it would make live is not the text being edited.
 */
import { useState } from 'react'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import type { PromptTestRun, StoredPrompt } from '@/lib/api/system-prompts'

import {
  BESIDE_FACT, COST_FACT, DRAFT_FACT, ESTIMATE_ROUTE, KEEP_EDITING, MAKE_LIVE, RAN_FACT, STARTED_BY_FACT, THIS_TEST,
  UNSAVED_TEXT_FIRST, VERSION_FACT, WHAT_NEXT, WHAT_NEXT_LINE, besideWords, routeWords, versionWords,
} from './copy'
import { FactRow } from './fact-row'
import { costWords, dayOf, isLiveRetest, promptsHref, startedBy } from './prompt-model'
import { usePromptVersions } from './prompt-queries'
import { ReasonDialog } from './reason-dialog'
import type { ReasonTarget } from './reason-target'
import { TEXT_AREA_ID } from './use-prompt-text'
import type { TestRunState } from './use-test-run'

/** Which versions ran: the draft and the live one beside it, or, for a re-test of the live text, that one version. */
function VersionFacts({ run }: { readonly run: PromptTestRun }) {
  if (isLiveRetest(run)) {
    return run.live_version_number === null ? null : <FactRow label={VERSION_FACT} value={besideWords(run.live_version_number)} />
  }
  return (
    <>
      {run.draft_version_number !== null && <FactRow label={DRAFT_FACT} value={versionWords(run.draft_version_number)} />}
      {run.live_version_number !== null && <FactRow label={BESIDE_FACT} value={besideWords(run.live_version_number)} />}
    </>
  )
}

function ThisTest({ run }: { readonly run: PromptTestRun }) {
  const who = startedBy(run)
  return (
    <SideCard title={THIS_TEST} testId="test-run-facts">
      <dl className="m-0 flex flex-col gap-2">
        <VersionFacts run={run} />
        {who && <FactRow label={STARTED_BY_FACT} value={who} testId="test-run-started-by" />}
        <FactRow label={RAN_FACT} value={dayOf(run.started_at) ?? run.started_at} />
        <FactRow label={COST_FACT} value={costWords(run.total_cost)} />
        <FactRow label={ESTIMATE_ROUTE} value={routeWords(run.route)} />
      </dl>
    </SideCard>
  )
}

function WhatNext({ prompt, run, readOnly }: { readonly prompt: StoredPrompt; readonly run: PromptTestRun; readonly readOnly: boolean }) {
  const versions = usePromptVersions(prompt.id)
  const [asking, setAsking] = useState<ReasonTarget | null>(null)
  const unsaved = useDraft().dirtyAreas.includes(TEXT_AREA_ID)
  const draft = versions.data?.find((version) => version.id === run.draft_version_id && version.status === 'draft')
  return (
    <SideCard title={WHAT_NEXT} testId="test-run-next">
      {draft && !readOnly && (
        <p className="m-0 text-[13px] leading-normal text-muted-foreground" data-testid="test-run-next-line">
          {unsaved ? UNSAVED_TEXT_FIRST : WHAT_NEXT_LINE}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        {draft && !readOnly && (
          <Button type="button" className={PART_BUTTON} disabled={unsaved} onClick={() => setAsking({ action: 'make_live', version: draft })}>
            {MAKE_LIVE}
          </Button>
        )}
        <Button asChild variant="outline" className={OUTLINE_BUTTON}><Link href={promptsHref(prompt.slug)}>{KEEP_EDITING}</Link></Button>
      </div>
      <ReasonDialog promptId={prompt.id} target={asking} liveNumber={prompt.active_version_number} onClose={() => setAsking(null)} />
    </SideCard>
  )
}

export interface RunSideProps {
  readonly prompt: StoredPrompt
  readonly run: TestRunState
  readonly readOnly: boolean
}

export function RunSide({ prompt, run, readOnly }: RunSideProps) {
  if (run.read.kind !== 'ready') {
    return (
      <SideCard title={WHAT_NEXT} testId="test-run-next">
        <Button asChild variant="outline" className={OUTLINE_BUTTON}><Link href={promptsHref(prompt.slug)}>{KEEP_EDITING}</Link></Button>
      </SideCard>
    )
  }
  return (
    <>
      <ThisTest run={run.read.run} />
      <WhatNext prompt={prompt} run={run.read.run} readOnly={readOnly} />
    </>
  )
}
