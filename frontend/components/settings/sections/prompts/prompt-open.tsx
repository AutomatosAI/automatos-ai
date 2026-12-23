'use client'

/**
 * PRD-294 §4.8 (US-206, US-207) — a prompt opened in place (`/settings/prompts?prompt=<slug>`), the main column:
 * a link back, its name and what it does, then its text (saved with the section's Save, as a new draft), Compare,
 * its versions and its test cases. With `&run=<id>` the run's result is shown instead; the text stays mounted,
 * hidden, so an unsaved edit is kept and leaving still asks. The versions are read once; when that read fails,
 * nothing is drawn to change, and Retry reads again. After a draft is saved, until the versions read has it, the
 * text shown stays the one saved and Test and Make live wait; when that re-read failed, it says so, with Retry.
 *
 * PRD-315 1.15: the versions and the test cases open and close, start closed and come back as they were left, the same
 * for every prompt. The text stays open; Compare is drawn by its own button, open.
 *
 * PRD-307: `PromptOpenBody` is the same without the head, for a workspace's own prompt in its dialog
 * (`components/prompts`). There the cards start open, and the text may start with what the person had typed outside.
 */
import { useState } from 'react'

import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { SkeletonCard } from '@/components/shared/page/load-states'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { PromptVersion } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import { CompareCard } from './compare-card'
import { CASES_TITLE, TEXT_AREA, VERSIONS_FAILED, VERSIONS_REREAD_FAILED } from './copy'
import { PromptActions } from './prompt-actions'
import { PromptBackLink } from './prompt-back-link'
import { isRunActive, liveVersion, newestDraft, type OpenedPrompt } from './prompt-model'
import { usePromptPlace } from './prompt-place'
import { usePromptRuns, usePromptVersions } from './prompt-queries'
import { PromptTextCard } from './prompt-text-card'
import { ReasonDialog } from './reason-dialog'
import type { ReasonTarget } from './reason-target'
import { FailedLine } from './status-lines'
import { CASES_AREA_ID } from './test-case-form'
import { TestCasesCard } from './test-cases-card'
import { TestRunPanel } from './test-run-panel'
import { TestStartDialog } from './test-start-dialog'
import { TEXT_AREA_ID, usePromptText } from './use-prompt-text'
import type { TestRunState } from './use-test-run'
import { VersionsCard } from './versions-card'

/** An open prompt's draft areas, in the page's order: its text and note, and a test case being written. */
export const PROMPT_AREAS: readonly DraftArea[] = [
  { id: TEXT_AREA_ID, label: TEXT_AREA }, { id: CASES_AREA_ID, label: CASES_TITLE },
]

/** Where the open cards are kept in this browser, and how they start: in Settings, and in a prompt's own dialog. */
const SETTINGS_CARDS = { start: 'closed', keptAs: 'settings.prompts' } as const
const DIALOG_CARDS = { start: 'open', keptAs: 'workspace.prompts' } as const
const NO_NAMES: readonly string[] = []
const VERSIONS_CARD = 'versions'
const CASES_CARD = 'cases'
const CARD_IDS: readonly string[] = [VERSIONS_CARD, CASES_CARD]

export interface PromptOpenProps {
  readonly prompt: OpenedPrompt & { readonly description: string | null }
  /** The run shown in place of the text, from the address; null: none. */
  readonly runId: string | null
  readonly run: TestRunState
  readonly readOnly: boolean
}

function Head({ prompt }: { readonly prompt: PromptOpenProps['prompt'] }) {
  return (
    <header className="flex flex-col gap-3.5" data-testid="prompt-open-head">
      <PromptBackLink />
      <div className="flex flex-col gap-1.5">
        <h2 className="m-0 font-serif text-[22px] font-medium leading-tight text-foreground">{prompt.display_name}</h2>
        {prompt.description && <p className="m-0 max-w-[68ch] text-sm leading-normal text-muted-foreground">{prompt.description}</p>}
      </div>
    </header>
  )
}

/** The versions read again after a change: whether that failed, and Retry. */
interface VersionsReread {
  readonly failed: boolean
  readonly retry: () => void
}

interface ReadyProps {
  readonly prompt: OpenedPrompt
  readonly versions: readonly PromptVersion[]
  readonly reread: VersionsReread
  readonly hidden: boolean
  readonly readOnly: boolean
  /** Words typed outside and not saved yet, which the text starts with; null: none. */
  readonly startWith: string | null
}

function OpenReady({ prompt, versions, reread, hidden, readOnly, startWith }: ReadyProps) {
  const draft = newestDraft(versions)
  const live = liveVersion(versions)
  const from = draft ?? live
  const text = usePromptText(prompt.id, from?.content ?? prompt.active_content ?? '', versions, startWith)
  const current = text.behind ? undefined : draft
  const runs = usePromptRuns(prompt.id)
  const [comparing, setComparing] = useState(false)
  const [asking, setAsking] = useState<ReasonTarget | null>(null)
  const [testing, setTesting] = useState<PromptVersion | null>(null)
  const active = runs.data?.find((run) => isRunActive(run.state))
  const cardsAs = usePromptPlace() ? DIALOG_CARDS : SETTINGS_CARDS
  const cards = useCardState(CARD_IDS, cardsAs.start, cardsAs.keptAs)
  const actions = (
    <PromptActions
      hasDraft={current !== undefined} waiting={text.behind} dirty={text.dirty} canCompare={versions.length > 1}
      comparing={comparing} slug={prompt.slug} runningId={active?.id ?? null}
      onTest={() => setTesting(current ?? null)}
      onMakeLive={() => setAsking(current ? { action: 'make_live', version: current } : null)}
      onCompare={() => setComparing((open) => !open)}
    />
  )
  return (
    <div hidden={hidden} className={cn('flex-col gap-4', hidden ? 'hidden' : 'flex')} data-testid="prompt-editor">
      <PromptTextCard
        names={prompt.placeholders} from={text.behind ? undefined : from} noVersionYet={versions.length === 0 && !text.behind}
        newerLive={draft && live && live.version_number > draft.version_number ? live.version_number : undefined}
        text={text} readOnly={readOnly} actions={actions}
      />
      {text.behind && reread.failed && (
        <FailedLine text={VERSIONS_REREAD_FAILED} onRetry={reread.retry} testId="prompt-versions-reread-failed" />
      )}
      {comparing && <CompareCard promptId={prompt.id} versions={versions} />}
      <OpenCloseAll cards={cards} />
      <VersionsCard
        promptId={prompt.id} slug={prompt.slug} versions={versions} readOnly={readOnly} opening={cards.bind(VERSIONS_CARD)}
        onRollBack={(version) => setAsking({ action: 'roll_back', version })}
      />
      <TestCasesCard
        promptId={prompt.id} placeholders={prompt.placeholders ?? NO_NAMES} caseKeys={prompt.case_keys} readOnly={readOnly}
        opening={cards.bind(CASES_CARD)}
      />
      <ReasonDialog
        promptId={prompt.id} target={asking} liveNumber={prompt.active_version_number}
        needsPassingTest={prompt.needs_passing_test} onClose={() => setAsking(null)}
      />
      <TestStartDialog promptId={prompt.id} slug={prompt.slug} version={testing} onClose={() => setTesting(null)} />
    </div>
  )
}

export interface PromptOpenBodyProps extends Omit<PromptOpenProps, 'prompt'> {
  readonly prompt: OpenedPrompt
  readonly startWith?: string | null
}

/** The opened prompt under its head: its text, versions and test cases, or one of its test runs. */
export function PromptOpenBody({ prompt, runId, run, readOnly, startWith = null }: PromptOpenBodyProps) {
  const versions = usePromptVersions(prompt.id)
  const showingRun = runId !== null
  return (
    <>
      {showingRun && <TestRunPanel state={run} promptName={prompt.display_name} />}
      {versions.data && (
        <OpenReady
          prompt={prompt} versions={versions.data} hidden={showingRun} readOnly={readOnly} startWith={startWith}
          reread={{ failed: versions.isError && !versions.isFetching, retry: () => { void versions.refetch() } }}
        />
      )}
      {!versions.data && versions.isError && !showingRun && (
        <FailedLine text={VERSIONS_FAILED} onRetry={() => { void versions.refetch() }} testId="prompt-versions-failed" />
      )}
      {!versions.data && !versions.isError && !showingRun && <SkeletonCard />}
    </>
  )
}

export function PromptOpen({ prompt, runId, run, readOnly }: PromptOpenProps) {
  return (
    <div className="flex flex-col gap-4" data-testid={`prompt-open-${prompt.slug}`}>
      <Head prompt={prompt} />
      <PromptOpenBody prompt={prompt} runId={runId} run={run} readOnly={readOnly} />
    </div>
  )
}
