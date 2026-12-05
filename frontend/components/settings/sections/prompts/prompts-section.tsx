'use client'

/**
 * PRD-294 §4.8 (US-206, US-207), PRD-293 §4.5 — Settings → Prompts on the section frame, operators only (D19), in
 * the list shape: every stored prompt (its live version, a draft mark and the draft's last test), one opened in
 * place by its slug (`?prompt=<slug>`), and one of its test runs (`&run=<id>`: the address a ticket links to). An
 * unknown slug shows the list with a line saying so; an unknown run, the prompt with a line saying so.
 *
 * The opened prompt's text is the section's one draft part: Save (or Save as draft) sends the text and the note as
 * a new draft, and leaving with it unsaved asks, also for a move that only closes the prompt (`openPromptOf`).
 * Make live, Roll back and Reset each ask for a reason. A run that is
 * queued or running is read again every few seconds until it ends. A failed first read shows the failed card with
 * Retry, never an empty list.
 */
import { useSearchParams } from 'next/navigation'

import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { PageKeyRule } from '@/components/shared/page/draft/leave-decision'
import type { StoredPrompt } from '@/lib/api/system-prompts'

import { CASES_TITLE, FAILED_DETAIL, HOW_LINE, HOW_TITLE, PROMPT_NOT_FOUND, TEXT_AREA } from './copy'
import { PromptList } from './prompt-list'
import { PROMPT_PARAM, RUN_PARAM } from './prompt-model'
import { PromptOpen } from './prompt-open'
import { PromptOpenSide } from './prompt-open-side'
import { NO_FILTERS, usePromptList } from './prompt-queries'
import { NotFoundLine } from './status-lines'
import { CASES_AREA_ID } from './test-case-form'
import { TEXT_AREA_ID } from './use-prompt-text'
import { useTestRun, type TestRunState } from './use-test-run'

/** The open prompt's draft areas, in the page's order: its text and note, and a test case being written. */
const AREAS: readonly DraftArea[] = [{ id: TEXT_AREA_ID, label: TEXT_AREA }, { id: CASES_AREA_ID, label: CASES_TITLE }]

/**
 * The prompt the address opens: a move to another prompt or to the list, by any way (the section's row in the
 * list, Back, a link), leaves the open prompt, so with its text unsaved it asks first. A run of the same prompt
 * (`&run=`) keeps the text mounted, so it does not.
 */
export const openPromptOf: PageKeyRule = (address) => address.searchParams.get(PROMPT_PARAM) ?? ''
const LOADING_CARDS: LoadingCards = { main: 2, side: 1 }

function HowCard() {
  return (
    <SideCard title={HOW_TITLE} testId="prompts-how">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{HOW_LINE}</p>
    </SideCard>
  )
}

interface ColumnsArgs {
  readonly prompt: StoredPrompt | undefined
  readonly slug: string | null
  readonly runId: string | null
  readonly run: TestRunState
  readonly readOnly: boolean
}

function columnsOf({ prompt, slug, runId, run, readOnly }: ColumnsArgs) {
  if (prompt) {
    return {
      main: <PromptOpen key={prompt.id} prompt={prompt} runId={runId} run={run} readOnly={readOnly} />,
      side: <PromptOpenSide key={prompt.id} prompt={prompt} runId={runId} run={run} readOnly={readOnly} />,
    }
  }
  const missing = slug !== null && <NotFoundLine text={PROMPT_NOT_FOUND} testId="prompt-not-found" />
  return { main: <>{missing}<PromptList /></>, side: <HowCard /> }
}

export function PromptsSection({ readOnly }: SectionBodyProps) {
  const list = usePromptList(NO_FILTERS)
  const params = useSearchParams()
  const slug = params?.get(PROMPT_PARAM) || null
  const runId = params?.get(RUN_PARAM) || null
  const prompt = slug === null ? undefined : list.data?.find((candidate) => candidate.slug === slug)
  const run = useTestRun(prompt?.id ?? null, prompt ? runId : null)
  const columns = list.data ? columnsOf({ prompt, slug, runId, run, readOnly }) : null
  return (
    <SectionFrame
      section="prompts" areas={prompt && !readOnly ? AREAS : undefined} readOnly={readOnly} pageKey={openPromptOf}
      read={sectionReadOf([list], FAILED_DETAIL)} loadingCards={LOADING_CARDS}
      main={columns?.main ?? null} side={columns?.side ?? null}
    />
  )
}
