'use client'

/**
 * PRD-294 §4.4, §4.8 — one version in the opened prompt's list: its number, state, when it was saved and by whom
 * (a name, or "the system"; never a bare id), the reason it was made live (and the mark when that was without a
 * test) from the prompt's record, unless its words were edited in place and nobody was asked, its note, and the latest test run on it (a link to the result; a re-test of the
 * live text, started by the system after a model change, reads as such). An older version can be rolled back to
 * (the reason dialog asks); a draft can be deleted, after a tick.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  DESTRUCTIVE_OUTLINE_BUTTON, FOCUS_RING, OUTLINE_BUTTON, StateChip, type ChipTone,
} from '@/components/shared/fold/chips'
import { ConfirmWithTick } from '@/components/settings/parts/confirm-with-tick'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { clearHarnessNote, deleteDraft, type PromptChange, type PromptTestRunSummary, type PromptVersion } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import {
  CLEAR_HARNESS_NOTE, CLEAR_NOTE_CARD_COPY, DELETE_DRAFT, HARNESS_AUTHOR, LIVE_RETEST_WORD, NOT_CHANGED, ROLL_BACK,
  STATE_WORDS, WITHOUT_TEST_MARK, byLine, changeLine, clearHarnessNoteWords, deleteDraftWords, noteLine, reasonLine,
  runResultWords, versionWords, whoDid,
} from './copy'
import { dayOf, isLiveRetest, startedBy } from './prompt-model'
import { RunLink } from './prompt-place'
import { useRefreshPrompts } from './prompt-queries'

const LINK_CLASS = cn('w-fit rounded-sm text-[12.5px] text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)

const STATE_TONES: Readonly<Record<PromptVersion['status'], ChipTone>> = { draft: 'warning', active: 'info', archived: 'resting' }

/** "4 December 2026 · by <name>"; "by the system" for a seed or HARNESS; no "by" for a person who is gone. */
function whenAndWho(version: PromptVersion): string {
  const who = whoDid(version.created_by_name, version.created_by)
  return [dayOf(version.created_at), who && byLine(who)].filter(Boolean).join(' · ')
}

/** The latest test run on this exact version: it opens its result. */
function LatestRunLink({ slug, run }: { readonly slug: string; readonly run: PromptTestRunSummary }) {
  const who = startedBy(run)
  const words = [isLiveRetest(run) ? LIVE_RETEST_WORD : null, runResultWords(run), who && byLine(who)]
  return (
    <RunLink slug={slug} runId={run.id} className={LINK_CLASS} testId="version-latest-run">
      {words.filter(Boolean).join(' · ')}
    </RunLink>
  )
}

function DeleteDraftButton({ promptId, version }: { readonly promptId: string; readonly version: PromptVersion }) {
  const [open, setOpen] = useState(false)
  const save = useInstantSave()
  const refresh = useRefreshPrompts()
  const confirmed = async () => {
    const done = await save.run(async () => {
      await deleteDraft(promptId, version.id)
      await refresh()
    }, NOT_CHANGED)
    if (done) setOpen(false)
  }
  return (
    <>
      <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} onClick={() => { save.reset(); setOpen(true) }}>
        {DELETE_DRAFT}
      </Button>
      <ConfirmWithTick
        open={open} words={deleteDraftWords(version.version_number)} busy={save.phase === 'saving'} refused={save.refused}
        onConfirm={() => { void confirmed() }} onCancel={() => setOpen(false)}
      />
    </>
  )
}

function ClearHarnessNoteButton({ promptId, version }: { readonly promptId: string; readonly version: PromptVersion }) {
  const [open, setOpen] = useState(false)
  const save = useInstantSave()
  const refresh = useRefreshPrompts()
  const confirmed = async () => {
    const done = await save.run(async () => {
      await clearHarnessNote(promptId, version.id)
      await refresh()
    }, NOT_CHANGED)
    if (done) setOpen(false)
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => { save.reset(); setOpen(true) }}>
        {CLEAR_HARNESS_NOTE}
      </Button>
      <span className="text-[11.5px] text-muted-foreground">{CLEAR_NOTE_CARD_COPY}</span>
      <ConfirmWithTick
        open={open} words={clearHarnessNoteWords(version.version_number)} busy={save.phase === 'saving'} refused={save.refused}
        onConfirm={() => { void confirmed() }} onCancel={() => setOpen(false)}
      />
    </div>
  )
}

export interface VersionRowProps {
  readonly promptId: string
  /** The prompt's slug, for the address of a test run's result. */
  readonly slug: string
  readonly version: PromptVersion
  /** The newest change that made this version live, from the record. */
  readonly change: PromptChange | undefined
  readonly readOnly: boolean
  readonly onRollBack: (version: PromptVersion) => void
}

export function VersionRow({ promptId, slug, version, change, readOnly, onRollBack }: VersionRowProps) {
  const canClearNote = !readOnly && !promptId.startsWith('/') && version.created_by === HARNESS_AUTHOR
    && (Boolean(version.change_note) || Boolean(version.aim))
  return (
    <li className="flex flex-wrap items-start gap-3 py-3" data-testid={`version-${version.version_number}`}>
      <div className="flex min-w-[12rem] flex-1 flex-col gap-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-foreground">{versionWords(version.version_number)}</span>
          <StateChip tone={STATE_TONES[version.status]}>{STATE_WORDS[version.status]}</StateChip>
          {change?.without_test && <StateChip tone="warning" testId="without-test-mark">{WITHOUT_TEST_MARK}</StateChip>}
        </div>
        <span className="text-[12.5px] text-muted-foreground" data-testid="version-when-who">{whenAndWho(version)}</span>
        {change && <span className="text-[12.5px] text-muted-foreground">{changeLine(change, dayOf(change.made_at))}</span>}
        {change?.reason && <span className="text-[12.5px] text-foreground" data-testid="version-reason">{reasonLine(change.reason)}</span>}
        {version.change_note && <span className="text-[12.5px] text-muted-foreground">{noteLine(version.change_note)}</span>}
        {canClearNote && <ClearHarnessNoteButton promptId={promptId} version={version} />}
        {version.latest_run && <LatestRunLink slug={slug} run={version.latest_run} />}
      </div>
      {!readOnly && version.status === 'archived' && (
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => onRollBack(version)}>{ROLL_BACK}</Button>
      )}
      {!readOnly && version.status === 'draft' && <DeleteDraftButton promptId={promptId} version={version} />}
    </li>
  )
}
