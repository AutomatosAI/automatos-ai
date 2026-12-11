'use client'

/**
 * PRD-300 §5.13 (US-213) — the Dashboards page's draft, as state: the turns with Auto, the draft Data's store holds
 * for the workspace (one without a dashboard id is a new dashboard), what Auto said, and saving or discarding it.
 *
 * - A turn's draft is held as it arrives, so the real tiles replace the placeholders; Stop puts back what was held
 *   before the turn (nothing, on a first turn), so a stopped turn keeps nothing. Discard while a change is being
 *   drafted stops that turn too, and nothing puts the discarded draft back.
 * - The note holds Auto's closing words; with no draft, the line that none was made (or that nothing was added to the
 *   draft already there).
 * - The slim box continues the chat the draft came from; a starting point's draft has none, so its first change
 *   starts one. A draft from a chat is marked as made by Auto when saved; a starting point's is not.
 * - Save makes the dashboard with the checked document the figures were read for, says the outcome on the dashboard
 *   it opens, and drops the draft. A refusal is the server's sentence, and the draft is kept.
 */
import { useState } from 'react'
import { useRouter } from 'next/navigation'

import { useWorkspace } from '@/components/workspace-provider'
import { useMakeDashboard } from '@/hooks/use-dashboard-edit'
import { useHeldDraft, type HeldDraft } from '@/lib/dashboards/draft-store'
import type { DescribeOutcome } from '@/lib/dashboards/describe'
import type { DraftAnswer, Starter } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { dashboardHref } from '../page/hrefs'
import { madeSentence, noteOf, type Note } from './outcomes'
import { useSavedOutcomeStore } from './saved-outcome'
import { useHolding } from './use-holding'
import { useDescribeTurn, type DescribeTurn } from './use-describe-turn'

export interface NewDashboardState {
  readonly turn: DescribeTurn
  /** The new dashboard's draft held for this workspace, or null. */
  readonly held: HeldDraft | null
  readonly note: Note | null
  readonly failure: string | null
  readonly saveRefused: string | null
  readonly saving: boolean
  /** Describes a dashboard (the full box) or a change to the draft (the slim box). */
  readonly describe: (sentence: string) => Promise<DescribeOutcome['kind']>
  readonly startFrom: (starter: Starter) => void
  readonly discard: () => void
  readonly save: (answer: DraftAnswer) => Promise<void>
}

function useSave(workspace: string, held: HeldDraft | null, drop: () => void) {
  const make = useMakeDashboard()
  const router = useRouter()
  const say = useSavedOutcomeStore((state) => state.say)
  const [refused, setRefused] = useState<string | null>(null)
  const save = async (answer: DraftAnswer) => {
    if (held === null) return
    setRefused(null)
    try {
      const change = await make.mutateAsync({
        title: held.draft.title,
        document: answer.document,
        ...(held.draft.described_as === null ? {} : { described_as: held.draft.described_as }),
        made_by_auto: held.chatId !== null,
      })
      say({ workspaceId: held.workspaceId, dashboardId: change.dashboard.id, sentence: madeSentence(change, workspace) })
      drop()
      router.push(dashboardHref(change.dashboard.id))
    } catch (error) {
      setRefused(themeErrorMessage(error))
    }
  }
  return { save, refused, saving: make.isLoading, clearRefused: () => setRefused(null) }
}

export function useNewDashboard(): NewDashboardState {
  const workspace = useWorkspace().workspace
  const stored = useHeldDraft(workspace?.id)
  const held = stored !== null && stored.draft.dashboard_id === null ? stored : null
  const holding = useHolding(workspace?.id)
  const turn = useDescribeTurn()
  const [chatId, setChatId] = useState<string | null>(null)
  const [note, setNote] = useState<Note | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const drop = () => {
    turn.stop()
    holding.clear()
    setChatId(null)
    setNote(null)
  }
  const saving = useSave(workspace?.name ?? '', held, drop)

  const describe = async (sentence: string) => {
    const before = held
    const storedBefore = stored
    setNote(null)
    setFailure(null)
    saving.clearRefused()
    const since = holding.mark()
    const end = await turn.start({ sentence, chatId: before?.chatId ?? chatId }, holding.put)
    // Discarded (or saved) while the turn ran: the turn was stopped, and its ending changes nothing.
    if (holding.mark() !== since) return end.outcome.kind
    setChatId(end.chatId)
    if (end.outcome.kind === 'stopped') holding.restore(storedBefore)
    else if (end.outcome.kind === 'failed') setFailure(end.outcome.sentence)
    else setNote(noteOf(end, before !== null))
    return end.outcome.kind
  }

  const startFrom = (starter: Starter) => {
    if (starter.document === null) {
      void describe(starter.described_as)
      return
    }
    setNote(null)
    holding.put({ title: starter.title, described_as: starter.described_as, document: starter.document, dashboard_id: null }, null)
  }

  return {
    turn, held, note, failure, describe, startFrom, discard: drop,
    save: saving.save, saveRefused: saving.refused, saving: saving.saving,
  }
}
