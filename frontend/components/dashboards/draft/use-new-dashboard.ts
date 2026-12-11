'use client'

/**
 * PRD-300 §5.13 (US-213) and the "Tell Auto" bar (11 Dec) — the Dashboards page's draft, as state: the sentences said
 * to Auto (./use-sentences.ts: the turn, Keep, Undo, Stop, Earlier), the draft Data's store holds for the workspace
 * (one without a dashboard id is a new dashboard), and saving or discarding it.
 *
 * - The first sentence comes from the page's box; from then on the dashboard being described has the bar pinned to its
 *   bottom (`describing`: Auto works, a draft is held, or the latest answer is still shown).
 * - A turn's draft is held as it arrives, so the real tiles replace the placeholders; Stop puts back what was held
 *   before the turn (nothing, on a first turn). Discard while a change is being drafted stops that turn too, and
 *   nothing puts the discarded draft back.
 * - The bar continues the chat the draft came from; a starting point's draft has none, so its first change starts
 *   one. A draft from a chat is marked as made by Auto when saved; a starting point's is not.
 * - Save makes the dashboard with the checked document the figures were read for, says the outcome on the dashboard
 *   it opens, and drops the draft. A refusal is the server's sentence, and the draft is kept.
 */
import { useState } from 'react'
import { useRouter } from 'next/navigation'

import { useWorkspace } from '@/components/workspace-provider'
import { useMakeDashboard } from '@/hooks/use-dashboard-edit'
import { useHeldDraft, type HeldDraft } from '@/lib/dashboards/draft-store'
import type { DraftAnswer, Starter } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { dashboardHref } from '../page/hrefs'
import { madeSentence } from './outcomes'
import { useSavedOutcomeStore } from './saved-outcome'
import { useSentences, type Sentences } from './use-sentences'

export interface NewDashboardState {
  readonly sentences: Sentences
  /** The new dashboard's draft held for this workspace, or null. */
  readonly held: HeldDraft | null
  /** The dashboard is being described: the bar is shown in place of the page's box. */
  readonly describing: boolean
  readonly saveRefused: string | null
  readonly saving: boolean
  /** Describes a dashboard (the page's box) or a change to the draft (the bar). */
  readonly describe: (sentence: string) => void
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
  const sentences = useSentences({
    workspaceId: workspace?.id, stored, held, base: null,
    request: (sentence, _tileIds, chatId) => ({ sentence, chatId }),
  })
  const drop = () => {
    sentences.drop()
    sentences.forgetChat()
  }
  const saving = useSave(workspace?.name ?? '', held, drop)
  const describe = (sentence: string) => {
    saving.clearRefused()
    void sentences.send(sentence, [])
  }
  const startFrom = (starter: Starter) => {
    if (starter.document === null) {
      describe(starter.described_as)
      return
    }
    sentences.holding.put({ title: starter.title, described_as: starter.described_as, document: starter.document, dashboard_id: null }, null)
  }
  return {
    sentences, held, describing: sentences.turn.running || held !== null || sentences.card !== null,
    describe, startFrom, discard: drop,
    save: saving.save, saveRefused: saving.refused, saving: saving.saving,
  }
}
