'use client'

/**
 * PRD-300, the "Tell Auto" bar (A2 to A4) — changing an open dashboard by saying, for a manager, as state. It replaces
 * the box and the tile panel's state (`useDashboardChanges`) and keeps what they did:
 *
 * - A sentence goes to Auto as one chat turn naming the dashboard by its title and id and the attached tiles by their
 *   labels (Data's `describeDashboard` writes the text); the next sentence continues the same chat.
 * - The draft that comes back carries the dashboard's id and is held in Data's store for it (./use-sentences.ts
 *   stacks the sentences, with Keep, Undo and Stop).
 * - A tile's menu "Remove" removes the tile from the document drawn, by Data's edit, as a change kept like any other.
 * - The outcome of a save is said once: a draft saved on the Dashboards page leaves it in the saved-outcome store.
 *
 * `attachTile(partId)` attaches a tile to the next sentence: the one way a tile is asked about. The tile menu's "Ask
 * Auto about this tile", the bar's "Attach a tile" then a click on a tile, and the frame's "Ask Auto" while the
 * dashboard is changed by hand all call it.
 *
 * `send(sentence, from)`: a sentence sent while the dashboard is changed by hand gives the change made by hand, when
 * there is one. It is kept as the unsaved change first (held in Data's store, as a change Auto drafted is), and the
 * sentence starts from it.
 *
 * A sentence sent while a change waits unsaved for this dashboard (one Auto drafted, or one made by hand) carries
 * that change's document as it was before the sentence (`heldDocument`), so Auto reads what is on the screen. With
 * only the saved version shown, nothing more is sent.
 *
 * Data's store holds one draft for the workspace. While it holds a draft for another dashboard, a sentence or a
 * Remove here would replace it, so each asks first (`replacing`: Keep the draft changes nothing; Replace it goes on).
 * Each draft put here is held with the shown version it was made from (`baseVersionOf`), which its save names.
 */
import { useEffect, useState } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import { useHeldDraft, type HeldDraft } from '@/lib/dashboards/draft-store'
import { removePart } from '@/lib/dashboards/edit'
import type { DashboardAnswer, PageMessage } from '@/lib/dashboards/types'

import { tileLabelOf } from './exchanges'
import { outcomeFor, useSavedOutcomeStore } from './saved-outcome'
import { useAttached, type Attached } from './use-attached'
import { useSentences, type Sentences, type SentencesInput } from './use-sentences'

export interface TellAuto {
  readonly sentences: Sentences
  readonly attached: Attached
  /** The change held for this dashboard, or null. */
  readonly held: HeldDraft | null
  /** Why a tile could not be removed, or null. */
  readonly refused: string | null
  readonly outcome: string | null
  /**
   * Sends the field's sentence with the tiles attached; `from`, a change made by hand, is kept first, and `leaving`
   * runs just before (the editor closing). Asks first when a draft for another dashboard would be replaced.
   */
  readonly send: (sentence: string, from?: PageMessage | null, leaving?: () => void) => void
  readonly attachTile: (partId: string) => void
  /** Takes the tile out as an unsaved change, asking first when that replaces a draft held elsewhere; `then` runs
   * once it is taken out (never when the person keeps the other draft). */
  readonly remove: (componentId: string, then?: () => void) => void
  readonly discard: () => void
  readonly saved: (sentence: string) => void
  /** The question before a draft held for another dashboard is replaced. */
  readonly replacing: Replacing
}

/** The question before a draft held for another dashboard is replaced: open while a send or a Remove waits on it. */
export interface Replacing {
  readonly open: boolean
  readonly keep: () => void
  readonly replace: () => void
}

/** Runs an act at once, or, while `elsewhere` (a draft for another dashboard is held), once the person says Replace it. */
function useAskBeforeReplacing(elsewhere: boolean) {
  const [pending, setPending] = useState<(() => void) | null>(null)
  const askFirst = (act: () => void) => (elsewhere ? setPending(() => act) : act())
  const replacing: Replacing = {
    open: pending !== null,
    keep: () => setPending(null),
    replace: () => {
      setPending(null)
      pending?.()
    },
  }
  return { askFirst, replacing }
}

/** The outcome a save on the Dashboards page left for this dashboard, taken once. */
function useTakenOutcome(workspaceId: string | undefined, dashboardId: string) {
  const left = useSavedOutcomeStore((state) => outcomeFor(state.outcome, workspaceId, dashboardId))
  const clearLeft = useSavedOutcomeStore((state) => state.clear)
  const [outcome, setOutcome] = useState<string | null>(left)
  useEffect(() => {
    if (left !== null) clearLeft()
  }, [left, clearLeft])
  return [outcome, setOutcome] as const
}

/** A sentence's request about this dashboard: its title and id, the attached tiles' labels, and the change waiting. */
function changeRequest(id: string, title: string): SentencesInput['request'] {
  return (sentence, tileIds, chatId, from, waiting) => ({
    sentence,
    chatId,
    dashboard: { id, title, tileLabels: tileIds.map((tile) => tileLabelOf(from, tile)) },
    ...(waiting === null ? {} : { heldDocument: waiting }),
  })
}

/** The shown version a change to this dashboard is made from: the held change's own, else the one shown now. */
export function baseVersionOf(held: HeldDraft | null, answer: DashboardAnswer): string | null {
  return held?.baseVersion ?? answer.shown_version
}

/** A change made by hand to this dashboard, as the store holds it once it is kept. */
function keptOf(workspaceId: string, answer: DashboardAnswer, held: HeldDraft | null, from: PageMessage): HeldDraft {
  const { id, title, described_as } = answer.dashboard
  return {
    workspaceId, draft: { title, described_as, document: from, dashboard_id: id }, chatId: held?.chatId ?? null,
    baseVersion: baseVersionOf(held, answer),
  }
}

export function useTellAuto(answer: DashboardAnswer): TellAuto {
  const { id, title, described_as } = answer.dashboard
  const workspaceId = useWorkspace().workspace?.id
  const stored = useHeldDraft(workspaceId)
  const held = stored !== null && stored.draft.dashboard_id === id ? stored : null
  const { askFirst, replacing } = useAskBeforeReplacing(stored !== null && held === null)
  const document = held?.draft.document ?? answer.document
  const attached = useAttached()
  const sentences = useSentences({
    workspaceId, stored, held, base: answer.document, baseVersion: baseVersionOf(held, answer),
    request: changeRequest(id, title),
  })
  const [refused, setRefused] = useState<string | null>(null)
  const [outcome, setOutcome] = useTakenOutcome(workspaceId, id)
  // A change made by hand, held as the unsaved change: what the store holds once it is put there.
  const keptByHand = (from: PageMessage | null | undefined): HeldDraft | undefined => {
    if (from === null || from === undefined || workspaceId === undefined) return undefined
    const kept = keptOf(workspaceId, answer, held, from)
    sentences.holding.put(kept.draft, kept.chatId)
    return kept
  }

  const send = (sentence: string, from?: PageMessage | null, leaving?: () => void) => askFirst(() => {
    leaving?.()
    setRefused(null)
    setOutcome(null)
    void sentences.send(sentence, attached.ids, keptByHand(from)).then((fate) => {
      if (fate === 'open' || fate === 'no_change') attached.clear()
    })
  })
  const attachTile = (partId: string) => {
    attached.attach(partId)
    sentences.field.focus()
  }
  const remove = (componentId: string, then?: () => void) => askFirst(() => {
    const edited = document === null ? null : removePart(document, componentId)
    setRefused(edited?.refused ?? null)
    if (edited === null || edited.refused !== null) return
    sentences.keep(false)
    sentences.holding.put({ title, described_as, document: edited.message, dashboard_id: id }, held?.chatId ?? null)
    then?.()
  })
  const discard = () => {
    sentences.drop()
    attached.clear()
  }
  const saved = (sentence: string) => {
    discard()
    setOutcome(sentence)
  }
  return { sentences, attached, held, refused, outcome, send, attachTile, remove, discard, saved, replacing }
}
