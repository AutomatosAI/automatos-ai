'use client'

/**
 * PRD-300 §5.13 (US-214) — changing an open dashboard by saying, as state, for a manager.
 *
 * - A sentence goes to Auto as one chat turn naming the dashboard by its title and id and, from the panel, the tile
 *   by its label (Data's `describeDashboard` writes the text). The next sentence continues the same chat.
 * - The draft that comes back carries the dashboard's id and is held in Data's store for it; Stop puts back what was
 *   held before. With no draft, Auto's words go in the note with "Nothing was added". Discarding or saving the
 *   change while another is being drafted stops that turn, and nothing puts the dropped change back.
 * - Remove (in the panel) removes the tile from the document shown, or from the change already held, by Data's edit,
 *   and holds the result as a change like any other.
 * - The outcome of a save is said once: a draft saved on the Dashboards page leaves it in the saved-outcome store for
 *   this dashboard, and the view takes it when it mounts.
 */
import { useEffect, useState } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import type { DescribeOutcome } from '@/lib/dashboards/describe'
import { useHeldDraft, type HeldDraft } from '@/lib/dashboards/draft-store'
import { removePart } from '@/lib/dashboards/edit'
import type { DashboardAnswer } from '@/lib/dashboards/types'

import { noteOf, type Note } from './outcomes'
import { outcomeFor, useSavedOutcomeStore } from './saved-outcome'
import { useDescribeTurn, type DescribeTurn } from './use-describe-turn'
import { useHolding } from './use-holding'

export interface DashboardChanges {
  readonly turn: DescribeTurn
  /** The change held for this dashboard, or null. */
  readonly held: HeldDraft | null
  readonly note: Note | null
  /** Auto's answer to a sentence sent from the panel. */
  readonly panelAnswer: string | null
  readonly failure: string | null
  readonly outcome: string | null
  readonly send: (sentence: string, tileLabel: string | null) => Promise<DescribeOutcome['kind']>
  readonly remove: (componentId: string) => void
  readonly discard: () => void
  readonly saved: (sentence: string) => void
}

/** A note as the panel says it: Auto's words, then the line under them. */
function inOneLine(note: Note | null): string | null {
  return note === null ? null : [note.words, note.after].filter((part) => part !== undefined).join(' ')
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

export function useDashboardChanges(answer: DashboardAnswer): DashboardChanges {
  const { id, title, described_as } = answer.dashboard
  const workspaceId = useWorkspace().workspace?.id
  const stored = useHeldDraft(workspaceId)
  const held = stored !== null && stored.draft.dashboard_id === id ? stored : null
  const holding = useHolding(workspaceId)
  const turn = useDescribeTurn()
  const [chatId, setChatId] = useState<string | null>(null)
  const [note, setNote] = useState<Note | null>(null)
  const [panelAnswer, setPanelAnswer] = useState<string | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const [outcome, setOutcome] = useTakenOutcome(workspaceId, id)

  const send = async (sentence: string, tileLabel: string | null) => {
    const storedBefore = stored
    setNote(null)
    setPanelAnswer(null)
    setFailure(null)
    setOutcome(null)
    const dashboard = { id, title, tileLabel }
    const since = holding.mark()
    const end = await turn.start({ sentence, chatId: held?.chatId ?? chatId, dashboard }, holding.put)
    // Discarded or saved while the turn ran: the turn was stopped, and its ending changes nothing.
    if (holding.mark() !== since) return end.outcome.kind
    setChatId(end.chatId)
    if (end.outcome.kind === 'stopped') holding.restore(storedBefore)
    else if (end.outcome.kind === 'failed') setFailure(end.outcome.sentence)
    else if (tileLabel !== null) setPanelAnswer(inOneLine(noteOf(end, true)))
    else setNote(noteOf(end, true))
    return end.outcome.kind
  }

  const remove = (componentId: string) => {
    const base = held?.draft.document ?? answer.document
    if (base === null) return
    const edited = removePart(base, componentId)
    if (edited.refused !== null) {
      setFailure(edited.refused)
      return
    }
    setFailure(null)
    holding.put({ title, described_as, document: edited.message, dashboard_id: id }, held?.chatId ?? chatId)
  }

  const discard = () => {
    turn.stop()
    holding.clear()
  }
  const saved = (sentence: string) => {
    turn.stop()
    holding.clear()
    setOutcome(sentence)
  }

  return { turn, held, note, panelAnswer, failure, outcome, send, remove, discard, saved }
}
