'use client'

/**
 * PRD-300 §5.13 (US-215, US-217) — what a manager's controls of an open dashboard open, as state: the editor (with
 * the document it starts from), the history, a comparison, the "Tell Auto" bar (`tell`, ../draft/use-tell-auto.ts),
 * and the one outcome the page says (a version saved, approved, refused or shown again).
 *
 * The bar's state lives here, beside the editor's, because the bar stays on the page while the dashboard is changed
 * by hand: a tile asked about from its frame is attached to it, and a sentence sent leaves the editor first, keeping
 * the change made by hand as the unsaved change. The editor can be opened (`startEditing`, by Edit and while editing:
 * ../open/use-edit-mode.ts) only while there is something to change (the change held for this dashboard, else the
 * shown version) and Auto is not working on a sentence; it keeps a change Auto answered and that was not kept yet, so
 * editing starts from it.
 */
import { useState } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import type { CompareDashboardAgainst } from '@/hooks/use-dashboard-history'
import { useHeldDraft } from '@/lib/dashboards/draft-store'
import type { DashboardAnswer, PageMessage } from '@/lib/dashboards/types'

import { useTellAuto, type TellAuto } from '../draft/use-tell-auto'

export interface DashboardTools {
  /** The document the open editor started from, or null while it is closed. */
  readonly editing: PageMessage | null
  /** Opens the editor; undefined while there is nothing to change or Auto works on a sentence. */
  readonly startEditing: (() => void) | undefined
  readonly stopEditing: () => void
  readonly history: boolean
  readonly setHistory: (open: boolean) => void
  readonly comparing: CompareDashboardAgainst | null
  readonly compare: (against: CompareDashboardAgainst) => void
  readonly closeCompare: () => void
  /** The "Tell Auto" bar. */
  readonly tell: TellAuto
  readonly outcome: string | null
  /** Says an outcome, closing the editor and the history. */
  readonly say: (sentence: string) => void
}

export function useDashboardTools(answer: DashboardAnswer): DashboardTools {
  const held = useHeldDraft(useWorkspace().workspace?.id)
  const tell = useTellAuto(answer)
  const [editing, setEditing] = useState<PageMessage | null>(null)
  const [history, setHistory] = useState(false)
  const [comparing, setComparing] = useState<CompareDashboardAgainst | null>(null)
  const [outcome, setOutcome] = useState<string | null>(null)
  const base = held !== null && held.draft.dashboard_id === answer.dashboard.id ? held.draft.document : answer.document
  return {
    editing,
    startEditing:
      base === null || tell.sentences.turn.running
        ? undefined
        : () => {
            tell.sentences.keep(false)
            setOutcome(null)
            setEditing(base)
          },
    stopEditing: () => setEditing(null),
    history,
    setHistory,
    comparing,
    compare: setComparing,
    closeCompare: () => setComparing(null),
    tell,
    outcome,
    say: (sentence) => {
      setEditing(null)
      setHistory(false)
      setOutcome(sentence)
    },
  }
}
